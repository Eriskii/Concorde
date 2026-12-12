//! GPU safety rule 0 for this crate's kernels: every loop has fuel and every looping kernel a per-thread cap (source
//! checks), every command buffer fits its time (a static check of the buffers `pipeline.rs` makes), and running out of
//! fuel fails the stage through the fuel buffer (a tiny input with every budget cut to a few steps). The source checks
//! run without a GPU (`cargo test --release -p concorde-ty --test fuel -- --skip exhausted`); the GPU test with
//! `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-ty --test fuel -- --test-threads=1`.

use concorde_gpu::safety;
use concorde_resolve::harness::write_crate;
use concorde_ty::fuel::{self, FuelOpts, KERNELS, SITES};
use concorde_ty::harness::World;
use std::collections::BTreeSet;

/// Every `while` and `for` of every shader is followed by a `FUEL_STEP` of a known site (or is marked as bounded by a
/// constant), and every site is used.
#[test]
fn every_loop_has_fuel() {
    let known: BTreeSet<&str> = SITES.iter().map(|s| s.0).collect();
    let mut used = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut bad = vec![];
    for lib in concorde_ty::LIBS {
        for (file, src) in lib.shaders {
            if !seen.insert(*file) {
                continue;
            }
            let lines: Vec<&str> = src.lines().collect();
            for (i, line) in lines.iter().enumerate() {
                let code = line.split("//").next().unwrap();
                if code.trim_start().starts_with("#define") {
                    continue;
                }
                for step in code.split("FUEL_STEP(").skip(1) {
                    let site = step.split(')').next().unwrap().rsplit(',').next().unwrap().trim();
                    if !known.contains(site) {
                        bad.push(format!("{file}:{}: unknown fuel site {site}", i + 1));
                    }
                    used.insert(site.to_string());
                }
                if !code.contains("while (") && !code.contains("for (") {
                    continue;
                }
                let next = lines.get(i + 1).copied().unwrap_or("");
                if !line.contains("// fuel: bounded") && !next.contains("FUEL_STEP(") {
                    bad.push(format!("{file}:{}: loop without fuel: {}", i + 1, line.trim()));
                }
            }
        }
    }
    for s in &known {
        if !used.contains(*s) {
            bad.push(format!("site {s} is never used"));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Every kernel that takes the fuel buffer (`[[buffer(30)]]`) is in `fuel::KERNELS`, returns at once when its command
/// buffer's pool is empty, and starts its threads' fuel with its own cap; every kernel of `KERNELS` is one of them, and
/// the host binds the fuel buffer only for those.
#[test]
fn every_looping_kernel_has_a_cap() {
    let known: BTreeSet<&str> = KERNELS.iter().map(|k| k.0).collect();
    let (mut found, mut seen, mut bad) = (BTreeSet::new(), BTreeSet::new(), vec![]);
    for lib in concorde_ty::LIBS {
        for (file, src) in lib.shaders {
            if !seen.insert(*file) {
                continue;
            }
            // Parameter-list macros (`#define X_BINDINGS ...`) that declare the fuel buffer.
            let mut takes = vec!["[[buffer(30)]]".to_string()];
            for def in src.split("#define ").skip(1) {
                let mut text = String::new();
                for l in def.lines() {
                    text.push_str(l);
                    if !l.ends_with('\\') {
                        break;
                    }
                }
                if text.contains("[[buffer(30)]]") {
                    takes.push(def.split_whitespace().next().unwrap().to_string());
                }
            }
            for chunk in src.split("kernel void ").skip(1) {
                let name = chunk.split('(').next().unwrap().trim();
                let body = &chunk[..chunk.find("\n}").unwrap_or(chunk.len())];
                if !takes.iter().any(|t| body.contains(t.as_str())) {
                    continue;
                }
                found.insert(name.to_string());
                if !known.contains(name) {
                    bad.push(format!("{file}: kernel {name} takes the fuel buffer but is not in fuel::KERNELS"));
                }
                if !body.contains("!ty_fuel_alive(fu_buf)) return;") {
                    bad.push(format!("{file}: kernel {name} does not return when its pool is empty"));
                }
                if !body.contains(&format!("ty_fuel_begin(fu_buf, TY_K_{name}, TY_CAP_{name})")) {
                    bad.push(format!("{file}: kernel {name} does not start its fuel with its own cap"));
                }
            }
        }
    }
    for k in &known {
        if !found.contains(*k) {
            bad.push(format!("fuel::KERNELS has {k}, which takes no fuel buffer"));
        }
    }
    let host = ["interner.rs", "pipeline.rs", "preds.rs", "index.rs", "rounds.rs"];
    for f in host {
        let src = std::fs::read_to_string(format!("{}/src/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap();
        for b in src.split("bind_fuel(").skip(1) {
            let Some(name) = b.split('"').nth(1) else { continue };
            if b.starts_with("&self") {
                continue;
            }
            if !known.contains(name) {
                bad.push(format!("{f}: bind_fuel for {name}, which is not in fuel::KERNELS"));
            }
        }
        if src.contains("set_buffer(fuel::BUF") || src.contains("set_buffer(FUEL") {
            bad.push(format!("{f}: binds the fuel buffer without bind_fuel"));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The looping kernels of each command buffer `pipeline.rs` encodes (a mirror: `Interner::end_buffer` checks the real
/// ones as they are encoded and refuses to commit one over its time).
fn buffers() -> Vec<(String, Vec<&'static str>)> {
    let inst = ["ty_inst_size", "ty_inst_copy"].repeat(concorde_ty::INST_ROUNDS);
    let generics = ["ls_insert", "ls_assign", "ty_insert", "ty_ident_req", "ls_insert", "ls_assign"];
    let per = fuel::rounds_per_buffer();
    vec![
        (
            "preparation".into(),
            vec![
                "ty_insert",
                "ty_attrs",
                "ty_gen_info",
                "ty_classify",
                "ty_wscatter",
                "ty_kids_count",
                "ty_kids_emit",
                "ty_leaf_info",
            ],
        ),
        ("instances and generics".into(), [inst, generics.to_vec()].concat()),
        (format!("{per} lowering rounds"), fuel::ROUND.repeat(per)),
        (
            "predicates".into(),
            vec!["ty_pred_flag", "ty_pred_count", "ty_pred_emit", "ls_insert", "ls_assign", "ty_insert"],
        ),
        ("impl index".into(), vec!["ix_flag", "ix_rec", "ix_spec"]),
    ]
}

/// Every command buffer's worst case (`fuel::buffer_ms`: its dispatches' caps in a row and its pool) is within
/// `safety::TARGET_MS`, with the caps and the pool of `fuel.rs`.
#[test]
fn every_command_buffer_fits_its_time() {
    assert!(fuel::POOL as u64 <= safety::POOL_MAX);
    for (name, kernels) in buffers() {
        let caps: Vec<u64> = kernels.iter().map(|k| fuel::cap(k) as u64).collect();
        let ms = fuel::buffer_ms(&caps);
        println!(
            "{name:<24} {:>2} looping dispatches, {:>7} steps of caps: {ms:5.1} ms",
            caps.len(),
            caps.iter().sum::<u64>()
        );
        assert!(ms <= safety::TARGET_MS, "{name}: {ms:.1} ms");
    }
}

const TINY: &str = r#"
pub struct S<T> { x: T }
pub trait Tr { type A; fn f(&self) -> Self::A; }
pub trait Sub: Tr {}
impl<T> Tr for S<T> { type A = T; fn f(&self) -> T { loop {} } }
pub fn g<U: Tr>(a: S<u8>, b: &[u16], c: U::A) -> (u8, [u16; 4]) { loop {} }
"#;

fn tiny(cap: Option<u32>) -> World {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("concorde-ty-fuel");
    let spec = write_crate(&dir, "tiny", &[("lib.rs", TINY)], 2021, &[]);
    World::new_with(vec![spec], &FuelOpts { cap, ..Default::default() }).unwrap()
}

/// A tiny crate lowers with the real budgets and no loop runs out; with every budget cut to one step the loops run
/// out, the fuel buffer says where, and `lower_headers` fails instead of returning tables.
#[test]
fn exhausted_fuel_fails_the_stage() {
    let w = tiny(None);
    let l = w.lower().unwrap();
    assert!(l.nw() > 0);
    assert_eq!(fuel::outs(l.interner.fuel.as_slice()).0, 0);

    let w = tiny(Some(1));
    let l = concorde_ty::lower_once(
        &w.stack.ctx,
        &w.input(),
        concorde_ty::Limits::for_nodes(w.input().n_nodes),
        concorde_ty::Caps::for_nodes(w.input().n_nodes),
    )
    .unwrap();
    let f = l.interner.fuel.as_slice();
    let (outs, site) = fuel::outs(f);
    println!("cap 1: {outs} loop exits ran out, largest site {site}");
    assert!(outs > 0);
    assert!(site >= 1 && site as usize <= SITES.len());
    let e = fuel::check(f).unwrap_err();
    assert!(e.contains("ran out of fuel"), "{e}");
    let e = w.lower().err().expect("lower_headers must fail when a loop ran out of fuel");
    assert!(e.contains("ran out of fuel"), "{e}");
}
