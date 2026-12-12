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

/// Every kernel that takes the fuel buffer (`[[buffer(30)]]`) is in `fuel::KERNELS`, runs on when its command buffer's
/// pool is empty (its loops end at once and its threads still write their outputs), and starts its threads' fuel with
/// its own cap; every kernel of `KERNELS` is one of them, and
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
                // A drained pool ends every loop at its first step; no thread returns before it writes its outputs.
                if body.contains("fuel_alive") {
                    bad.push(format!(
                        "{file}: kernel {name} returns before writing its outputs when its pool is empty"
                    ));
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

/// Every group of dispatches (`fuel::Group`: what `Submit::fit` packs into command buffers) fits a command buffer of
/// its own, with its caps and its share of the pool on the std graph and on an arena eight times its size, in tight and
/// in wide runs (`Interner::end_buffer` checks every real command buffer as it is encoded and refuses to commit one
/// over its time).
#[test]
fn every_group_fits_a_command_buffer() {
    for wide in [false, true] {
        for nodes in [fuel::STD_NODES, 8 * fuel::STD_NODES] {
            for g in fuel::GROUPS {
                let caps = g.caps(wide);
                let pool = g.share(nodes, wide).min(fuel::room(&caps));
                let ms = fuel::buffer_ms(&caps, pool);
                println!(
                    "{:<24} wide {wide:<5} nodes {nodes:>9} {:>2} looping dispatches, {:>7} steps of caps, pool {pool:>10}: \
                     {ms:5.1} ms",
                    g.name,
                    caps.len(),
                    caps.iter().sum::<u64>()
                );
                // A share too big for one command buffer is cut to what fits (its threads may run out, and the run
                // is redone wide); the caps alone leave room for a pool.
                assert!(ms <= safety::TARGET_MS, "{}: {ms:.1} ms", g.name);
                assert!(fuel::room(&caps) >= 1 << 22, "{}: room for a pool of {}", g.name, fuel::room(&caps));
            }
        }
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
