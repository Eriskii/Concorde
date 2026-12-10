//! GPU safety rule 0 for this crate's kernels: every loop has fuel (a source check), and running out of it fails the
//! stage through the fuel buffer (a tiny input with every budget cut to a few steps). Run the GPU test with
//! `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-ty --test fuel -- --test-threads=1`.

use concorde_resolve::harness::write_crate;
use concorde_ty::fuel::{self, FuelOpts, SITES};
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
    World::new_with(vec![spec], &FuelOpts { stats: false, cap }).unwrap()
}

/// A tiny crate lowers with the real budgets and no loop runs out; with every budget cut to one step the loops run
/// out, the fuel buffer says where, and `lower_headers` fails instead of returning tables.
#[test]
fn exhausted_fuel_fails_the_stage() {
    let w = tiny(None);
    let l = w.lower().unwrap();
    assert!(l.nw() > 0);
    assert_eq!(l.interner.fuel.as_slice()[fuel::W_OUT], 0);

    let w = tiny(Some(1));
    let l = concorde_ty::lower_once(
        &w.stack.ctx,
        &w.input(),
        concorde_ty::Limits::for_nodes(w.input().n_nodes),
        concorde_ty::Caps::for_nodes(w.input().n_nodes),
    )
    .unwrap();
    let f = l.interner.fuel.as_slice();
    println!("cap 1: {} loop exits ran out, largest site {}", f[fuel::W_OUT], f[fuel::W_SITE]);
    assert!(f[fuel::W_OUT] > 0);
    assert!(f[fuel::W_SITE] >= 1 && f[fuel::W_SITE] as usize <= SITES.len());
    let e = fuel::check(f).unwrap_err();
    assert!(e.contains("ran out of fuel"), "{e}");
    let e = w.lower().err().expect("lower_headers must fail when a loop ran out of fuel");
    assert!(e.contains("ran out of fuel"), "{e}");
}
