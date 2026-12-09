//! The whole item-position expansion of core, alloc, cfg_if and std: nothing is left unresolved, only a handful of
//! diagnostics, and the result is deterministic and the same with the Metal interpreters.
#![cfg(feature = "syntax")]
mod support;
use eris_expand::driver::Expander;
use eris_expand::gpu::{self, GpuBackend, GpuCaps, GpuExpander};
use eris_gpu::MetalContext;
use support::corpus;

fn specs() -> Vec<&'static corpus::CrateSpec> {
    vec![&corpus::CORE, &corpus::ALLOC, &corpus::CFG_IF, &corpus::STD]
}

/// FNV-1a over the kind, flags, aux and context of every output token of every expansion. Context ids depend on
/// the order expansions were started in (the batch backend starts its jobs first), so a context counts as the macro
/// whose expansion marked it.
fn expansion_hashes(ex: &Expander) -> Vec<u64> {
    ex.expansions
        .iter()
        .map(|e| {
            let mut h = 0xcbf29ce484222325u64;
            for i in e.lo as usize..e.hi as usize {
                let c = ex.toks.ctx[i] as usize;
                let cm = if c == 0 { u32::MAX } else { ex.hyg.expn[ex.hyg.ctx[c].expn as usize].macro_id };
                for v in [ex.toks.kind[i] as u32, ex.toks.flags[i] as u32, ex.toks.aux[i], cm] {
                    h = (h ^ v as u64).wrapping_mul(0x100000001b3);
                }
            }
            h
        })
        .collect()
}

#[test]
fn std_item_expansion_is_complete_and_deterministic() {
    let run = || {
        let mut c = corpus::load(&specs());
        c.ex.start();
        let rounds = c.ex.run(&mut c.syn, 64).unwrap();
        (c, rounds)
    };
    let (a, rounds) = run();
    println!("{rounds} rounds, {} expansions, {} diagnostics", a.ex.expansions.len(), a.ex.diags.len());
    for d in a.ex.diags.iter().take(5) {
        println!("  diag: {}", d.msg);
    }
    assert_eq!(a.ex.pending_calls(), 0, "unexpanded invocations");
    assert!(a.ex.diags.len() <= 2, "{:?}", a.ex.diags);
    assert!(rounds <= 40);
    let (b, _) = run();
    assert_eq!(expansion_hashes(&a.ex), expansion_hashes(&b.ex), "two runs differ");
    assert_eq!(a.ex.arena.head, b.ex.arena.head);
    assert_eq!(a.ex.arena.parent, b.ex.arena.parent);
    assert_eq!(a.ex.arena.payload, b.ex.arena.payload);
}

#[test]
fn metal_interpreters_give_the_same_expansions() {
    let mut cpu = corpus::load(&specs());
    cpu.ex.start();
    cpu.ex.run(&mut cpu.syn, 64).unwrap();
    let mut mctx = MetalContext::empty().unwrap();
    gpu::register(&mut mctx).unwrap();
    let mut g = corpus::load(&specs());
    g.ex.start();
    let cap = g.ex.toks.len() + 6_000_000;
    let mut backend = GpuBackend { gpu: GpuExpander::new(&mctx, GpuCaps::default(), cap).unwrap(), min_jobs: 16 };
    g.ex.run_with(&mut g.syn, 64, Some(&mut backend)).unwrap();
    assert_eq!(cpu.ex.expansions.len(), g.ex.expansions.len());
    assert_eq!(cpu.ex.diags.len(), g.ex.diags.len());
    // Outputs sit at different token positions (the GPU writes its batch first), so compare the multiset.
    let (mut x, mut y) = (expansion_hashes(&cpu.ex), expansion_hashes(&g.ex));
    x.sort();
    y.sort();
    assert_eq!(x, y);
}
