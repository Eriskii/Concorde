//! The whole item-position expansion of core, alloc, cfg_if and std: nothing is left unresolved, only a handful of
//! diagnostics, and the result is deterministic and the same with the Metal interpreters.
#![cfg(feature = "syntax")]
mod support;
use concorde_expand::driver::Expander;
use concorde_expand::gpu::{self, GpuBackend, GpuCaps, GpuExpander};
use concorde_expand::tok::*;
use concorde_gpu::MetalContext;
use support::corpus;

fn specs() -> Vec<&'static corpus::CrateSpec> {
    vec![&corpus::CORE, &corpus::ALLOC, &corpus::CFG_IF, &corpus::STD]
}

/// FNV-1a over the kind, flags, text and context of every output token of every expansion (deferred bodies
/// materialized). Context ids depend on the order expansions were started in (the batch backend starts its jobs
/// first), so a context counts as the macro whose expansion marked it; symbol ids depend on when a name was first
/// needed, so an identifier counts as its text.
fn expansion_hashes(ex: &mut Expander) -> Vec<u64> {
    (0..ex.expansions.len())
        .map(|i| {
            let mut h = 0xcbf29ce484222325u64;
            let mut feed = |v: u64| h = (h ^ v).wrapping_mul(0x100000001b3);
            for (kd, fl, lo, hi, aux, c) in ex.expansion_tokens(i).unwrap() {
                let cm = if c == 0 { u32::MAX } else { ex.hyg.expn[ex.hyg.ctx[c as usize].expn as usize].macro_id };
                feed(kd as u64);
                feed(fl as u64);
                feed(cm as u64);
                if kd == kind::IDENT || kd == kind::LIFETIME {
                    if aux == DOLLAR_CRATE {
                        feed(1);
                    } else {
                        ex.syms.text(&ex.src, aux).iter().for_each(|&b| feed(b as u64));
                    }
                } else if kind::is_lit(kd) {
                    ex.src.text(lo, hi).iter().for_each(|&b| feed(b as u64));
                } else {
                    feed(aux as u64);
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
    let (mut a, rounds) = run();
    println!("{rounds} rounds, {} expansions, {} diagnostics", a.ex.expansions.len(), a.ex.diags.len());
    for d in a.ex.diags.iter().take(5) {
        println!("  diag: {}", d.msg);
    }
    assert_eq!(a.ex.pending_calls(), 0, "unexpanded invocations");
    assert!(a.ex.diags.len() <= 2, "{:?}", a.ex.diags);
    assert!(rounds <= 40);
    let (mut b, _) = run();
    assert_eq!(expansion_hashes(&mut a.ex), expansion_hashes(&mut b.ex), "two runs differ");
    assert_eq!(a.ex.arena.head, b.ex.arena.head);
    assert_eq!(a.ex.arena.parent, b.ex.arena.parent);
    assert_eq!(a.ex.arena.payload, b.ex.arena.payload);
}

#[test]
fn metal_interpreters_give_the_same_expansions() {
    if let Err(e) = concorde_gpu::safety::unbounded("the GPU macro expander") {
        eprintln!("skipping: {e}");
        return;
    }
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
    let (mut x, mut y) = (expansion_hashes(&mut cpu.ex), expansion_hashes(&mut g.ex));
    x.sort();
    y.sort();
    assert_eq!(x, y);
}
