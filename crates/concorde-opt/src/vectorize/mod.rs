//! Vectorization: 128-bit SIMD code from scalar loops and straight-line code.
pub mod bundle;
pub mod deps;
mod divide;
pub mod emit;
pub mod expr;
mod halves;
pub mod legal;
mod slp;
pub mod sme;
pub mod target;

pub use slp::{run as run_straight, run_with_features as run_straight_with_features};

use crate::ir::{BlockId, DomTree, SsaFn};
use crate::loops::LoopForest;
use crate::scev::Defs;
use crate::{FnFeatures, OptConfig, OptTarget};

/// Vectorizes the innermost loops where that pays. Returns how many.
pub fn run(f: &mut SsaFn, cfg: &OptConfig) -> usize {
    run_with_features(f, cfg, FnFeatures::scan(f))
}

/// Feature-gated [`run`]: skips `halves` when no loads/stores exist and skips loop vectorization in O(1) when acyclic.
pub fn run_with_features(f: &mut SsaFn, cfg: &OptConfig, feats: FnFeatures) -> usize {
    if feats.has(FnFeatures::HAS_LOAD | FnFeatures::HAS_STORE) {
        crate::check::pass(f, "vectorize.halves", halves::run);
    }
    if !feats.has(FnFeatures::HAS_CYCLE) {
        return 0;
    }
    if cfg.target == OptTarget::Arm64Macos && feats.has(FnFeatures::HAS_FLOAT) {
        let _ = sme::record_pre_neon_kernel(f);
    }
    crate::check::pass(f, "loop_opt.vectorize", |f| {
        vectorize_loops(f, cfg.target, None, &mut |f, header, why| {
            if why != Some("done before") && crate::dump::wanted().is_some_and(|w| f.name.contains(w)) {
                eprintln!("vectorize {} bb{}: {}", f.name, header.0, why.unwrap_or("done"));
            }
        })
    })
}

/// Conservative O(B) pre-check: every directed cycle in a CFG has at least one edge `(b -> s)` with `s <= b`.
/// When all edges go strictly forward (`s > b`), the CFG is a DAG and cannot contain any loops.
pub(crate) fn may_have_loop(f: &SsaFn) -> bool {
    for (b, block) in f.blocks.iter().enumerate() {
        let mut back = false;
        block.for_each_succ(|s| {
            if s.index() <= b {
                back = true;
            }
        });
        if back {
            return true;
        }
    }
    false
}

/// `said` hears of each innermost loop, with the reason if it stays as it is. With `force`, loops are vectorized even if
/// that does not pay, with this many vectors per round (tests only).
fn vectorize_loops(
    f: &mut SsaFn,
    target: OptTarget,
    force: Option<u32>,
    said: &mut dyn FnMut(&SsaFn, BlockId, Option<&'static str>),
) -> usize {
    if !may_have_loop(f) {
        return 0;
    }
    let mut tried: Vec<BlockId> = Vec::new();
    let mut done = 0;
    // Every round but the last changes one loop.
    'again: loop {
        let (dom, preds) = DomTree::compute_with_preds(f);
        let forest = LoopForest::build(f, &dom, &preds);
        if forest.loops.is_empty() || forest.loops.len() > 64 {
            return done;
        }
        let mut any_candidate = false;
        for lp in &forest.loops {
            if !lp.innermost || tried.contains(&lp.header) || f.blocks[lp.header.index()].is_cold {
                continue;
            }
            match legal::cheap_loop_ok(f, lp) {
                Ok(()) => any_candidate = true,
                Err(why) => {
                    tried.push(lp.header);
                    said(f, lp.header, Some(why));
                }
            }
        }
        if !any_candidate {
            return done;
        }
        let defs = Defs::new(f);
        for l in 0..forest.loops.len() {
            let header = forest.loops[l].header;
            if !forest.loops[l].innermost || tried.contains(&header) || f.blocks[header.index()].is_cold {
                continue;
            }
            tried.push(header);
            match legal::analyze(f, &dom, &forest, &defs, l) {
                Err(why) => said(f, header, Some(why)),
                Ok(plan) => match emit::run(f, &plan, &preds, target, force) {
                    Err(why) => said(f, header, Some(why)),
                    Ok(()) => {
                        debug_assert!(f.verify().is_ok(), "{:?}\n{}", f.verify(), crate::dump::text(f));
                        said(f, header, None);
                        done += 1;
                        continue 'again;
                    }
                },
            }
        }
        return done;
    }
}

#[cfg(test)]
mod interp;
#[cfg(test)]
mod loop_tests;
#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
pub(crate) mod neon_tests;
