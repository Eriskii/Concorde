//! Vectorization: 128-bit SIMD code from scalar loops and straight-line code.
pub mod bundle;
pub mod deps;
mod divide;
pub mod emit;
pub mod expr;
mod halves;
pub mod legal;
mod slp;
pub mod target;

pub use slp::run as run_straight;

use crate::ir::{BlockId, DomTree, SsaFn};
use crate::loops::LoopForest;
use crate::scev::Defs;
use crate::{OptConfig, OptTarget};

/// Vectorizes the innermost loops where that pays. Returns how many.
pub fn run(f: &mut SsaFn, cfg: &OptConfig) -> usize {
    crate::check::pass(f, "vectorize.halves", halves::run);
    crate::check::pass(f, "loop_opt.vectorize", |f| {
        vectorize_loops(f, cfg.target, None, &mut |f, header, why| {
            if why != Some("done before") && crate::dump::wanted().is_some_and(|w| f.name.contains(w)) {
                eprintln!("vectorize {} bb{}: {}", f.name, header.0, why.unwrap_or("done"));
            }
        })
    })
}

/// `said` hears of each innermost loop, with the reason if it stays as it is. With `force`, loops are vectorized even if
/// that does not pay, with this many vectors per round (tests only).
fn vectorize_loops(
    f: &mut SsaFn,
    target: OptTarget,
    force: Option<u32>,
    said: &mut dyn FnMut(&SsaFn, BlockId, Option<&'static str>),
) -> usize {
    let mut tried: Vec<BlockId> = Vec::new();
    let mut done = 0;
    // Every round but the last changes one loop.
    'again: loop {
        let (dom, preds) = DomTree::compute_with_preds(f);
        let forest = LoopForest::build(f, &dom, &preds);
        if forest.loops.len() > 64 {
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
