//! Straight-line vectorization: where a block stores to neighbouring places, the values stored are computed as lanes of
//! vectors, if that takes fewer instructions.
//!
//! [`segment`] cuts a block into stretches without calls and finds out which instructions must stay in order. For a run
//! of neighbouring stores [`tree`] goes from the stored values back to what they are computed from: where all lanes do
//! the same operation it becomes one vector operation, and loads of neighbouring places become one vector load. It
//! ends at constants, at values that are the same in all lanes, and where lanes have to be put together one by one.
//! [`emit`] writes the vector instructions, in an order that keeps every value before its uses and every two accesses
//! that may touch the same byte as they were.
//!
//! [`fill`] does arrays with the same value everywhere.
mod emit;
mod fill;
mod segment;
mod tree;

use crate::OptTarget;
use crate::ir::{BlockId, DomTree, Inst, SsaFn, Terminator, Ty, VecElem};
use crate::loops::{LoopForest, NONE};
use crate::scev::{Atom, Defs, Lin};
use segment::{Segment, Values, View};
use tree::Tree;

/// Vectorizes straight-line code where that pays. Returns how many runs of stores and filled arrays.
pub fn run(f: &mut SsaFn, target: OptTarget) -> usize {
    let filled = crate::check::pass(f, "vectorize.fill", |f| fill::run(f, target));
    filled + runs_of_stores(f, target)
}

fn runs_of_stores(f: &mut SsaFn, target: OptTarget) -> usize {
    if !f.blocks.iter().any(|b| stores(b.insts.iter())) {
        return 0;
    }
    crate::check::pass(f, "vectorize.straight", |f| {
        let said = crate::dump::wanted().is_some_and(|w| f.name.contains(w));
        let done = straight(f, target, 1, &mut |f, b, lanes, gain| {
            if said {
                eprintln!("straight {} bb{b}: {lanes} lanes, {gain:?}", f.name);
            }
        });
        if done > 0 {
            crate::gvn::dce(f);
        }
        done
    })
}

fn is_store(i: &Inst) -> bool {
    matches!(i, Inst::Store { .. } | Inst::StoreIdx { .. } | Inst::SlotStore { .. })
}

/// How many instructions are looked at again after changes, in one function: in very large blocks the rest stays as it is.
const WORK: usize = 1 << 26;

/// How often every value is used.
fn all_uses(f: &SsaFn) -> Vec<u32> {
    let mut uses = vec![0u32; f.val_ty.len()];
    for b in &f.blocks {
        b.phis.iter().flat_map(|p| &p.args).for_each(|a| uses[a.1.index()] += 1);
        b.insts.iter().for_each(|i| i.for_each_use(|v| uses[v.index()] += 1));
        b.term.for_each_use(|v| uses[v.index()] += 1);
    }
    uses
}

/// Whether there are two or more stores.
fn stores<'a>(insts: impl Iterator<Item = &'a Inst>) -> bool {
    insts.filter(|i| is_store(i)).nth(1).is_some()
}

/// What tells one place in a segment from the others while it changes.
type Seed = (Option<u32>, Vec<(Atom, u64)>, u64, usize);

/// Hears of each tree: the block, how many lanes, what it saves (`None`: there is no tree).
type Said<'a> = dyn FnMut(&SsaFn, usize, usize, Option<i32>) + 'a;

/// [`run`] with trees that save at least `least` half instructions.
fn straight(f: &mut SsaFn, target: OptTarget, least: i32, said: &mut Said) -> usize {
    let (dom, preds) = DomTree::compute_with_preds(f);
    let forest = LoopForest::build(f, &dom, &preds);
    let mut vals = Values::default();
    // Both for the whole function: what a change makes different is corrected.
    let (mut defs, mut uses) = (Defs::new(f), all_uses(f));
    let (mut done, mut work) = (0, 0);
    for b in 0..f.blocks.len() {
        if f.blocks[b].is_cold || !stores(f.blocks[b].insts.iter()) || dom.rpo_idx[b] == u32::MAX {
            continue;
        }
        let pre = before_loops(f, &forest, &preds, b);
        let mut start = 0;
        while start < f.blocks[b].insts.len() {
            // What did not pay may pay when something else was vectorized, so go on until a round changes nothing.
            let mut next = start + 1;
            for _ in 0..4 {
                let mut tried: Vec<Seed> = Vec::new();
                let mut changed = false;
                loop {
                    let w = View { f, defs: &defs, preds: &preds };
                    let mut seg = Segment::new(&w, &mut vals, b, start);
                    next = seg.end.max(start) + 1;
                    let at = (pre, &dom);
                    let Some(plan) = pick(&w, &uses, &mut vals, &mut seg, target, at, least, &mut tried, said) else {
                        break;
                    };
                    let (from, len) = (seg.start, f.blocks[b].insts.len());
                    let early = pre.map(|p| (p, f.blocks[p.index()].insts.len()));
                    let old = &f.blocks[b].insts[from..seg.end];
                    old.iter().for_each(|i| i.for_each_use(|v| uses[v.index()] -= 1));
                    emit::write(f, (&defs, &preds), &seg, &plan, pre);
                    uses.resize(f.val_ty.len(), 0);
                    let end = seg.end + f.blocks[b].insts.len() - len;
                    let mut new = f.blocks[b].insts[from..end].iter().collect::<Vec<_>>();
                    defs.again(f, BlockId(b as u32), from);
                    if let Some((p, n)) = early {
                        new.extend(&f.blocks[p.index()].insts[n..]);
                        defs.again(f, p, n);
                    }
                    new.into_iter().for_each(|i| i.for_each_use(|v| uses[v.index()] += 1));
                    debug_assert!(f.val_ty.len() > 4096 || uses == all_uses(f));
                    work += len;
                    if work > WORK {
                        return done + 1;
                    }
                    debug_assert!(f.verify().is_ok(), "{:?}\n{}", f.verify(), crate::dump::text(f));
                    changed = true;
                    done += 1;
                }
                if !changed {
                    break;
                }
            }
            start = next;
        }
    }
    done
}

/// The next run of stores in `seg` whose tree pays.
#[allow(clippy::too_many_arguments)]
fn pick(
    w: &View,
    uses: &[u32],
    vals: &mut Values,
    seg: &mut Segment,
    target: OptTarget,
    pre: (Option<BlockId>, &DomTree),
    least: i32,
    tried: &mut Vec<Seed>,
    said: &mut Said,
) -> Option<emit::Plan> {
    let runs = runs(w, seg);
    if runs.is_empty() {
        return None;
    }
    seg.order(w, vals);
    for r in &runs {
        // The most lanes first, from every start.
        let mut lanes = 16 / r.size as usize;
        while lanes >= 2 && lanes * r.size as usize >= 4 {
            for s in 0..(r.at.len() + 1).saturating_sub(lanes) {
                let at = &r.at[s..s + lanes];
                let seed = (r.slot, r.lin.terms().to_vec(), at[0].0 as u64, lanes);
                if tried.contains(&seed) {
                    continue;
                }
                tried.push(seed);
                let mut t = Tree::new(w, seg, uses, target, pre);
                let gain = t.grow(at.iter().map(|x| x.1).collect()).map(|()| t.gain());
                said(w.f, seg.block, lanes, gain);
                if gain.is_some_and(|g| g >= least) {
                    return Some(emit::plan(t));
                }
            }
            lanes /= 2;
        }
    }
    None
}

/// Stores of values of one size to places next to each other.
struct Run {
    slot: Option<u32>,
    lin: Lin,
    size: u32,
    /// Offset and instruction, in the order of the places.
    at: Vec<(i64, u32)>,
}

fn runs(w: &View, seg: &Segment) -> Vec<Run> {
    let insts = &w.f.blocks[seg.block].insts[seg.start..seg.end];
    let mut groups: Vec<(Run, VecElem)> = Vec::new();
    for a in seg.accesses.iter().filter(|a| a.store) {
        let (Inst::Store { ty, .. } | Inst::StoreIdx { ty, .. } | Inst::SlotStore { ty, .. }) = insts[a.at as usize]
        else {
            continue;
        };
        let Some(elem) = VecElem::of(if ty == Ty::Ptr { Ty::I64 } else { ty }) else { continue };
        let x = (a.place.lin.c as i64, a.at);
        let same = |r: &Run| r.slot == a.place.slot && r.lin.terms() == a.place.lin.terms();
        match groups.iter_mut().find(|(r, e)| *e == elem && same(r)) {
            Some((r, _)) => r.at.push(x),
            None => {
                let r = Run { slot: a.place.slot, lin: a.place.lin, size: ty.bytes(), at: vec![x] };
                groups.push((r, elem));
            }
        }
    }
    let mut out = Vec::new();
    for (mut r, _) in groups {
        // Of several stores to one place the last one.
        r.at.sort_unstable();
        r.at.reverse();
        r.at.dedup_by_key(|x| x.0);
        r.at.reverse();
        let size = r.size as i64;
        for part in r.at.chunk_by(|a, b| b.0 == a.0.wrapping_add(size)) {
            if part.len() >= 2 {
                out.push(Run { at: part.to_vec(), ..r });
            }
        }
    }
    out
}

/// The block that runs once before all loops around `b`, as far out as there is one.
fn before_loops(f: &SsaFn, forest: &LoopForest, preds: &[Vec<BlockId>], b: usize) -> Option<BlockId> {
    let mut l = Some(forest.of_block[b]).filter(|&l| l != NONE)? as usize;
    let mut found = None;
    loop {
        let Some(p) = forest.preheader(f, preds, l) else { return found };
        debug_assert!(matches!(f.blocks[p.index()].term, Terminator::Jump(_)));
        found = Some(p);
        match forest.loops[l].parent {
            Some(up) => l = up as usize,
            None => return found,
        }
    }
}

#[cfg(test)]
mod tests;
