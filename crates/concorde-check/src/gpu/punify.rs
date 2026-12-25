//! Parallel unification (docs/TYPES.md, "The GPU-resident check"): a drain as passes over every queued pair
//! of a round, each pair on a thread of its own (`shaders/check_punify.metal` mirrors this file). The CPU twin runs
//! the threads one after another, which is one of the orders the GPU may take.
//!
//! A thread unifies its pair to the end on a small stack of its own (kids are processed in place, not in a later
//! pass); what does not fit, or runs out of the thread's fuel, goes to the next pass. A variable is bound by a
//! compare-and-swap of its root from `UNSET`, so two threads never both bind it: the loser finds the winner's binding
//! and goes on with it. Two unbound roots link the one with the larger key to the other: the key is the class first
//! (an integer or float variable before a general one) and then the id, the root `Infer::step` keeps. Following a
//! chain of variable links compresses it (each link then points at the root).
//!
//! The variable table that comes out is equivalent to `Infer::drain`'s (every variable resolves to the same type),
//! not equal (links point elsewhere, and a class bound twice keeps the first binding of a different order). Whether
//! two types unify does not depend on the order, but which one a mismatching variable keeps does, and so does which
//! side a variable keeps when one of its pairs is an alias to normalize later: every pair that meets a mismatch (kinds,
//! class, occurs) or defers an alias pair through a variable marks its body, and the caller drains that body again on
//! the CPU from its state before the drain.

use super::tys::{Tys, kid, nkids};
use concorde_ty::consts::{CONST_TAG, UNSET, ck, tf, tk};

/// What one pair's thread may use in one pass.
#[derive(Clone, Copy, Debug)]
pub struct PCaps {
    /// Loop steps (pairs, chain links, occurs pops), summed.
    pub fuel: u32,
    /// Pairs on its own stack.
    pub stack: u32,
    /// Passes in all.
    pub passes: u32,
}

impl PCaps {
    pub const DEFAULT: PCaps = PCaps { fuel: 1 << 10, stack: 64, passes: 16 };
}

/// Status of a drain.
pub mod st {
    /// Pairs were left after the last pass: the caller drains every body on the CPU.
    pub const PASSES: u32 = 1;
}

pub const OCCURS_POPS: u32 = 4096;
pub const CONST_CHAIN: u32 = 64;

#[derive(Clone, Debug, Default)]
pub struct POut {
    pub status: u32,
    /// Bodies a mismatch marked (sorted, distinct).
    pub marked: Vec<u32>,
    /// Alias pairs to normalize: `(a, b, body)`.
    pub deferred: Vec<(u32, u32, u32)>,
    pub passes: u32,
    pub steps: u64,
    /// Pairs that went on to a later pass, the most steps one pair took in a pass, and the longest chain walked.
    pub carried: u64,
    pub max_steps: u32,
    pub max_chain: u32,
    pub pairs: u64,
    /// What marked bodies: `[mismatch, loose equality through a variable, alias through a variable, cycle]`.
    pub why: [u64; 4],
}

struct Px<'t, 'a, 'b> {
    tys: &'t Tys<'t>,
    ivar: &'a mut [u32],
    fuel: u32,
    steps: u32,
    max_chain: u32,
    mismatch: bool,
    body: u32,
    /// Shared `(var, body)` buffer for variables bound to a type (cycle check after the passes; zero per-pair alloc).
    bound: &'b mut Vec<(u32, u32)>,
}

/// What one step did.
enum Step {
    Done,
    /// Equal without being the same type (two parameters of one index, two error types, loose consts): fine for
    /// closed types, but a variable reached on the way keeps whichever side came first.
    Loose,
    Mismatch,
    /// An alias pair: normalized later (`Infer::deferred`).
    Defer(u32, u32),
    /// A compare-and-swap lost, or the fuel ran out: the pair goes on the stack again.
    Again,
}

/// `[ck::INFER, v, ..]`: the variable of a const variable.
fn const_var(tys: &Tys, c: u32) -> Option<u32> {
    let l = c & !CONST_TAG;
    (tys.list_len(l) >= 2 && tys.elem(l, 0) == ck::INFER).then(|| tys.elem(l, 1))
}

fn const_head(tys: &Tys, c: u32) -> Option<u32> {
    let l = c & !CONST_TAG;
    (tys.list_len(l) > 0).then(|| tys.elem(l, 0))
}

/// The order of roots: the root with the smaller key stays (`Infer::step`: the more specific class wins, then the
/// smaller id).
fn key(class: u32, v: u32) -> u64 {
    ((class == 0) as u64) << 32 | v as u64
}

impl Px<'_, '_, '_> {
    fn take(&mut self) -> bool {
        if self.steps == self.fuel {
            return false;
        }
        self.steps += 1;
        true
    }

    /// Compare-and-swap of `ivar[v]` from `UNSET` (the GPU's `atomic_compare_exchange`).
    fn cas(&mut self, v: u32, t: u32) -> bool {
        match self.ivar.get_mut(v as usize) {
            Some(x) if *x == UNSET => {
                *x = t;
                true
            }
            _ => false,
        }
    }

    /// The variable of a variable's type.
    fn var(&self, t: u32) -> Option<u32> {
        let e = self.tys.ent(t);
        (e[0] == tk::INFER).then_some(e[1])
    }

    /// `Infer::shallow` without mutating `ivar` (mirrors `check_punify.metal`'s `pfind`). `None` when fuel runs out.
    fn find(&mut self, t: u32) -> Option<u32> {
        let (mut x, mut n) = (t, 0);
        while let Some(v) = self.var(x) {
            let b = self.ivar.get(v as usize).copied().unwrap_or(UNSET);
            if b == UNSET {
                break;
            }
            if !self.take() {
                return None;
            }
            x = b;
            n += 1;
        }
        self.max_chain = self.max_chain.max(n);
        Some(x)
    }

    fn shallow_const(&mut self, mut c: u32) -> u32 {
        for _ in 0..CONST_CHAIN {
            let Some(v) = const_var(self.tys, c) else { break };
            match self.ivar.get(v as usize) {
                Some(&b) if b != UNSET => c = b,
                _ => break,
            }
        }
        c
    }

    /// One pair (`Infer::step`); kids go onto `stack`.
    fn step(&mut self, p: u32, t: u32, stack: &mut Vec<(u32, u32, bool)>, via: bool, occ: &mut Vec<u32>) -> Step {
        let ok = |b: bool| if b { Step::Loose } else { Step::Mismatch };
        if p == t {
            return Step::Done;
        }
        if p == UNSET || t == UNSET || p == 0 || t == 0 {
            return Step::Mismatch;
        }
        if (p ^ t) & CONST_TAG != 0 {
            let (c, other) = if p & CONST_TAG != 0 { (p, t) } else { (t, p) };
            return ok(const_head(self.tys, c).is_none_or(|k| k == ck::ERROR || k == ck::INFER)
                || self.tys.kind(other) == tk::ERROR);
        }
        if p & CONST_TAG != 0 {
            let (p, t) = (self.shallow_const(p), self.shallow_const(t));
            if p == t {
                return Step::Done;
            }
            let is_err = |c: u32| const_head(self.tys, c).is_none_or(|k| k == ck::ERROR);
            match (const_var(self.tys, p), const_var(self.tys, t)) {
                (Some(v), _) if !is_err(t) => return if self.cas(v, t) { Step::Done } else { Step::Again },
                (_, Some(v)) if !is_err(p) => return if self.cas(v, p) { Step::Done } else { Step::Again },
                (Some(_), _) | (_, Some(_)) => return Step::Loose,
                _ => {}
            }
            let (Some(p0), Some(t0)) = (const_head(self.tys, p), const_head(self.tys, t)) else { return Step::Loose };
            let (pl, tl) = (p & !CONST_TAG, t & !CONST_TAG);
            return ok(p0 == ck::ERROR
                || t0 == ck::ERROR
                || p0 == ck::UNEVAL
                || t0 == ck::UNEVAL
                || p0 == ck::PARAM
                    && t0 == ck::PARAM
                    && self.tys.list_len(pl) >= 2
                    && self.tys.list_len(tl) >= 2
                    && self.tys.elem(pl, 1) == self.tys.elem(tl, 1));
        }
        let (Some(p), Some(t)) = (self.find(p), self.find(t)) else { return Step::Again };
        if p == t {
            return Step::Done;
        }
        let (pe, te) = (self.tys.ent(p), self.tys.ent(t));
        match (pe[0] == tk::INFER, te[0] == tk::INFER) {
            (true, true) => {
                let (cp, ct) = (pe[2], te[2]);
                if cp != 0 && ct != 0 && cp != ct {
                    return Step::Mismatch;
                }
                let (lose, win) = if key(cp, pe[1]) > key(ct, te[1]) { (pe[1], t) } else { (te[1], p) };
                return if self.cas(lose, win) { Step::Done } else { Step::Again };
            }
            (true, false) | (false, true) => {
                let (v, other) = if pe[0] == tk::INFER { (pe, t) } else { (te, p) };
                if !self.tys.class_ok(v[2], other) || occurs_in(self.tys, self.ivar, v[1], other, occ) {
                    return Step::Mismatch;
                }
                if !self.cas(v[1], other) {
                    return Step::Again;
                }
                if self.tys.flags(other) & tf::HAS_INFER != 0 {
                    self.bound.push((v[1], self.body));
                }
                return Step::Done;
            }
            _ => {}
        }
        if pe[0] == tk::ALIAS_PROJ || te[0] == tk::ALIAS_PROJ {
            return Step::Defer(p, t);
        }
        if pe[0] != te[0] {
            return Step::Mismatch;
        }
        match pe[0] {
            tk::ERROR => return Step::Loose,
            tk::PARAM => return ok(pe[1] == te[1]),
            tk::FOREIGN | tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::STR | tk::NEVER => {
                return Step::Mismatch;
            }
            tk::ADT | tk::FN_DEF | tk::CLOSURE | tk::ALIAS_OPAQUE | tk::ALIAS_INHERENT | tk::ALIAS_FREE
                if pe[1] != te[1] =>
            {
                return Step::Mismatch;
            }
            tk::FN_PTR if self.tys.elem(pe[1], 0) != self.tys.elem(te[1], 0) => return Step::Mismatch,
            tk::DYN => {
                let (lp, lt) = (pe[1], te[1]);
                let (np, nt) = (self.tys.elem(lp, 1), self.tys.elem(lt, 1));
                if self.tys.elem(lp, 0) != self.tys.elem(lt, 0) || np != nt {
                    return Step::Mismatch;
                }
                for i in 0..np {
                    if self.tys.elem(lp, 2 + i) != self.tys.elem(lt, 2 + i) {
                        return Step::Mismatch;
                    }
                }
                let ap = 2 + np;
                let nargs = self.tys.elem(lp, ap);
                if nargs != self.tys.elem(lt, ap) {
                    return Step::Mismatch;
                }
                let bp = ap + 1 + nargs;
                let nassoc = self.tys.elem(lp, bp);
                if nassoc != self.tys.elem(lt, bp) {
                    return Step::Mismatch;
                }
                for i in 0..nassoc {
                    if self.tys.elem(lp, bp + 1 + 2 * i) != self.tys.elem(lt, bp + 1 + 2 * i) {
                        return Step::Mismatch;
                    }
                }
            }
            _ => {}
        }
        let n = nkids(self.tys, p);
        if n != nkids(self.tys, t) {
            return Step::Mismatch;
        }
        for i in (0..n).rev() {
            stack.push((kid(self.tys, p, i), kid(self.tys, t, i), via));
        }
        Step::Done
    }
}

/// `Infer::occurs` over `ivar` as it is (a cycle concurrent bindings close is caught after the passes).
pub fn occurs_in(tys: &Tys, ivar: &[u32], v: u32, t: u32, occ: &mut Vec<u32>) -> bool {
    if tys.flags(t) & tf::HAS_INFER == 0 {
        return false;
    }
    occ.clear();
    occ.push(t);
    let mut n = 0;
    while let Some(x) = occ.pop() {
        n += 1;
        if n > OCCURS_POPS {
            return true;
        }
        if x == UNSET || x == 0 || x & CONST_TAG != 0 || tys.flags(x) & tf::HAS_INFER == 0 {
            continue;
        }
        let e = tys.ent(x);
        if e[0] == tk::INFER {
            if e[1] == v {
                return true;
            }
            let b = ivar.get(e[1] as usize).copied().unwrap_or(UNSET);
            if b != UNSET {
                occ.push(b);
            }
            continue;
        }
        for j in 0..nkids(tys, x) {
            occ.push(kid(tys, x, j));
        }
    }
    false
}

/// One drain: `pairs` are `(a, b, body)`, in the order they were queued. Binds in `ivar`; returns the bodies to drain
/// again on the CPU and the deferred alias pairs.
pub fn drain_par(tys: &Tys, ivar: &mut [u32], pairs: &[(u32, u32, u32)], caps: PCaps) -> POut {
    let mut o = POut { pairs: pairs.len() as u64, ..Default::default() };
    let mut cur: Vec<(u32, u32, u32, bool)> = pairs.iter().map(|&(a, b, body)| (a, b, body, false)).collect();
    let mut next: Vec<(u32, u32, u32, bool)> = vec![];
    let mut bound: Vec<(u32, u32)> = vec![];
    let (mut stack, mut occ): (Vec<(u32, u32, bool)>, Vec<u32>) =
        (Vec::with_capacity((caps.stack as usize).min(64)), Vec::with_capacity(32));
    while !cur.is_empty() {
        if o.passes == caps.passes {
            o.status |= st::PASSES;
            break;
        }
        o.passes += 1;
        // Thread `i` takes pair `i` (the twin runs them in order).
        for &(a, b, body, via0) in &cur {
            let mut px =
                Px { tys, ivar, fuel: caps.fuel, steps: 0, max_chain: 0, mismatch: false, body, bound: &mut bound };
            stack.clear();
            stack.push((a, b, via0));
            while let Some((p, t, via)) = stack.pop() {
                if stack.len() >= caps.stack as usize || !px.take() {
                    stack.push((p, t, via));
                    break;
                }
                // Whether a variable's binding was followed on the way to this pair.
                let via = via || tys.kind(p) == tk::INFER || tys.kind(t) == tk::INFER;
                match px.step(p, t, &mut stack, via, &mut occ) {
                    Step::Done => {}
                    // Equal but not the same, or an alias to normalize later, reached through a variable: which side
                    // the variable keeps depends on the order (the sequential drain keeps the one it met first).
                    Step::Loose => {
                        px.mismatch |= via;
                        o.why[1] += via as u64;
                    }
                    Step::Defer(pp, tt) => {
                        px.mismatch |= via;
                        o.why[2] += via as u64;
                        o.deferred.push((pp, tt, body));
                    }
                    Step::Mismatch => {
                        px.mismatch = true;
                        o.why[0] += 1;
                    }
                    Step::Again => {
                        stack.push((p, t, via));
                        break;
                    }
                }
            }
            // What is left on the thread's stack goes to the next pass.
            o.carried += stack.len() as u64;
            next.extend(stack.drain(..).map(|(p, t, via)| (p, t, body, via)));
            if px.mismatch {
                o.marked.push(body);
            }
            o.steps += px.steps as u64;
            o.max_steps = o.max_steps.max(px.steps);
            o.max_chain = o.max_chain.max(px.max_chain);
        }
        std::mem::swap(&mut cur, &mut next);
        next.clear();
    }
    // A cycle two threads closed together (each saw no occurrence): the bodies go to the CPU.
    for &(v, body) in &bound {
        let b = ivar[v as usize];
        if b != UNSET && tys.kind(b) != tk::INFER && occurs_in(tys, ivar, v, b, &mut occ) {
            o.marked.push(body);
            o.why[3] += 1;
        }
    }
    o.marked.sort_unstable();
    o.marked.dedup();
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::punify_metal::{PIn, PunifyGpu};
    use crate::test_util::base_tcx;
    use concorde_ty::consts::ty;

    #[test]
    fn dyn_assoc_item_def_mismatch_marks_body_cpu_and_gpu() {
        let mut tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        // Layout: [principal=10, n_auto=0, n_args=0, n_assoc=1, assoc_def, assoc_val]
        let l1 = tcx.intern_list(&[10, 0, 0, 1, 20, u32_ty]);
        let l2 = tcx.intern_list(&[10, 0, 0, 1, 21, u32_ty]);
        let d1 = tcx.mk(tk::DYN, l1, 0);
        let d2 = tcx.mk(tk::DYN, l2, 0);
        let d1_same = tcx.mk(tk::DYN, l1, 0);

        let ents = tcx.to_ents_vec();
        let pool = tcx.to_pool_vec();
        let tys = Tys { ents: &ents, pool: &pool };

        let mut iv = vec![UNSET];
        let o = drain_par(&tys, &mut iv, &[(d1, d2, 0)], PCaps::DEFAULT);
        assert_eq!(o.marked, vec![0], "CPU punify must reject dyn with different assoc-type DefIds");

        let mut iv_ok = vec![UNSET];
        let o_ok = drain_par(&tys, &mut iv_ok, &[(d1, d1_same, 0)], PCaps::DEFAULT);
        assert!(o_ok.marked.is_empty());

        if concorde_cpu::Capabilities::global().has_gpu() {
            let mut gpu = PunifyGpu::new().expect("PunifyGpu::new");
            gpu.set_types(&ents, &pool).expect("set_types");
            let (res, _, _, _) = gpu
                .run(&[
                    PIn { ivar: vec![UNSET], pairs: vec![(d1, d2, 0)], n_bodies: 1 },
                    PIn { ivar: vec![UNSET], pairs: vec![(d1, d1_same, 0)], n_bodies: 1 },
                ])
                .expect("PunifyGpu::run");
            assert_eq!(res[0].marked, vec![0], "GPU punify must reject dyn with different assoc-type DefIds");
            assert!(res[1].marked.is_empty());
        }
    }
}
