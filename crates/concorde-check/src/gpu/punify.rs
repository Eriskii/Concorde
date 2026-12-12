//! Parallel unification (docs/TYPES.md, "The GPU-resident check", step b): a drain as passes over every queued pair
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

use super::tys::Tys;
use super::unify::{kid, nkids};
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

struct Px<'t, 'a> {
    tys: &'t Tys<'t>,
    ivar: &'a mut [u32],
    fuel: u32,
    steps: u32,
    max_chain: u32,
    mismatch: bool,
    /// Variables this thread bound to a type (for the cycle check after the passes).
    bound: Vec<u32>,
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

impl Px<'_, '_> {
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

    /// `Infer::shallow`, compressing the links it walks: every variable on the way then points at the last one (the
    /// root, unbound or bound to a type). `None` when the fuel ran out.
    fn find(&mut self, t: u32) -> Option<u32> {
        let (mut x, mut last, mut n) = (t, t, 0);
        while let Some(v) = self.var(x) {
            let b = self.ivar.get(v as usize).copied().unwrap_or(UNSET);
            if b == UNSET {
                break;
            }
            if !self.take() {
                return None;
            }
            last = x;
            x = b;
            n += 1;
        }
        self.max_chain = self.max_chain.max(n);
        // `last` is the root's variable when the end is a type; the end itself when it is an unbound variable.
        let root = if self.var(x).is_some() { x } else { last };
        if n > 1 {
            let mut y = t;
            while y != root {
                let Some(v) = self.var(y) else { break };
                let next = self.ivar[v as usize];
                if next == root || self.var(next).is_none() {
                    break;
                }
                self.ivar[v as usize] = root;
                y = next;
            }
        }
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

    fn class_ok(&self, class: u32, t: u32) -> bool {
        match class {
            1 => matches!(self.tys.kind(t), tk::INT | tk::UINT | tk::INFER | tk::ERROR),
            2 => matches!(self.tys.kind(t), tk::FLOAT | tk::INFER | tk::ERROR),
            _ => true,
        }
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
                if !self.class_ok(v[2], other) || occurs_in(self.tys, self.ivar, v[1], other, occ) {
                    return Step::Mismatch;
                }
                if !self.cas(v[1], other) {
                    return Step::Again;
                }
                if self.tys.flags(other) & tf::HAS_INFER != 0 {
                    self.bound.push(v[1]);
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
                if self.tys.elem(lp, 2 + np) != self.tys.elem(lt, 2 + nt) {
                    return Step::Mismatch;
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
    let (mut stack, mut occ): (Vec<(u32, u32, bool)>, Vec<u32>) = (vec![], vec![]);
    while !cur.is_empty() {
        if o.passes == caps.passes {
            o.status |= st::PASSES;
            break;
        }
        o.passes += 1;
        // Thread `i` takes pair `i` (the twin runs them in order).
        for &(a, b, body, via0) in &cur {
            let mut px = Px { tys, ivar, fuel: caps.fuel, steps: 0, max_chain: 0, mismatch: false, bound: vec![] };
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
            bound.extend(px.bound.iter().map(|&v| (v, body)));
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

/// What the parallel drains of a run did (`ECHK_PAR_DRAIN=1`), summed over threads.
#[derive(Default, Clone, Debug)]
pub struct Totals {
    pub drains: u64,
    pub redone: u64,
    pub pairs: u64,
    pub steps: u64,
    pub carried: u64,
    pub max_steps: u32,
    pub max_chain: u32,
    /// Drains by passes: 1, 2, .., 16.
    pub passes: [u64; 17],
    /// `ECHK_PAR_CHECK`: drains compared with the sequential drain, and those where a variable resolved differently.
    pub checked: u64,
    pub differ: u64,
    /// Drains marked by: a mismatch, a loose equality through a variable, an alias through a variable, a cycle (the
    /// first of these the drain met, in this order of precedence).
    pub why: [u64; 4],
}

static TOTAL: std::sync::Mutex<Option<Totals>> = std::sync::Mutex::new(None);

/// Variables that resolved differently from the sequential drain (`ECHK_PAR_CHECK=1`), and drains checked.
pub fn note_check(bad: u64) {
    let mut t = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    let t = t.get_or_insert_with(Totals::default);
    t.checked += 1;
    t.differ += (bad > 0) as u64;
}

/// Adds one drain to the run's totals.
pub fn note(o: &POut, redone: bool) {
    let mut t = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    let t = t.get_or_insert_with(Totals::default);
    t.drains += 1;
    t.redone += redone as u64;
    t.pairs += o.pairs;
    t.steps += o.steps;
    t.carried += o.carried;
    t.max_steps = t.max_steps.max(o.max_steps);
    t.max_chain = t.max_chain.max(o.max_chain);
    t.passes[(o.passes as usize).min(16)] += 1;
    if let Some(i) = (0..4).find(|&i| o.why[i] > 0) {
        t.why[i] += 1;
    }
}

static LAST: std::sync::Mutex<Option<Totals>> = std::sync::Mutex::new(None);

/// The totals `report` printed last.
pub fn last() -> Totals {
    LAST.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default()
}

/// Takes the totals as a printable line (empty when nothing ran).
pub fn report() -> String {
    let Some(t) = TOTAL.lock().unwrap_or_else(|e| e.into_inner()).take() else { return String::new() };
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(t.clone());
    format!(
        "parallel drains: {} ({} redone sequentially: a body met a mismatch), {} pairs, {} steps, {} pairs carried to a \
         later pass; per thread at most {} steps, chain {}; drains by passes (0, 1, 2, ..): {:?}; checked against the \
         sequential drain: {} ({} differ); redone because of a mismatch {}, a loose equality {}, an alias {}, a cycle \
         {}\n",
        t.drains,
        t.redone,
        t.pairs,
        t.steps,
        t.carried,
        t.max_steps,
        t.max_chain,
        t.passes,
        t.checked,
        t.differ,
        t.why[0],
        t.why[1],
        t.why[2],
        t.why[3]
    )
}
