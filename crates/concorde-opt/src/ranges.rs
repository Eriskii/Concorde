//! Value ranges and order facts, and the checks they make superfluous: bounds checks, overflow checks, comparisons
//! already decided on every path, impossible switch arms.
//!
//! Every scalar integer (and pointer) is read as the unsigned number its bits spell. What is known about them are
//! intervals `lo <= x <= hi` and differences `x <= y + c`, from
//! - how a value is computed (`x & m`, `x >> k`, `x % n`, `min`, an addition that cannot wrap, extensions, ..),
//! - the branches on the way to a block (a dominator tree walk; a fact is dropped when the walk leaves its subtree),
//! - what holds on all ways into a merge, for its phis,
//! - the recurrences and trip counts of `scev`,
//! - loop invariants `phi <= bound`, guessed from the comparisons in the loop. They are assumed at the header and must
//!   be provable on every edge into it; where one is not, it is dropped and the walk starts over. The walk whose result
//!   is used had no such failure.
//! - loads and stores that have run: their address is not null, and what they touch does not wrap around.
//!
//! The walk only reads the function. Its edits are applied at the end, so no fact is about a changed instruction.
//! A signed comparison counts where both sides have a known sign.

use crate::ir::{BlockId, DomTree, GlobalKind, ICmpOp, Inst, IntBinOp, IntUnOp, OvfOp, Phi, SsaFn, Terminator, Ty, Val};
use crate::loops::{LoopForest, NONE};
use crate::scev::{Atom, Defs, Lin, Scev};

/// What [`run`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Conditional branches and switches that became jumps or lost arms.
    pub branches: usize,
    /// Comparisons, overflow flags, selects and other instructions replaced by something simpler.
    pub insts: usize,
}

/// Functions with more loops than this get no loop facts.
const MAX_LOOPS: usize = 64;
/// Walks before all guessed invariants are given up.
const WALKS: usize = 4;
/// Invariants guessed per loop.
const GUESSES: usize = 32;
/// Steps and depth of one search through the difference facts.
const STEPS: usize = 40;
const DEPTH: usize = 8;
/// Bounds a merge keeps per phi and direction.
const PHI_BOUNDS: usize = 4;

/// A number as `value of the node + offset`; node 0 is the constant 0, node `i + 1` the value `i`.
type Term = (u32, i64);
const ZERO: u32 = 0;
const NIL: u32 = u32::MAX;
/// Larger constants never become offsets, so sums of a few fit an `i64`.
const FAR: i128 = 1 << 58;

#[derive(Clone, Copy)]
struct Edge {
    to: u32,
    c: i64,
    next: u32,
}

enum Undo {
    Lo(u32, u64),
    Hi(u32, u64),
    Term(u32, Term),
    /// Pops the last edge, which starts at this node.
    Up(u32),
    Down(u32),
}

/// A comparison that holds: type, operator and both sides.
type Fact = (Ty, ICmpOp, Val, Result<Val, u64>);

/// `left <= right + c`, claimed for the phis of a loop header.
#[derive(Clone, Copy)]
struct Guess {
    left: Side,
    right: Side,
    c: i64,
    alive: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Side {
    /// This phi of the header; on an edge into the header, its argument there.
    Phi(u32),
    /// A value from outside the loop.
    Val(Val),
    Zero,
}

/// What scalar evolution says about a header phi, whose value on the first iteration is `first`.
enum LoopFact {
    /// It never comes below (`up`) or above `first`; `signed`: in signed order.
    Monotone { phi: Val, first: Val, up: bool, signed: bool },
    /// It is at most `node + c`. This needs `node + shift >= 0` and, unless `sure`, the same bound for `first`.
    Bound { phi: Val, first: Val, node: u32, c: i64, shift: i64, sure: bool },
}

/// `phi <= node + c` in the block an exit test goes on to, if `node + shift >= 0`.
struct StayFact {
    block: BlockId,
    phi: Val,
    node: u32,
    c: i64,
    shift: i64,
}

/// What the edges into a merge block have in common.
#[derive(Default)]
struct Merge {
    /// Set by the first edge.
    begun: bool,
    facts: Vec<Fact>,
    phis: Vec<PhiIn>,
}

#[derive(Clone)]
struct PhiIn {
    lo: u64,
    hi: u64,
    /// Smallest and largest constant argument.
    consts: Option<(u64, u64)>,
    /// `phi <= node + c` and `phi >= node + c` for the arguments that are no constants; `None` before the first.
    up: Option<Vec<Term>>,
    down: Option<Vec<Term>>,
}

enum Edit {
    Inst(BlockId, usize, Inst, Option<Inst>),
    Term(BlockId, Terminator),
}

struct Walk<'a> {
    f: &'a SsaFn,
    dom: &'a DomTree,
    preds: &'a [Vec<BlockId>],
    defs: &'a Defs,
    forest: &'a LoopForest,
    /// The loop a block is the header of.
    header_of: Vec<u32>,
    /// Entries of cycles with several: a block walked later leads here, so they are walked whatever is known before.
    entered_later: Vec<BlockId>,
    lpad: Vec<bool>,
    loop_facts: Vec<Vec<LoopFact>>,
    stay_facts: Vec<StayFact>,
    guesses: Vec<Vec<Guess>>,

    /// Per value: what it is, once its definition has been walked.
    term: Vec<Term>,
    /// Per node: its interval, and the heads of its lists of difference facts.
    lo: Vec<u64>,
    hi: Vec<u64>,
    up: Vec<u32>,
    down: Vec<u32>,
    edges: Vec<Edge>,
    /// `x - y != d`.
    differs: Vec<(u32, u32, i64)>,
    undo: Vec<Undo>,
    merges: Vec<Option<Merge>>,
    live: Vec<bool>,
    edits: Vec<Edit>,
    /// A guess that was relied on did not hold.
    failed: bool,
    /// Scratch of [`Walk::search`].
    seen: Vec<(u32, i128)>,
}

/// Removes what the facts decide. Leaves unreachable blocks behind if [`Stats::branches`] is not 0.
pub fn run(f: &mut SsaFn, dom: &DomTree, preds: &[Vec<BlockId>]) -> Stats {
    let decides = |t: &Terminator| {
        use Terminator::{BrICmp, BrICmpImm, BrIf, Switch};
        matches!(t, BrIf { .. } | BrICmp { .. } | BrICmpImm { .. } | Switch { .. })
    };
    if !f.blocks.iter().any(|b| decides(&b.term)) {
        return Stats::default();
    }
    let edits = {
        let f = &*f;
        let defs = Defs::new(f);
        let mut forest = LoopForest::build(f, dom, preds);
        if forest.loops.len() > MAX_LOOPS {
            forest.loops.clear();
            forest.of_block.fill(NONE);
        }
        let mut w = Walk::new(f, dom, preds, &defs, &forest);
        let mut walks = 0;
        loop {
            w.walk();
            if !w.failed {
                break w.edits;
            }
            walks += 1;
            if walks == WALKS {
                w.guesses.iter_mut().for_each(Vec::clear);
            }
        }
    };
    apply(f, edits)
}

fn apply(f: &mut SsaFn, edits: Vec<Edit>) -> Stats {
    let mut stats = Stats::default();
    let mut added: Vec<(BlockId, usize, Inst)> = Vec::new();
    for e in edits {
        match e {
            Edit::Inst(b, i, new, more) => {
                f.blocks[b.index()].insts[i] = new;
                added.extend(more.map(|m| (b, i, m)));
                stats.insts += 1;
            }
            Edit::Term(b, new) => {
                let mut gone = Vec::new();
                f.blocks[b.index()].term.for_each_succ(|s| gone.push(s));
                f.blocks[b.index()].term = new;
                f.blocks[b.index()].for_each_succ(|s| gone.retain(|&g| g != s));
                for g in gone {
                    for p in &mut f.blocks[g.index()].phis {
                        p.args.retain(|a| a.0 != b);
                    }
                }
                stats.branches += 1;
            }
        }
    }
    // Later ones first, so that the indices stay right.
    added.sort_by_key(|a| (a.0.0, a.1));
    for (b, i, inst) in added.into_iter().rev() {
        f.blocks[b.index()].insts.insert(i + 1, inst);
    }
    stats
}

fn node(v: Val) -> u32 {
    v.0 + 1
}

fn small(c: i128) -> Option<i64> {
    (c.abs() < FAR).then_some(c as i64)
}

/// All ones from the highest set bit of `x` down.
fn fill_ones(x: i128) -> i128 {
    let x = x as u64;
    if x == 0 { 0 } else { (u64::MAX >> x.leading_zeros()) as i128 }
}

/// The argument a header phi of loop `l` enters it with, if there is just one.
fn first_of(forest: &LoopForest, l: usize, phi: &Phi) -> Option<Val> {
    let mut outside = phi.args.iter().filter(|a| !forest.contains(l, a.0)).map(|a| a.1);
    let first = outside.next()?;
    outside.all(|a| a == first).then_some(first)
}

impl<'a> Walk<'a> {
    fn new(
        f: &'a SsaFn,
        dom: &'a DomTree,
        preds: &'a [Vec<BlockId>],
        defs: &'a Defs,
        forest: &'a LoopForest,
    ) -> Walk<'a> {
        let nb = f.blocks.len();
        let mut lpad = vec![false; nb];
        for i in f.blocks.iter().flat_map(|b| &b.insts) {
            if let Inst::Call(ci) = i
                && let Some(p) = ci.lpad
            {
                lpad[p.index()] = true;
            }
        }
        let mut header_of = vec![NONE; nb];
        for (l, lp) in forest.loops.iter().enumerate() {
            header_of[lp.header.index()] = l as u32;
        }
        let later = |b: BlockId, p: BlockId| dom.rpo_idx[p.index()] >= dom.rpo_idx[b.index()] && !dom.dominates(b, p);
        let entered_later = |&b: &BlockId| preds[b.index()].iter().any(|&p| dom.is_reachable(p) && later(b, p));
        let n = f.val_ty.len() + 1;
        let mut w = Walk {
            f,
            dom,
            preds,
            defs,
            forest,
            header_of,
            entered_later: dom.rpo.iter().copied().filter(entered_later).collect(),
            lpad,
            loop_facts: Vec::new(),
            stay_facts: Vec::new(),
            guesses: Vec::new(),
            term: vec![(ZERO, 0); n],
            lo: vec![0; n],
            hi: vec![0; n],
            up: vec![NIL; n],
            down: vec![NIL; n],
            edges: Vec::new(),
            differs: Vec::new(),
            undo: Vec::new(),
            merges: (0..nb).map(|_| None).collect(),
            live: vec![false; nb],
            edits: Vec::new(),
            failed: false,
            seen: Vec::new(),
        };
        for l in 0..forest.loops.len() {
            w.learn_loop(l);
            let guesses = w.guess(l);
            w.guesses.push(guesses);
        }
        w
    }

    // ── Loops ──

    /// Asks scalar evolution about the header phis of loop `l`.
    fn learn_loop(&mut self, l: usize) {
        let phis = &self.f.blocks[self.forest.loops[l].header.index()].phis;
        let mut facts = Vec::new();
        let mut se = Scev::new(self.f, self.dom, self.forest, self.defs, l);
        let counts = if phis.is_empty() { Vec::new() } else { se.exits() };
        for phi in phis.iter().filter(|p| p.ty.is_scalar_gpr()) {
            let Some(first) = first_of(self.forest, l, phi) else { continue };
            let Some(r) = se.rec(phi.dst) else { continue };
            let Some(k) = r.step.sconst().filter(|&k| k != 0) else { continue };
            let phi = phi.dst;
            if r.nuw || (r.nsw && k > 0) {
                facts.push(LoopFact::Monotone { phi, first, up: k > 0, signed: !r.nuw });
            }
            // On iteration n it is `s + n * k`, and n is at most the count of any test, and below it past the test.
            let Some(s) = r.start.konst().filter(|_| r.nuw && k > 0) else { continue };
            for c in &counts {
                let Some(n) = c.bound() else { continue };
                let (node, last, shift, sure) = if let Some(n) = n.konst() {
                    (ZERO, (k as i128).saturating_mul(n as i128).saturating_add(s as i128), 0, true)
                } else if k == 1
                    && let Some((node, shift)) = self.single(&n)
                {
                    (node, s as i128 + shift as i128, shift, c.guard.is_none())
                } else {
                    continue;
                };
                let Some(m) = small(last) else { continue };
                facts.push(LoopFact::Bound { phi, first, node, c: m, shift, sure });
                if self.preds[c.stay.index()].len() == 1 && !self.lpad[c.stay.index()] && c.konst != Some(0) {
                    self.stay_facts.push(StayFact { block: c.stay, phi, node, c: m.saturating_sub(k), shift });
                }
            }
        }
        self.loop_facts.push(facts);
    }

    /// `l` as one value plus a constant.
    fn single(&self, l: &Lin) -> Option<Term> {
        let &[(a, 1)] = l.terms() else { return None };
        let v = match a {
            Atom::ZExt(v) => v,
            Atom::Val(v) if self.f.val_ty(v).bits() == l.bits => v,
            _ => return None,
        };
        let up = 64 - l.bits;
        Some((node(v), small((((l.c << up) as i64) >> up) as i128)?))
    }

    /// Bounds that the header phis of `l` may keep: the first value, and what values in the loop are compared with.
    fn guess(&self, l: usize) -> Vec<Guess> {
        let lp = &self.forest.loops[l];
        let phis = &self.f.blocks[lp.header.index()].phis;
        if lp.blocks.len() > 256 || !phis.iter().any(|p| p.ty.is_scalar_gpr()) {
            return Vec::new();
        }
        let mut sides: Vec<(Side, u32, i64)> = Vec::new();
        let mut not_zero: Vec<u32> = Vec::new();
        let mut add = |ty: Ty, op: ICmpOp, l_: Val, r: Result<Val, u64>| {
            if matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                && r == Err(0)
                && let Some(i) = phis.iter().position(|p| p.dst == l_ && p.ty.bits() == ty.bits())
                && !not_zero.contains(&(i as u32))
            {
                not_zero.push(i as u32);
            }
            if op == ICmpOp::Eq || op.is_signed() {
                return;
            }
            let side = |v: Val| match phis.iter().position(|p| p.dst == v) {
                Some(i) => Some((Side::Phi(i as u32), ty.bits(), 0)),
                None => {
                    let b = self.defs.block(v);
                    let outside = b != BlockId::INVALID && !self.forest.contains(l, b);
                    outside.then_some((Side::Val(v), ty.bits(), 0))
                }
            };
            let right = match r {
                Ok(v) => side(v),
                Err(k) => small(k as i128).map(|c| (Side::Zero, ty.bits(), c)),
            };
            for s in [side(l_), right].into_iter().flatten() {
                if !sides.contains(&s) {
                    sides.push(s);
                }
            }
        };
        for &b in &lp.blocks {
            let blk = &self.f.blocks[b.index()];
            for i in &blk.insts {
                match *i {
                    Inst::ICmp { ty, op, lhs, rhs, .. } => add(ty, op, lhs, Ok(rhs)),
                    Inst::ICmpImm { ty, op, lhs, imm, .. } => add(ty, op, lhs, Err(imm & ty.mask_u64())),
                    Inst::IntOvf { ty, op: OvfOp::SubU, lhs, rhs, .. } => add(ty, ICmpOp::ULt, lhs, Ok(rhs)),
                    _ => {}
                }
            }
            match blk.term {
                Terminator::BrICmp { ty, op, lhs, rhs, .. } => add(ty, op, lhs, Ok(rhs)),
                Terminator::BrICmpImm { ty, op, lhs, imm, .. } => add(ty, op, lhs, Err(imm & ty.mask_u64())),
                _ => {}
            }
        }
        // A pointer that is asked for null each time: an iterator's, which never is.
        let positive = |&i: &u32| Guess { left: Side::Zero, right: Side::Phi(i), c: -1, alive: true };
        let mut out: Vec<Guess> = not_zero.iter().map(positive).collect();
        for (i, phi) in phis.iter().enumerate().filter(|(_, p)| p.ty.is_scalar_gpr()) {
            let me = Side::Phi(i as u32);
            if let Some(first) = first_of(self.forest, l, phi) {
                out.push(Guess { left: Side::Val(first), right: me, c: 0, alive: true });
                out.push(Guess { left: me, right: Side::Val(first), c: 0, alive: true });
            }
            for &(right, bits, c) in &sides {
                if right != me && bits == phi.ty.bits() {
                    out.push(Guess { left: me, right, c, alive: true });
                }
            }
        }
        out.truncate(GUESSES);
        out
    }

    // ── Facts ──

    fn reset(&mut self) {
        for (i, ty) in self.f.val_ty.iter().enumerate() {
            self.term[i + 1] = (i as u32 + 1, 0);
            self.hi[i + 1] = if ty.is_scalar_gpr() { ty.mask_u64() } else { u64::MAX };
        }
        self.lo.fill(0);
        self.up.fill(NIL);
        self.down.fill(NIL);
        self.edges.clear();
        self.differs.clear();
        self.undo.clear();
        self.merges.iter_mut().for_each(|m| *m = None);
        self.live.fill(false);
        self.entered_later.iter().for_each(|b| self.live[b.index()] = true);
        self.edits.clear();
        self.failed = false;
    }

    fn mark(&self) -> (usize, usize) {
        (self.undo.len(), self.differs.len())
    }

    fn back_to(&mut self, (undo, differs): (usize, usize)) {
        self.differs.truncate(differs);
        while self.undo.len() > undo {
            match self.undo.pop().expect("longer than the mark") {
                Undo::Lo(n, x) => self.lo[n as usize] = x,
                Undo::Hi(n, x) => self.hi[n as usize] = x,
                Undo::Term(n, t) => self.term[n as usize] = t,
                Undo::Up(n) => self.up[n as usize] = self.edges.pop().expect("one per undo").next,
                Undo::Down(n) => self.down[n as usize] = self.edges.pop().expect("one per undo").next,
            }
        }
    }

    fn set_term(&mut self, n: u32, t: Term) {
        let old = self.term[n as usize];
        if old != t {
            self.undo.push(Undo::Term(n, old));
            self.term[n as usize] = t;
        }
    }

    fn t(&self, v: Val) -> Term {
        self.term[node(v) as usize]
    }

    fn at_most(&mut self, n: u32, x: i128) {
        if n != ZERO && x < self.hi[n as usize] as i128 {
            self.undo.push(Undo::Hi(n, self.hi[n as usize]));
            // Below 0 only where no execution comes.
            self.hi[n as usize] = x.max(0) as u64;
        }
    }

    fn at_least(&mut self, n: u32, x: i128) {
        if n != ZERO && x > self.lo[n as usize] as i128 {
            self.undo.push(Undo::Lo(n, self.lo[n as usize]));
            self.lo[n as usize] = x.min(u64::MAX as i128) as u64;
        }
    }

    /// Records `a <= b + c`.
    fn le(&mut self, a: Term, b: Term, c: i128) {
        let c = c + b.1 as i128 - a.1 as i128;
        let (a, b) = (a.0, b.0);
        if a == b {
            return;
        }
        let (hi_b, lo_a) = (self.hi[b as usize] as i128, self.lo[a as usize] as i128);
        self.at_most(a, hi_b + c);
        self.at_least(b, lo_a - c);
        if a != ZERO
            && b != ZERO
            && let Some(c) = small(c)
        {
            self.edges.push(Edge { to: b, c, next: self.up[a as usize] });
            self.up[a as usize] = self.edges.len() as u32 - 1;
            self.undo.push(Undo::Up(a));
            self.edges.push(Edge { to: a, c, next: self.down[b as usize] });
            self.down[b as usize] = self.edges.len() as u32 - 1;
            self.undo.push(Undo::Down(b));
        }
    }

    /// Visits nodes `n` with `from <= n + d` (`up`) or `n <= from + d`, until `f` returns true.
    fn search(&mut self, from: u32, up: bool, mut f: impl FnMut(&Self, u32, i128) -> bool) -> bool {
        let mut seen = std::mem::take(&mut self.seen);
        seen.clear();
        seen.push((from, 0));
        let (mut at, mut level_end, mut depth) = (0, 1, 0);
        let mut found = false;
        while at < seen.len() && at < STEPS {
            if at == level_end {
                (level_end, depth) = (seen.len(), depth + 1);
                if depth == DEPTH {
                    break;
                }
            }
            let (n, d) = seen[at];
            at += 1;
            if f(self, n, d) {
                found = true;
                break;
            }
            let mut e = if up { self.up[n as usize] } else { self.down[n as usize] };
            while e != NIL && seen.len() < 4 * STEPS {
                let Edge { to, c, next } = self.edges[e as usize];
                let d = d + c as i128;
                // Again only on a shorter way.
                if !seen.iter().any(|s| s.0 == to && s.1 <= d) {
                    seen.push((to, d));
                }
                e = next;
            }
        }
        self.seen = seen;
        found
    }

    /// Whether `a <= b + c` is known.
    fn known(&mut self, a: Term, b: Term, c: i128) -> bool {
        let c = c + b.1 as i128 - a.1 as i128;
        let (a, b) = (a.0, b.0);
        if a == b {
            return c >= 0;
        }
        let (hi_a, lo_b) = (self.hi[a as usize] as i128, self.lo[b as usize] as i128);
        if hi_a <= lo_b + c {
            return true;
        }
        let up = |w: &Self, n: u32, d: i128| (n == b && d <= c) || w.hi[n as usize] as i128 + d <= lo_b + c;
        if self.up[a as usize] != NIL && self.search(a, true, up) {
            return true;
        }
        self.down[b as usize] != NIL && self.search(b, false, |w, n, d| hi_a <= w.lo[n as usize] as i128 - d + c)
    }

    fn upper(&mut self, t: Term) -> i128 {
        let mut best = self.hi[t.0 as usize] as i128;
        if self.up[t.0 as usize] != NIL {
            self.search(t.0, true, |w, n, d| {
                best = best.min(w.hi[n as usize] as i128 + d);
                false
            });
        }
        best + t.1 as i128
    }

    fn lower(&mut self, t: Term) -> i128 {
        let mut best = self.lo[t.0 as usize] as i128;
        if self.down[t.0 as usize] != NIL {
            self.search(t.0, false, |w, n, d| {
                best = best.max(w.lo[n as usize] as i128 - d);
                false
            });
        }
        best + t.1 as i128
    }

    /// `v` read as a number of type `ty`: none if that may cut bits off.
    fn side(&mut self, ty: Ty, v: Val) -> Option<Term> {
        let vt = self.f.val_ty(v);
        if !vt.is_scalar_gpr() || !ty.is_scalar_gpr() {
            return None;
        }
        let t = self.t(v);
        (vt.bits() <= ty.bits() || self.upper(t) <= ty.mask_u64() as i128).then_some(t)
    }

    /// Both sides of a comparison: `a op b + k`. The constant is apart since it may be too large for an offset.
    fn sides(&mut self, ty: Ty, l: Val, r: Result<Val, u64>) -> Option<(Term, Term, i128)> {
        let a = self.side(ty, l)?;
        match r {
            Ok(r) => Some((a, self.side(ty, r)?, 0)),
            Err(k) => Some((a, (ZERO, 0), (k & ty.mask_u64()) as i128)),
        }
    }

    /// Whether `t + k` as a signed `ty` is not negative, if that is known.
    fn not_negative(&mut self, ty: Ty, t: Term, k: i128) -> Option<bool> {
        let top = (ty.mask_u64() >> 1) as i128;
        if self.upper(t) + k <= top { Some(true) } else { (self.lower(t) + k > top).then_some(false) }
    }

    /// Records that a comparison holds.
    fn assume(&mut self, (ty, op, l, r): Fact) {
        let Some((a, b, k)) = self.sides(ty, l, r) else { return };
        let mut op = op;
        if op.is_signed() {
            let top = (ty.mask_u64() >> 1) as i128;
            let less = matches!(op, ICmpOp::SLt | ICmpOp::SLe);
            match (less, self.not_negative(ty, a, 0), self.not_negative(ty, b, k)) {
                (_, Some(x), Some(y)) if x == y => {}
                // What is larger than something not negative is not negative either.
                (true, Some(true), None) => self.le(b, (ZERO, 0), top - k),
                (false, None, Some(true)) => self.le(a, (ZERO, 0), top),
                // `x > -1` and `x < 0`.
                (false, None, Some(false)) if op == ICmpOp::SGt && r.is_err() && k == ty.mask_u64() as i128 => {
                    self.le(a, (ZERO, 0), top);
                    return;
                }
                (true, None, Some(true)) if op == ICmpOp::SLt && b.0 == ZERO && b.1 as i128 + k == 0 => {
                    self.le((ZERO, 0), a, -(top + 1));
                    return;
                }
                _ => return,
            }
            op = unsigned(op);
        }
        match op {
            ICmpOp::ULt => self.le(a, b, k - 1),
            ICmpOp::ULe => self.le(a, b, k),
            ICmpOp::UGt => self.le(b, a, -k - 1),
            ICmpOp::UGe => self.le(b, a, -k),
            ICmpOp::Eq => {
                self.le(a, b, k);
                self.le(b, a, -k);
            }
            _ => {
                if self.known(a, b, k) {
                    self.le(a, b, k - 1);
                } else if self.known(b, a, -k) {
                    self.le(b, a, -k - 1);
                } else if let Some(d) = small(b.1 as i128 + k - a.1 as i128) {
                    self.differs.push((a.0, b.0, d));
                }
            }
        }
    }

    /// Whether a comparison holds, if that is known.
    fn decide(&mut self, ty: Ty, op: ICmpOp, l: Val, r: Result<Val, u64>) -> Option<bool> {
        let (a, b, k) = self.sides(ty, l, r)?;
        let mut op = op;
        if op.is_signed() {
            let (x, y) = (self.not_negative(ty, a, 0)?, self.not_negative(ty, b, k)?);
            if x != y {
                // The negative one is less.
                return Some(matches!(op, ICmpOp::SLt | ICmpOp::SLe) == y);
            }
            op = unsigned(op);
        }
        let either = |yes: bool, no: bool| if yes { Some(true) } else { no.then_some(false) };
        match op {
            ICmpOp::ULt => either(self.known(a, b, k - 1), self.known(b, a, -k)),
            ICmpOp::UGe => either(self.known(b, a, -k), self.known(a, b, k - 1)),
            ICmpOp::ULe => either(self.known(a, b, k), self.known(b, a, -k - 1)),
            ICmpOp::UGt => either(self.known(b, a, -k - 1), self.known(a, b, k)),
            _ => {
                let ne = self.known(a, b, k - 1) || self.known(b, a, -k - 1) || self.differ(a, b, k);
                let eq = !ne && self.known(a, b, k) && self.known(b, a, -k);
                either(eq, ne).map(|x| x == (op == ICmpOp::Eq))
            }
        }
    }

    /// Whether `a != b + k` was recorded.
    fn differ(&self, a: Term, b: Term, k: i128) -> bool {
        let d = b.1 as i128 + k - a.1 as i128;
        self.differs
            .iter()
            .rev()
            .take(64)
            .any(|&(x, y, e)| ((x, y) == (a.0, b.0) && e as i128 == d) || ((x, y) == (b.0, a.0) && -(e as i128) == d))
    }

    /// Records that `c` is not 0 (`yes`) or is 0, and what follows from how it is computed.
    fn assume_cond(&mut self, c: Val, yes: bool, depth: u32) {
        let t = self.t(c);
        if yes {
            self.le((ZERO, 0), t, -1);
        } else {
            self.le(t, (ZERO, 0), 0);
        }
        let Some(inst) = self.defs.inst(self.f, c) else { return };
        let Some(depth) = depth.checked_sub(1) else { return };
        let fits = |v: Val, ty: Ty| self.f.val_ty(v).is_scalar_gpr() && self.f.val_ty(v).bits() <= ty.bits();
        match *inst {
            Inst::ICmp { ty, op, lhs, rhs, .. } => {
                self.assume((ty, if yes { op } else { op.invert() }, lhs, Ok(rhs)));
            }
            Inst::ICmpImm { ty, op, lhs, imm, .. } => {
                self.assume_imm(ty, if yes { op } else { op.invert() }, lhs, imm, depth);
            }
            Inst::Copy { src, .. } | Inst::ZExt { src, .. }
                if self.f.val_ty(src).is_scalar_gpr() && self.t(src) == t =>
            {
                self.assume_cond(src, yes, depth);
            }
            Inst::IntUn { op: IntUnOp::Neg, ty, src, .. } if fits(src, ty) => self.assume_cond(src, yes, depth),
            Inst::IntBin { op: IntBinOp::And, lhs, rhs, .. } if yes => {
                self.assume_cond(lhs, true, depth);
                self.assume_cond(rhs, true, depth);
            }
            Inst::IntBin { op: IntBinOp::Or, ty, lhs, rhs, .. } if !yes && fits(lhs, ty) && fits(rhs, ty) => {
                self.assume_cond(lhs, false, depth);
                self.assume_cond(rhs, false, depth);
            }
            // The inverse of a flag.
            Inst::IntBinImm { op: IntBinOp::Xor, ty, lhs, imm: 1, .. } if fits(lhs, ty) => {
                let x = self.t(lhs);
                if self.upper(x) <= 1 {
                    self.assume_cond(lhs, !yes, depth);
                }
            }
            Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } if dst_ovf == c => {
                self.assume_ovf(dst_val, ty, op, lhs, rhs, yes);
            }
            _ => {}
        }
    }

    /// Records a comparison with a constant; a flag compared with 0 says more.
    fn assume_imm(&mut self, ty: Ty, op: ICmpOp, l: Val, imm: u64, depth: u32) {
        let k = imm & ty.mask_u64();
        self.assume((ty, op, l, Err(k)));
        if k == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) && self.f.val_ty(l).bits() <= ty.bits() {
            self.assume_cond(l, op == ICmpOp::Ne, depth);
        }
    }

    /// Records whether an unsigned addition or subtraction overflowed.
    fn assume_ovf(&mut self, v: Val, ty: Ty, op: OvfOp, l: Val, r: Val, yes: bool) {
        let (Some(a), Some(b)) = (self.side(ty, l), self.side(ty, r)) else { return };
        let (v, top) = (self.t(v), ty.mask_u64() as i128);
        match (op, yes) {
            (OvfOp::SubU, true) => self.le(a, b, -1),
            (OvfOp::SubU, false) => {
                self.le(b, a, 0);
                self.is_difference(v, a, b);
            }
            (OvfOp::AddU, false) => {
                let (la, lb) = (self.lower(a), self.lower(b));
                self.le(a, (ZERO, 0), top - lb);
                self.le(b, (ZERO, 0), top - la);
                self.is_sum(v, a, b);
            }
            (OvfOp::AddU, true) => {
                let (ha, hb) = (self.upper(a), self.upper(b));
                self.le((ZERO, 0), a, hb - top - 1);
                self.le((ZERO, 0), b, ha - top - 1);
            }
            _ => {}
        }
    }

    /// Records `v = a + b` for a sum that does not wrap.
    fn is_sum(&mut self, v: Term, a: Term, b: Term) {
        for (x, y) in [(a, b), (b, a)] {
            let (lo, hi) = (self.lower(y), self.upper(y));
            self.le(v, x, hi);
            self.le(x, v, -lo);
        }
    }

    /// Records `v = a - b` where `b <= a`.
    fn is_difference(&mut self, v: Term, a: Term, b: Term) {
        let ((la, ha), (lb, hb)) = ((self.lower(a), self.upper(a)), (self.lower(b), self.upper(b)));
        self.le(v, a, -lb);
        self.le(a, v, hb);
        self.le(v, (ZERO, 0), ha - lb);
        self.le((ZERO, 0), v, hb - la);
    }

    // ── Instructions ──

    fn edit(&mut self, b: BlockId, i: usize, new: Inst) {
        self.edits.push(Edit::Inst(b, i, new, None));
    }

    /// Learns from instruction `i` of block `b`, and replaces it if its result is known.
    fn inst(&mut self, b: BlockId, i: usize) {
        let f = self.f;
        match f.blocks[b.index()].insts[i] {
            Inst::Const { dst, ty, val } if ty.is_scalar_gpr() && f.val_ty(dst).is_scalar_gpr() => {
                let k = (val & ty.mask_u64() & f.val_ty(dst).mask_u64()) as i128;
                if let Some(k) = small(k) {
                    self.set_term(node(dst), (ZERO, k));
                } else {
                    self.at_least(node(dst), k);
                    self.at_most(node(dst), k);
                }
            }
            Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. }
                if f.val_ty(src).is_scalar_gpr()
                    && f.val_ty(dst).is_scalar_gpr()
                    && f.val_ty(src).bits() == f.val_ty(dst).bits() =>
            {
                let t = self.t(src);
                self.set_term(node(dst), t);
            }
            Inst::ZExt { dst, src_ty, src, .. } if f.val_ty(dst).is_scalar_gpr() => match self.side(src_ty, src) {
                Some(t) => self.set_term(node(dst), t),
                None => self.at_most(node(dst), src_ty.mask_u64() as i128),
            },
            Inst::SExt { dst, dst_ty, src_ty, src } if f.val_ty(dst).is_scalar_gpr() => {
                if let Some(t) = self.side(src_ty, src)
                    && self.not_negative(src_ty, t, 0) == Some(true)
                {
                    self.set_term(node(dst), t);
                    self.edit(b, i, Inst::ZExt { dst, dst_ty, src_ty, src });
                }
            }
            Inst::Trunc { dst, dst_ty, src, .. } if f.val_ty(src).is_scalar_gpr() && f.val_ty(dst) == dst_ty => {
                match self.side(dst_ty, src) {
                    Some(t) => self.set_term(node(dst), t),
                    None => {
                        let s = self.t(src);
                        self.le((node(dst), 0), s, 0);
                    }
                }
            }
            Inst::IntBinImm { dst, ty, op, lhs, imm } if ty.is_scalar_gpr() => {
                if let Some(a) = self.side(ty, lhs) {
                    self.binary(b, i, dst, ty, op, a, None, (imm & ty.mask_u64()) as i128);
                }
            }
            Inst::IntBin { dst, ty, op, lhs, rhs } if ty.is_scalar_gpr() => {
                if let (Some(x), Some(y)) = (self.side(ty, lhs), self.side(ty, rhs)) {
                    self.binary_of(b, i, dst, ty, op, x, y);
                }
            }
            Inst::IntUn { dst, ty, op: IntUnOp::Clz | IntUnOp::Popcnt, .. } => {
                self.at_most(node(dst), ty.bits() as i128)
            }
            Inst::ICmp { dst, ty, op, lhs, rhs } => {
                let r = self.decide(ty, op, lhs, Ok(rhs));
                self.flag(b, i, dst, r);
            }
            Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                let r = self.decide(ty, op, lhs, Err(imm));
                self.flag(b, i, dst, r);
            }
            Inst::FCmp { dst, .. } => self.at_most(node(dst), 1),
            Inst::Select { dst, ty, cond, tval, fval } if ty.is_scalar_gpr() => {
                self.select(b, i, dst, ty, cond, tval, fval);
            }
            Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
                self.checked(b, i, (dst_val, dst_ovf), ty, op, lhs, rhs);
            }
            // The address of a weak import is null when the symbol is missing (match all `GlobalKind` variants explicitly).
            Inst::GlobalAddr { dst, kind: GlobalKind::ExtDataGot(_) } => self.at_most(node(dst), i64::MAX as i128),
            // Not null, and in the lower half as every address of a process.
            Inst::StackAddr { dst, .. }
            | Inst::GlobalAddr {
                dst,
                kind: GlobalKind::Data(_) | GlobalKind::Rodata(_) | GlobalKind::Func(_) | GlobalKind::Tls(_),
            }
            | Inst::ParamAddr { dst, .. } => {
                self.at_least(node(dst), 1);
                self.at_most(node(dst), i64::MAX as i128);
            }
            _ => {}
        }
    }

    /// Learns from a memory access that has run: nothing can be accessed in the first and the last page of the address
    /// space, so its address is not null, and neither it nor its end is on the other side of zero.
    fn accessed(&mut self, inst: &Inst) {
        if let Inst::Load { ty, ptr, off, .. } | Inst::Store { ty, ptr, off, .. } = *inst
            && off.unsigned_abs() < 4096 - 64
        {
            let p = self.t(ptr);
            self.le((ZERO, 0), p, -(1 - off.min(0) as i128));
            self.le(p, (ZERO, 0), u64::MAX as i128 - (off + ty.bytes() as i32).max(0) as i128);
        }
    }

    /// A 0/1 result: the constant if it is known.
    fn flag(&mut self, b: BlockId, i: usize, dst: Val, known: Option<bool>) {
        match known {
            Some(x) => {
                self.set_term(node(dst), (ZERO, x as i64));
                self.edit(b, i, Inst::Const { dst, ty: self.f.val_ty(dst), val: x as u64 });
            }
            None => self.at_most(node(dst), 1),
        }
    }

    /// [`Walk::binary`] with a constant operand, if there is one, as its constant.
    #[allow(clippy::too_many_arguments)]
    fn binary_of(&mut self, b: BlockId, i: usize, dst: Val, ty: Ty, op: IntBinOp, x: Term, y: Term) {
        use IntBinOp::{Add, And, Mul, Or, Xor};
        match (x, y) {
            (_, (ZERO, k)) => self.binary(b, i, dst, ty, op, x, None, k as i128),
            ((ZERO, k), _) if matches!(op, Add | Mul | And | Or | Xor) => {
                self.binary(b, i, dst, ty, op, y, None, k as i128);
            }
            _ => self.binary(b, i, dst, ty, op, x, Some(y), 0),
        }
    }

    /// `dst = a op b`, or `a op k` without a `b`.
    #[allow(clippy::too_many_arguments)]
    fn binary(&mut self, bb: BlockId, i: usize, dst: Val, ty: Ty, op: IntBinOp, a: Term, b: Option<Term>, k: i128) {
        if self.f.val_ty(dst).bits() != ty.bits() {
            return;
        }
        let (v, top) = ((node(dst), 0i64), ty.mask_u64() as i128);
        let (la, ha) = (self.lower(a).max(0), self.upper(a).clamp(0, top));
        let (lb, hb) = match b {
            Some(b) => (self.lower(b).max(0), self.upper(b).clamp(0, top)),
            None => (k, k),
        };
        let other = b.unwrap_or((ZERO, 0));
        match op {
            IntBinOp::Add => match b {
                None if ha + k <= top => self.shifted(v, a, k),
                // Adding -j: a subtraction, if there is enough.
                None if la > top - k => self.shifted(v, a, k - top - 1),
                Some(b) if ha + hb <= top => self.is_sum(v, a, b),
                _ => {}
            },
            IntBinOp::Sub => match b {
                None if la >= k => self.shifted(v, a, -k),
                Some(b) if la >= hb || self.known(b, a, 0) => self.is_difference(v, a, b),
                _ => {}
            },
            IntBinOp::Mul if ha.saturating_mul(hb) <= top => {
                self.le(v, (ZERO, 0), ha * hb);
                self.le((ZERO, 0), v, -(la * lb));
                if lb >= 1 {
                    self.le(a, v, 0);
                }
            }
            IntBinOp::Shl if b.is_none() && k < ty.bits() as i128 && ha << k <= top => {
                self.le(v, (ZERO, 0), ha << k);
                self.le((ZERO, 0), v, -(la << k));
                self.le(a, v, 0);
            }
            // The same as the unsigned operation where nothing is negative.
            IntBinOp::AShr | IntBinOp::SDiv | IntBinOp::SRem if ha <= top >> 1 && hb <= top >> 1 => {
                let op = match op {
                    IntBinOp::AShr => IntBinOp::LShr,
                    IntBinOp::SDiv => IntBinOp::UDiv,
                    _ => IntBinOp::URem,
                };
                let new = match self.f.blocks[bb.index()].insts[i] {
                    Inst::IntBinImm { lhs, imm, .. } => Inst::IntBinImm { dst, ty, op, lhs, imm },
                    Inst::IntBin { lhs, rhs, .. } => Inst::IntBin { dst, ty, op, lhs, rhs },
                    _ => return,
                };
                self.edit(bb, i, new);
                self.binary(bb, i, dst, ty, op, a, b, k);
            }
            IntBinOp::LShr => {
                self.le(v, a, 0);
                if b.is_none() && k < ty.bits() as i128 {
                    self.le(v, (ZERO, 0), ha >> k);
                    self.le((ZERO, 0), v, -(la >> k));
                }
            }
            IntBinOp::UDiv if lb >= 1 => {
                self.le(v, a, 0);
                self.le(v, (ZERO, 0), ha / lb);
                self.le((ZERO, 0), v, -(la / hb.max(1)));
            }
            // Division by 0 has no remainder to learn from, and must not say that the divisor is not 0.
            IntBinOp::URem if lb >= 1 => {
                if self.known(a, other, k - 1) && self.same_as_left(bb, i, dst, ty, a) {
                    return;
                }
                self.le(v, a, 0);
                self.le(v, other, k - 1);
            }
            IntBinOp::And => {
                // A mask that keeps every bit there can be.
                let bits = fill_ones(ha);
                if b.is_none() && k & bits == bits && self.same_as_left(bb, i, dst, ty, a) {
                    return;
                }
                self.le(v, a, 0);
                self.le(v, other, k);
            }
            IntBinOp::Or => {
                self.le(a, v, 0);
                self.le(other, v, -k);
                self.at_most(v.0, fill_ones(ha | hb));
            }
            IntBinOp::Xor => self.at_most(v.0, fill_ones(ha | hb)),
            _ => {}
        }
    }

    /// Records `v = a + by`, which does not wrap.
    fn shifted(&mut self, v: Term, a: Term, by: i128) {
        match small(a.1 as i128 + by) {
            Some(c) => self.set_term(v.0, (a.0, c)),
            None => {
                self.le(v, a, by);
                self.le(a, v, -by);
            }
        }
    }

    /// Replaces a binary instruction by its left operand `a`; false if that has another type.
    fn same_as_left(&mut self, b: BlockId, i: usize, dst: Val, ty: Ty, a: Term) -> bool {
        let src = match self.f.blocks[b.index()].insts[i] {
            Inst::IntBinImm { lhs, .. } | Inst::IntBin { lhs, .. } if self.t(lhs) == a => lhs,
            _ => return false,
        };
        if self.f.val_ty(src).bits() != ty.bits() {
            return false;
        }
        self.set_term(node(dst), a);
        self.edit(b, i, Inst::Copy { dst, ty, src });
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn select(&mut self, b: BlockId, i: usize, dst: Val, ty: Ty, cond: Val, x: Val, y: Val) {
        let same = |w: &Self, v: Val| w.f.val_ty(v).bits() == w.f.val_ty(dst).bits();
        if !self.f.val_ty(cond).is_scalar_gpr() || !same(self, x) || !same(self, y) {
            return;
        }
        let c = self.t(cond);
        let taken = if self.lower(c) >= 1 { Some(x) } else { (self.upper(c) <= 0).then_some(y) };
        if let Some(src) = taken {
            let t = self.t(src);
            self.set_term(node(dst), t);
            self.edit(b, i, Inst::Copy { dst, ty, src });
            return;
        }
        let (tx, ty_) = (self.t(x), self.t(y));
        // Each arm under its condition: its range, and its order to the other arm.
        let mut arm = |yes: bool, me: Term, other: Term| {
            let m = self.mark();
            self.assume_cond(cond, yes, 3);
            let r = (self.lower(me), self.upper(me), self.known(me, other, 0), self.known(other, me, 0));
            self.back_to(m);
            r
        };
        let (lx, hx, x_le, x_ge) = arm(true, tx, ty_);
        let (ly, hy, y_le, y_ge) = arm(false, ty_, tx);
        let v = (node(dst), 0);
        self.at_most(v.0, hx.max(hy));
        self.at_least(v.0, lx.min(ly));
        for (holds, t) in [(y_le, tx), (x_le, ty_)] {
            if holds {
                self.le(v, t, 0);
            }
        }
        for (holds, t) in [(y_ge, tx), (x_ge, ty_)] {
            if holds {
                self.le(t, v, 0);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn checked(&mut self, b: BlockId, i: usize, (v, flag): (Val, Val), ty: Ty, op: OvfOp, l: Val, r: Val) {
        self.at_most(node(flag), 1);
        let (Some(x), Some(y)) = (self.side(ty, l), self.side(ty, r)) else { return };
        let (top, half) = (ty.mask_u64() as i128, (ty.mask_u64() >> 1) as i128);
        let (hx, hy) = (self.upper(x).min(top), self.upper(y).min(top));
        let fits = match op {
            OvfOp::AddU => hx + hy <= top,
            OvfOp::SubU => self.known(y, x, 0),
            OvfOp::MulU => hx.saturating_mul(hy) <= top,
            // Numbers of different signs always have a sum, those of the same sign a difference.
            OvfOp::AddS => {
                let signs = (self.not_negative(ty, x, 0), self.not_negative(ty, y, 0));
                hx + hy <= half || matches!(signs, (Some(a), Some(b)) if a != b)
            }
            OvfOp::SubS => {
                let signs = (self.not_negative(ty, x, 0), self.not_negative(ty, y, 0));
                matches!(signs, (Some(a), Some(b)) if a == b)
            }
            OvfOp::MulS => hx.saturating_mul(hy) <= half,
        };
        if !fits {
            return;
        }
        let op = match op {
            OvfOp::AddU | OvfOp::AddS => IntBinOp::Add,
            OvfOp::SubU | OvfOp::SubS => IntBinOp::Sub,
            OvfOp::MulU | OvfOp::MulS => IntBinOp::Mul,
        };
        self.set_term(node(flag), (ZERO, 0));
        let zero = Inst::Const { dst: flag, ty: self.f.val_ty(flag), val: 0 };
        let int = if ty == Ty::Ptr { Ty::I64 } else { ty };
        self.edits.push(Edit::Inst(b, i, Inst::IntBin { dst: v, ty: int, op, lhs: l, rhs: r }, Some(zero)));
        self.binary_of(b, i, v, ty, op, x, y);
    }

    // ── Control flow ──

    /// Where the terminator of `b` goes, if that is known.
    fn decided(&mut self, b: BlockId) -> Option<BlockId> {
        let pick = |yes: bool, t: BlockId, e: BlockId| if yes { t } else { e };
        match self.f.blocks[b.index()].term {
            Terminator::BrIf { cond, then_bb, else_bb } if self.f.val_ty(cond).is_scalar_gpr() => {
                let c = self.t(cond);
                if self.lower(c) >= 1 { Some(then_bb) } else { (self.upper(c) <= 0).then_some(else_bb) }
            }
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                self.decide(ty, op, lhs, Ok(rhs)).map(|x| pick(x, then_bb, else_bb))
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                self.decide(ty, op, lhs, Err(imm)).map(|x| pick(x, then_bb, else_bb))
            }
            Terminator::Switch { val, ty, default, ref cases } => {
                let t = self.side(ty, val)?;
                let x = self.lower(t);
                let case = |c: &&(u64, BlockId)| (c.0 & ty.mask_u64()) as i128 == x;
                (x == self.upper(t)).then(|| cases.iter().find(case).map_or(default, |c| c.1))
            }
            _ => None,
        }
    }

    /// A switch without the arms its value never selects, if there are such.
    fn narrowed(&mut self, b: BlockId) -> Option<Terminator> {
        let Terminator::Switch { val, ty, mut default, ref cases } = self.f.blocks[b.index()].term else { return None };
        let t = self.side(ty, val)?;
        let (lo, hi) = (self.lower(t), self.upper(t));
        let inside = |k: u64| (lo..=hi).contains(&((k & ty.mask_u64()) as i128));
        let mut kept: Vec<(u64, BlockId)> = cases.iter().copied().filter(|c| inside(c.0)).collect();
        // With an arm for every value left, the last arm can be the default. (No value at all is left where the program
        // never comes, although that was not seen before.)
        if lo <= hi && hi - lo < kept.len() as i128 {
            let mut keys: Vec<u64> = kept.iter().map(|c| c.0 & ty.mask_u64()).collect();
            keys.sort_unstable();
            keys.dedup();
            if keys.len() as i128 == hi - lo + 1 && !kept.iter().any(|c| c.1 == default) {
                default = kept[kept.len() - 1].1;
                kept.retain(|c| c.1 != default);
            }
        }
        if kept.len() == cases.len() {
            return None;
        }
        Some(if kept.is_empty() {
            Terminator::Jump(default)
        } else {
            Terminator::Switch { val, ty, default, cases: kept }
        })
    }

    /// Records what the terminator of `b` says on its edge to `s`.
    fn assume_edge(&mut self, b: BlockId, s: BlockId) {
        match self.f.blocks[b.index()].term {
            Terminator::BrIf { cond, then_bb, else_bb }
                if then_bb != else_bb && self.f.val_ty(cond).is_scalar_gpr() =>
            {
                self.assume_cond(cond, s == then_bb, 4);
            }
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } if then_bb != else_bb => {
                self.assume((ty, if s == then_bb { op } else { op.invert() }, lhs, Ok(rhs)));
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } if then_bb != else_bb => {
                self.assume_imm(ty, if s == then_bb { op } else { op.invert() }, lhs, imm, 4);
            }
            Terminator::Switch { val, ty, default, ref cases } => {
                let Some(t) = self.side(ty, val) else { return };
                let key = |c: &(u64, BlockId)| (c.0 & ty.mask_u64()) as i128;
                if s != default {
                    let mine = || cases.iter().filter(|c| c.1 == s).map(key);
                    if let (Some(lo), Some(hi)) = (mine().min(), mine().max()) {
                        self.le((ZERO, 0), t, -lo);
                        self.le(t, (ZERO, 0), hi);
                    }
                    return;
                }
                // Values at the ends of its range move them; others are only ruled out.
                let mut out: Vec<i128> = cases.iter().filter(|c| c.1 != s).map(key).collect();
                out.sort_unstable();
                let (mut lo, mut hi) = (self.lower(t), self.upper(t));
                out.iter().for_each(|&k| lo += i128::from(k == lo));
                out.iter().rev().for_each(|&k| hi -= i128::from(k == hi));
                self.le((ZERO, 0), t, -lo);
                self.le(t, (ZERO, 0), hi);
                for &k in out.iter().filter(|&&k| lo < k && k < hi).take(8) {
                    if let Some(d) = small(k - t.1 as i128) {
                        self.differs.push((t.0, ZERO, d));
                    }
                }
            }
            _ => {}
        }
    }

    /// Adds the live edge from `b` to `s`, a block with several ways in, to what is known at `s`.
    fn merge_edge(&mut self, b: BlockId, s: BlockId) {
        let m = self.mark();
        self.assume_edge(b, s);
        let l = self.header_of[s.index()];
        if l != NONE {
            self.check_guesses(l as usize, b, s);
        }
        // Facts about values from outside a loop hold in all of it, so its back edges do not matter for them.
        if l == NONE || !self.forest.contains(l as usize, b) {
            let mut g = self.merges[s.index()].take().unwrap_or_default();
            if g.begun {
                g.facts.retain(|&(ty, op, l, r)| self.decide(ty, op, l, r) == Some(true));
            } else {
                g.begun = true;
                let doms = |v: Val| {
                    let def = self.defs.block(v);
                    def != BlockId::INVALID && self.dom.dominates(def, s)
                };
                if let Some((c, yes, no)) = crate::scev::branch_cmp(self.f, self.defs, b)
                    && yes != no
                    && doms(c.lhs)
                    && c.rhs.map_or(true, doms)
                {
                    g.facts.push((c.ty, if s == yes { c.op } else { c.op.invert() }, c.lhs, c.rhs));
                }
                if l == NONE {
                    let none = PhiIn { lo: u64::MAX, hi: 0, consts: None, up: None, down: None };
                    g.phis = vec![none; self.f.blocks[s.index()].phis.len()];
                }
            }
            for (i, p) in g.phis.iter_mut().enumerate() {
                self.merge_phi(b, s, i, p);
            }
            self.merges[s.index()] = Some(g);
        }
        self.back_to(m);
    }

    fn merge_phi(&mut self, b: BlockId, s: BlockId, i: usize, p: &mut PhiIn) {
        let phi = &self.f.blocks[s.index()].phis[i];
        let arg = phi.args.iter().find(|a| a.0 == b).map(|a| a.1);
        let Some(a) = arg.filter(|&a| phi.ty.is_scalar_gpr() && self.f.val_ty(a).bits() == phi.ty.bits()) else {
            (p.lo, p.hi, p.up, p.down) = (0, u64::MAX, Some(Vec::new()), Some(Vec::new()));
            return;
        };
        let t = self.t(a);
        let clamp = |x: i128| x.clamp(0, u64::MAX as i128) as u64;
        p.lo = p.lo.min(clamp(self.lower(t)));
        p.hi = p.hi.max(clamp(self.upper(t)));
        if t.0 == ZERO {
            let k = clamp(t.1 as i128);
            let (lo, hi) = p.consts.unwrap_or((k, k));
            p.consts = Some((lo.min(k), hi.max(k)));
            return;
        }
        p.up = Some(self.phi_bounds(t, s, p.up.take(), true));
        p.down = Some(self.phi_bounds(t, s, p.down.take(), false));
    }

    /// The bounds of `old` that hold for the argument `t` as well, weakened as needed; without `old`, bounds of `t`.
    fn phi_bounds(&mut self, t: Term, s: BlockId, old: Option<Vec<Term>>, up: bool) -> Vec<Term> {
        // `t <= n + d`, or `n - d <= t`.
        let bound = |d: i128| if up { d } else { -d } + t.1 as i128;
        let Some(old) = old else {
            let mut near: Vec<Term> = Vec::new();
            self.search(t.0, up, |_, n, d| {
                near.extend(small(bound(d)).map(|c| (n, c)));
                near.len() >= 2 * PHI_BOUNDS
            });
            near.retain(|&(n, _)| {
                let def = self.defs.block(Val(n - 1));
                def != s && self.dom.dominates(def, s)
            });
            near.truncate(PHI_BOUNDS);
            return near;
        };
        let mut out = Vec::new();
        for (n, c) in old {
            // The best bound this argument has towards the same value.
            let mut best: Option<i128> = None;
            self.search(t.0, up, |_, x, d| {
                if x == n {
                    let c = bound(d);
                    best = Some(best.map_or(c, |b| if up { b.min(c) } else { b.max(c) }));
                }
                false
            });
            if best.is_none() {
                let holds = if up { self.known(t, (n, 0), c as i128) } else { self.known((n, 0), t, -(c as i128)) };
                best = holds.then_some(c as i128);
            }
            if let Some(d) = best.and_then(small) {
                out.push((n, if up { c.max(d) } else { c.min(d) }));
            }
        }
        out
    }

    /// A side of a guess about header `h`: at the header, or on the edge `from` into it.
    fn guess_side(&self, s: Side, h: BlockId, from: Option<BlockId>) -> Option<Term> {
        let v = match (s, from) {
            (Side::Zero, _) => return Some((ZERO, 0)),
            (Side::Val(v), _) => v,
            (Side::Phi(i), None) => self.f.blocks[h.index()].phis[i as usize].dst,
            (Side::Phi(i), Some(b)) => self.f.blocks[h.index()].phis[i as usize].args.iter().find(|a| a.0 == b)?.1,
        };
        self.f.val_ty(v).is_scalar_gpr().then(|| self.t(v))
    }

    /// Drops the guesses of loop `l` that the edge from `b` into its header `h` does not prove.
    fn check_guesses(&mut self, l: usize, b: BlockId, h: BlockId) {
        for i in 0..self.guesses[l].len() {
            let g = self.guesses[l][i];
            if !g.alive {
                continue;
            }
            let sides = self.guess_side(g.left, h, Some(b)).zip(self.guess_side(g.right, h, Some(b)));
            if !sides.is_some_and(|(x, y)| self.known(x, y, g.c as i128)) {
                self.guesses[l][i].alive = false;
                // An edge from after the header: the loop has been walked with it.
                self.failed |= self.dom.rpo_idx[b.index()] >= self.dom.rpo_idx[h.index()];
            }
        }
    }

    /// Records what holds on entry to the live block `b`.
    fn enter(&mut self, b: BlockId) {
        let l = self.header_of[b.index()];
        let preds = &self.preds[b.index()];
        // An unwinding call leaves its block in the middle: nothing about the end of that block holds in the pad.
        if self.lpad[b.index()] || b == BlockId::ENTRY {
            return;
        }
        if preds.len() == 1 {
            self.assume_edge(preds[0], b);
        } else if let Some(g) = self.merges[b.index()].take() {
            // All other ways in must have been walked or be dead; only an irreducible cycle has some that were not.
            let own = |p: BlockId| l != NONE && self.forest.contains(l as usize, p);
            let walked = |p: BlockId| self.dom.rpo_idx[p.index()] < self.dom.rpo_idx[b.index()];
            if preds.iter().all(|&p| own(p) || walked(p) || !self.dom.is_reachable(p)) {
                g.facts.iter().for_each(|&x| self.assume(x));
                for (i, p) in g.phis.iter().enumerate() {
                    self.leave_phi(b, i, p);
                }
            }
        }
        if l != NONE {
            self.enter_loop(l as usize, b);
        }
        for i in 0..self.stay_facts.len() {
            let StayFact { block, phi, node: n, c, shift } = self.stay_facts[i];
            if block == b && (shift >= 0 || self.lower((n, 0)) >= -(shift as i128)) {
                self.le((node(phi), 0), (n, 0), c as i128);
            }
        }
    }

    fn leave_phi(&mut self, b: BlockId, i: usize, p: &PhiIn) {
        let phi = &self.f.blocks[b.index()].phis[i];
        if !phi.ty.is_scalar_gpr() || p.lo > p.hi {
            return;
        }
        let v = (node(phi.dst), 0);
        self.at_most(v.0, p.hi as i128);
        self.at_least(v.0, p.lo as i128);
        for &(n, c) in p.up.iter().flatten() {
            if p.consts.is_none_or(|k| self.known((ZERO, 0), (n, 0), c as i128 - k.1 as i128)) {
                self.le(v, (n, 0), c as i128);
            }
        }
        for &(n, c) in p.down.iter().flatten() {
            if p.consts.is_none_or(|k| self.known((n, 0), (ZERO, 0), k.0 as i128 - c as i128)) {
                self.le((n, 0), v, -(c as i128));
            }
        }
    }

    fn enter_loop(&mut self, l: usize, h: BlockId) {
        let facts = std::mem::take(&mut self.loop_facts[l]);
        for x in &facts {
            match *x {
                LoopFact::Monotone { phi, first, up, signed } => {
                    let (p, s) = (self.t(phi), self.t(first));
                    if !signed {
                        if up {
                            self.le(s, p, 0)
                        } else {
                            self.le(p, s, 0)
                        }
                        continue;
                    }
                    // Counting up from something not negative without signed overflow.
                    let ty = self.f.val_ty(phi);
                    if self.not_negative(ty, s, 0) == Some(true) {
                        self.le(p, (ZERO, 0), (ty.mask_u64() >> 1) as i128);
                        self.le(s, p, 0);
                    }
                }
                LoopFact::Bound { phi, first, node: n, c, shift, sure } => {
                    let s = self.t(first);
                    if (shift >= 0 || self.lower((n, 0)) >= -(shift as i128))
                        && (sure || self.known(s, (n, 0), c as i128))
                    {
                        self.le((node(phi), 0), (n, 0), c as i128);
                    }
                }
            }
        }
        self.loop_facts[l] = facts;
        for i in 0..self.guesses[l].len() {
            let g = self.guesses[l][i];
            if g.alive
                && let Some((x, y)) = self.guess_side(g.left, h, None).zip(self.guess_side(g.right, h, None))
            {
                self.le(x, y, g.c as i128);
            }
        }
    }

    fn block(&mut self, b: BlockId) {
        let blk = &self.f.blocks[b.index()];
        let mut unwound = false;
        for (i, inst) in blk.insts.iter().enumerate() {
            self.inst(b, i);
            if let Inst::Call(ci) = inst
                && let Some(p) = ci.lpad
            {
                self.live[p.index()] = true;
                unwound = true;
            }
            // What runs after an unwinding call says nothing about its landing pad, which is below this block too.
            if !unwound {
                self.accessed(inst);
            }
        }
        let new = match self.decided(b) {
            Some(s) => Some(Terminator::Jump(s)),
            None => self.narrowed(b),
        };
        let mut succs: Vec<BlockId> = Vec::new();
        new.as_ref().unwrap_or(&blk.term).for_each_succ(|s| {
            if !succs.contains(&s) {
                succs.push(s);
            }
        });
        self.edits.extend(new.map(|t| Edit::Term(b, t)));
        for s in succs {
            self.live[s.index()] = true;
            if self.preds[s.index()].len() > 1 && !self.lpad[s.index()] {
                self.merge_edge(b, s);
            }
        }
    }

    fn walk(&mut self) {
        self.reset();
        self.live[BlockId::ENTRY.index()] = true;
        enum Step {
            Enter(BlockId),
            Leave((usize, usize)),
        }
        let mut todo = vec![Step::Enter(BlockId::ENTRY)];
        while let Some(s) = todo.pop() {
            match s {
                Step::Leave(m) => self.back_to(m),
                // Never entered: neither are the blocks below it. (All ways in were walked before, but for back edges,
                // which come from below, and those to `entered_later`.)
                Step::Enter(b) if !self.live[b.index()] => {}
                Step::Enter(b) => {
                    todo.push(Step::Leave(self.mark()));
                    self.enter(b);
                    self.block(b);
                    // In reverse post-order: what enters a merge comes before the merge.
                    let mut next = self.dom.children[b.index()].clone();
                    next.sort_unstable_by_key(|c| std::cmp::Reverse(self.dom.rpo_idx[c.index()]));
                    todo.extend(next.into_iter().map(Step::Enter));
                }
            }
        }
    }
}

/// The unsigned operator with the same order.
fn unsigned(op: ICmpOp) -> ICmpOp {
    match op {
        ICmpOp::SLt => ICmpOp::ULt,
        ICmpOp::SLe => ICmpOp::ULe,
        ICmpOp::SGt => ICmpOp::UGt,
        ICmpOp::SGe => ICmpOp::UGe,
        op => op,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testgen::{self, Build};

    fn ranges(f: &mut SsaFn) -> Stats {
        let (dom, preds) = DomTree::compute_with_preds(f);
        let s = run(f, &dom, &preds);
        f.verify().unwrap();
        s
    }

    /// Runs the pass; whether the branch at the end of each of `blocks` was decided.
    fn folds(b: Build, blocks: &[usize]) -> Vec<bool> {
        let mut f = b.f;
        f.verify().unwrap();
        ranges(&mut f);
        blocks.iter().map(|&b| matches!(f.blocks[b].term, Terminator::Jump(_))).collect()
    }

    /// `i = start; while i op n { check(i); check(i + 1); i += step }`; the checks are the branches of 2 and 3.
    fn counted(start: Option<u64>, op: ICmpOp, step: u64) -> Vec<bool> {
        let (mut b, p) = Build::new(2, 6);
        let s = start.map_or(p[1], |k| b.konst(k));
        b.jump(1);
        b.to(1);
        let i = b.phi(&[(0, s)]);
        b.br(op, i, p[0], 2, 5);
        b.to(2);
        b.br(ICmpOp::ULt, i, p[0], 3, 5);
        b.to(3);
        let i1 = b.imm(IntBinOp::Add, i, 1);
        b.br(ICmpOp::ULt, i1, p[0], 4, 5);
        b.to(4);
        let next = b.imm(IntBinOp::Add, i, step);
        b.arg(i, 4, next);
        b.jump(1);
        b.to(5);
        b.ret(&[i]);
        folds(b, &[2, 3])
    }

    #[test]
    fn a_counter_below_the_length_needs_no_check_but_the_next_index_does() {
        assert_eq!(counted(Some(0), ICmpOp::ULt, 1), [true, false]);
        assert_eq!(counted(None, ICmpOp::ULt, 3), [true, false]);
        // `i != n` from 0 is as good; from anywhere else it may be past the end already.
        assert_eq!(counted(Some(0), ICmpOp::Ne, 1), [true, false]);
        assert_eq!(counted(None, ICmpOp::Ne, 1), [false, false]);
        // By two it cannot jump over `n` either, since `i + 1 < n` was checked on the way; by three it can.
        assert_eq!(counted(Some(0), ICmpOp::Ne, 2), [true, false]);
        assert_eq!(counted(Some(0), ICmpOp::Ne, 3), [false, false]);
        assert_eq!(counted(Some(0), ICmpOp::ULe, 1), [false, false]);
        // A signed comparison says nothing about a length that may be negative as a signed number.
        assert_eq!(counted(None, ICmpOp::SLt, 1), [false, false]);
    }

    /// `loop { if p != null { sum += *p }; p += step; if p == null || i == n { break } }`, behind a test for null or not:
    /// the tests of 1 and 3.
    fn pointer(tested: bool, step: u64) -> Vec<bool> {
        let (mut b, p) = Build::new(2, 6);
        let zero = b.konst(0);
        match tested {
            true => b.br_imm(ICmpOp::Eq, p[0], 0, 5, 1),
            false => b.jump(1),
        }
        b.to(1);
        let (at, i, sum) = (b.phi(&[(0, p[0])]), b.phi(&[(0, zero)]), b.phi(&[(0, zero)]));
        b.br_imm(ICmpOp::Eq, at, 0, 3, 2);
        b.to(2);
        let x = b.def(Ty::I64, |dst| Inst::Load { dst, ty: Ty::I64, ptr: at, off: 0 });
        let more = b.bin(IntBinOp::Add, sum, x);
        b.jump(3);
        b.to(3);
        let sum1 = b.phi(&[(1, sum), (2, more)]);
        let next = b.imm(IntBinOp::Add, at, step);
        b.br_imm(ICmpOp::Eq, next, 0, 5, 4);
        b.to(4);
        let i1 = b.imm(IntBinOp::Add, i, 1);
        for (phi, v) in [(at, next), (i, i1), (sum, sum1)] {
            b.arg(phi, 4, v);
        }
        b.br(ICmpOp::Ne, i1, p[1], 1, 5);
        b.to(5);
        b.ret(&[]);
        // That it is always read is known once it is known not to be null.
        ranges(&mut b.f);
        folds(b, &[1, 3])
    }

    #[test]
    fn only_a_weak_import_may_have_no_address() {
        let cases = [(GlobalKind::ExtDataGot(3), false), (GlobalKind::Data(8), true), (GlobalKind::Func(0), true)];
        for (kind, decided) in cases {
            let (mut b, _) = Build::new(1, 3);
            let g = b.def(Ty::Ptr, |dst| Inst::GlobalAddr { dst, kind });
            let g = b.def(Ty::I64, |dst| Inst::Bitcast { dst, dst_ty: Ty::I64, src: g });
            b.br_imm(ICmpOp::Eq, g, 0, 1, 2);
            for to in 1..3 {
                b.to(to);
                b.ret(&[g]);
            }
            assert_eq!(folds(b, &[0]), [decided], "{kind:?}");
        }
    }

    #[test]
    fn a_pointer_that_was_not_null_and_is_read_stays_so() {
        assert_eq!(pointer(true, 8), [true, true]);
        // Further than what was read, it may wrap around to null.
        assert_eq!(pointer(true, 16), [true, false]);
        assert_eq!(pointer(false, 8), [false, false]);
    }

    /// `i = 0; while i < n { if c == 0 { i += a } else { i += b } }; check(i <= n)`: the branch of 5.
    fn steps(a: u64, b_: u64) -> bool {
        let (mut b, p) = Build::new(2, 7);
        let zero = b.konst(0);
        b.jump(1);
        b.to(1);
        let i = b.phi(&[(0, zero)]);
        b.br(ICmpOp::ULt, i, p[0], 2, 5);
        b.to(2);
        let c = b.bin(IntBinOp::Xor, i, p[1]);
        b.br_imm(ICmpOp::Eq, c, 0, 3, 4);
        for (at, k) in [(3, a), (4, b_)] {
            b.to(at);
            let next = b.imm(IntBinOp::Add, i, k);
            b.arg(i, at, next);
            b.jump(1);
        }
        b.to(5);
        b.br(ICmpOp::ULe, i, p[0], 6, 6);
        b.to(6);
        b.ret(&[i]);
        folds(b, &[5])[0]
    }

    #[test]
    fn a_position_that_steps_by_one_or_not_at_all_stays_within_the_length() {
        assert!(steps(1, 0) && steps(1, 1));
        assert!(!steps(1, 2));
    }

    /// `x = p0 % p1` (after `p1 != 0` if `checked`), then the branch `p1 == 0` and the check `x < p1`.
    fn remainder(checked: bool) -> Vec<bool> {
        let (mut b, p) = Build::new(2, 5);
        if checked {
            b.br_imm(ICmpOp::Ne, p[1], 0, 1, 4);
        } else {
            b.jump(1);
        }
        b.to(1);
        let x = b.bin(IntBinOp::URem, p[0], p[1]);
        b.br_imm(ICmpOp::Eq, p[1], 0, 4, 2);
        b.to(2);
        b.br(ICmpOp::ULt, x, p[1], 3, 4);
        b.to(3);
        b.ret(&[x]);
        b.to(4);
        b.ret(&[p[1]]);
        folds(b, &[1, 2])
    }

    #[test]
    fn a_remainder_does_not_say_that_its_divisor_is_not_zero() {
        assert_eq!(remainder(true), [true, true]);
        assert_eq!(remainder(false), [false, false]);
    }

    /// Two accesses through `p0` around a call that may unwind, then a null check in its pad and in the next block.
    fn unwinding(load_first: bool) -> Vec<bool> {
        let (mut b, p) = Build::new(1, 5);
        let load = |b: &mut Build| b.def(Ty::I64, |dst| Inst::Load { dst, ty: Ty::I64, ptr: p[0], off: 0 });
        if load_first {
            load(&mut b);
        }
        b.f.blocks[0].insts.push(Inst::Call(Box::new(crate::ir::CallInfo {
            target: crate::ir::CallTarget::Direct(1),
            args: Vec::new(),
            rets: Vec::new(),
            lpad: Some(BlockId(1)),
            lpad_catch: true,
        })));
        b.jump(4);
        b.to(4);
        load(&mut b);
        b.jump(2);
        for at in [1, 2] {
            b.to(at);
            b.br_imm(ICmpOp::Eq, p[0], 0, 3, 3);
        }
        b.to(3);
        b.ret(&[p[0]]);
        folds(b, &[1, 2])
    }

    #[test]
    fn a_landing_pad_knows_only_what_ran_before_the_call() {
        assert_eq!(unwinding(true), [true, true]);
        assert_eq!(unwinding(false), [false, true]);
    }

    #[test]
    fn switches_lose_arms_that_cannot_be() {
        let (mut b, p) = Build::new(1, 5);
        let x = b.imm(IntBinOp::And, p[0], 1);
        let cases = vec![(0, BlockId(1)), (1, BlockId(2)), (2, BlockId(3))];
        b.f.blocks[0].term = Terminator::Switch { val: x, ty: Ty::I64, default: BlockId(4), cases };
        for at in 1..5 {
            b.to(at);
            b.ret(&[x]);
        }
        let mut f = b.f;
        ranges(&mut f);
        let left = Terminator::Switch { val: x, ty: Ty::I64, default: BlockId(2), cases: vec![(0, BlockId(1))] };
        assert_eq!(f.blocks[0].term, left);
    }

    /// `x = p & 1; loop { match x { 0 => return, 1 => B, _ => A } }`, where A goes on to B or round again with 2, and B
    /// goes on to A: the cycle of A and B has two entries, and on the first round only B is entered.
    #[test]
    fn a_cycle_with_two_entries_is_entered_from_its_later_block_too() {
        let (mut b, p) = Build::new(2, 6);
        let [entry, header, first, second, exit] = [0, 1, 2, 3, 4].map(BlockId);
        let bit = b.imm(IntBinOp::And, p[0], 1);
        b.jump(1);
        let (x, two) = (b.f.new_val(Ty::I64), b.f.new_val(Ty::I64));
        b.f.blocks[1].phis.push(Phi { dst: x, ty: Ty::I64, args: vec![(entry, bit), (first, two)] });
        let cases = vec![(0, exit), (1, second)];
        b.f.blocks[1].term = Terminator::Switch { val: x, ty: Ty::I64, default: first, cases };
        b.to(2);
        b.f.blocks[2].insts.push(Inst::Const { dst: two, ty: Ty::I64, val: 2 });
        b.br_imm(ICmpOp::Eq, p[1], 0, 3, 1);
        b.to(3);
        b.jump(2);
        b.to(4);
        b.ret(&[x]);
        b.to(5);
        b.ret(&[]);
        let mut f = b.f;
        f.verify().unwrap();
        let (dom, _) = DomTree::compute_with_preds(&f);
        assert!(dom.rpo_idx[first.index()] < dom.rpo_idx[second.index()], "the skipped block is the earlier one");
        let term = f.blocks[header.index()].term.clone();
        ranges(&mut f);
        assert_eq!(f.blocks[header.index()].term, term);
    }

    #[test]
    fn backtrack_restores_term_and_merge_edge_checks_dominance() {
        // Diamond `b0 -> {b1, b2} -> b3`:
        // - `b1`: checks `a >= 1`, defines `x = a - 1` (non-wrapping in b1 -> `term[x] = a - 1`), branches `x < 5 -> b3`
        // - `b2`: checks `a == 0` -> jumps to `b3`
        // - `b3`: checks `a == 0` (MUST NOT be folded to false via stale `term[x]` from `b1`!).
        let (mut b, p) = Build::new(2, 7);
        let a = p[0];
        let c = p[1];
        let zero = b.konst(0);
        let one = b.konst(1);
        b.br_imm(ICmpOp::Eq, c, 0, 1, 2);
        b.to(1);
        b.br_imm(ICmpOp::UGe, a, 1, 4, 6);
        b.to(4);
        let x = b.imm(IntBinOp::Sub, a, 1);
        b.br_imm(ICmpOp::ULt, x, 5, 3, 6);
        b.to(2);
        b.br_imm(ICmpOp::Eq, a, 0, 3, 6);
        b.to(3);
        b.br_imm(ICmpOp::Eq, a, 0, 5, 6);
        b.to(5);
        b.ret(&[one]);
        b.to(6);
        b.ret(&[zero]);
        let before = b.f.clone();
        before.verify().unwrap();
        let mut f = before.clone();
        ranges(&mut f);
        f.verify().unwrap();
        // For `(a = 0, c = 1)`, execution goes `b0 -> b2 -> b3 -> b5` and MUST return 1!
        let r_before = crate::interp::run_with(&before, &[0, 1], 64, |_, _| {});
        let r_after = crate::interp::run_with(&f, &[0, 1], 64, |_, _| {});
        assert_eq!(r_before.end, crate::interp::End::Ret(vec![1]));
        assert_eq!(r_after.end, crate::interp::End::Ret(vec![1]), "{}", crate::dump::text(&f));
    }

    #[test]
    fn random_functions_do_the_same() {
        let (mut branches, mut insts) = (0, 0);
        for seed in 0..20_000 {
            let mut f = testgen::function(seed);
            if seed % 2 == 0 {
                crate::sccp::run(&mut f);
                crate::gvn::run(&mut f, 1);
            }
            let before = f.clone();
            let s = ranges(&mut f);
            (branches, insts) = (branches + s.branches, insts + s.insts);
            if let Err(e) = testgen::same(&before, &f, seed) {
                panic!("{e}\n{}\n{}", crate::dump::text(&before), crate::dump::text(&f));
            }
        }
        assert!(branches > 1000 && insts > 1000, "{branches} branches, {insts} instructions");
    }
}
