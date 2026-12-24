//! Tests that together ask in which class a value is: `matches!(b, b'a'..=b'z' | b'A'..=b'Z' | b'_')`, `is_ascii_*`, a
//! `match` on a character with ranges, a chain of `if x == A || x == B`.
//!
//! Such a chain of branches, or a tree of `&`, `|`, `!` over comparisons, is read as sets of values, one per place it
//! leads to. Then each set is asked for in the cheapest way: one comparison, a range (one subtraction), two ranges that
//! differ in one bit (upper and lower case), or a lookup in a mask of 64 or 128 bits. A set need only be told apart from
//! the values that are still possible after the tests before it.
//!
//! This runs after the passes that read comparisons (`ranges`, the vectorizer), which a mask lookup would tell nothing.

use crate::ir::{BlockId, DomTree, ICmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty, Val};
use crate::scev::Defs;

/// Tests in one chain or tree, places it leads to, and intervals in one set.
const MAX_TESTS: usize = 24;
const MAX_PLACES: usize = 4;
const MAX_PARTS: usize = 24;

// ── Sets ─────────────────────────────────────────────────────────────────────────────────────────────────

/// A set of numbers up to `max`, as intervals with both ends, in order and with gaps between them.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Set {
    parts: Vec<(u64, u64)>,
    max: u64,
}

impl Set {
    fn none(max: u64) -> Set {
        Set { parts: Vec::new(), max }
    }

    fn all(max: u64) -> Set {
        Set { parts: vec![(0, max)], max }
    }

    /// `lo, lo + 1, .. hi` modulo `max + 1`.
    fn span(lo: u64, hi: u64, max: u64) -> Set {
        let parts = if lo <= hi { vec![(lo, hi)] } else { vec![(0, hi), (lo, max)] };
        Set { parts, max }.tidy()
    }

    /// Where `x op k` holds.
    fn of(op: ICmpOp, k: u64, ty: Ty) -> Set {
        let max = ty.mask_u64();
        let k = k & max;
        let smin = (max >> 1) + 1;
        let up_to = |lo: u64, hi: u64| Set::span(lo, hi, max);
        match op {
            ICmpOp::Eq => up_to(k, k),
            ICmpOp::ULe => up_to(0, k),
            ICmpOp::ULt if k == 0 => Set::none(max),
            ICmpOp::ULt => up_to(0, k - 1),
            ICmpOp::SLe if k == smin - 1 => Set::all(max),
            ICmpOp::SLe => up_to(smin, k),
            ICmpOp::SLt if k == smin => Set::none(max),
            ICmpOp::SLt => up_to(smin, k.wrapping_sub(1) & max),
            ICmpOp::Ne | ICmpOp::UGt | ICmpOp::UGe | ICmpOp::SGt | ICmpOp::SGe => Set::of(op.invert(), k, ty).not(),
        }
    }

    fn tidy(mut self) -> Set {
        self.parts.sort_unstable();
        let mut out: Vec<(u64, u64)> = Vec::with_capacity(self.parts.len());
        for (lo, hi) in self.parts {
            match out.last_mut() {
                Some(last) if lo <= last.1 || lo - 1 == last.1 => last.1 = last.1.max(hi),
                _ => out.push((lo, hi)),
            }
        }
        Set { parts: out, max: self.max }
    }

    fn is_none(&self) -> bool {
        self.parts.is_empty()
    }

    fn not(&self) -> Set {
        let mut parts = Vec::with_capacity(self.parts.len() + 1);
        let mut from = Some(0);
        for &(lo, hi) in &self.parts {
            if let Some(f) = from
                && lo > f
            {
                parts.push((f, lo - 1));
            }
            from = (hi < self.max).then(|| hi + 1);
        }
        parts.extend(from.map(|f| (f, self.max)));
        Set { parts, max: self.max }
    }

    fn or(&self, o: &Set) -> Set {
        Set { parts: [&self.parts[..], &o.parts[..]].concat(), max: self.max }.tidy()
    }

    fn and(&self, o: &Set) -> Set {
        self.not().or(&o.not()).not()
    }

    /// The `x` with `x + k` in the set.
    fn minus(&self, k: u64) -> Set {
        let mut out = Set::none(self.max);
        for &(lo, hi) in &self.parts {
            out.parts.extend(Set::span(lo.wrapping_sub(k) & self.max, hi.wrapping_sub(k) & self.max, self.max).parts);
        }
        out.tidy()
    }

    /// Whether it is two ranges that differ in one bit.
    fn folds(&self) -> bool {
        self.parts.len() == 2 && matches!(ask(self, &Set::all(self.max)), Some(How::Fold(..)))
    }

    /// The set as it may look if values outside `possible` do not matter: with as few intervals as that allows.
    fn loosened(&self, possible: &Set) -> Set {
        let others = possible.and(&self.not());
        let mut parts: Vec<(u64, u64)> = Vec::with_capacity(self.parts.len());
        for &(lo, hi) in &self.parts {
            match parts.last_mut() {
                Some(last) if !others.parts.iter().any(|&(a, b)| a < lo && b > last.1) => last.1 = hi,
                _ => parts.push((lo, hi)),
            }
        }
        if let Some(first) = parts.first_mut()
            && others.parts.first().is_none_or(|o| o.0 > first.0)
        {
            first.0 = 0;
        }
        if let Some(last) = parts.last_mut()
            && others.parts.last().is_none_or(|o| o.1 < last.1)
        {
            last.1 = self.max;
        }
        Set { parts, max: self.max }
    }
}

// ── Reading ──────────────────────────────────────────────────────────────────────────────────────────────

/// A set of values of `x`.
#[derive(Clone, Debug)]
struct Class {
    x: Val,
    ty: Ty,
    set: Set,
}

/// `x op k`, as a set of what `x` is computed from.
fn leaf(f: &SsaFn, defs: &Defs, ty: Ty, op: ICmpOp, x: Val, k: u64) -> Option<Class> {
    if !ty.is_scalar_gpr() || !f.val_ty(x).is_scalar_gpr() || f.val_ty(x).bits() != ty.bits() {
        return None;
    }
    seen_through(f, defs, Class { x, ty, set: Set::of(op, k, ty) })
}

/// The same class, said about what its value is computed from.
fn seen_through(f: &SsaFn, defs: &Defs, mut c: Class) -> Option<Class> {
    if !c.ty.is_scalar_gpr() || f.val_ty(c.x).bits() != c.ty.bits() {
        return None;
    }
    for _ in 0..4 {
        match defs.inst(f, c.x) {
            Some(&Inst::IntBinImm { ty, op: IntBinOp::Add, lhs, imm, .. }) if ty == c.ty => {
                c = Class { x: lhs, ty, set: c.set.minus(imm & ty.mask_u64()) };
            }
            Some(&Inst::IntBinImm { ty, op: IntBinOp::Sub, lhs, imm, .. }) if ty == c.ty => {
                c = Class { x: lhs, ty, set: c.set.minus(imm.wrapping_neg() & ty.mask_u64()) };
            }
            Some(&Inst::ZExt { dst_ty, src_ty, src, .. })
                if dst_ty == c.ty && src_ty.is_scalar_gpr() && src_ty.bits() >= 8 && f.val_ty(src) == src_ty =>
            {
                let max = src_ty.mask_u64();
                let mut set = c.set.and(&Set::span(0, max, c.set.max));
                set.max = max;
                c = Class { x: src, ty: src_ty, set };
            }
            _ => break,
        }
    }
    Some(c)
}

/// What is known of a flag: a class, or that it is constant.
enum Flag {
    In(Class),
    Always(bool),
}

/// The class of values for which the flag `v` is 1. Counts the comparisons and all instructions behind it.
fn flag(f: &SsaFn, defs: &Defs, v: Val, depth: usize, tests: &mut usize, insts: &mut usize) -> Option<Flag> {
    *insts += 1;
    match *defs.inst(f, v)? {
        Inst::ICmpImm { ty, op, lhs, imm, .. } => {
            // A flag compared with 0 or 1.
            if ty == Ty::I8 && imm <= 1 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) && depth > 0 {
                let (mut t, mut i) = (*tests, *insts);
                if matches!(
                    defs.inst(f, lhs),
                    Some(
                        Inst::ICmpImm { .. }
                            | Inst::IntBin { op: IntBinOp::And | IntBinOp::Or, .. }
                            | Inst::Select { .. }
                    )
                ) && let Some(inner) = flag(f, defs, lhs, depth - 1, &mut t, &mut i)
                {
                    (*tests, *insts) = (t, i);
                    return Some(if (op == ICmpOp::Eq) == (imm == 1) { inner } else { inner.not() });
                }
            }
            *tests += 1;
            if matches!(defs.inst(f, lhs), Some(Inst::IntBinImm { .. })) {
                *insts += 1;
            }
            leaf(f, defs, ty, op, lhs, imm).map(Flag::In)
        }
        Inst::Const { val, ty, .. } if ty == Ty::I8 && val & 0xff <= 1 => Some(Flag::Always(val & 1 == 1)),
        Inst::IntBinImm { ty: Ty::I8, op: IntBinOp::Xor, lhs, imm: 1, .. } if depth > 0 => {
            Some(flag(f, defs, lhs, depth - 1, tests, insts)?.not())
        }
        Inst::IntBin { ty: Ty::I8, op: op @ (IntBinOp::And | IntBinOp::Or), lhs, rhs, .. } if depth > 0 => {
            let a = flag(f, defs, lhs, depth - 1, tests, insts)?;
            let b = flag(f, defs, rhs, depth - 1, tests, insts)?;
            if op == IntBinOp::And { a.and(b) } else { a.not().and(b.not()).map(Flag::not) }
        }
        Inst::Select { ty: Ty::I8, cond, tval, fval, .. } if depth > 0 => {
            let c = flag(f, defs, cond, depth - 1, tests, insts)?;
            let t = flag(f, defs, tval, depth - 1, tests, insts)?;
            let e = flag(f, defs, fval, depth - 1, tests, insts)?;
            // `(c & t) | (!c & e)`
            let not_c = c.clone().not();
            c.and(t)?.not().and(not_c.and(e)?.not()).map(Flag::not)
        }
        _ => None,
    }
}

impl Clone for Flag {
    fn clone(&self) -> Flag {
        match self {
            Flag::In(c) => Flag::In(c.clone()),
            Flag::Always(b) => Flag::Always(*b),
        }
    }
}

impl Flag {
    fn not(self) -> Flag {
        match self {
            Flag::In(c) => Flag::In(Class { set: c.set.not(), ..c }),
            Flag::Always(b) => Flag::Always(!b),
        }
    }

    /// `None` if the two are about different values.
    fn and(self, o: Flag) -> Option<Flag> {
        Some(match (self, o) {
            (Flag::Always(false), _) | (_, Flag::Always(false)) => Flag::Always(false),
            (Flag::Always(true), x) | (x, Flag::Always(true)) => x,
            (Flag::In(a), Flag::In(b)) => {
                if (a.x, a.ty) != (b.x, b.ty) {
                    return None;
                }
                Flag::In(Class { set: a.set.and(&b.set), ..a })
            }
        })
    }
}

// ── Asking ───────────────────────────────────────────────────────────────────────────────────────────────

/// How to ask whether a value is in a set; `not` turns the answer round.
#[derive(Clone, Debug)]
struct Plan {
    how: How,
    not: bool,
    /// Instructions, the branch or the flag at the end not counted.
    cost: usize,
}

#[derive(Clone, Debug)]
enum How {
    /// `lo <= x <= hi`.
    Range(u64, u64),
    /// `lo <= x & !bit <= hi`.
    Fold(u64, u64, u64),
    /// Bit `x - lo` of a mask of 64 or 128 bits. `checked`: `x - lo` may be larger.
    Mask { lo: u64, bits: [u64; 2], checked: bool },
}

/// The cheapest way to tell `set` from the rest of `possible`, if there is a better one than comparison by comparison.
fn plan(set: &Set, possible: &Set) -> Option<Plan> {
    let rest = possible.and(&set.not());
    let one = |s: &Set, not: bool| {
        // Loosened it has fewer intervals, but two that differ in one bit may no longer do so.
        let hows = [ask(&s.loosened(possible), possible), ask(s, possible)];
        let how = hows.into_iter().flatten().min_by_key(|h| h.cost(s.max))?;
        let cost = how.cost(s.max);
        Some(Plan { how, not, cost })
    };
    let (a, b) = (one(set, false), one(&rest, true));
    match (a, b) {
        (Some(a), Some(b)) => Some(if b.cost < a.cost { b } else { a }),
        (a, b) => a.or(b),
    }
}

fn ask(s: &Set, possible: &Set) -> Option<How> {
    let (&(lo, first_hi), &(last_lo, hi)) = (s.parts.first()?, s.parts.last()?);
    if s.parts.len() == 1 {
        return Some(How::Range(lo, hi));
    }
    if s.parts.len() == 2 {
        let bit = last_lo - lo;
        // Both ranges lie in one block of `bit` numbers each, the lower one where the bit is 0.
        if bit.is_power_of_two() && hi - first_hi == bit && lo & bit == 0 && lo / bit == first_hi / bit {
            return Some(How::Fold(bit, lo, first_hi));
        }
    }
    let base = if hi < 64 || (hi < 128 && hi - lo >= 64) { 0 } else { lo };
    if hi - base >= 128 {
        return None;
    }
    let mut bits = [0u64; 2];
    for &(a, b) in &s.parts {
        for v in a - base..=b - base {
            bits[(v / 64) as usize] |= 1 << (v % 64);
        }
    }
    let size = if hi - base < 64 { 64 } else { 128 };
    let checked = possible.parts.iter().any(|&(a, b)| a < base || b - base >= size);
    Some(How::Mask { lo: base, bits, checked })
}

impl How {
    fn cost(&self, max: u64) -> usize {
        match *self {
            How::Range(lo, hi) => 1 + usize::from(lo != 0 && hi != max && lo != hi),
            How::Fold(_, lo, hi) => 2 + usize::from(lo != hi),
            How::Mask { lo, bits, checked } => {
                2 + usize::from(lo != 0) + 2 * usize::from(checked) + 2 * usize::from(bits[1] != 0)
            }
        }
    }
}

/// What one instruction that always runs counts in [`expected`].
const RUNS: usize = 64;

/// What a branch counts, in instructions: itself, and how often it is guessed wrong.
const BRANCH: usize = 3;

/// The instructions that run in a chain of tests which take `costs`, if at each of them a quarter of all values leave.
fn expected(costs: impl IntoIterator<Item = usize>) -> usize {
    let mut runs = RUNS;
    let mut sum = 0;
    for c in costs {
        sum += (c + BRANCH) * runs;
        runs = (runs * 3 / 4).max(1);
    }
    sum
}

/// `s` as several sets that are easy to ask for: ranges that differ in one bit, what is left of single ones, or all of
/// that together if it is many.
fn in_pieces(s: &Set) -> Vec<Set> {
    let set = |parts: Vec<(u64, u64)>| Set { parts, max: s.max };
    let mut left = s.parts.clone();
    let mut out = Vec::new();
    while !left.is_empty() {
        let (n, first) = (left.len(), left[0]);
        let pair = |&i: &usize| set(vec![first, left[i]]).folds();
        let with = (1..n).find(pair);
        if with.is_none() && n >= 3 && !(1..n).any(|i| (i + 1..n).any(|j| set(vec![left[i], left[j]]).folds())) {
            out.push(set(std::mem::take(&mut left)));
            break;
        }
        let mut parts = vec![first];
        parts.extend(with.map(|i| left.remove(i)));
        left.remove(0);
        out.push(set(parts));
    }
    out
}

/// Writes instructions into a list; constants that need more than one instruction go to `wide`.
struct Emit<'a> {
    f: &'a mut SsaFn,
    out: Vec<Inst>,
    wide: &'a mut Vec<(u64, Val)>,
}

impl Emit<'_> {
    fn def(&mut self, ty: Ty, make: impl FnOnce(Val) -> Inst) -> Val {
        let v = self.f.new_val(ty);
        self.out.push(make(v));
        v
    }

    fn mask(&mut self, bits: u64) -> Val {
        if bits == 0 {
            return self.def(Ty::I64, |dst| Inst::Const { dst, ty: Ty::I64, val: 0 });
        }
        if let Some(&(_, v)) = self.wide.iter().find(|w| w.0 == bits) {
            return v;
        }
        let v = self.f.new_val(Ty::I64);
        self.wide.push((bits, v));
        v
    }

    /// `x` in at least 32 bits: narrower arithmetic has to clear the upper bits after every step.
    fn wide(&mut self, x: Val, ty: Ty, to: Ty) -> (Val, Ty) {
        if ty.bits() >= to.bits() {
            return (x, ty);
        }
        (self.def(to, |dst| Inst::ZExt { dst, dst_ty: to, src_ty: ty, src: x }), to)
    }

    /// The comparison `x` in `lo..=hi` ends in.
    fn range(&mut self, x: Val, ty: Ty, lo: u64, hi: u64) -> (Ty, ICmpOp, Val, u64) {
        if lo == hi {
            return (ty, ICmpOp::Eq, x, lo);
        } else if lo == 0 {
            return (ty, ICmpOp::ULe, x, hi);
        } else if hi == ty.mask_u64() {
            return (ty, ICmpOp::UGe, x, lo);
        }
        let (x, ty) = self.wide(x, ty, Ty::I32);
        // (Not an address: `Inst::address_step`.)
        let ty = if ty == Ty::Ptr { Ty::I64 } else { ty };
        let x = self.def(ty, |dst| Inst::IntBinImm { dst, ty, op: IntBinOp::Sub, lhs: x, imm: lo });
        (ty, ICmpOp::ULe, x, hi - lo)
    }

    /// A comparison that holds if `x` is in the set of `p`.
    fn test(&mut self, x: Val, ty: Ty, p: &Plan) -> (Ty, ICmpOp, Val, u64) {
        let (ty, op, lhs, imm) = match p.how {
            How::Range(lo, hi) => self.range(x, ty, lo, hi),
            How::Fold(bit, lo, hi) => {
                let imm = !bit & ty.mask_u64();
                let x = self.def(ty, |dst| Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs: x, imm });
                self.range(x, ty, lo, hi)
            }
            How::Mask { lo, bits, checked } => {
                let ty64 = Ty::I64;
                let (mut x, _) = self.wide(x, ty, ty64);
                if lo != 0 {
                    x = self.def(ty64, |dst| Inst::IntBinImm { dst, ty: ty64, op: IntBinOp::Sub, lhs: x, imm: lo });
                }
                let mut word = self.mask(bits[0]);
                let mut pick = |e: &mut Self, below: u64, high: Val| {
                    let imm = below - 1;
                    let low = e.def(Ty::I8, |dst| Inst::ICmpImm { dst, ty: ty64, op: ICmpOp::ULe, lhs: x, imm });
                    let tval = word;
                    word = e.def(ty64, |dst| Inst::Select { dst, ty: ty64, cond: low, tval, fval: high });
                };
                if bits[1] != 0 {
                    let mut high = self.mask(bits[1]);
                    if checked {
                        let zero = self.mask(0);
                        let imm = 127;
                        let cond =
                            self.def(Ty::I8, |dst| Inst::ICmpImm { dst, ty: ty64, op: ICmpOp::ULe, lhs: x, imm });
                        let tval = high;
                        high = self.def(ty64, |dst| Inst::Select { dst, ty: ty64, cond, tval, fval: zero });
                    }
                    pick(self, 64, high);
                } else if checked {
                    let zero = self.mask(0);
                    pick(self, 64, zero);
                }
                if checked || bits[1] != 0 {
                    x = self.def(ty64, |dst| Inst::IntBinImm { dst, ty: ty64, op: IntBinOp::And, lhs: x, imm: 63 });
                }
                let bit = self.def(ty64, |dst| Inst::IntBin { dst, ty: ty64, op: IntBinOp::LShr, lhs: word, rhs: x });
                let bit = self.def(ty64, |dst| Inst::IntBinImm { dst, ty: ty64, op: IntBinOp::And, lhs: bit, imm: 1 });
                (ty64, ICmpOp::Ne, bit, 0)
            }
        };
        (ty, if p.not { op.invert() } else { op }, lhs, imm)
    }
}

// ── The pass ─────────────────────────────────────────────────────────────────────────────────────────────

/// The pass on a function that no other pass will read comparisons of. Returns whether it changed.
pub fn finish(f: &mut SsaFn) -> bool {
    // Two tests in a row, or one on a narrow value.
    let tests = |b: &crate::ir::Block| match b.term {
        Terminator::BrICmpImm { ty, .. } if ty.bits() < 32 => 2,
        Terminator::BrICmpImm { .. } | Terminator::BrIf { .. } => 1,
        Terminator::Switch { .. } => 2,
        _ => 0,
    };
    let flags = |i: &Inst| matches!(i, Inst::IntBin { ty: Ty::I8, op: IntBinOp::And | IntBinOp::Or, .. });
    if f.blocks.iter().map(tests).sum::<usize>() < 2 && !f.blocks.iter().any(|b| b.insts.iter().any(flags)) {
        return false;
    }
    let (dom, preds) = DomTree::compute_with_preds(f);
    crate::check::pass(f, "classes", |f| {
        let (changed, blocks) = run(f, &dom, &preds);
        if blocks {
            crate::sccp::compact_unreachable_blocks(f);
        }
        if changed {
            // What the old tests computed.
            crate::gvn::dce(f);
        }
        changed
    })
}

/// Returns whether the function changed, and whether blocks are left without predecessors.
fn run(f: &mut SsaFn, dom: &DomTree, preds: &[Vec<BlockId>]) -> (bool, bool) {
    let blocks = chains(f, dom, preds);
    let values = flags(f, dom);
    let ends = narrow_ends(f);
    (blocks || values || ends, blocks)
}

/// Rewrites flags computed by several comparisons of one value.
fn flags(f: &mut SsaFn, dom: &DomTree) -> bool {
    let defs = Defs::new(f);
    // Flags other flags are made of: only the last one of a tree is rewritten.
    let mut inner = vec![false; f.val_ty.len()];
    for i in f.blocks.iter().flat_map(|b| &b.insts) {
        match *i {
            Inst::IntBin { ty: Ty::I8, op: IntBinOp::And | IntBinOp::Or, lhs, rhs, .. } => {
                (inner[lhs.index()], inner[rhs.index()]) = (true, true);
            }
            Inst::IntBinImm { ty: Ty::I8, op: IntBinOp::Xor, lhs, imm: 1, .. } => inner[lhs.index()] = true,
            Inst::Select { ty: Ty::I8, cond, tval, fval, .. } => {
                for v in [cond, tval, fval] {
                    inner[v.index()] = true;
                }
            }
            _ => {}
        }
    }
    // (Written when all are read: `defs` knows instructions by their places.)
    let mut all: Vec<(usize, Vec<(usize, Vec<Inst>)>, Vec<(u64, Val)>)> = Vec::new();
    // (The blocks `chains` added hold tests in their final form.)
    for b in 0..f.blocks.len().min(dom.idom.len()) {
        let mut edits: Vec<(usize, Vec<Inst>)> = Vec::new();
        let mut wide = Vec::new();
        for i in 0..f.blocks[b].insts.len() {
            let dst = match f.blocks[b].insts[i] {
                Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::And | IntBinOp::Or, .. }
                | Inst::Select { dst, ty: Ty::I8, .. }
                | Inst::ICmpImm { dst, .. } => dst,
                _ => continue,
            };
            // A flag of the same tree in another block still needs this one.
            if inner[dst.index()] {
                continue;
            }
            let (mut tests, mut insts) = (0, 0);
            let Some(Flag::In(c)) = flag(f, &defs, dst, 8, &mut tests, &mut insts) else { continue };
            let Some(p) = plan(&c.set, &Set::all(c.set.max)) else { continue };
            // (On 8 and 16 bits the upper bits are cleared after each addition.)
            let looked_through = !matches!(f.blocks[b].insts[i], Inst::ICmpImm { lhs, .. } if lhs == c.x);
            let narrow = c.ty.bits() < 32 && looked_through;
            if tests > MAX_TESTS || c.set.is_none() || c.set.not().is_none() {
                continue;
            }
            if (tests == 1 && !narrow) || p.cost >= insts + tests {
                continue;
            }
            let mut e = Emit { f, out: Vec::new(), wide: &mut wide };
            let (ty, op, lhs, imm) = e.test(c.x, c.ty, &p);
            e.out.push(Inst::ICmpImm { dst, ty, op, lhs, imm });
            edits.push((i, e.out));
        }
        if !edits.is_empty() {
            all.push((b, edits, wide));
        }
    }
    let changed = !all.is_empty();
    for (b, edits, _) in &mut all {
        let b = *b;
        let old = std::mem::take(&mut f.blocks[b].insts);
        let mut edits = std::mem::take(edits).into_iter().peekable();
        for (i, inst) in old.into_iter().enumerate() {
            match edits.next_if(|e| e.0 == i) {
                Some(e) => f.blocks[b].insts.extend(e.1),
                None => f.blocks[b].insts.push(inst),
            }
        }
    }
    for (b, _, wide) in all {
        place(f, dom, BlockId(b as u32), wide);
    }
    changed
}

/// Defines constants above `b`, outside every loop.
fn place(f: &mut SsaFn, dom: &DomTree, b: BlockId, consts: Vec<(u64, Val)>) {
    if consts.is_empty() {
        return;
    }
    let mut at = b;
    // (Blocks of a rewritten chain are dead; its first block, above them, dominates what they did.)
    let dead = |b: &crate::ir::Block| b.insts.is_empty() && matches!(b.term, Terminator::Unreachable);
    while at != BlockId::ENTRY && (f.blocks[at.index()].loop_depth > 0 || dead(&f.blocks[at.index()])) {
        at = BlockId(dom.idom[at.index()]);
    }
    let insts = &mut f.blocks[at.index()].insts;
    // In the block itself they go first, elsewhere last; never behind a call that can unwind.
    let pos = if at == b {
        insts.iter().take_while(|i| matches!(i, Inst::Param { .. })).count()
    } else {
        insts.len() - usize::from(matches!(insts.last(), Some(Inst::Call(_))))
    };
    insts.splice(pos..pos, consts.into_iter().map(|(val, dst)| Inst::Const { dst, ty: Ty::I64, val }));
}

/// Range tests of 8 and 16 bits at the end of blocks, with one subtraction in 32 bits.
fn narrow_ends(f: &mut SsaFn) -> bool {
    let defs = Defs::new(f);
    let mut changed = false;
    for b in 0..f.blocks.len() {
        let Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } = f.blocks[b].term else { continue };
        let last_unwinds = matches!(f.blocks[b].insts.last(), Some(Inst::Call(ci)) if ci.lpad.is_some());
        if ty.bits() >= 32 || last_unwinds {
            continue;
        }
        let Some(c) = leaf(f, &defs, ty, op, lhs, imm) else { continue };
        if c.x == lhs || c.set.is_none() || c.set.not().is_none() {
            continue;
        }
        let Some(p) = plan(&c.set, &Set::all(c.set.max)) else { continue };
        if !matches!(p.how, How::Range(..)) {
            continue;
        }
        let mut em = Emit { f, out: Vec::new(), wide: &mut Vec::new() };
        let (ty, op, lhs, imm) = em.test(c.x, c.ty, &p);
        let out = em.out;
        f.blocks[b].insts.extend(out);
        f.blocks[b].term = Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb };
        changed = true;
    }
    changed
}

/// An instruction between two tests: it may run whatever the tests before it say.
fn cheap(i: &Inst) -> bool {
    matches!(
        i,
        Inst::Const { .. }
            | Inst::Copy { .. }
            | Inst::Bitcast { .. }
            | Inst::ZExt { .. }
            | Inst::SExt { .. }
            | Inst::Trunc { .. }
            | Inst::ICmp { .. }
            | Inst::ICmpImm { .. }
            | Inst::Select { .. }
            | Inst::IntBin { op: IntBinOp::And | IntBinOp::Or | IntBinOp::Xor, .. }
            | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor, .. }
    )
}

/// The test at the end of a block: the value it is about and, for every way on, the values that go there.
struct Test {
    x: Val,
    ty: Ty,
    ways: Vec<(BlockId, Set)>,
    /// About how many branches it is.
    branches: usize,
}

impl Test {
    /// The instructions before the branch.
    fn cost(&self) -> usize {
        let set = &self.ways[0].1;
        match plan(set, &Set::all(set.max)) {
            Some(p) if self.branches == 1 => p.cost,
            _ => 3,
        }
    }
}

fn test_of(f: &SsaFn, defs: &Defs, b: BlockId) -> Option<Test> {
    let (c, yes, no) = match f.blocks[b.index()].term {
        Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
            let c = if ty == Ty::I8 && imm <= 1 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) {
                match flag(f, defs, lhs, 8, &mut 0, &mut 0) {
                    Some(Flag::In(c)) => {
                        let set = if (op == ICmpOp::Eq) == (imm == 1) { c.set } else { c.set.not() };
                        Class { set, ..c }
                    }
                    _ => leaf(f, defs, ty, op, lhs, imm)?,
                }
            } else {
                leaf(f, defs, ty, op, lhs, imm)?
            };
            (c, then_bb, else_bb)
        }
        Terminator::BrIf { cond, then_bb, else_bb } => match flag(f, defs, cond, 8, &mut 0, &mut 0)? {
            Flag::In(c) => (c, then_bb, else_bb),
            Flag::Always(_) => return None,
        },
        Terminator::Switch { val, ty, default, ref cases } => return switch(f, defs, val, ty, default, cases),
        _ => return None,
    };
    let ways = vec![(yes, c.set.clone()), (no, c.set.not())];
    (yes != no).then_some(Test { x: c.x, ty: c.ty, ways, branches: 1 })
}

fn switch(f: &SsaFn, defs: &Defs, val: Val, ty: Ty, default: BlockId, cases: &[(u64, BlockId)]) -> Option<Test> {
    let cases: Vec<(u64, BlockId)> = cases.iter().map(|&(k, to)| (k & ty.mask_u64(), to)).collect();
    let mut places: Vec<BlockId> = cases.iter().map(|c| c.1).filter(|&b| b != default).collect();
    places.sort_unstable();
    places.dedup();
    if places.is_empty() || places.len() >= MAX_PLACES {
        return None;
    }
    let mut ways = Vec::with_capacity(places.len() + 1);
    let (mut others, mut of) = (Set::none(ty.mask_u64()), None);
    for to in places {
        let parts = cases.iter().filter(|c| c.1 == to).map(|c| (c.0, c.0)).collect();
        let set = Set { parts, max: ty.mask_u64() }.tidy();
        others = others.or(&set);
        // In terms of what `val` is computed from.
        let c = seen_through(f, defs, Class { x: val, ty, set })?;
        of = Some((c.x, c.ty));
        ways.push((to, c.set));
    }
    let c = seen_through(f, defs, Class { x: val, ty, set: others.not() })?;
    ways.push((default, c.set));
    // A table jump takes about as long as a few branches.
    let ((x, ty), branches) = (of?, cases.len().min(4));
    Some(Test { x, ty, ways, branches })
}

/// A place a chain leads to, with the arguments of its phis, and the values that go there.
struct Place {
    to: BlockId,
    args: Vec<Val>,
    set: Set,
}

/// Rewrites chains of branches on one value.
fn chains(f: &mut SsaFn, dom: &DomTree, preds: &[Vec<BlockId>]) -> bool {
    let defs = Defs::new(f);
    let nb = f.blocks.len();
    let mut done = vec![false; nb];
    let mut changed = false;
    // The constants for the masks, placed at the end: `defs` knows instructions by their places.
    let mut consts: Vec<(BlockId, Vec<(u64, Val)>)> = Vec::new();
    for &h in &dom.rpo {
        if done[h.index()] || matches!(f.blocks[h.index()].insts.last(), Some(Inst::Call(ci)) if ci.lpad.is_some()) {
            continue;
        }
        let Some(first) = test_of(f, &defs, h) else { continue };
        let (x, ty, all) = (first.x, first.ty, Set::all(first.ty.mask_u64()));
        // The blocks of the chain with the values that reach them, in reverse post-order: every way in is known
        // when a block's turn comes.
        let mut chain: Vec<(BlockId, Set)> = vec![(h, all.clone())];
        let mut places: Vec<Place> = Vec::new();
        let mut open: Vec<(BlockId, BlockId, Set)> = Vec::new();
        let (mut branches, mut costs) = (0, Vec::new());
        let mut next = Some(first);
        while let Some(test) = next.take() {
            branches += test.branches;
            costs.push(test.cost());
            let (b, possible) = chain.last().expect("a chain has a first block").clone();
            open.extend(test.ways.into_iter().map(|(to, set)| (b, to, possible.and(&set))));
            // The next block all of whose ways in are open edges.
            let mut cands: Vec<BlockId> = open.iter().map(|o| o.1).collect();
            cands.sort_unstable_by_key(|s| dom.rpo_idx[s.index()]);
            cands.dedup();
            for s in cands {
                let block = &f.blocks[s.index()];
                let mine = s != h
                    && !done[s.index()]
                    && chain.len() < MAX_TESTS
                    && block.phis.is_empty()
                    && block.insts.len() <= 8
                    && block.insts.iter().all(cheap)
                    && preds[s.index()].iter().all(|p| open.iter().any(|o| o.0 == *p && o.1 == s));
                if !mine {
                    continue;
                }
                let Some(n) = test_of(f, &defs, s) else { continue };
                if (n.x, n.ty) != (x, ty) {
                    continue;
                }
                let set = open.iter().filter(|o| o.1 == s).fold(all.not(), |a, o| a.or(&o.2));
                open.retain(|o| o.1 != s);
                chain.push((s, set));
                next = Some(n);
                break;
            }
        }
        if branches < 2 {
            continue;
        }
        let mut targets: Vec<BlockId> = Vec::new();
        for (b, to, set) in open {
            if !targets.contains(&to) {
                targets.push(to);
            }
            if set.is_none() {
                continue;
            }
            let arg = |p: &crate::ir::Phi| p.args.iter().find(|a| a.0 == b).map(|a| a.1);
            let args: Option<Vec<Val>> = f.blocks[to.index()].phis.iter().map(arg).collect();
            let Some(args) = args else { continue };
            match places.iter_mut().find(|p| p.to == to && p.args == args) {
                Some(p) => p.set = p.set.or(&set),
                None => places.push(Place { to, args, set }),
            }
        }
        if places.len() > MAX_PLACES || places.iter().any(|p| p.set.parts.len() > MAX_PARTS) {
            continue;
        }
        // Every place once as the one that is left over; the others stay in the order of the chain.
        let order = |last: usize| {
            let mut possible = all.clone();
            let mut plans: Vec<(usize, Plan)> = Vec::new();
            for i in (0..places.len()).filter(|&i| i != last) {
                let ways = [vec![places[i].set.clone()], in_pieces(&places[i].set)];
                let plans_of = |sets: Vec<Set>| {
                    let mut possible = possible.clone();
                    let one = |s: &Set| {
                        let p = plan(s, &possible)?;
                        possible = possible.and(&s.not());
                        Some(p)
                    };
                    sets.iter().map(one).collect::<Option<Vec<Plan>>>()
                };
                let best = ways.into_iter().filter_map(plans_of).min_by_key(|p| expected(p.iter().map(|p| p.cost)))?;
                plans.extend(best.into_iter().map(|p| (i, p)));
                possible = possible.and(&places[i].set.not());
            }
            Some(plans)
        };
        let cost = |plans: &[(usize, Plan)]| expected(plans.iter().map(|p| p.1.cost));
        let best = (0..places.len()).rev().filter_map(|l| Some((l, order(l)?))).min_by_key(|(_, p)| cost(p));
        let Some((last, plans)) = best else { continue };
        if plans.len() >= branches || cost(&plans) >= expected(costs) {
            continue;
        }

        for &(b, _) in &chain {
            done[b.index()] = true;
        }
        // What the blocks of the chain compute is computed in the first one.
        let from = f.blocks[h.index()].insts.len();
        for &(b, _) in &chain[1..] {
            let insts = std::mem::take(&mut f.blocks[b.index()].insts);
            f.blocks[h.index()].insts.extend(insts);
        }
        f.forget_nonnull(h, from);
        for &to in &targets {
            for phi in &mut f.blocks[to.index()].phis {
                phi.args.retain(|a| !chain.iter().any(|c| c.0 == a.0));
            }
        }
        for &(b, _) in &chain[1..] {
            f.blocks[b.index()].term = Terminator::Unreachable;
        }
        let (depth, cold) = (f.blocks[h.index()].loop_depth, f.blocks[h.index()].is_cold);
        let mut wide = Vec::new();
        let mut from = h;
        let enter = |f: &mut SsaFn, from: BlockId, p: &Place| {
            for (phi, &v) in f.blocks[p.to.index()].phis.iter_mut().zip(&p.args) {
                phi.args.push((from, v));
            }
        };
        for (n, (i, plan)) in plans.iter().enumerate() {
            let mut em = Emit { f, out: Vec::new(), wide: &mut wide };
            let (ty, op, lhs, imm) = em.test(x, ty, plan);
            let out = em.out;
            f.blocks[from.index()].insts.extend(out);
            let (p, other) = (&places[*i], &places[last]);
            let else_bb = if n + 1 == plans.len() && other.to != p.to {
                enter(f, from, other);
                other.to
            } else {
                // The next test; or the place itself, which cannot be entered twice from one block.
                let new = f.new_block();
                (f.blocks[new.index()].loop_depth, f.blocks[new.index()].is_cold) = (depth, cold);
                if n + 1 == plans.len() {
                    f.blocks[new.index()].term = Terminator::Jump(other.to);
                    enter(f, new, other);
                }
                new
            };
            enter(f, from, p);
            f.blocks[from.index()].term = Terminator::BrICmpImm { ty, op, lhs, imm, then_bb: p.to, else_bb };
            from = else_bb;
        }
        if plans.is_empty() {
            f.blocks[h.index()].term = Terminator::Jump(places[last].to);
            enter(f, h, &places[last]);
        }
        consts.push((h, wide));
        changed = true;
    }
    for (h, wide) in consts {
        place(f, dom, h, wide);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::run_with;
    use crate::sccp::fold_icmp;
    use crate::testgen::{Build, Rng};

    const OPS: [ICmpOp; 10] = [
        ICmpOp::Eq,
        ICmpOp::Ne,
        ICmpOp::ULt,
        ICmpOp::ULe,
        ICmpOp::UGt,
        ICmpOp::UGe,
        ICmpOp::SLt,
        ICmpOp::SLe,
        ICmpOp::SGt,
        ICmpOp::SGe,
    ];

    fn has(s: &Set, x: u64) -> bool {
        s.parts.iter().any(|&(lo, hi)| (lo..=hi).contains(&x))
    }

    #[test]
    fn sets_hold_what_they_say() {
        let mut r = Rng(3);
        for _ in 0..2000 {
            let (op, k, op2, k2, add) = (r.pick(&OPS), r.number(), r.pick(&OPS), r.number(), r.number());
            let holds = |op, x: u64, k| fold_icmp(Ty::I8, op, x, k & 0xff) == Some(1);
            let (a, b) = (Set::of(op, k, Ty::I8), Set::of(op2, k2, Ty::I8));
            let (both, either, moved) = (a.and(&b), a.or(&b), a.minus(add & 0xff));
            let loose = both.loosened(&either);
            for x in 0..256 {
                let (p, q) = (holds(op, x, k), holds(op2, x, k2));
                assert_eq!(
                    (has(&a, x), has(&both, x), has(&either, x)),
                    (p, p && q, p || q),
                    "{op:?} {k} {op2:?} {k2}"
                );
                assert_eq!(has(&moved, x), holds(op, (x + add) & 0xff, k));
                assert!(!(p || q) || has(&loose, x) == (p && q), "{both:?} {loose:?}");
            }
        }
    }

    /// Constants that make classes as programs have them.
    fn edge(r: &mut Rng) -> u64 {
        let k = r.pick(&[9, 10, 13, 32, b'0', b'9', b'A', b'Z', b'_', b'a', b'f', b'z', 0x7f, 0x80, 0xbf, 0xe0]) as u64;
        k.wrapping_add(r.pick(&[0, 0, 0, 1, 0xff])) & 0xff
    }

    fn compare(b: &mut Build, r: &mut Rng, x: Val, ty: Ty) -> (Ty, ICmpOp, Val, u64) {
        let (mut lhs, mut imm) = (x, edge(r));
        if r.one_in(3) {
            let k = edge(r).wrapping_neg() & ty.mask_u64();
            lhs = b.def(ty, |dst| Inst::IntBinImm { dst, ty, op: IntBinOp::Add, lhs, imm: k });
            imm = r.next() % 40;
        }
        let few = [ICmpOp::Eq, ICmpOp::Eq, ICmpOp::Ne, ICmpOp::ULt, ICmpOp::ULe, ICmpOp::UGt, ICmpOp::UGe];
        (ty, if r.one_in(5) { r.pick(&OPS) } else { r.pick(&few) }, lhs, imm)
    }

    fn tree(b: &mut Build, r: &mut Rng, x: Val, ty: Ty, depth: usize) -> Val {
        let i8 = Ty::I8;
        if depth == 0 || r.one_in(5) {
            let (ty, op, lhs, imm) = compare(b, r, x, ty);
            return b.def(i8, |dst| Inst::ICmpImm { dst, ty, op, lhs, imm });
        }
        let p = tree(b, r, x, ty, depth - 1);
        let q = tree(b, r, x, ty, depth - 1);
        match r.below(6) {
            0 => b.def(i8, |dst| Inst::IntBinImm { dst, ty: i8, op: IntBinOp::Xor, lhs: p, imm: 1 }),
            1 => {
                let cond = tree(b, r, x, ty, 0);
                b.def(i8, |dst| Inst::Select { dst, ty: i8, cond, tval: p, fval: q })
            }
            2 | 3 => b.def(i8, |dst| Inst::IntBin { dst, ty: i8, op: IntBinOp::And, lhs: p, rhs: q }),
            _ => b.def(i8, |dst| Inst::IntBin { dst, ty: i8, op: IntBinOp::Or, lhs: p, rhs: q }),
        }
    }

    /// `x` of the type `ty` from the first parameter.
    fn start(blocks: usize, ty: Ty) -> (Build, Val) {
        let (mut b, p) = Build::new(1, blocks);
        let x = if ty == Ty::I64 {
            p[0]
        } else {
            b.def(ty, |dst| Inst::Trunc { dst, dst_ty: ty, src_ty: Ty::I64, src: p[0] })
        };
        (b, x)
    }

    fn check(before: SsaFn) -> (bool, bool, usize) {
        before.verify().unwrap();
        let mut f = before.clone();
        let (dom, preds) = DomTree::compute_with_preds(&f);
        crate::loops::LoopForest::build(&f, &dom, &preds).stamp_depths(&mut f);
        let (changed, cfg) = run(&mut f, &dom, &preds);
        crate::sccp::compact_unreachable_blocks(&mut f);
        f.verify().unwrap_or_else(|e| panic!("{e}\n{}\n{}", crate::dump::text(&before), crate::dump::text(&f)));
        for x in (0..260).chain([0x8000_0041, 0xffff_ff30, u64::MAX, 1 << 40]) {
            let (a, b) = (run_with(&before, &[x], 300, |_, _| {}), run_with(&f, &[x], 300, |_, _| {}));
            assert!(a == b, "{x}: {a:?} {b:?}\n{}\n{}", crate::dump::text(&before), crate::dump::text(&f));
        }
        (changed, cfg, f.inst_count())
    }

    #[test]
    fn trees_do_the_same() {
        let mut changed = 0;
        for seed in 0..5000 {
            let mut r = Rng(seed);
            let ty = r.pick(&[Ty::I8, Ty::I8, Ty::I32, Ty::I64]);
            let (mut b, x) = start(1, ty);
            let v = tree(&mut b, &mut r, x, ty, 1 + seed as usize % 3);
            let v = b.def(Ty::I64, |dst| Inst::ZExt { dst, dst_ty: Ty::I64, src_ty: Ty::I8, src: v });
            b.ret(&[v]);
            changed += usize::from(check(b.f).0);
        }
        assert!(changed > 1000, "{changed}");
    }

    /// `if x == 65 || x == 97 { return } loop { .. matches!(y, 1 | 17 | 40 | 55) .. }`: the mask belongs above the loop,
    /// where the block of the second test was.
    #[test]
    fn a_mask_for_a_loop_behind_a_chain_is_defined_in_a_block_that_stays() {
        let (mut b, p) = Build::new(1, 4);
        let (x, zero) = (p[0], b.konst(0));
        b.br_imm(ICmpOp::Eq, x, 65, 3, 1);
        b.to(1);
        b.br_imm(ICmpOp::Eq, x, 97, 3, 2);
        b.to(2);
        let (n, sum) = (b.phi(&[(1, zero)]), b.phi(&[(1, zero)]));
        let y = b.bin(IntBinOp::Xor, n, x);
        let is =
            |b: &mut Build, imm| b.def(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I64, op: ICmpOp::Eq, lhs: y, imm });
        let mut any = is(&mut b, 1);
        for k in [17, 40, 55] {
            let (lhs, rhs) = (any, is(&mut b, k));
            any = b.def(Ty::I8, |dst| Inst::IntBin { dst, ty: Ty::I8, op: IntBinOp::Or, lhs, rhs });
        }
        let one = b.def(Ty::I64, |dst| Inst::ZExt { dst, dst_ty: Ty::I64, src_ty: Ty::I8, src: any });
        let (more, next) = (b.bin(IntBinOp::Add, sum, one), b.imm(IntBinOp::Add, n, 1));
        b.br_imm(ICmpOp::ULt, next, 60, 2, 3);
        b.arg(n, 2, next);
        b.arg(sum, 2, more);
        b.to(3);
        let result = b.phi(&[(0, x), (1, zero), (2, more)]);
        b.ret(&[result]);
        let (_, blocks, left) = check(b.f.clone());
        assert!(!blocks, "the two ways to the end bring different results");
        b.f.blocks[3].phis[0].args[0].1 = zero;
        let (_, blocks, now) = check(b.f);
        assert!(blocks && now <= left, "{now} instructions, {left} before");
    }

    /// `if x is 8, 20, 23, 45 or 60 { x * 3; if x is 8, 20 or 45 { .. } }`: the mask of the first chain goes in front of what
    /// `x` is computed from, and the second chain still has to find `x`, not the sum that stands before it.
    #[test]
    fn a_second_chain_after_a_mask() {
        let (mut b, p) = Build::new(1, 11);
        let product = b.imm(IntBinOp::Mul, p[0], 37);
        let sums: Vec<Val> = (1..4).map(|k| b.imm(IntBinOp::Add, p[0], k)).collect();
        let x = b.bin(IntBinOp::Xor, p[0], product);
        let (inside, few, many, out) = (5, 8, 9, 10);
        for (i, k) in [8, 20, 23, 45, 60].into_iter().enumerate() {
            b.to(i as u32);
            b.br_imm(ICmpOp::Eq, x, k, inside, if i == 4 { out } else { i as u32 + 1 });
        }
        b.to(inside);
        let y = b.imm(IntBinOp::Mul, x, 3);
        for (i, k) in [8, 20, 45].into_iter().enumerate() {
            b.to(inside + i as u32);
            b.br_imm(ICmpOp::Eq, x, k, few, if i == 2 { many } else { inside + i as u32 + 1 });
        }
        for to in [few, many, out] {
            b.to(to);
            let n = b.konst(to as u64);
            let all = sums.iter().fold(if to == out { x } else { y }, |a, &s| b.bin(IntBinOp::Xor, a, s));
            b.ret(&[n, all]);
        }
        let mut f = b.f.clone();
        let (dom, preds) = DomTree::compute_with_preds(&f);
        run(&mut f, &dom, &preds);
        let tests = |f: &SsaFn| f.blocks.iter().filter(|b| matches!(b.term, Terminator::BrICmpImm { .. })).count();
        assert_eq!((tests(&b.f), tests(&f)), (8, 2), "{}", crate::dump::text(&f));
        check(b.f);
    }

    #[test]
    fn letters_and_a_few_others_are_two_questions() {
        let of = |parts: &[(u8, u8)]| {
            let parts = parts.iter().map(|&(a, b)| (a as u64, b as u64)).collect();
            Set { parts, max: 255 }.tidy()
        };
        let word = of(&[(b'0', b'9'), (b'A', b'Z'), (b'_', b'_'), (b'a', b'z')]);
        let pieces = in_pieces(&word);
        let want = [of(&[(b'0', b'9')]), of(&[(b'A', b'Z'), (b'a', b'z')]), of(&[(b'_', b'_')])];
        assert_eq!(pieces, want);
        let brackets = of(&[(b'(', b')'), (b'[', b'['), (b']', b']'), (b'{', b'{'), (b'}', b'}')]);
        assert!(in_pieces(&brackets).len() <= 3, "{:?}", in_pieces(&brackets));
    }

    #[test]
    fn chains_do_the_same() {
        let mut changed = 0;
        for seed in 0..5000 {
            let mut r = Rng(seed);
            let ty = r.pick(&[Ty::I8, Ty::I8, Ty::I32, Ty::I64]);
            let many = r.one_in(3);
            let (tests, places) = (2 + r.below(if many { 13 } else { 7 }), 2 + r.below(if many { 12 } else { 3 }));
            let (tests, places) = (tests as u32, places as u32);
            // The entry, the tests, a loop latch, the places, the end.
            let (mut b, x0) = start((tests + places + 3) as usize, ty);
            let ks: Vec<Val> = (0..4).map(|k| b.konst(k)).collect();
            b.jump(1);
            let (latch, first) = (tests + 1, tests + 2);
            let end = first + places;
            b.to(1);
            // Some go round a few times with another value.
            let n = b.phi(&[(0, ks[0])]);
            let n1 = b.imm(IntBinOp::Add, n, 1);
            let wide = b.imm(IntBinOp::Mul, n, 37);
            let d = if ty == Ty::I64 {
                wide
            } else {
                b.def(ty, |dst| Inst::Trunc { dst, dst_ty: ty, src_ty: Ty::I64, src: wide })
            };
            let x = b.def(ty, |dst| Inst::IntBin { dst, ty, op: IntBinOp::Xor, lhs: x0, rhs: d });
            let mut into: Vec<Vec<(u32, Val)>> = vec![Vec::new(); places as usize];
            for t in 1..=tests {
                b.to(t);
                let way = |r: &mut Rng| {
                    let to = 1 + t + r.below((tests - t) as usize + 2) as u32;
                    if to <= tests { to } else { first + r.below(places as usize) as u32 }
                };
                let (yes, mut no) = (way(&mut r), way(&mut r));
                if yes == no {
                    no = if yes == first { first + 1 } else { first };
                }
                for to in [yes, no] {
                    if to >= first {
                        into[(to - first) as usize].push((t, r.pick(&ks)));
                    }
                }
                if r.one_in(5) {
                    // Runs of values that go one of the ways.
                    let mut cases = Vec::new();
                    for _ in 0..1 + r.below(3) {
                        let (from, to) = (edge(&mut r), BlockId(r.pick(&[yes, yes, no])));
                        cases.extend((0..1 + r.below(6) as u64).map(|k| (from.wrapping_add(k) & 0xff, to)));
                    }
                    cases.sort_by_key(|c| c.0);
                    cases.dedup_by_key(|c| c.0);
                    let default = BlockId(no);
                    b.f.blocks[t as usize].term = Terminator::Switch { val: x, ty, default, cases };
                } else if r.one_in(4) {
                    let cond = tree(&mut b, &mut r, x, ty, 1);
                    let (then_bb, else_bb) = (BlockId(yes), BlockId(no));
                    b.f.blocks[t as usize].term = Terminator::BrIf { cond, then_bb, else_bb };
                } else {
                    let (ty, op, lhs, imm) = compare(&mut b, &mut r, x, ty);
                    let (then_bb, else_bb) = (BlockId(yes), BlockId(no));
                    b.f.blocks[t as usize].term = Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb };
                }
            }
            let looped = r.one_in(2);
            b.to(end);
            let result = b.phi(&[]);
            b.ret(&[result, n]);
            for p in 0..places {
                b.to(first + p);
                let v = b.phi(&into[p as usize]);
                let v = b.imm(IntBinOp::Add, v, 100 * (p as u64 + 1));
                if p == 0 && looped {
                    b.br_imm(ICmpOp::ULt, n, 3, latch, end);
                } else {
                    b.jump(end);
                }
                b.arg(result, first + p, v);
            }
            b.to(latch);
            b.jump(1);
            b.arg(n, latch, n1);
            let mut f = b.f;
            // Tests that nothing leads to go, and with them their phi arguments.
            crate::sccp::compact_unreachable_blocks(&mut f);
            changed += usize::from(check(f).1);
        }
        assert!(changed > 1000, "{changed}");
    }

    #[test]
    fn chains_strips_dead_phi_args_on_empty_set_edges() {
        // `b0`: if p[1] == 0 -> dead_target else -> b1 (chain head)
        // `b1`: if p[0] == 1 -> t1 else -> b2
        // `b2`: if p[0] == 1 -> dead_target (empty set!) else -> b3
        // `b3`: if p[0] == 2 -> t1 else -> t2
        // `dead_target` has a Phi with args from `b0` (live) and `b2` (empty-set chain edge!).
        let (mut b, p) = Build::new(2, 7);
        let c1 = b.konst(1);
        let c2 = b.konst(2);
        b.br_imm(ICmpOp::Eq, p[1], 0, 4, 1);
        b.to(1);
        b.br_imm(ICmpOp::Eq, p[0], 1, 5, 2);
        b.to(2);
        b.br_imm(ICmpOp::Eq, p[0], 1, 4, 3);
        b.to(3);
        b.br_imm(ICmpOp::Eq, p[0], 2, 5, 6);
        b.to(4);
        let phi_dead = b.phi(&[(0, c1), (2, c2)]);
        b.ret(&[phi_dead]);
        b.to(5);
        b.ret(&[c1]);
        b.to(6);
        b.ret(&[c2]);
        let before = b.f.clone();
        before.verify().unwrap();
        let mut f = before.clone();
        let (dom, preds) = DomTree::compute_with_preds(&f);
        let (changed, blocks) = run(&mut f, &dom, &preds);
        assert!(changed && blocks, "chain should rewrite: {}", crate::dump::text(&f));
        crate::sccp::compact_unreachable_blocks(&mut f);
        f.verify().unwrap_or_else(|e| panic!("{e}\n{}", crate::dump::text(&f)));
        for x in 0..5 {
            for y in [0, 1] {
                assert_eq!(run_with(&before, &[x, y], 64, |_, _| {}), run_with(&f, &[x, y], 64, |_, _| {}));
            }
        }
    }
}
