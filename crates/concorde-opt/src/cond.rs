//! Conditions in one form, so that the passes that read them (`ranges`, `scev`, loop rotation, instruction selection) have
//! one form to know:
//! - a constant stands on the right of a comparison;
//! - `x & -(c as uN)`, how the lowering spells "`x` if `c`, else 0" for niches and `min`/`max`, is a select, and so are
//!   the usual combinations of such masks;
//! - two comparisons of one value with constants whose answers together are an interval (`x >= a && x <= b`,
//!   `x < a || x > b`, on bytes, characters, discriminants) are one subtraction and one unsigned comparison, whether they
//!   are combined by `&`/`|` or by two branches with a common target;
//! - a branch on `(c ? x : 0) == 0` is a branch on `c` and one on `x == 0`: an iterator's `next` tests its end and the
//!   niche of the pointer it returns in one go, and apart the first is a loop's exit test and the second usually known.
//!
//! Everything here is pure arithmetic: no instruction with an effect is moved, added or removed.

use crate::ir::{BlockId, ICmpOp, Inst, IntBinOp, IntUnOp, SsaFn, Terminator, Ty, Val};
use crate::scev::Defs;

/// Rewrites comparisons, masks and selects in place. Returns whether anything changed; the control flow stays.
pub fn values(f: &mut SsaFn) -> bool {
    // A mask becomes a select with a new zero, which the rules on selects see in the next round.
    let mut rounds = 0;
    while rounds < 3 && round(f) {
        rounds += 1;
    }
    rounds > 0
}

fn round(f: &mut SsaFn) -> bool {
    let defs = Defs::new(f);
    let mut added: Vec<(usize, usize, Inst)> = Vec::new();
    let mut changed = false;
    for b in 0..f.blocks.len() {
        for i in 0..f.blocks[b].insts.len() {
            // One rule can make another apply, each makes the instruction simpler.
            for _ in 0..4 {
                let Some((mut new, before)) = simpler(f, &defs, &f.blocks[b].insts[i]) else { break };
                let helper = match before {
                    Before::Nothing => None,
                    Before::Zero(ty) => {
                        let dst = f.new_val(ty);
                        Some((dst, Inst::Const { dst, ty, val: 0 }))
                    }
                    Before::Add(ty, x, k) => {
                        let ty = plain(ty);
                        let dst = f.new_val(ty);
                        Some((dst, Inst::IntBinImm { dst, ty, op: IntBinOp::Add, lhs: x, imm: k }))
                    }
                };
                if let Some((dst, helper)) = helper {
                    new.remap_uses(|v| *v = if *v == HELPER { dst } else { *v });
                    added.push((b, i, helper));
                }
                f.blocks[b].insts[i] = new;
                changed = true;
            }
        }
        if let Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } = f.blocks[b].term
            && let Some((op, lhs, imm)) = with_constant(f, &defs, op, lhs, rhs)
        {
            f.blocks[b].term = Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb };
            changed = true;
        }
    }
    insert(f, added);
    changed
}

/// Puts each `(block, index, instruction)` before the instruction that had this index.
fn insert(f: &mut SsaFn, mut added: Vec<(usize, usize, Inst)>) {
    added.sort_by_key(|a| (a.0, a.1));
    let mut added = added.into_iter().peekable();
    while let Some(&(b, ..)) = added.peek() {
        let old = std::mem::take(&mut f.blocks[b].insts);
        let mut new = Vec::with_capacity(old.len() + 4);
        for (i, inst) in old.into_iter().enumerate() {
            while let Some(a) = added.next_if(|a| (a.0, a.1) == (b, i)) {
                new.push(a.2);
            }
            new.push(inst);
        }
        f.blocks[b].insts = new;
    }
}

/// Stands in a simpler instruction for the value that the instruction it needs before it will define.
const HELPER: Val = Val(u32::MAX);

/// The instruction needed before a simpler one.
enum Before {
    Nothing,
    Zero(Ty),
    /// The value plus a constant.
    Add(Ty, Val, u64),
}

/// The type of an addition that has nothing to do with an object: one of type `Ptr` stays inside of it.
fn plain(ty: Ty) -> Ty {
    if ty == Ty::Ptr { Ty::I64 } else { ty }
}

fn simpler(f: &SsaFn, defs: &Defs, inst: &Inst) -> Option<(Inst, Before)> {
    let plain = |i: Inst| Some((i, Before::Nothing));
    match *inst {
        Inst::ICmp { dst, ty, op, lhs, rhs } => {
            let (op, lhs, imm) = with_constant(f, defs, op, lhs, rhs)?;
            plain(Inst::ICmpImm { dst, ty, op, lhs, imm })
        }
        Inst::IntBin { dst, ty, op: IntBinOp::And, lhs, rhs } => {
            for (x, m) in [(lhs, rhs), (rhs, lhs)] {
                if let Some((cond, flip)) = mask(f, defs, m) {
                    let (tval, fval) = if flip { (HELPER, x) } else { (x, HELPER) };
                    return Some((Inst::Select { dst, ty, cond, tval, fval }, Before::Zero(ty)));
                }
            }
            in_range(f, defs, dst, lhs, rhs, true)
        }
        Inst::IntBin { dst, ty, op, lhs, rhs } if matches!(op, IntBinOp::Xor | IntBinOp::Or) => {
            for (y, s) in [(lhs, rhs), (rhs, lhs)] {
                let Some((cond, x, flip)) = or_zero(f, defs, s) else { continue };
                // `y ^ (c ? x ^ y : 0)`
                if op == IntBinOp::Xor
                    && let Some(&Inst::IntBin { op: IntBinOp::Xor, lhs: a, rhs: b, .. }) = defs.inst(f, x)
                    && (a == y || b == y)
                {
                    let other = if a == y { b } else { a };
                    let (tval, fval) = if flip { (y, other) } else { (other, y) };
                    return plain(Inst::Select { dst, ty, cond, tval, fval });
                }
                // `(c ? x : 0) | (c ? 0 : y)`
                if let Some((c2, y, flip2)) = or_zero(f, defs, y)
                    && c2 == cond
                    && flip != flip2
                {
                    let (tval, fval) = if flip { (y, x) } else { (x, y) };
                    return plain(Inst::Select { dst, ty, cond, tval, fval });
                }
            }
            if op == IntBinOp::Or { in_range(f, defs, dst, lhs, rhs, false) } else { None }
        }
        Inst::Select { dst, ty, cond, tval, fval } => {
            // An arm that is a select on the same condition is that one's arm.
            if let Some(&Inst::Select { cond: c, tval: t, .. }) = defs.inst(f, tval)
                && c == cond
            {
                return plain(Inst::Select { dst, ty, cond, tval: t, fval });
            }
            if let Some(&Inst::Select { cond: c, fval: e, .. }) = defs.inst(f, fval)
                && c == cond
            {
                return plain(Inst::Select { dst, ty, cond, tval, fval: e });
            }
            // `a && b` and `a || b` as the if-conversion of `if a { b } else { false }` leaves them.
            if ty == Ty::I8 {
                let both = if defs.konst(f, fval) == Some(0) {
                    in_range(f, defs, dst, cond, tval, true)
                } else if defs.konst(f, tval) == Some(1) {
                    in_range(f, defs, dst, cond, fval, false)
                } else {
                    None
                };
                if both.is_some() {
                    return both;
                }
            }
            // `s != 0 ? p : 0` with `s = c ? p : 0` is `s`.
            let (op, s) = match *defs.inst(f, cond)? {
                Inst::ICmpImm { op, lhs, imm: 0, .. } => (op, lhs),
                _ => return None,
            };
            let (p, zero) = match op {
                ICmpOp::Ne => (tval, fval),
                ICmpOp::Eq => (fval, tval),
                _ => return None,
            };
            let s = strip(f, defs, s);
            let (_, q, _) = or_zero(f, defs, s)?;
            let same = strip(f, defs, p) == strip(f, defs, q) && f.val_ty(s).bits() == ty.bits();
            (same && defs.konst(f, zero) == Some(0)).then_some(())?;
            let same_ty = f.val_ty(s) == ty;
            plain(if same_ty { Inst::Copy { dst, ty, src: s } } else { Inst::Bitcast { dst, dst_ty: ty, src: s } })
        }
        _ => None,
    }
}

/// `lhs op rhs` with the constant on the right as an immediate.
fn with_constant(f: &SsaFn, defs: &Defs, op: ICmpOp, lhs: Val, rhs: Val) -> Option<(ICmpOp, Val, u64)> {
    if let Some(k) = defs.konst(f, rhs) {
        return Some((op, lhs, k));
    }
    defs.konst(f, lhs).map(|k| (op.swap(), rhs, k))
}

/// The value behind copies and bitcasts between integers and pointers of one width.
fn strip(f: &SsaFn, defs: &Defs, mut v: Val) -> Val {
    for _ in 0..8 {
        v = match defs.inst(f, v) {
            Some(&Inst::Copy { src, .. }) => src,
            Some(&Inst::Bitcast { dst_ty, src, .. })
                if dst_ty.is_scalar_gpr() && f.val_ty(src).is_scalar_gpr() && dst_ty.bits() == f.val_ty(src).bits() =>
            {
                src
            }
            _ => break,
        };
    }
    v
}

/// Whether `v` can only be 0 or 1.
fn is_bool(f: &SsaFn, defs: &Defs, v: Val, depth: u32) -> bool {
    match defs.inst(f, v) {
        Some(Inst::ICmp { .. } | Inst::ICmpImm { .. } | Inst::FCmp { .. }) => true,
        Some(&Inst::IntOvf { dst_ovf, .. }) => dst_ovf == v,
        Some(&Inst::Const { val, ty, .. }) => val & ty.mask_u64() <= 1,
        Some(&Inst::IntBinImm { op: IntBinOp::And, imm: 1, .. }) => true,
        Some(&Inst::IntBinImm { op: IntBinOp::Xor, imm: 1, lhs, .. }) if depth > 0 => is_bool(f, defs, lhs, depth - 1),
        Some(&Inst::IntBin { op: IntBinOp::And | IntBinOp::Or | IntBinOp::Xor, lhs, rhs, .. }) if depth > 0 => {
            is_bool(f, defs, lhs, depth - 1) && is_bool(f, defs, rhs, depth - 1)
        }
        _ => false,
    }
}

/// `c` if `v` is all ones where `c` holds and 0 where not (`-(c as uN)`), or the other way round (`true`).
fn mask(f: &SsaFn, defs: &Defs, v: Val) -> Option<(Val, bool)> {
    match *defs.inst(f, v)? {
        Inst::IntUn { ty, op: IntUnOp::Neg, src, .. } => {
            let c = match *defs.inst(f, src)? {
                Inst::ZExt { src, src_ty, .. } if src_ty.bits() == 8 => src,
                _ if ty == Ty::I8 => src,
                _ => return None,
            };
            is_bool(f, defs, c, 4).then_some((c, false))
        }
        Inst::IntUn { op: IntUnOp::Not, src, .. } => mask(f, defs, src).map(|(c, flip)| (c, !flip)),
        // `(c as uN) - 1`
        Inst::IntBinImm { ty, op, lhs, imm, .. }
            if (op == IntBinOp::Sub && imm == 1)
                || (op == IntBinOp::Add && imm & ty.mask_u64() == ty.mask_u64())
                || (op == IntBinOp::Xor && imm & ty.mask_u64() == ty.mask_u64()) =>
        {
            if op == IntBinOp::Xor {
                return mask(f, defs, lhs).map(|(c, flip)| (c, !flip));
            }
            let Inst::ZExt { src, src_ty, .. } = *defs.inst(f, lhs)? else { return None };
            (src_ty.bits() == 8 && is_bool(f, defs, src, 4)).then_some((src, true))
        }
        _ => None,
    }
}

/// `(c, x, false)` if `v` is `c ? x : 0`, `(c, x, true)` if it is `c ? 0 : x`.
fn or_zero(f: &SsaFn, defs: &Defs, v: Val) -> Option<(Val, Val, bool)> {
    let Inst::Select { cond, tval, fval, .. } = *defs.inst(f, v)? else { return None };
    if defs.konst(f, fval) == Some(0) {
        return Some((cond, tval, false));
    }
    (defs.konst(f, tval) == Some(0)).then_some((cond, fval, true))
}

// ── Intervals ────────────────────────────────────────────────────────────────────────────────────────────

/// The values `lo, lo + 1, .. lo + len` modulo `2^bits`: neither none nor all of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    lo: u64,
    len: u64,
    mask: u64,
}

impl Span {
    /// Where `x op k` holds.
    fn of(op: ICmpOp, k: u64, ty: Ty) -> Option<Span> {
        let mask = ty.mask_u64();
        let k = k & mask;
        let smin = (mask >> 1) + 1;
        let s = |lo: u64, hi: u64| Some(Span { lo: lo & mask, len: hi.wrapping_sub(lo) & mask, mask });
        match op {
            ICmpOp::Eq => s(k, k),
            ICmpOp::Ne => s(k.wrapping_add(1), k.wrapping_sub(1)),
            ICmpOp::ULt if k > 0 => s(0, k - 1),
            ICmpOp::ULe if k < mask => s(0, k),
            ICmpOp::UGt if k < mask => s(k + 1, mask),
            ICmpOp::UGe if k > 0 => s(k, mask),
            ICmpOp::SLt if k != smin => s(smin, k.wrapping_sub(1)),
            ICmpOp::SLe if k != smin - 1 => s(smin, k),
            ICmpOp::SGt if k != smin - 1 => s(k.wrapping_add(1), smin - 1),
            ICmpOp::SGe if k != smin => s(k, smin - 1),
            _ => None,
        }
    }

    fn not(self) -> Span {
        let lo = self.lo.wrapping_add(self.len).wrapping_add(1) & self.mask;
        Span { lo, len: self.mask - self.len - 1, mask: self.mask }
    }

    /// The values of both, if there are some and they are an interval again.
    fn and(self, o: Span) -> Option<Span> {
        // With `self` moved to `0..=a`, `o` is `b..=e`, or `b..` and `..=e`.
        let a = self.len;
        let b = o.lo.wrapping_sub(self.lo) & self.mask;
        let e = b.wrapping_add(o.len) & self.mask;
        let (lo, hi) = match (e >= b, b <= a) {
            (true, true) => (b, a.min(e)),
            (true, false) => return None,
            (false, true) => return None,
            (false, false) => (0, a.min(e)),
        };
        Some(Span { lo: self.lo.wrapping_add(lo) & self.mask, len: hi - lo, mask: self.mask })
    }

    /// The same of `x + k`, asked about `x`.
    fn shifted(self, k: u64) -> Span {
        Span { lo: self.lo.wrapping_sub(k) & self.mask, ..self }
    }

    /// `x` is in it, as `(k, op, m)`: `x + k op m`; `k` is 0 where one comparison does without.
    fn test(self) -> (u64, ICmpOp, u64) {
        let Span { lo, len, mask } = self;
        let hi = lo.wrapping_add(len) & mask;
        let smin = (mask >> 1) + 1;
        if len == 0 {
            (0, ICmpOp::Eq, lo)
        } else if len == mask - 1 {
            (0, ICmpOp::Ne, lo.wrapping_sub(1) & mask)
        } else if lo == 0 {
            (0, ICmpOp::ULe, hi)
        } else if hi == mask {
            (0, ICmpOp::UGe, lo)
        } else if lo == smin {
            (0, ICmpOp::SLe, hi)
        } else if hi == smin - 1 {
            (0, ICmpOp::SGe, lo)
        } else {
            (lo.wrapping_neg() & mask, ICmpOp::ULe, len)
        }
    }
}

/// `x op k` as the values of `x` (without a constant added to it) where it holds.
fn span(f: &SsaFn, defs: &Defs, ty: Ty, op: ICmpOp, x: Val, k: u64) -> Option<(Val, Span)> {
    let s = Span::of(op, k, ty)?;
    match defs.inst(f, x) {
        Some(&Inst::IntBinImm { ty: t, op: IntBinOp::Add, lhs, imm, .. }) if t == ty => Some((lhs, s.shifted(imm))),
        Some(&Inst::IntBinImm { ty: t, op: IntBinOp::Sub, lhs, imm, .. }) if t == ty => {
            Some((lhs, s.shifted(imm.wrapping_neg())))
        }
        _ => Some((x, s)),
    }
}

/// `lhs && rhs` or `lhs || rhs` of two comparisons of one value.
fn in_range(f: &SsaFn, defs: &Defs, dst: Val, lhs: Val, rhs: Val, and: bool) -> Option<(Inst, Before)> {
    let side = |v: Val| match *defs.inst(f, v)? {
        Inst::ICmpImm { ty, op, lhs, imm, .. } => Some((ty, span(f, defs, ty, op, lhs, imm)?)),
        _ => None,
    };
    let ((ty, (x, a)), (t2, (y, b))) = (side(lhs)?, side(rhs)?);
    if ty != t2 || x != y {
        return None;
    }
    let s = if and { a.and(b)? } else { a.not().and(b.not())?.not() };
    let (k, op, imm) = s.test();
    if k == 0 {
        return Some((Inst::ICmpImm { dst, ty, op, lhs: x, imm }, Before::Nothing));
    }
    Some((Inst::ICmpImm { dst, ty, op, lhs: HELPER, imm }, Before::Add(ty, x, k)))
}

// ── Branches ─────────────────────────────────────────────────────────────────────────────────────────────

/// Joins two branches that together ask whether a value is in an interval, and splits a branch on a select with a zero
/// arm. Returns whether the control flow changed; blocks may be left without predecessors, and `preds` is out of date.
pub fn branches(f: &mut SsaFn, preds: &mut Vec<Vec<BlockId>>) -> bool {
    let defs = Defs::new(f);
    let mut changed = false;
    let mut b = 0;
    // A split adds a block, whose own test may be of such a select again.
    while b < f.blocks.len() {
        while join(f, &defs, preds, b) {
            changed = true;
        }
        if split(f, &defs, b) {
            // Never the only block to lead to one of its targets: `join` does not look at it.
            preds.push(Vec::new());
            changed = true;
        }
        b += 1;
    }
    changed
}

/// The comparison with a constant that `b` ends in: type, operator, value, constant, and both targets.
fn test_of(f: &SsaFn, defs: &Defs, b: usize) -> Option<(Ty, ICmpOp, Val, u64, BlockId, BlockId)> {
    match f.blocks[b].term {
        Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => Some((ty, op, lhs, imm, then_bb, else_bb)),
        Terminator::BrIf { cond, then_bb, else_bb } => match *defs.inst(f, cond)? {
            Inst::ICmpImm { ty, op, lhs, imm, .. } => Some((ty, op, lhs, imm, then_bb, else_bb)),
            _ => None,
        },
        _ => None,
    }
}

/// `b` and a block only it leads to ask about one value and share a target.
fn join(f: &mut SsaFn, defs: &Defs, preds: &mut [Vec<BlockId>], b: usize) -> bool {
    let Some((ty, op, x, k, t1, e1)) = test_of(f, defs, b) else { return false };
    let Some((x, first)) = span(f, defs, ty, op, x, k) else { return false };
    // Nothing goes behind a call that can unwind: it is the last instruction of its block.
    if matches!(f.blocks[b].insts.last(), Some(Inst::Call(ci)) if ci.lpad.is_some()) {
        return false;
    }
    for (next, other, into) in [(t1, e1, first), (e1, t1, first.not())] {
        let n = next.index();
        if next == other || n == b || preds[n] != [BlockId(b as u32)] || !f.blocks[n].phis.is_empty() {
            continue;
        }
        let Some((ty2, op2, y, k2, t2, e2)) = test_of(f, defs, n) else { continue };
        let Some((y, second)) = span(f, defs, ty2, op2, y, k2) else { continue };
        // Both ask about one value, and going on past both means `into` and `on`.
        let (on, target) = if e2 == other { (second, t2) } else { (second.not(), e2) };
        if ty2 != ty || x != y || (e2 != other && t2 != other) || t2 == e2 {
            continue;
        }
        let Some(s) = into.and(on) else { continue };
        // The second block's instructions run earlier now: few, and without an effect or a trap.
        if f.blocks[n].insts.len() > 2 || !f.blocks[n].insts.iter().all(cheap) {
            continue;
        }
        let from = |a: &(BlockId, Val), p: usize| a.0.index() == p;
        let same = f.blocks[other.index()].phis.iter().all(|p| {
            let arg = |b: usize| p.args.iter().find(|a| from(a, b)).map(|a| a.1);
            arg(b) == arg(n)
        });
        if !same || target.index() == b {
            continue;
        }
        let moved = std::mem::take(&mut f.blocks[n].insts);
        let start = f.blocks[b].insts.len();
        f.blocks[b].insts.extend(moved);
        f.forget_nonnull(BlockId(b as u32), start);
        let (add, op, imm) = s.test();
        let mut lhs = x;
        if add != 0 {
            let ty = plain(ty);
            lhs = f.new_val(ty);
            f.blocks[b].insts.push(Inst::IntBinImm { dst: lhs, ty, op: IntBinOp::Add, lhs: x, imm: add });
        }
        f.blocks[b].term = Terminator::BrICmpImm { ty, op, lhs, imm, then_bb: target, else_bb: other };
        f.blocks[n].term = Terminator::Unreachable;
        for p in &mut f.blocks[other.index()].phis {
            p.args.retain(|a| !from(a, n));
        }
        for a in f.blocks[target.index()].phis.iter_mut().flat_map(|p| &mut p.args) {
            if from(a, n) {
                a.0 = BlockId(b as u32);
            }
        }
        for p in &mut preds[target.index()] {
            if p.index() == n {
                *p = BlockId(b as u32);
            }
        }
        // `defs` still says that these instructions are in `n`; the caller's next look at them finds none there.
        return true;
    }
    false
}

/// An instruction that may run where it did not: cheap and pure.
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
            | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor, .. }
    )
}

/// `if (c ? x : 0) == 0 { z } else { n }` becomes `if !c { z } else if x == 0 { z } else { n }`.
fn split(f: &mut SsaFn, defs: &Defs, b: usize) -> bool {
    // Do not rewrite `not`'s phi predecessor `b -> new` if `b` also has an unwinding call edge to a landing pad.
    if matches!(f.blocks[b].insts.last(), Some(Inst::Call(ci)) if ci.lpad.is_some()) {
        return false;
    }
    let Some((ty, op, v, 0, t, e)) = test_of(f, defs, b) else { return false };
    let (zero, not) = match op {
        ICmpOp::Eq => (t, e),
        ICmpOp::Ne => (e, t),
        _ => return false,
    };
    let s = strip(f, defs, v);
    let Some((cond, x, flip)) = or_zero(f, defs, s) else { return false };
    if zero == not || f.val_ty(s).bits() != ty.bits() {
        return false;
    }
    // `x` is computed in `b` or above it, like the select, and `x == 0` has no effect.
    let from = BlockId(b as u32);
    let new = f.new_block();
    let (loop_depth, is_cold) = (f.blocks[b].loop_depth, f.blocks[b].is_cold || f.blocks[not.index()].is_cold);
    let n = &mut f.blocks[new.index()];
    (n.loop_depth, n.is_cold) = (loop_depth, is_cold);
    let ty = plain(ty);
    n.term = Terminator::BrICmpImm { ty, op: ICmpOp::Eq, lhs: x, imm: 0, then_bb: zero, else_bb: not };
    for p in &mut f.blocks[zero.index()].phis {
        if let Some(&(_, v)) = p.args.iter().find(|a| a.0 == from) {
            p.args.push((new, v));
        }
    }
    for a in f.blocks[not.index()].phis.iter_mut().flat_map(|p| &mut p.args) {
        if a.0 == from {
            a.0 = new;
        }
    }
    let (then_bb, else_bb) = if flip { (zero, new) } else { (new, zero) };
    f.blocks[b].term = match defs.inst(f, cond) {
        Some(&Inst::ICmp { ty, op, lhs, rhs, .. }) => Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb },
        Some(&Inst::ICmpImm { ty, op, lhs, imm, .. }) => Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb },
        _ => Terminator::BrIf { cond, then_bb, else_bb },
    };
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sccp::fold_icmp;
    use crate::testgen;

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

    fn holds(op: ICmpOp, x: u64, k: u64) -> bool {
        fold_icmp(Ty::I8, op, x, k) == Some(1)
    }

    fn has(s: Span, x: u64) -> bool {
        let (add, op, m) = s.test();
        holds(op, (x + add) & 0xff, m)
    }

    #[test]
    fn intervals_hold_what_their_comparisons_say() {
        let ks = [0, 1, 2, 3, 0x30, 0x39, 0x7e, 0x7f, 0x80, 0x81, 0xfd, 0xfe, 0xff];
        let mut spans = Vec::new();
        for op in OPS {
            for k in ks {
                match Span::of(op, k, Ty::I8) {
                    Some(s) => {
                        assert!((0..256).all(|x| has(s, x) == holds(op, x, k) && has(s.not(), x) != has(s, x)));
                        assert!((0..256).all(|x| has(s.shifted(7), x) == holds(op, (x + 7) & 0xff, k)));
                        spans.push(s);
                    }
                    // Only where it says nothing.
                    None => assert!((1..256).all(|x| holds(op, x, k) == holds(op, 0, k)), "{op:?} {k}"),
                }
            }
        }
        let mut joined = 0;
        for &a in &spans {
            for &b in &spans {
                let both: Vec<bool> = (0..256).map(|x| has(a, x) && has(b, x)).collect();
                // How often "in" follows "not in" on the way round: once for an interval.
                let runs = (0..256).filter(|&x| both[x] && !both[(x + 255) % 256]).count();
                match a.and(b) {
                    Some(s) => assert!((0..256).all(|x| has(s, x as u64) == both[x]), "{a:?} {b:?}"),
                    None => assert!(runs != 1, "{a:?} {b:?}"),
                }
                joined += usize::from(runs == 1);
            }
        }
        assert!(joined > 1000);
    }

    #[test]
    fn random_functions_do_the_same() {
        let mut changes = [0; 2];
        for seed in 0..20_000 {
            let mut f = testgen::function(seed);
            if seed % 2 == 0 {
                crate::sccp::run(&mut f);
                crate::gvn::run(&mut f, 1);
            }
            let before = f.clone();
            changes[0] += usize::from(values(&mut f));
            f.verify().unwrap();
            let mut preds = f.preds();
            if branches(&mut f, &mut preds) {
                changes[1] += 1;
                crate::sccp::compact_unreachable_blocks(&mut f);
            }
            if let Err(e) = testgen::same(&before, &f, seed) {
                panic!("{e}\n{}\n{}", crate::dump::text(&before), crate::dump::text(&f));
            }
        }
        assert!(changes[0] > 1000 && changes[1] > 1000, "{changes:?}");
    }

    #[test]
    fn split_skips_block_ending_in_unwinding_call() {
        use crate::ir::{AbiReg, CallInfo, CallTarget, Phi};
        let mut f = SsaFn::new(0, "cond_split_lpad".into());
        let b0 = f.new_block();
        let b_zero = f.new_block();
        let b_not = f.new_block();
        let c = f.new_val(Ty::I8);
        let x = f.new_val(Ty::I64);
        let z = f.new_val(Ty::I64);
        let s = f.new_val(Ty::I64);
        let phi_v = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I8, c), (AbiReg::Gpr(1), Ty::I64, x)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: c, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            Inst::Select { dst: s, ty: Ty::I64, cond: c, tval: x, fval: z },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![],
                rets: vec![],
                lpad: Some(b_not),
                lpad_catch: false,
            })),
        ];
        f.blocks[b0.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: s, imm: 0, then_bb: b_zero, else_bb: b_not };
        f.blocks[b_zero.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);
        f.blocks[b_not.index()].phis = vec![Phi { dst: phi_v, ty: Ty::I64, args: vec![(b0, x)] }];
        f.blocks[b_not.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, phi_v)]);
        f.verify().unwrap();

        let mut preds = f.preds();
        assert!(!branches(&mut f, &mut preds), "must not split block ending in unwinding call");
        f.verify().unwrap();
    }
}
