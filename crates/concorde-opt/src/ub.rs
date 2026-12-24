//! What a program without undefined behaviour cannot do, it does not do: a load through a null pointer, an arm that is
//! `unreachable_unchecked`. Iterators that decode something leave such code behind: `iter.next().unwrap_unchecked()` is
//! `if ptr != end { ptr } else { null }` followed by a load, so `ptr != end` holds there.
//!
//! Only what surely happens next counts: between the place a fact is used in and the undefined access there is no call
//! (it may not return) and no atomic access (volatile accesses are those too).

use crate::clone::edge_removed;
use crate::ir::{BlockId, Inst, IntBinOp, SsaFn, Terminator, Ty, Val};
use crate::sccp::apply_val_replacements;
use crate::scev::Defs;

/// Addresses that nothing can be at. Rust's dangling pointers are constants as well, but nobody loads through them.
const NOWHERE: u64 = 4096;

/// Returns whether the function changed; blocks may be left without predecessors. `arms`: branches to arms that are
/// `unreachable_unchecked` go as well. Before that, what they say about their conditions should have been used
/// (`ranges`).
pub fn run(f: &mut SsaFn, arms: bool) -> bool {
    let defs = Defs::new(f);
    let nb = f.blocks.len();
    // Conditions that hold, selects that take their first or second value, and blocks that are never entered from ..
    let mut holds: Vec<(Val, bool)> = Vec::new();
    let mut is: Vec<(Val, Val)> = Vec::new();
    let mut edges: Vec<(BlockId, BlockId)> = Vec::new();
    // .. any block at all.
    let mut never = vec![false; nb];
    for (bi, b) in f.blocks.iter().enumerate() {
        let mut since = 0;
        for (i, inst) in b.insts.iter().enumerate() {
            if may_stay(inst) {
                since = i + 1;
                continue;
            }
            let Some(p) = address(inst) else { continue };
            let p = base(f, &defs, p);
            if nowhere(f, &defs, p) {
                never[bi] |= since == 0;
                continue;
            }
            if let Some(phi) = defs.phi(f, p) {
                if since == 0 && defs.block(p).index() == bi {
                    let null = phi.args.iter().filter(|a| nowhere(f, &defs, a.1));
                    edges.extend(null.map(|a| (a.0, BlockId(bi as u32))));
                }
                continue;
            }
            let Some(&Inst::Select { dst, cond, tval, fval, .. }) = defs.inst(f, p) else { continue };
            let here = |v: Val| defs.pos(v).is_some_and(|(b, i)| b == bi && i >= since);
            let first = match (nowhere(f, &defs, tval), nowhere(f, &defs, fval)) {
                (false, true) => true,
                (true, false) => false,
                _ => continue,
            };
            if here(dst) {
                is.push((dst, if first { tval } else { fval }));
                // Every time the condition is computed, the access follows.
                if here(cond) {
                    holds.push((cond, first));
                }
            }
        }
        never[bi] |= arms && since == 0 && matches!(b.term, Terminator::Unreachable);
    }

    let mut changed = false;
    if !edges.is_empty() || never.contains(&true) {
        let preds = f.preds();
        let into = |b: usize| preds[b].iter().map(move |&p| (p, BlockId(b as u32)));
        edges.extend((0..nb).filter(|&b| never[b]).flat_map(into));
        while let Some((from, to)) = edges.pop() {
            if !cut(f, &defs, from, to, &mut holds) {
                continue;
            }
            changed = true;
            // A block that only leads there is not entered either.
            let b = &f.blocks[from.index()];
            if !never[from.index()] && matches!(b.term, Terminator::Unreachable) && !b.insts.iter().any(may_stay) {
                never[from.index()] = true;
                edges.extend(into(from.index()));
            }
        }
    }

    if holds.is_empty() && is.is_empty() {
        return changed;
    }
    let mut any = false;
    let mut repl: Vec<Val> = (0..f.val_ty.len() as u32).map(Val).collect();
    for (dst, src) in is {
        if f.val_ty(dst) == f.val_ty(src) {
            repl[dst.index()] = src;
            any = true;
        }
    }
    for (cond, yes) in holds {
        // The instruction becomes the constant it always was: only pure, single-def `I8`
        // instructions (never `Param` or memory loads), and for `yes == true` only `{0, 1}` booleans
        // (since `BrIf`/`Select` treat any non-zero byte as true, e.g. `42 != 1`).
        if let Some((b, i)) = defs.pos(cond)
            && let Some(inst) = defs.inst(f, cond)
            && inst.dst() == Some(cond)
            && f.val_ty(cond) == Ty::I8
            && !matches!(inst, Inst::Param { .. })
            && !inst.has_side_effects()
            && !inst.may_read_mem()
            && (!yes || is_pure_bool(f, &defs, cond, 4))
        {
            f.blocks[b].insts[i] = Inst::Const { dst: cond, ty: Ty::I8, val: yes as u64 };
            any = true;
        }
    }
    if any {
        apply_val_replacements(f, &mut repl);
    }
    changed || any
}

/// Takes the edge from the terminator of `from` to `to` away. A condition that nothing else is computed after holds, or
/// does not, from then on.
fn cut(f: &mut SsaFn, defs: &Defs, from: BlockId, to: BlockId, holds: &mut Vec<(Val, bool)>) -> bool {
    let b = &f.blocks[from.index()];
    let mut flag = |cond: Val, yes: bool| {
        let after = |(at, i): (usize, usize)| at == from.index() && !b.insts[i..].iter().any(may_stay);
        if defs.pos(cond).is_some_and(after) {
            holds.push((cond, yes));
        }
    };
    let term = match b.term {
        Terminator::Jump(t) if t == to => Terminator::Unreachable,
        Terminator::BrIf { cond, then_bb, else_bb } if then_bb != else_bb && (then_bb == to || else_bb == to) => {
            flag(cond, else_bb == to);
            Terminator::Jump(if then_bb == to { else_bb } else { then_bb })
        }
        Terminator::BrICmp { then_bb, else_bb, .. } | Terminator::BrICmpImm { then_bb, else_bb, .. }
            if then_bb != else_bb && (then_bb == to || else_bb == to) =>
        {
            Terminator::Jump(if then_bb == to { else_bb } else { then_bb })
        }
        Terminator::Switch { val, ty, default, ref cases } if cases.iter().any(|c| c.1 != to) => {
            let mut cases: Vec<(u64, BlockId)> = cases.iter().copied().filter(|c| c.1 != to).collect();
            // Without a default the last case is the one that is left.
            let default = if default == to { cases.pop().map_or(to, |c| c.1) } else { default };
            if default == to {
                return false;
            }
            cases.retain(|c| c.1 != default);
            if cases.is_empty() { Terminator::Jump(default) } else { Terminator::Switch { val, ty, default, cases } }
        }
        _ => return false,
    };
    f.blocks[from.index()].term = term;
    edge_removed(f, from, to);
    true
}

/// Whether `v` is a pure `{0, 1}` boolean (safe to replace with `Const(1)` when proven non-zero).
fn is_pure_bool(f: &SsaFn, defs: &Defs, v: Val, depth: u32) -> bool {
    match defs.inst(f, v) {
        Some(Inst::ICmp { .. } | Inst::ICmpImm { .. } | Inst::FCmp { .. }) => true,
        Some(&Inst::Const { val, ty, .. }) => val & ty.mask_u64() <= 1,
        Some(&Inst::IntBinImm { op: IntBinOp::And, imm: 1, .. }) => true,
        Some(&Inst::IntBinImm { op: IntBinOp::Xor, imm: 1, lhs, .. }) if depth > 0 => {
            is_pure_bool(f, defs, lhs, depth - 1)
        }
        Some(&Inst::IntBin { op: IntBinOp::And | IntBinOp::Or | IntBinOp::Xor, lhs, rhs, .. }) if depth > 0 => {
            is_pure_bool(f, defs, lhs, depth - 1) && is_pure_bool(f, defs, rhs, depth - 1)
        }
        _ => false,
    }
}

/// Whether the program may stop at `i`, or do something there that others see.
fn may_stay(i: &Inst) -> bool {
    match *i {
        Inst::Call(_)
        | Inst::AtomicLoad { .. }
        | Inst::AtomicStore { .. }
        | Inst::AtomicRmw { .. }
        | Inst::AtomicCas { .. }
        | Inst::Fence { .. } => true,
        Inst::IntBin { op, .. } => op.divides(),
        Inst::IntBinImm { ty, op, imm, .. } => op.divides() && (ty == Ty::I128 || op.may_trap_by(ty, imm)),
        _ => false,
    }
}

/// The pointer an access goes through, if the access is within the first bytes behind it.
fn address(i: &Inst) -> Option<Val> {
    match *i {
        Inst::Load { ptr, off, .. } | Inst::Store { ptr, off, .. } => {
            (0..NOWHERE as i64 / 2).contains(&(off as i64)).then_some(ptr)
        }
        _ => None,
    }
}

/// Looks through conversions that keep all bits.
fn base(f: &SsaFn, defs: &Defs, mut p: Val) -> Val {
    for _ in 0..4 {
        match defs.inst(f, p) {
            Some(&Inst::Bitcast { src, .. } | &Inst::Copy { src, .. })
                if f.val_ty(src).is_scalar_gpr() && f.val_ty(src).bits() == f.val_ty(p).bits() =>
            {
                p = src;
            }
            _ => break,
        }
    }
    p
}

fn nowhere(f: &SsaFn, defs: &Defs, p: Val) -> bool {
    defs.konst(f, p).is_some_and(|k| k < NOWHERE / 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AtomicOrd, ICmpOp, IntBinOp};
    use crate::testgen::Build;

    fn unit(blocks: usize, make: impl FnOnce(&mut Build, &[Val])) -> SsaFn {
        let (mut b, p) = Build::new(3, blocks);
        make(&mut b, &p);
        b.f.verify().unwrap();
        let mut f = b.f;
        run(&mut f, true);
        f.verify().unwrap_or_else(|e| panic!("{e}\n{}", crate::dump::text(&f)));
        crate::sccp::run(&mut f);
        crate::gvn::run(&mut f, 2);
        f
    }

    fn next(b: &mut Build, p: &[Val], between: impl FnOnce(&mut Build)) {
        let null = b.konst(0);
        let more = b.def(Ty::I8, |dst| Inst::ICmp { dst, ty: Ty::I64, op: ICmpOp::Ne, lhs: p[0], rhs: p[1] });
        between(b);
        let at = b.def(Ty::I64, |dst| Inst::Select { dst, ty: Ty::I64, cond: more, tval: p[0], fval: null });
        let step = b.def(Ty::I64, |dst| Inst::ZExt { dst, dst_ty: Ty::I64, src_ty: Ty::I8, src: more });
        let after = b.bin(IntBinOp::Add, p[0], step);
        let ptr = b.def(Ty::Ptr, |dst| Inst::Bitcast { dst, dst_ty: Ty::Ptr, src: at });
        let v = b.def(Ty::I64, |dst| Inst::Load { dst, ty: Ty::I64, ptr, off: 0 });
        b.ret(&[v, after]);
    }

    fn count(f: &SsaFn, what: impl Fn(&Inst) -> bool) -> usize {
        f.blocks.iter().flat_map(|b| &b.insts).filter(|i| what(i)).count()
    }

    #[test]
    fn a_pointer_that_is_loaded_from_was_not_null() {
        let f = unit(1, |b, p| next(b, p, |_| {}));
        let tests = |i: &Inst| matches!(i, Inst::Select { .. } | Inst::ICmp { .. });
        assert_eq!(count(&f, tests), 0, "{}", crate::dump::text(&f));
        // After something that may not return, only the pointer is known.
        let fence = |b: &mut Build| b.push(Inst::Fence { ord: AtomicOrd::AcqRel });
        let f = unit(1, |b, p| next(b, p, fence));
        assert_eq!(count(&f, |i| matches!(i, Inst::Select { .. })), 0);
        assert_eq!(count(&f, |i| matches!(i, Inst::ICmp { .. })), 1, "{}", crate::dump::text(&f));
    }

    /// Whether the condition is still asked for.
    fn tested(f: &SsaFn) -> bool {
        f.blocks.len() > 1 || count(f, |i| matches!(i, Inst::ICmp { .. })) > 0
    }

    #[test]
    fn ways_to_a_load_of_null_or_to_nowhere_go() {
        // `let p = if a == b { null } else { a }; *p`, and the same with a call before the load.
        for stay in [false, true] {
            let f = unit(4, |b, p| {
                let null = b.konst(0);
                b.br(ICmpOp::Eq, p[0], p[1], 1, 2);
                b.to(1);
                b.jump(3);
                b.to(2);
                b.jump(3);
                b.to(3);
                let at = b.phi(&[(1, null), (2, p[0])]);
                if stay {
                    b.push(Inst::Fence { ord: AtomicOrd::AcqRel });
                }
                let ptr = b.def(Ty::Ptr, |dst| Inst::Bitcast { dst, dst_ty: Ty::Ptr, src: at });
                let v = b.def(Ty::I64, |dst| Inst::Load { dst, ty: Ty::I64, ptr, off: 8 });
                b.ret(&[v]);
            });
            assert_eq!(tested(&f), stay, "{}", crate::dump::text(&f));
        }
        // An arm that is unreachable, directly and behind a block that does something.
        for stay in [false, true] {
            let f = unit(4, |b, p| {
                b.br_imm(ICmpOp::Eq, p[0], 7, 1, 2);
                b.to(1);
                if stay {
                    b.push(Inst::Fence { ord: AtomicOrd::AcqRel });
                }
                b.jump(3);
                b.to(3);
                b.f.blocks[3].term = Terminator::Unreachable;
                b.to(2);
                b.ret(&[p[2]]);
            });
            assert_eq!(tested(&f), stay, "{}", crate::dump::text(&f));
        }
    }

    #[test]
    fn a_switch_loses_its_unreachable_arms() {
        let f = unit(5, |b, p| {
            let cases = vec![(0, BlockId(1)), (1, BlockId(2)), (2, BlockId(3))];
            b.f.blocks[0].term = Terminator::Switch { val: p[0], ty: Ty::I64, default: BlockId(4), cases };
            for (at, v) in [(1, p[1]), (2, p[2]), (3, p[0])] {
                b.to(at);
                b.ret(&[v]);
            }
            b.f.blocks[4].term = Terminator::Unreachable;
        });
        let Terminator::Switch { ref cases, .. } = f.blocks[0].term else { panic!("{}", crate::dump::text(&f)) };
        assert_eq!((cases.len(), f.blocks.len()), (2, 4));
    }

    #[test]
    fn non_bool_i8_param_and_load_not_folded_to_one() {
        use crate::ir::AbiReg;
        // Case 1: non-boolean `u8` parameter (`x = 42`) tested by `BrIf` against `Unreachable`.
        let mut f = SsaFn::new(0, "ub_nonbool_param".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let x = f.new_val(Ty::I8);
        f.params = vec![(AbiReg::Gpr(0), Ty::I8, x)];
        f.blocks[b0.index()].insts = vec![Inst::Param { dst: x, ty: Ty::I8, reg: AbiReg::Gpr(0) }];
        f.blocks[b0.index()].term = Terminator::BrIf { cond: x, then_bb: b1, else_bb: b2 };
        f.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, x)]);
        f.blocks[b2.index()].term = Terminator::Unreachable;
        f.verify().unwrap();

        let before = f.clone();
        run(&mut f, true);
        f.verify().unwrap();
        assert!(
            f.blocks[b0.index()].insts.iter().any(|i| matches!(i, Inst::Param { dst, .. } if *dst == x)),
            "Inst::Param must never be overwritten with Const(1)!"
        );
        let r_before = crate::interp::run_with(&before, &[42], 64, |_, _| {});
        let r_after = crate::interp::run_with(&f, &[42], 64, |_, _| {});
        assert_eq!(r_before.end, crate::interp::End::Ret(vec![42]));
        assert_eq!(r_after.end, crate::interp::End::Ret(vec![42]));

        // Case 2: non-boolean `u8` load (`42`) feeding `Select(x, ptr, null); Load(at)`.
        let mut g = SsaFn::new(1, "ub_nonbool_load".into());
        let g0 = g.new_block();
        let s = g.new_slot(8, 8, 0);
        g.slots[s.index()].escaped = true;
        let ptr = g.new_val(Ty::Ptr);
        let c42 = g.new_val(Ty::I8);
        let null = g.new_val(Ty::Ptr);
        let loaded = g.new_val(Ty::I8);
        let sel = g.new_val(Ty::Ptr);
        let v = g.new_val(Ty::I8);
        g.blocks[g0.index()].insts = vec![
            Inst::StackAddr { dst: ptr, slot: s, off: 0 },
            Inst::Const { dst: c42, ty: Ty::I8, val: 42 },
            Inst::Store { ty: Ty::I8, ptr, off: 0, val: c42 },
            Inst::Const { dst: null, ty: Ty::Ptr, val: 0 },
            Inst::Load { dst: loaded, ty: Ty::I8, ptr, off: 0 },
            Inst::Select { dst: sel, ty: Ty::Ptr, cond: loaded, tval: ptr, fval: null },
            Inst::Load { dst: v, ty: Ty::I8, ptr: sel, off: 0 },
        ];
        g.blocks[g0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, loaded)]);
        g.verify().unwrap();
        let g_before = g.clone();
        run(&mut g, true);
        g.verify().unwrap();
        let gr_before = crate::interp::run_with(&g_before, &[], 64, |_, _| {});
        let gr_after = crate::interp::run_with(&g, &[], 64, |_, _| {});
        assert_eq!(gr_before.end, crate::interp::End::Ret(vec![42]));
        assert_eq!(gr_after.end, crate::interp::End::Ret(vec![42]));
    }

    #[test]
    fn trapping_div_before_unreachable_preserved() {
        let (mut b, p) = Build::new(3, 3);
        let cond = b.def(Ty::I8, |dst| Inst::ICmpImm { dst, ty: Ty::I64, op: ICmpOp::Ne, lhs: p[0], imm: 0 });
        let cond64 = b.def(Ty::I64, |dst| Inst::ZExt { dst, dst_ty: Ty::I64, src_ty: Ty::I8, src: cond });
        let q = b.def(Ty::I64, |dst| Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::UDiv, lhs: p[1], rhs: cond64 });
        b.f.blocks[0].term = Terminator::BrIf { cond, then_bb: BlockId(1), else_bb: BlockId(2) };
        b.to(1);
        b.ret(&[q]);
        b.to(2);
        b.f.blocks[2].term = Terminator::Unreachable;
        b.f.verify().unwrap();
        run(&mut b.f, true);
        b.f.verify().unwrap();
        assert!(
            b.f.blocks[0].insts.iter().any(|i| matches!(i, Inst::ICmpImm { dst, .. } if *dst == cond)),
            "cond before trapping UDiv must NOT be overwritten with Const(1)!"
        );
    }
}
