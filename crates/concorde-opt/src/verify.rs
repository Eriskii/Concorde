//! The rules every `SsaFn` obeys between passes ([`SsaFn::verify`](crate::SsaFn::verify)), beyond ids being in range:
//!
//! - a call that can unwind is the last instruction of its block (`SsaFn::cut_after_unwinding_calls`);
//! - every use is dominated by its definition, landing pads included: a call's results are not there in its landing pad;
//! - a phi has exactly one argument for each predecessor and none for other blocks that can run;
//! - every operand has the type its instruction reads, and sits in the register class its ABI location names;
//! - slot accesses stay inside a live slot; stack arguments fit `out_args`.
//!
//! Blocks no path reaches are only checked for ids in range: passes leave them for `compact_unreachable_blocks`.

use crate::ir::*;

/// A slot whose address is taken is marked `escaped`: the memory passes trust the mark, and drop stores into a slot
/// that has none. (Apart from [`check`]: only `CONCORDE_OPT_VERIFY` asks, tests build slots without marks.)
pub(crate) fn escapes(f: &SsaFn) -> Result<(), String> {
    for (bi, b) in f.blocks.iter().enumerate() {
        for inst in &b.insts {
            if let Inst::StackAddr { slot, .. } = *inst
                && !f.slots[slot.index()].escaped
            {
                return Err(format!("bb{bi}: the address of slot {} is taken, but it is not marked `escaped`", slot.0));
            }
        }
    }
    Ok(())
}

/// Dominators of the blocks cut after every call with a landing pad: one node per piece.
struct Flow {
    /// Per block: its first piece; the pieces of a block follow each other.
    first: Vec<u32>,
    /// Per piece: its block.
    block: Vec<u32>,
    /// Per piece: when the walk of the dominator tree enters and leaves it (`u32::MAX`: unreachable).
    enter: Vec<u32>,
    leave: Vec<u32>,
    /// Per block: the pieces with an edge into it.
    into: Vec<Vec<u32>>,
}

fn unwinds(i: &Inst) -> Option<BlockId> {
    match i {
        Inst::Call(ci) => ci.lpad,
        _ => None,
    }
}

impl Flow {
    fn new(f: &SsaFn) -> Flow {
        let (mut first, mut block) = (vec![], vec![]);
        for (bi, b) in f.blocks.iter().enumerate() {
            first.push(block.len() as u32);
            let pieces = 1 + b.insts.iter().filter(|i| unwinds(i).is_some()).count();
            block.extend(std::iter::repeat_n(bi as u32, pieces));
        }
        let n = block.len();
        let mut succ: Vec<Vec<u32>> = vec![vec![]; n];
        let mut into = vec![vec![]; f.blocks.len()];
        for (bi, b) in f.blocks.iter().enumerate() {
            let mut p = first[bi];
            for lp in b.insts.iter().filter_map(unwinds) {
                succ[p as usize].extend([first[lp.index()], p + 1]);
                into[lp.index()].push(p);
                p += 1;
            }
            b.term.for_each_succ(|s| {
                succ[p as usize].push(first[s.index()]);
                if into[s.index()].last() != Some(&p) {
                    into[s.index()].push(p);
                }
            });
        }
        // Reverse postorder, then Cooper-Harvey-Kennedy.
        let (mut order, mut seen, mut work) = (vec![], vec![false; n], vec![(0u32, 0usize)]);
        seen[0] = true;
        while let Some((p, k)) = work.last_mut() {
            match succ[*p as usize].get(*k) {
                Some(&s) => {
                    *k += 1;
                    if !std::mem::replace(&mut seen[s as usize], true) {
                        work.push((s, 0));
                    }
                }
                None => {
                    order.push(*p);
                    work.pop();
                }
            }
        }
        order.reverse();
        let mut at = vec![u32::MAX; n];
        for (i, &p) in order.iter().enumerate() {
            at[p as usize] = i as u32;
        }
        let mut preds: Vec<Vec<u32>> = vec![vec![]; order.len()];
        for (i, &p) in order.iter().enumerate() {
            for &s in &succ[p as usize] {
                preds[at[s as usize] as usize].push(i as u32);
            }
        }
        // `idom` and `preds` count in `order`.
        let mut idom = vec![u32::MAX; order.len()];
        idom[0] = 0;
        let mut again = true;
        while again {
            again = false;
            for i in 1..order.len() {
                let mut new = u32::MAX;
                for &p in &preds[i] {
                    if idom[p as usize] == u32::MAX {
                        continue;
                    }
                    let mut p = p;
                    if new != u32::MAX {
                        while p != new {
                            if p > new {
                                p = idom[p as usize];
                            } else {
                                new = idom[new as usize];
                            }
                        }
                    }
                    new = p;
                }
                if idom[i] != new {
                    idom[i] = new;
                    again = true;
                }
            }
        }
        let mut kids: Vec<Vec<u32>> = vec![vec![]; order.len()];
        for i in 1..order.len() {
            kids[idom[i] as usize].push(i as u32);
        }
        let (mut enter, mut leave) = (vec![u32::MAX; n], vec![u32::MAX; n]);
        let (mut time, mut work) = (1, vec![(0u32, 0usize)]);
        enter[0] = 0;
        while let Some((i, k)) = work.last_mut() {
            match kids[*i as usize].get(*k) {
                Some(&c) => {
                    *k += 1;
                    enter[order[c as usize] as usize] = time;
                    time += 1;
                    work.push((c, 0));
                }
                None => {
                    leave[order[*i as usize] as usize] = time;
                    time += 1;
                    work.pop();
                }
            }
        }
        Flow { first, block, enter, leave, into }
    }

    fn reachable(&self, piece: u32) -> bool {
        self.enter[piece as usize] != u32::MAX
    }

    fn dominates(&self, a: u32, b: u32) -> bool {
        let (a, b) = (a as usize, b as usize);
        self.enter[a] <= self.enter[b] && self.leave[b] <= self.leave[a]
    }
}

/// Where a value is defined: the piece, and the position in its block (phis at 0, instruction `i` at `i + 1`).
type Def = (u32, u32);

/// Checks `f`, whose ids are all in range. Not `whole`: between the steps of one pass, where a phi may keep the argument
/// of an edge just removed (`simplify_cfg` takes it out).
pub(crate) fn check(f: &SsaFn, whole: bool) -> Result<(), String> {
    let flow = Flow::new(f);
    let mut defs: Vec<Def> = vec![(u32::MAX, 0); f.val_ty.len()];
    for (bi, b) in f.blocks.iter().enumerate() {
        let mut p = flow.first[bi];
        for phi in &b.phis {
            defs[phi.dst.index()] = (p, 0);
        }
        for (i, inst) in b.insts.iter().enumerate() {
            // The results of a call that unwinds belong to the piece after it.
            p += unwinds(inst).is_some() as u32;
            inst.for_each_def(|v| defs[v.index()] = (p, i as u32 + 1));
        }
    }
    let there = |v: Val, piece: u32, at: u32| {
        let (dp, di) = defs[v.index()];
        dp != u32::MAX && if dp == piece { di < at } else { flow.dominates(dp, piece) }
    };
    for (bi, b) in f.blocks.iter().enumerate() {
        let mut p = flow.first[bi];
        if !flow.reachable(p) {
            continue;
        }
        let from: Vec<u32> = flow.into[bi].iter().copied().filter(|&p| flow.reachable(p)).collect();
        for phi in &b.phis {
            let err = |what: String| Err(format!("SsaFn::verify: bb{bi} phi v{}: {what}", phi.dst.0));
            if f.val_ty(phi.dst) != phi.ty {
                return err(format!("is {:?}, defined as {:?}", f.val_ty(phi.dst), phi.ty));
            }
            for (k, &(pred, v)) in phi.args.iter().enumerate() {
                if phi.args[..k].iter().any(|a| a.0 == pred) {
                    return err(format!("two arguments for bb{}", pred.0));
                }
                if !flow.into[bi].iter().any(|&p| flow.block[p as usize] == pred.0) {
                    if whole && flow.reachable(flow.first[pred.index()]) {
                        return err(format!("argument for bb{}, which does not lead here", pred.0));
                    }
                    continue;
                }
                if !same_reg(f.val_ty(v), phi.ty) {
                    return err(format!("{:?} with argument v{} of {:?}", phi.ty, v.0, f.val_ty(v)));
                }
            }
            for &p in &from {
                let pred = flow.block[p as usize];
                let Some(&(_, v)) = phi.args.iter().find(|a| a.0.0 == pred) else {
                    return err(format!("no argument for bb{pred}"));
                };
                if !there(v, p, u32::MAX) {
                    return err(format!("v{} does not reach the end of bb{pred}", v.0));
                }
            }
        }
        for (i, inst) in b.insts.iter().enumerate() {
            let err = |what: String| Err(format!("SsaFn::verify: bb{bi} inst {i}: {what}: {inst:?}"));
            let mut bad = None;
            inst.for_each_use(|v| {
                if !there(v, p, i as u32 + 1) {
                    bad.get_or_insert(v);
                }
            });
            if let Some(v) = bad {
                return err(format!("v{} is used where its definition does not reach", v.0));
            }
            if let Err(e) = types(f, inst) {
                return err(e);
            }
            if whole && unwinds(inst).is_some() && i + 1 < b.insts.len() {
                return err("a call that can unwind inside a block".into());
            }
            p += unwinds(inst).is_some() as u32;
        }
        let err = |what: String| Err(format!("SsaFn::verify: bb{bi} terminator: {what}: {:?}", b.term));
        let mut bad = None;
        b.term.for_each_use(|v| {
            if !there(v, p, u32::MAX) {
                bad.get_or_insert(v);
            }
        });
        if let Some(v) = bad {
            return err(format!("v{} is used where its definition does not reach", v.0));
        }
        if let Err(e) = term_types(f, &b.term) {
            return err(e);
        }
    }
    Ok(())
}

/// Whether a value of type `have` may stand where `want` is read: pointers are 64-bit integers.
fn same_reg(have: Ty, want: Ty) -> bool {
    let k = |t| if t == Ty::Ptr { Ty::I64 } else { t };
    k(have) == k(want)
}

fn abi(f: &SsaFn, locs: &[(AbiReg, Ty, Val)], out_args: Option<u32>) -> Result<(), String> {
    for (i, &(reg, ty, v)) in locs.iter().enumerate() {
        if !same_reg(f.val_ty(v), ty) {
            return Err(format!("v{} is {:?}, passed as {ty:?}", v.0, f.val_ty(v)));
        }
        let fits = match reg {
            AbiReg::Gpr(r) => r <= 8 && ty.is_scalar_gpr(),
            AbiReg::GprSext(r) => r <= 7 && ty.is_scalar_gpr(),
            AbiReg::Fpr(r) => r <= 7 && (ty.is_float() || ty.is_vec()),
            AbiReg::Stack { off, .. } => out_args.is_none_or(|n| off + ty.bytes() <= n),
        };
        if !fits {
            return Err(format!("v{} of {ty:?} cannot go in {reg:?}", v.0));
        }
        if locs[..i].iter().any(|l| l.0 == reg) {
            return Err(format!("{reg:?} is used twice"));
        }
    }
    Ok(())
}

fn types(f: &SsaFn, inst: &Inst) -> Result<(), String> {
    let is = |v: Val, want: Ty| {
        let have = f.val_ty(v);
        if same_reg(have, want) { Ok(()) } else { Err(format!("v{} is {have:?}, not {want:?}", v.0)) }
    };
    let all = |vs: &[Val], want: Ty| vs.iter().try_for_each(|&v| is(v, want));
    let need = |ok: bool, what: &str| if ok { Ok(()) } else { Err(what.to_string()) };
    let in_slot = |s: SlotId, off: u32, len: u32| {
        let slot = &f.slots[s.index()];
        need(!slot.dead, "the slot is dead")?;
        need(off as u64 + len as u64 <= slot.size as u64, "outside its slot")
    };
    let scale_ok = |s: u8| need(s <= 4, "scale over 4");
    match *inst {
        Inst::Const { dst, ty, val } => {
            is(dst, ty)?;
            need(ty != Ty::I128 && ty != Ty::V128, "a wide constant needs Const128")?;
            need(val & !ty.mask_u64() == 0, "constant wider than its type")
        }
        Inst::Const128 { dst, .. } => need(f.val_ty(dst).bytes() == 16, "not a 128-bit value"),
        Inst::Copy { dst, ty, src } => all(&[dst, src], ty),
        Inst::Param { dst, ty, .. } => is(dst, ty),
        Inst::StackAddr { dst, slot, .. } => {
            is(dst, Ty::Ptr)?;
            need(!f.slots[slot.index()].dead, "the slot is dead")
        }
        Inst::GlobalAddr { dst, .. } | Inst::ParamAddr { dst, .. } => is(dst, Ty::Ptr),
        Inst::IntBin { dst, ty, op, lhs, rhs } => {
            need(ty.is_int(), "not an integer type")?;
            need(ty != Ty::I128 || !op.divides(), "128 bits are divided by a call")?;
            all(&[dst, lhs, rhs], ty)
        }
        Inst::IntBinImm { dst, ty, op, lhs, .. } => {
            need(ty.is_int(), "not an integer type")?;
            need(ty != Ty::I128 || !op.divides(), "128 bits are divided by a call")?;
            all(&[dst, lhs], ty)
        }
        Inst::IntUn { dst, ty, src, .. } => {
            need(ty.is_int(), "not an integer type")?;
            all(&[dst, src], ty)
        }
        Inst::FltBin { dst, ty, lhs, rhs, .. } => {
            need(ty.is_float(), "not a float type")?;
            all(&[dst, lhs, rhs], ty)
        }
        Inst::FltUn { dst, ty, src, .. } => {
            need(ty.is_float(), "not a float type")?;
            all(&[dst, src], ty)
        }
        Inst::MAdd { dst, ty, lhs, rhs, acc, .. } => all(&[dst, lhs, rhs, acc], ty),
        Inst::ICmp { dst, ty, lhs, rhs, .. } => {
            need(ty.is_int(), "not an integer type")?;
            is(dst, Ty::I8)?;
            all(&[lhs, rhs], ty)
        }
        Inst::ICmpImm { dst, ty, lhs, .. } => {
            need(ty.is_int(), "not an integer type")?;
            is(dst, Ty::I8)?;
            is(lhs, ty)
        }
        Inst::FCmp { dst, ty, lhs, rhs, .. } => {
            need(ty.is_float(), "not a float type")?;
            is(dst, Ty::I8)?;
            all(&[lhs, rhs], ty)
        }
        Inst::Select { dst, ty, cond, tval, fval } => {
            is(cond, Ty::I8)?;
            all(&[dst, tval, fval], ty)
        }
        Inst::ZExt { dst, dst_ty, src_ty, src } | Inst::SExt { dst, dst_ty, src_ty, src } => {
            need(dst_ty.is_int() && src_ty.is_int() && src_ty.log2() <= dst_ty.log2(), "does not widen")?;
            is(dst, dst_ty)?;
            is(src, src_ty)
        }
        Inst::Trunc { dst, dst_ty, src_ty, src } => {
            need(dst_ty.is_int() && src_ty.is_int() && dst_ty.log2() <= src_ty.log2(), "does not narrow")?;
            is(dst, dst_ty)?;
            is(src, src_ty)
        }
        Inst::IntToFlt { dst, dst_ty, src_ty, src, .. } => {
            need(dst_ty.is_float() && src_ty.is_scalar_gpr(), "not integer to float")?;
            is(dst, dst_ty)?;
            is(src, src_ty)
        }
        Inst::FltToInt { dst, dst_ty, src_ty, src, .. } => {
            need(dst_ty.is_scalar_gpr() && src_ty.is_float(), "not float to integer")?;
            is(dst, dst_ty)?;
            is(src, src_ty)
        }
        Inst::FpExt { dst, src } => {
            is(dst, Ty::F64)?;
            is(src, Ty::F32)
        }
        Inst::FpTrunc { dst, src } => {
            is(dst, Ty::F32)?;
            is(src, Ty::F64)
        }
        Inst::Bitcast { dst, dst_ty, src } => {
            is(dst, dst_ty)?;
            need(f.val_ty(src).bytes() == dst_ty.bytes(), "the widths differ")
        }
        Inst::IntOvf { dst_val, dst_ovf, ty, lhs, rhs, .. } => {
            is(dst_ovf, Ty::I8)?;
            all(&[dst_val, lhs, rhs], ty)
        }
        Inst::PtrIdx { dst, base, idx, scale } => {
            scale_ok(scale)?;
            all(&[dst, base, idx], Ty::Ptr)
        }
        Inst::Load { dst, ty, ptr, .. } | Inst::AtomicLoad { dst, ty, ptr, .. } => {
            is(dst, ty)?;
            is(ptr, Ty::Ptr)
        }
        Inst::LoadIdx { dst, ty, base, idx, scale } => {
            scale_ok(scale)?;
            is(dst, ty)?;
            all(&[base, idx], Ty::Ptr)
        }
        Inst::Store { ty, ptr, val, .. } | Inst::AtomicStore { ty, ptr, val, .. } => {
            is(val, ty)?;
            is(ptr, Ty::Ptr)
        }
        Inst::StoreIdx { ty, base, idx, scale, val } => {
            scale_ok(scale)?;
            is(val, ty)?;
            all(&[base, idx], Ty::Ptr)
        }
        Inst::SlotLoad { dst: v, ty, slot, off } | Inst::SlotStore { ty, slot, off, val: v } => {
            is(v, ty)?;
            in_slot(slot, off, ty.bytes())
        }
        Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
            in_slot(dst_slot, dst_off, len)?;
            in_slot(src_slot, src_off, len)
        }
        Inst::MemCpy { dst, src, .. } => all(&[dst, src], Ty::Ptr),
        Inst::Call(ref ci) => {
            if let CallTarget::Indirect(v) = ci.target {
                is(v, Ty::Ptr)?;
            }
            abi(f, &ci.args, Some(f.out_args))?;
            abi(f, &ci.rets, None)
        }
        Inst::AtomicRmw { dst, ty, ptr, val, .. } => {
            is(ptr, Ty::Ptr)?;
            all(&[dst, val], ty)
        }
        Inst::AtomicCas { dst_old, dst_ok, ty, ptr, expected, desired, .. } => {
            is(ptr, Ty::Ptr)?;
            is(dst_ok, Ty::I8)?;
            all(&[dst_old, expected, desired], ty)
        }
        Inst::Fence { .. } => Ok(()),
        Inst::Prefetch { ptr, locality, .. } => {
            need(locality <= 3, "invalid prefetch locality")?;
            is(ptr, Ty::Ptr)
        }
        Inst::VecSplat { dst, elem, src } | Inst::VecLow { dst, elem, val: src } => {
            is(dst, Ty::V128)?;
            is(src, elem.scalar_ty())
        }
        Inst::VecLoad { dst: v, ptr, .. } | Inst::VecStore { ptr, val: v, .. } => {
            is(v, Ty::V128)?;
            is(ptr, Ty::Ptr)
        }
        Inst::VecBin { dst, lhs, rhs, .. } => all(&[dst, lhs, rhs], Ty::V128),
        Inst::VecUn { dst, src, .. } => all(&[dst, src], Ty::V128),
        Inst::VecBsl { dst, mask, tval, fval } => all(&[dst, mask, tval, fval], Ty::V128),
        Inst::VecExtract { dst, dst_ty, elem, vec, lane } => {
            need(lane < elem.lanes(), "no such lane")?;
            is(dst, dst_ty)?;
            is(vec, Ty::V128)
        }
        Inst::VecInsert { dst, elem, vec, lane, val } => {
            need(lane < elem.lanes(), "no such lane")?;
            is(val, elem.scalar_ty())?;
            all(&[dst, vec], Ty::V128)
        }
        Inst::VecReduceAdd { dst, dst_ty, vec, .. } => {
            is(dst, dst_ty)?;
            is(vec, Ty::V128)
        }
        Inst::VecConst { dst, .. } => is(dst, Ty::V128),
        Inst::VecReduce { dst, elem, vec, .. } => {
            is(dst, elem.scalar_ty())?;
            is(vec, Ty::V128)
        }
        Inst::VecAnyTrue { dst, vec } => {
            is(dst, Ty::I64)?;
            is(vec, Ty::V128)
        }
        Inst::VecFirstTrue { dst, mask, .. } => {
            is(dst, Ty::I64)?;
            is(mask, Ty::V128)
        }
        Inst::VecExt { dst, lo, hi, amt } => {
            need(amt < 16, "no such byte")?;
            all(&[dst, lo, hi], Ty::V128)
        }
        Inst::VecTbl { dst, table, idx } => all(&[dst, table, idx], Ty::V128),
    }
}

fn term_types(f: &SsaFn, t: &Terminator) -> Result<(), String> {
    let is = |v: Val, want: Ty| {
        let have = f.val_ty(v);
        if same_reg(have, want) { Ok(()) } else { Err(format!("v{} is {have:?}, not {want:?}", v.0)) }
    };
    match *t {
        Terminator::BrIf { cond, .. } => is(cond, Ty::I8),
        Terminator::BrICmp { ty, lhs, rhs, .. } => is(lhs, ty).and(is(rhs, ty)),
        Terminator::BrICmpImm { ty, lhs, .. } => is(lhs, ty),
        Terminator::Switch { val, ty, ref cases, .. } => {
            is(val, ty)?;
            let mut keys: Vec<u64> = cases.iter().map(|c| c.0 & ty.mask_u64()).collect();
            keys.sort_unstable();
            if keys.windows(2).any(|w| w[0] == w[1]) { Err("two cases for one value".into()) } else { Ok(()) }
        }
        Terminator::Ret(ref vals) => abi(f, vals, None),
        Terminator::TailCall { target, ref args } => {
            if let CallTarget::Indirect(v) = target {
                is(v, Ty::Ptr)?;
            }
            abi(f, args, None)
        }
        Terminator::Jump(_) | Terminator::Trap | Terminator::Unreachable => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(lpad: Option<BlockId>, rets: Vec<(AbiReg, Ty, Val)>) -> Inst {
        Inst::Call(Box::new(CallInfo { target: CallTarget::Ext(0), args: vec![], rets, lpad, lpad_catch: false }))
    }

    fn broken(f: &SsaFn, by: &str) {
        let e = f.verify().expect_err("a broken function");
        assert!(e.contains(by), "{e}");
    }

    #[test]
    fn a_taken_address_needs_the_mark() {
        let mut f = SsaFn::new(0, "f".into());
        let b = f.new_block();
        let slot = f.new_slot(8, 8, 0);
        let dst = f.new_val(Ty::Ptr);
        f.blocks[b.index()].insts.push(Inst::StackAddr { dst, slot, off: 0 });
        assert!(super::escapes(&f).is_err());
        f.slots[slot.index()].escaped = true;
        assert!(super::escapes(&f).is_ok());
    }

    /// `slot = 1; call; slot = 2; call`, both with a landing pad that returns the slot.
    fn flag() -> SsaFn {
        let mut f = SsaFn::new(0, "flag".into());
        let (b0, pad) = (f.new_block(), f.new_block());
        let slot = f.new_slot(8, 8, 0);
        let (one, two, seen) = (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
        f.blocks[0].insts = vec![
            Inst::Const { dst: one, ty: Ty::I64, val: 1 },
            Inst::Const { dst: two, ty: Ty::I64, val: 2 },
            Inst::SlotStore { ty: Ty::I64, slot, off: 0, val: one },
            call(Some(pad), vec![]),
            Inst::SlotStore { ty: Ty::I64, slot, off: 0, val: two },
            call(Some(pad), vec![]),
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![]);
        f.blocks[pad.index()].insts = vec![Inst::SlotLoad { dst: seen, ty: Ty::I64, slot, off: 0 }];
        f.blocks[pad.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, seen)]);
        f
    }

    #[test]
    fn a_landing_pad_sees_what_was_there_at_its_call() {
        let mut f = flag();
        broken(&f, "inside a block");
        f.cut_after_unwinding_calls();
        f.verify().expect("cut");
        assert_eq!(crate::mem2reg::run(&mut f), 1);
        f.verify().expect("promoted");
        // Not one value for both calls: 1 from the first, 2 from the second.
        let phi = &f.blocks[1].phis[0];
        let mut from: Vec<u32> = phi.args.iter().map(|a| a.1.0).collect();
        from.sort_unstable();
        assert_eq!(from, [0, 1], "{phi:?}");
    }

    #[test]
    fn cutting_keeps_phi_arguments_with_their_edges() {
        let mut f = SsaFn::new(0, "cut".into());
        let (b0, pad, end) = (f.new_block(), f.new_block(), f.new_block());
        let (a, r, p, q) = (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
        f.blocks[0].insts = vec![
            Inst::Const { dst: a, ty: Ty::I64, val: 7 },
            call(Some(pad), vec![(AbiReg::Gpr(0), Ty::I64, r)]),
            call(Some(pad), vec![]),
            call(None, vec![]),
        ];
        f.blocks[0].term = Terminator::Jump(end);
        f.blocks[pad.index()].phis = vec![Phi { dst: p, ty: Ty::I64, args: vec![(b0, a)] }];
        f.blocks[pad.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, p)]);
        f.blocks[end.index()].phis = vec![Phi { dst: q, ty: Ty::I64, args: vec![(b0, r)] }];
        f.blocks[end.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, q)]);
        f.cut_after_unwinding_calls();
        f.verify().expect("cut");
        assert_eq!(f.blocks.len(), 5);
        assert_eq!(f.blocks[pad.index()].phis[0].args.len(), 2);
        assert_eq!(f.blocks[end.index()].phis[0].args, [(BlockId(4), r)]);
    }

    #[test]
    fn rules() {
        // A call's result is not there in its landing pad.
        let mut f = SsaFn::new(0, "f".into());
        let (_, pad) = (f.new_block(), f.new_block());
        let r = f.new_val(Ty::I64);
        f.blocks[0].insts = vec![call(Some(pad), vec![(AbiReg::Gpr(0), Ty::I64, r)])];
        f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        f.blocks[pad.index()].term = Terminator::Ret(vec![]);
        f.verify().expect("the result on the way on");
        f.blocks[pad.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        broken(&f, "does not reach");

        // Types, phi arguments, slot bounds.
        let mut f = SsaFn::new(0, "f".into());
        let (b0, b1) = (f.new_block(), f.new_block());
        let slot = f.new_slot(8, 8, 0);
        let (a, b, p) = (f.new_val(Ty::I32), f.new_val(Ty::I64), f.new_val(Ty::I64));
        f.blocks[0].insts =
            vec![Inst::Const { dst: a, ty: Ty::I32, val: 1 }, Inst::Const { dst: b, ty: Ty::I64, val: 1 }];
        f.blocks[0].term = Terminator::Jump(b1);
        f.blocks[1].phis = vec![Phi { dst: p, ty: Ty::I64, args: vec![(b0, b)] }];
        f.blocks[1].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, p)]);
        f.verify().expect("fine");
        let good = f.clone();
        f.blocks[1].phis[0].args[0].1 = a;
        broken(&f, "with argument");
        f = good.clone();
        f.blocks[1].phis[0].args.clear();
        broken(&f, "no argument");
        f = good.clone();
        f.blocks[0].insts.push(Inst::SlotStore { ty: Ty::I64, slot, off: 4, val: b });
        broken(&f, "outside its slot");
        f = good.clone();
        f.blocks[1].insts = vec![Inst::SlotStore { ty: Ty::I64, slot, off: 0, val: a }];
        broken(&f, "not I64");
        f = good;
        f.blocks[0].insts.swap(0, 1);
        f.verify().expect("fine in any order");
        f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Fpr(0), Ty::I64, b)]);
        broken(&f, "cannot go in");
    }
}
