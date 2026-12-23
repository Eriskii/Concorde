//! Post-regalloc x86_64 peephole optimizer (`peep::run`).
//!
//! Runs after `x64::regalloc::allocate` on physical-register `X64Func`:
//! - Pass 1 (per-block local):
//!   - Deletes `Nop` and self-moves (`Mov(r, r)`), plus immediately reversed `Mov(a, b); Mov(b, a)`.
//!   - Eliminates redundant `MovImm` when the destination GPR already holds the exact constant.
//!   - Canonicalizes `CmpImm(r, 0)` -> `Test(r, r)` (1 byte shorter, sets identical ZF/SF/PF/CF=0/OF=0,
//!     and macro-fuses with `Jcc` on Intel/AMD).
//!   - Eliminates redundant `Test(r, r)` immediately after flag-setting `Alu`/`AluImm` feeding `Jcc`/`SetCc`/`CMov`
//!     (enabling hardware macro-fusion of `sub r, 1; jne loop` into 1 uop!).
//!   - Eliminates no-op `AluImm(Add|Sub|Or|Xor, 0)` and `ShiftImm(0)` when flags are not read by the next inst.
//!   - Performs intra-block private `[rsp]` `X64Mem::Spill` store-to-load forwarding and redundant spill reload
//!     elimination (`Store(Spill(o), r) ... Load(d, Spill(o))` -> `Mov(d, r)` or deleted if `d == r`).
//! - Pass 2 (CFG cleanup):
//!   - Threads empty `Jmp(t)` trampoline blocks (cycle-guarded).
//!   - Removes fallthrough `Jmp(bi + 1)` and inverts `Jcc(cc, bi + 1); Jmp(other)` -> `Jcc(cc.invert(), other)`.

use concorde_cpu::FxMap;

use super::mir::{
    X64AluOp, X64Cc, X64Func, X64Inst, X64Mem, X64MemSize, X64Reg, X64RegClass,
};

/// True if `inst` consumes EFLAGS set by an earlier instruction.
#[inline]
fn reads_flags(inst: &X64Inst) -> bool {
    matches!(
        inst,
        X64Inst::Jcc { .. }
            | X64Inst::JmpFcc { .. }
            | X64Inst::SetCc { .. }
            | X64Inst::SetFcc { .. }
            | X64Inst::CMov { .. }
            | X64Inst::AdcSbb { .. }
    )
}

/// True if `Alu`/`AluImm` with `op` sets every flag needed by `cc` identically to `test dst, dst` (`ZF, SF, OF=0, CF=0`).
#[inline]
fn alu_flags_cover_cc(op: X64AluOp, cc: X64Cc) -> bool {
    match op {
        // Bitwise `and`/`or`/`xor` always clear OF=0, CF=0 and set ZF/SF/PF identically to `test dst, dst`.
        X64AluOp::And | X64AluOp::Or | X64AluOp::Xor => true,
        // `add`/`sub` set ZF and SF identically to `test dst, dst` (OF/CF reflect arithmetic overflow/carry).
        X64AluOp::Add | X64AluOp::Sub => matches!(cc, X64Cc::E | X64Cc::Ne | X64Cc::S | X64Cc::Ns),
    }
}

/// Returns the `X64Cc` consumed by `inst` if it is a single flag-consumer (`Jcc`/`SetCc`/`CMov`).
#[inline]
fn consumed_cc(inst: &X64Inst) -> Option<X64Cc> {
    match *inst {
        X64Inst::Jcc { cc, .. } | X64Inst::SetCc { cc, .. } | X64Inst::CMov { cc, .. } => Some(cc),
        _ => None,
    }
}

/// Invalidate cached GPR/XMM state for all registers defined or clobbered by `inst`.
fn invalidate_state(
    inst: &X64Inst,
    const_gprs: &mut [Option<(u64, bool)>; 16],
    spill_cache: &mut FxMap<i32, (X64Reg, X64MemSize)>,
) {
    let mut gpr_mask = inst.clobber_gpr_mask();
    let mut xmm_mask = inst.clobber_xmm_mask();

    let is_xmm_def = matches!(
        inst,
        X64Inst::Mov { class: X64RegClass::Xmm, .. }
            | X64Inst::FltBin { .. }
            | X64Inst::FltUn { .. }
            | X64Inst::IntToFlt { .. }
            | X64Inst::FpCvt { .. }
            | X64Inst::MovGprXmm { to_xmm: true, .. }
            | X64Inst::Load { size: X64MemSize::F32 | X64MemSize::F64 | X64MemSize::V128, .. }
            | X64Inst::VecSplat { .. }
            | X64Inst::VecBin { .. }
            | X64Inst::VecUn { .. }
            | X64Inst::VecBsl { .. }
            | X64Inst::VecExtract { elem: crate::ir::VecElem::F32 | crate::ir::VecElem::F64, .. }
            | X64Inst::VecInsert { .. }
            | X64Inst::VecReduceAdd { elem: crate::ir::VecElem::F32 | crate::ir::VecElem::F64, .. }
    );

    if let X64Inst::Call { ret_gpr_mask, ret_xmm_mask, .. } = *inst {
        gpr_mask |= ret_gpr_mask;
        xmm_mask |= ret_xmm_mask;
    } else if let X64Inst::ParCopy(moves) = inst {
        for m in moves {
            if m.dst.is_phys() {
                match m.class {
                    X64RegClass::Gpr => gpr_mask |= 1 << m.dst.phys_num(),
                    X64RegClass::Xmm => xmm_mask |= 1 << m.dst.phys_num(),
                }
            }
        }
    } else {
        inst.for_each_def(|d| {
            if d.is_phys() {
                if is_xmm_def {
                    xmm_mask |= 1 << d.phys_num();
                } else {
                    gpr_mask |= 1 << d.phys_num();
                }
            }
        });
    }

    for r in 0..16u8 {
        if (gpr_mask & (1 << r)) != 0 {
            const_gprs[r as usize] = None;
        }
    }
    if gpr_mask != 0 || xmm_mask != 0 {
        spill_cache.retain(|_, &mut (reg, sz)| {
            if !reg.is_phys() {
                return false;
            }
            let bit = 1u16 << reg.phys_num();
            match sz.class() {
                X64RegClass::Gpr => (gpr_mask & bit) == 0,
                X64RegClass::Xmm => (xmm_mask & bit) == 0,
            }
        });
    }
}

/// Runs post-regalloc x86_64 peepholes on `mf`.
pub fn run(mf: &mut X64Func) {
    // ---- Pass 1: Local per-block cleanup, flag fusion & private spill forwarding ----
    for blk in &mut mf.blocks {
        let old = std::mem::take(&mut blk.insts);
        let n_old = old.len();
        let mut out: Vec<X64Inst> = Vec::with_capacity(n_old);
        let mut const_gprs: [Option<(u64, bool)>; 16] = [None; 16];
        // Maps private `[rsp + off]` spill slot offset -> `(holding_phys_reg, size)`.
        let mut spill_cache: FxMap<i32, (X64Reg, X64MemSize)> = FxMap::default();

        for idx in 0..n_old {
            let mut inst = old[idx].clone();
            let next_reads_flags = old.get(idx + 1).is_some_and(reads_flags);

            // 1. Delete `Nop` and self-moves (`Mov(r, r)`).
            if matches!(inst, X64Inst::Nop) {
                continue;
            }
            if let X64Inst::Mov { dst, src, .. } = inst
                && dst == src
            {
                continue;
            }
            // Delete immediately reversed move (`Mov(a, b); Mov(b, a)`).
            if let X64Inst::Mov { dst, src, class } = inst
                && let Some(&X64Inst::Mov { dst: pd, src: ps, class: pc }) = out.last()
                && pc == class
                && pd == src
                && ps == dst
            {
                continue;
            }

            // 2. Delete no-op `AluImm(Add|Sub|Or|Xor, 0)` and `ShiftImm(0)` when flags are dead.
            if !next_reads_flags {
                match inst {
                    X64Inst::AluImm { dst, is64: true, op, lhs, imm: 0 }
                        if dst == lhs && matches!(op, X64AluOp::Add | X64AluOp::Sub | X64AluOp::Or | X64AluOp::Xor) =>
                    {
                        continue;
                    }
                    X64Inst::ShiftImm { dst, is64: true, lhs, amt: 0, .. } if dst == lhs => {
                        continue;
                    }
                    _ => {}
                }
            }

            // 3. Delete redundant `MovImm` when `dst` already holds the exact constant (and flags are dead).
            if let X64Inst::MovImm { dst, is64, val } = inst
                && dst.is_phys()
                && !next_reads_flags
            {
                let norm = if is64 { val } else { val & 0xFFFF_FFFF };
                if let Some((prev_v, prev_64)) = const_gprs[dst.phys_num() as usize]
                    && prev_v == norm
                    && (prev_64 == is64 || norm <= u32::MAX as u64)
                {
                    continue;
                }
            }

            // 4. Canonicalize `CmpImm(lhs, 0)` -> `Test(lhs, lhs)` (identical flags, shorter, macro-fuses with Jcc).
            if let X64Inst::CmpImm { is64, lhs, imm: 0 } = inst {
                inst = X64Inst::Test { is64, lhs, rhs: lhs };
            }

            // 5. Eliminate redundant `Test(r, r)` immediately after matching flag-setting `Alu`/`AluImm`,
            //    unlocking macro-fused `sub r, 1; jne loop` (1 uop on Intel/AMD)!
            if let X64Inst::Test { is64, lhs, rhs } = inst
                && lhs == rhs
                && let Some(next_inst) = old.get(idx + 1)
                && let Some(cc) = consumed_cc(next_inst)
                && !old.get(idx + 2).is_some_and(reads_flags)
            {
                let redundant = match out.last() {
                    Some(&X64Inst::Alu { dst, is64: a64, op, .. })
                    | Some(&X64Inst::AluImm { dst, is64: a64, op, .. }) => {
                        dst == lhs && a64 == is64 && alu_flags_cover_cc(op, cc)
                    }
                    _ => false,
                };
                if redundant {
                    continue;
                }
            }

            // 6. Private `[rsp]` spill slot store-to-load forwarding & redundant reload elimination.
            if let X64Inst::Load { dst, size, mem: X64Mem::Spill { off } } = inst
                && dst.is_phys()
                && matches!(size, X64MemSize::U64 | X64MemSize::F32 | X64MemSize::F64 | X64MemSize::V128)
                && let Some(&(cached, csz)) = spill_cache.get(&off)
                && csz == size
            {
                if cached == dst {
                    continue;
                }
                inst = X64Inst::Mov { dst, src: cached, class: size.class() };
            }

            // Update tracked state for emitted instruction.
            invalidate_state(&inst, &mut const_gprs, &mut spill_cache);
            match inst {
                X64Inst::MovImm { dst, is64, val } if dst.is_phys() => {
                    let norm = if is64 { val } else { val & 0xFFFF_FFFF };
                    const_gprs[dst.phys_num() as usize] = Some((norm, is64));
                }
                X64Inst::Mov { dst, src, class: X64RegClass::Gpr } if dst.is_phys() && src.is_phys() => {
                    const_gprs[dst.phys_num() as usize] = const_gprs[src.phys_num() as usize];
                }
                X64Inst::Store { src, size, mem: X64Mem::Spill { off } } if src.is_phys() => {
                    let sz_bytes = size.bytes() as i32;
                    spill_cache.retain(|&o, &mut (_, s)| o + s.bytes() as i32 <= off || off + sz_bytes <= o);
                    spill_cache.insert(off, (src, size));
                }
                X64Inst::Load { dst, size, mem: X64Mem::Spill { off } } if dst.is_phys() => {
                    spill_cache.insert(off, (dst, size));
                }
                _ => {}
            }

            out.push(inst);
        }

        blk.insts = out;
    }

    // ---- Pass 2: Trampoline threading, fallthrough `Jmp` removal & `Jcc; Jmp` inversion ----
    let nb = mf.blocks.len();
    if nb <= 1 {
        return;
    }

    // Identify pure `Jmp(target)` trampoline blocks (`bi > 0`, 1 instruction).
    let mut tramp: Vec<Option<u32>> = vec![None; nb];
    for (bi, blk) in mf.blocks.iter().enumerate() {
        if bi > 0
            && blk.insts.len() == 1
            && let X64Inst::Jmp(t) = blk.insts[0]
            && t as usize != bi
        {
            tramp[bi] = Some(t);
        }
    }
    let resolve_tramp = |mut t: u32| -> u32 {
        for _ in 0..8 {
            if let Some(nt) = tramp.get(t as usize).copied().flatten() {
                if nt == t {
                    break;
                }
                t = nt;
            } else {
                break;
            }
        }
        t
    };

    for bi in 0..nb {
        for inst in &mut mf.blocks[bi].insts {
            match inst {
                X64Inst::Jmp(t) | X64Inst::Jcc { target: t, .. } | X64Inst::JmpFcc { target: t, .. } => {
                    *t = resolve_tramp(*t);
                }
                X64Inst::JmpTable { targets, .. } => {
                    for t in targets {
                        *t = resolve_tramp(*t);
                    }
                }
                _ => {}
            }
        }

        let next_bb = (bi + 1) as u32;
        // Invert `Jcc(cc, bi + 1); Jmp(other)` -> `Jcc(cc.invert(), other)`.
        let len = mf.blocks[bi].insts.len();
        if len >= 2
            && let X64Inst::Jcc { cc, target } = mf.blocks[bi].insts[len - 2]
            && let X64Inst::Jmp(other) = mf.blocks[bi].insts[len - 1]
            && target == next_bb
            && other != next_bb
        {
            mf.blocks[bi].insts[len - 2] = X64Inst::Jcc { cc: cc.invert(), target: other };
            mf.blocks[bi].insts.pop();
        }
        // Drop redundant fallthrough `Jmp(bi + 1)`.
        if let Some(&X64Inst::Jmp(t)) = mf.blocks[bi].insts.last()
            && t == next_bb
        {
            mf.blocks[bi].insts.pop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x64::mir::{RAX, RCX, RDX, X64Block};

    fn make_func(blocks: Vec<X64Block>) -> X64Func {
        X64Func {
            func_id: 0,
            blocks,
            vreg_class: vec![],
            vreg_hint: vec![],
            slots: vec![],
            slot_offs: vec![],
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            has_fp: false,
            frameless: true,
        }
    }

    #[test]
    fn peep_fuses_sub_test_jcc_forwards_spills_and_drops_fallthrough() {
        let mut mf = make_func(vec![
            X64Block {
                insts: vec![
                    X64Inst::MovImm { dst: X64Reg::phys(RAX), is64: true, val: 42 },
                    X64Inst::MovImm { dst: X64Reg::phys(RAX), is64: true, val: 42 }, // redundant -> deleted
                    X64Inst::Mov { dst: X64Reg::phys(RAX), src: X64Reg::phys(RAX), class: X64RegClass::Gpr }, // self -> deleted
                    X64Inst::Store { src: X64Reg::phys(RAX), size: X64MemSize::U64, mem: X64Mem::Spill { off: 8 } },
                    X64Inst::Load { dst: X64Reg::phys(RCX), size: X64MemSize::U64, mem: X64Mem::Spill { off: 8 } }, // -> Mov(RCX, RAX)
                    X64Inst::Jmp(1), // fallthrough -> deleted
                ],
                succs: vec![1],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block {
                insts: vec![
                    X64Inst::AluImm {
                        dst: X64Reg::phys(RDX),
                        is64: true,
                        op: X64AluOp::Sub,
                        lhs: X64Reg::phys(RDX),
                        imm: 1,
                    },
                    X64Inst::CmpImm { is64: true, lhs: X64Reg::phys(RDX), imm: 0 }, // -> Test -> deleted after Sub!
                    X64Inst::Jcc { cc: X64Cc::Ne, target: 1 },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ],
                succs: vec![1],
                loop_depth: 1,
                is_cold: false,
            },
        ]);

        run(&mut mf);
        assert_eq!(
            mf.blocks[0].insts.iter().filter(|i| matches!(i, X64Inst::MovImm { .. })).count(),
            1,
            "redundant MovImm must be eliminated: {:?}",
            mf.blocks[0].insts
        );
        assert!(
            mf.blocks[0].insts.iter().any(|i| matches!(
                i,
                X64Inst::Mov { dst, src, class: X64RegClass::Gpr }
                    if *dst == X64Reg::phys(RCX) && *src == X64Reg::phys(RAX)
            )),
            "private spill load must forward to reg Mov: {:?}",
            mf.blocks[0].insts
        );
        assert!(
            !mf.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::Jmp(_))),
            "fallthrough Jmp(1) must be deleted"
        );
        assert!(
            !mf.blocks[1].insts.iter().any(|i| matches!(i, X64Inst::CmpImm { .. } | X64Inst::Test { .. })),
            "Sub + CmpImm(#0) + Jcc(Ne) must fuse to Sub + Jcc(Ne): {:?}",
            mf.blocks[1].insts
        );
    }
}
