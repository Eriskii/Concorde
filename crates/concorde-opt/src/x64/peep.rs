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
    RSP, X64AluOp, X64Cc, X64Func, X64Inst, X64Mem, X64MemSize, X64Reg, X64RegClass, X64ShiftOp,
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
    zext32_gprs: &mut u16,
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
            | X64Inst::VecConst { .. }
            | X64Inst::VecSplat { .. }
            | X64Inst::VecBin { .. }
            | X64Inst::VecUn { .. }
            | X64Inst::VecBsl { .. }
            | X64Inst::VecBlendv { .. }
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

    *zext32_gprs &= !gpr_mask;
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

/// True if `inst` produces a GPR result guaranteed to have upper 32 bits (`63..32`) all zero.
#[inline]
fn inst_defines_zext32(inst: &X64Inst) -> Option<u8> {
    match *inst {
        X64Inst::MovImm { dst, is64, val } if dst.is_phys() && (!is64 || val <= u32::MAX as u64) => {
            Some(dst.phys_num())
        }
        X64Inst::Alu { dst, is64: false, .. }
        | X64Inst::AluImm { dst, is64: false, .. }
        | X64Inst::AluMem { dst, is64: false, .. }
        | X64Inst::Imul { dst, is64: false, .. }
        | X64Inst::ImulImm { dst, is64: false, .. }
        | X64Inst::ShiftImm { dst, is64: false, .. }
        | X64Inst::ShiftCl { dst, is64: false, .. }
        | X64Inst::Unary { dst, is64: false, .. }
        | X64Inst::AdcSbb { dst, is64: false, .. }
        | X64Inst::CMov { dst, is64: false, .. }
        | X64Inst::SetCc { dst, .. }
        | X64Inst::SetFcc { dst, .. }
        | X64Inst::Extend { dst, signed: false, .. }
        | X64Inst::Load { dst, size: X64MemSize::U8 | X64MemSize::U16 | X64MemSize::U32, .. }
        | X64Inst::MovGprXmm { dst, is64: false, to_xmm: false, .. }
        | X64Inst::AtomicCas { dst_ok: dst, .. }
            if dst.is_phys() =>
        {
            Some(dst.phys_num())
        }
        X64Inst::AluImm { dst, is64: true, op: X64AluOp::And, imm, .. } if dst.is_phys() && imm >= 0 => {
            Some(dst.phys_num())
        }
        _ => None,
    }
}

/// True if `inst` never modifies RFLAGS (`sub r, N; <inst>; jne` can sink `sub` past `<inst>` safely!).
#[inline]
fn preserves_flags(inst: &X64Inst) -> bool {
    matches!(
        inst,
        X64Inst::Mov { .. }
            | X64Inst::Lea { .. }
            | X64Inst::Load { .. }
            | X64Inst::Store { .. }
            | X64Inst::MovGprXmm { .. }
            | X64Inst::FltBin { .. }
            | X64Inst::FltUn { .. }
            | X64Inst::FpCvt { .. }
            | X64Inst::VecConst { .. }
            | X64Inst::VecSplat { .. }
            | X64Inst::VecBin { .. }
            | X64Inst::VecUn { .. }
            | X64Inst::VecBsl { .. }
            | X64Inst::VecBlendv { .. }
            | X64Inst::VecExtract { .. }
            | X64Inst::VecInsert { .. }
            | X64Inst::GlobalAddr { .. }
    ) || matches!(inst, X64Inst::MovImm { val, .. } if *val != 0)
}

/// True if `inst` reads or writes physical GPR `r` (either explicitly or via implicit clobbers).
fn inst_touches_gpr(inst: &X64Inst, r: u8) -> bool {
    if (inst.clobber_gpr_mask() & (1u16 << r)) != 0 {
        return true;
    }
    let mut hit = false;
    let target = X64Reg::phys(r);
    inst.for_each_use(|u| {
        if u == target {
            hit = true;
        }
    });
    inst.for_each_def(|d| {
        if d == target {
            hit = true;
        }
    });
    hit
}

/// Sinks a matching `AluImm(Sub|Add|And|Or|Xor, r, imm)` past flag-preserving independent instructions immediately
/// before `Test(r, r); Jcc(E|Ne, target)` and deletes `Test(r, r)` to unlock macro-fused `sub r, N; jne loop`!
fn fuse_sink_sub_jcc(insts: &mut Vec<X64Inst>) {
    let n = insts.len();
    if n < 3 {
        return;
    }
    let test_idx = if n >= 3
        && matches!(insts[n - 1], X64Inst::Jmp(_) | X64Inst::Ret { .. })
        && matches!(insts[n - 2], X64Inst::Jcc { cc: X64Cc::E | X64Cc::Ne, .. })
        && matches!(insts[n - 3], X64Inst::Test { lhs, rhs, .. } if lhs == rhs && lhs.is_phys())
    {
        n - 3
    } else if matches!(insts[n - 1], X64Inst::Jcc { cc: X64Cc::E | X64Cc::Ne, .. })
        && matches!(insts[n - 2], X64Inst::Test { lhs, rhs, .. } if lhs == rhs && lhs.is_phys())
    {
        n - 2
    } else {
        return;
    };
    let (X64Inst::Test { is64, lhs, .. }, X64Inst::Jcc { cc, .. }) = (insts[test_idx].clone(), insts[test_idx + 1].clone())
    else {
        return;
    };
    let r = lhs.phys_num();
    let lo = test_idx.saturating_sub(8);
    let mut cand = None;
    for k in (lo..test_idx).rev() {
        match insts[k] {
            X64Inst::AluImm { dst, is64: a64, op, lhs: al, .. }
                if dst == lhs && al == lhs && a64 == is64 && alu_flags_cover_cc(op, cc) =>
            {
                cand = Some(k);
                break;
            }
            _ => {
                if !preserves_flags(&insts[k]) || inst_touches_gpr(&insts[k], r) {
                    break;
                }
            }
        }
    }
    if let Some(k) = cand {
        // Rotate `insts[k]` right into `test_idx - 1` and remove `Test` at `test_idx`!
        insts[k..test_idx].rotate_left(1);
        insts.remove(test_idx);
    }
}

/// Runs post-regalloc x86_64 peepholes on `mf`.
pub fn run(mf: &mut X64Func) {
    // ---- Pass 1: Local per-block cleanup, 3-op `Lea` folding, `zext32` elision, flag fusion & spill forwarding ----
    for blk in &mut mf.blocks {
        let old = std::mem::take(&mut blk.insts);
        let n_old = old.len();
        let mut out: Vec<X64Inst> = Vec::with_capacity(n_old);
        let mut const_gprs: [Option<(u64, bool)>; 16] = [None; 16];
        let mut zext32_gprs: u16 = 0;
        // Maps private `[rsp + off]` spill slot offset -> `(holding_phys_reg, size)`.
        let mut spill_cache: FxMap<i32, (X64Reg, X64MemSize)> = FxMap::default();

        for idx in 0..n_old {
            let mut inst = old[idx].clone();
            let next_reads_flags = old.get(idx + 1).is_some_and(reads_flags);

            // 1. Delete `Nop`, self-moves (`Mov(r, r)`), and no-op `Lea(r, [r + 0])`.
            if matches!(inst, X64Inst::Nop) {
                continue;
            }
            if let X64Inst::Mov { dst, src, .. } = inst
                && dst == src
            {
                continue;
            }
            if let X64Inst::Lea { dst, mem: X64Mem::BaseDisp { base, disp: 0 } } = inst
                && dst == base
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

            // 1.05. Fold `Lea(d, ...) + AluImm(d, Add|Sub, d, imm)` / `Lea(d, BaseDisp) + Alu(d, Add, d, r)` when flags dead!
            if !next_reads_flags
                && let Some(&X64Inst::Lea { dst: pd, mem: pmem }) = out.last()
                && pd.is_phys()
            {
                let folded_mem = match (pmem, &inst) {
                    (
                        X64Mem::BaseDisp { base, disp: d1 },
                        &X64Inst::AluImm { dst, is64: true, op: X64AluOp::Add, lhs, imm: d2 },
                    ) if dst == pd && lhs == pd => d1.checked_add(d2).map(|disp| X64Mem::BaseDisp { base, disp }),
                    (
                        X64Mem::BaseDisp { base, disp: d1 },
                        &X64Inst::AluImm { dst, is64: true, op: X64AluOp::Sub, lhs, imm: d2 },
                    ) if dst == pd && lhs == pd => d1.checked_sub(d2).map(|disp| X64Mem::BaseDisp { base, disp }),
                    (
                        X64Mem::Sib { base, idx, scale, disp: d1 },
                        &X64Inst::AluImm { dst, is64: true, op: X64AluOp::Add, lhs, imm: d2 },
                    ) if dst == pd && lhs == pd => {
                        d1.checked_add(d2).map(|disp| X64Mem::Sib { base, idx, scale, disp })
                    }
                    (
                        X64Mem::Sib { base, idx, scale, disp: d1 },
                        &X64Inst::AluImm { dst, is64: true, op: X64AluOp::Sub, lhs, imm: d2 },
                    ) if dst == pd && lhs == pd => {
                        d1.checked_sub(d2).map(|disp| X64Mem::Sib { base, idx, scale, disp })
                    }
                    (
                        X64Mem::BaseDisp { base, disp: d1 },
                        &X64Inst::Alu { dst, is64: true, op: X64AluOp::Add, lhs, rhs },
                    ) if dst == pd && lhs == pd && rhs.is_phys() && rhs != pd && rhs != X64Reg::phys(RSP) => {
                        Some(X64Mem::Sib { base, idx: rhs, scale: 1, disp: d1 })
                    }
                    _ => None,
                };
                if let Some(mem) = folded_mem {
                    out.pop();
                    inst = X64Inst::Lea { dst: pd, mem };
                }
            }

            // 1.1. Collapse 2-instruction `Mov(d, s); Add/Sub/Shl1(d, ...)` into 1-instruction 3-op `Lea` when flags dead!
            if !next_reads_flags
                && let Some(&X64Inst::Mov { dst: pd, src: ps, class: X64RegClass::Gpr }) = out.last()
                && pd.is_phys()
                && ps.is_phys()
                && pd != ps
                && ps != X64Reg::phys(RSP)
            {
                let lea_mem = match inst {
                    X64Inst::AluImm { dst, is64: true, op: X64AluOp::Add, lhs, imm } if dst == pd && lhs == pd => {
                        Some(X64Mem::BaseDisp { base: ps, disp: imm })
                    }
                    X64Inst::AluImm { dst, is64: true, op: X64AluOp::Sub, lhs, imm }
                        if dst == pd && lhs == pd && imm.checked_neg().is_some() =>
                    {
                        Some(X64Mem::BaseDisp { base: ps, disp: -imm })
                    }
                    X64Inst::Alu { dst, is64: true, op: X64AluOp::Add, lhs, rhs }
                        if dst == pd && lhs == pd && rhs.is_phys() && rhs != pd && rhs != X64Reg::phys(RSP) =>
                    {
                        Some(X64Mem::Sib { base: ps, idx: rhs, scale: 1, disp: 0 })
                    }
                    X64Inst::ShiftImm { dst, is64: true, op: X64ShiftOp::Shl, lhs, amt: 1 }
                        if dst == pd && lhs == pd =>
                    {
                        Some(X64Mem::Sib { base: ps, idx: ps, scale: 1, disp: 0 })
                    }
                    _ => None,
                };
                if let Some(mem) = lea_mem {
                    out.pop();
                    inst = X64Inst::Lea { dst: pd, mem };
                }
            }

            // 1.2. Eliminate redundant 32->64 zero-extension (`mov r32, r32`) when `src` is already zero-extended!
            if let X64Inst::Extend { dst, src_bits: 32, signed: false, src, .. } = inst
                && dst.is_phys()
                && src.is_phys()
                && (zext32_gprs & (1u16 << src.phys_num())) != 0
            {
                if dst == src {
                    continue;
                }
                inst = X64Inst::Mov { dst, src, class: X64RegClass::Gpr };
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

            // 3. Delete redundant `MovImm` when `dst` already holds the exact constant (and share 10-byte `movabs`
            //    from another live physical GPR already holding the exact 64-bit constant!).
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
                let is_movabs = is64 && norm > u32::MAX as u64 && ((norm as i64) < i32::MIN as i64 || (norm as i64) > i32::MAX as i64);
                if is_movabs
                    && let Some(holder) = (0..16u8).find(|&r| {
                        r != dst.phys_num() && const_gprs[r as usize] == Some((norm, true))
                    })
                {
                    inst = X64Inst::Mov { dst, src: X64Reg::phys(holder), class: X64RegClass::Gpr };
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

            // Capture `zext32` source state before invalidating `dst`.
            let mov_src_zext = match inst {
                X64Inst::Mov { dst, src, class: X64RegClass::Gpr } if dst.is_phys() && src.is_phys() => {
                    Some((dst.phys_num(), (zext32_gprs & (1u16 << src.phys_num())) != 0))
                }
                _ => None,
            };

            // Update tracked state for emitted instruction.
            invalidate_state(&inst, &mut const_gprs, &mut zext32_gprs, &mut spill_cache);
            if let Some((d, is_z)) = mov_src_zext {
                if is_z {
                    zext32_gprs |= 1u16 << d;
                }
            } else if let Some(d) = inst_defines_zext32(&inst) {
                zext32_gprs |= 1u16 << d;
            }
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

        fuse_sink_sub_jcc(&mut out);
        blk.insts = out;
    }

    // ---- Pass 2: Trampoline threading, dead-trampoline pruning, backedge inlining & fallthrough removal ----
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
    }

    // Count incoming references (including landing pads and fallthroughs!) to prune unreachable pure trampolines
    // and safely inline single-pred hot backedge trampolines!
    let mut pred_cnt = vec![0u32; nb];
    pred_cnt[0] = 1;
    for bi in 0..nb {
        let mut falls = true;
        for inst in &mf.blocks[bi].insts {
            match inst {
                X64Inst::Jmp(t) => {
                    if (*t as usize) < nb {
                        pred_cnt[*t as usize] += 1;
                    }
                    falls = false;
                }
                X64Inst::Jcc { target: t, .. } | X64Inst::JmpFcc { target: t, .. } => {
                    if (*t as usize) < nb {
                        pred_cnt[*t as usize] += 1;
                    }
                }
                X64Inst::JmpTable { targets, .. } => {
                    for &t in targets {
                        if (t as usize) < nb {
                            pred_cnt[t as usize] += 1;
                        }
                    }
                    falls = false;
                }
                X64Inst::Call { lpad: Some(lp), .. } => {
                    if (*lp as usize) < nb {
                        pred_cnt[*lp as usize] += 1;
                    }
                }
                X64Inst::Ret { .. } | X64Inst::TailCall { .. } | X64Inst::Trap => {
                    falls = false;
                }
                _ => {}
            }
        }
        if falls && bi + 1 < nb {
            pred_cnt[bi + 1] += 1;
        }
    }
    for bi in 1..nb {
        if pred_cnt[bi] == 0 && tramp[bi].is_some() {
            mf.blocks[bi].insts.clear();
        }
    }

    for bi in 0..nb {
        let next_bb = ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty()).map(|k| k as u32);
        let len = mf.blocks[bi].insts.len();
        // Inline small single-pred hot backedge trampoline (`Jcc(cc, tr); Jmp(exit)` where `exit == next_bb` and
        // `tr` is `<1..4 moves>; Jmp(hdr)` with `hdr <= bi`) -> `Jcc(cc.invert(), exit); <moves>; Jmp(hdr)`!
        if len >= 2
            && let Some(nbb) = next_bb
            && let X64Inst::Jcc { cc, target: tr } = mf.blocks[bi].insts[len - 2]
            && let X64Inst::Jmp(exit) = mf.blocks[bi].insts[len - 1]
            && exit == nbb
            && (tr as usize) < nb
            && (tr as usize) > bi
            && pred_cnt[tr as usize] == 1
            && mf.blocks[tr as usize].insts.len() >= 2
            && mf.blocks[tr as usize].insts.len() <= 5
            && let Some(&X64Inst::Jmp(hdr)) = mf.blocks[tr as usize].insts.last()
            && (hdr as usize) <= bi
            && !mf.blocks[tr as usize].insts.iter().any(X64Inst::is_call_like)
        {
            let mut body = std::mem::take(&mut mf.blocks[tr as usize].insts);
            body.pop(); // remove trailing `Jmp(hdr)`
            mf.blocks[bi].insts[len - 2] = X64Inst::Jcc { cc: cc.invert(), target: exit };
            mf.blocks[bi].insts.pop(); // remove `Jmp(exit)`
            mf.blocks[bi].insts.extend(body);
            mf.blocks[bi].insts.push(X64Inst::Jmp(hdr));
            continue;
        }
        // Invert `Jcc(cc, next_bb); Jmp(other)` -> `Jcc(cc.invert(), other)`.
        if len >= 2
            && let Some(nbb) = next_bb
            && let X64Inst::Jcc { cc, target } = mf.blocks[bi].insts[len - 2]
            && let X64Inst::Jmp(other) = mf.blocks[bi].insts[len - 1]
            && target == nbb
            && other != nbb
        {
            mf.blocks[bi].insts[len - 2] = X64Inst::Jcc { cc: cc.invert(), target: other };
            mf.blocks[bi].insts.pop();
        }
        // Drop redundant fallthrough `Jmp(next_bb)`.
        if let Some(nbb) = next_bb
            && let Some(&X64Inst::Jmp(t)) = mf.blocks[bi].insts.last()
            && t == nbb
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

    #[test]
    fn wave74_peep_lea_fold_zext32_elision_and_sink_sub_jcc() {
        let mut mf = make_func(vec![X64Block {
            insts: vec![
                // `Mov(RCX, RAX); Add(RCX, 16)` -> single `Lea(RCX, [RAX + 16])`
                X64Inst::Mov { dst: X64Reg::phys(RCX), src: X64Reg::phys(RAX), class: X64RegClass::Gpr },
                X64Inst::AluImm { dst: X64Reg::phys(RCX), is64: true, op: X64AluOp::Add, lhs: X64Reg::phys(RCX), imm: 16 },
                // 32-bit add already zero-extends RDX -> redundant `Extend(32, false)` deleted!
                X64Inst::AluImm { dst: X64Reg::phys(RDX), is64: false, op: X64AluOp::Add, lhs: X64Reg::phys(RDX), imm: 5 },
                X64Inst::Extend { dst: X64Reg::phys(RDX), dst_64: true, src_bits: 32, signed: false, src: X64Reg::phys(RDX) },
                // `Sub(RAX, 4)` separated from `Test(RAX, RAX); Jcc(Ne)` by flag-preserving `Lea` -> sinks & deletes `Test`!
                X64Inst::AluImm { dst: X64Reg::phys(RAX), is64: true, op: X64AluOp::Sub, lhs: X64Reg::phys(RAX), imm: 4 },
                X64Inst::Lea { dst: X64Reg::phys(RCX), mem: X64Mem::BaseDisp { base: X64Reg::phys(RCX), disp: 64 } },
                X64Inst::Test { is64: true, lhs: X64Reg::phys(RAX), rhs: X64Reg::phys(RAX) },
                X64Inst::Jcc { cc: X64Cc::Ne, target: 0 },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ],
            succs: vec![0],
            loop_depth: 1,
            is_cold: false,
        }]);
        run(&mut mf);
        let insts = &mf.blocks[0].insts;
        assert!(
            matches!(insts[0], X64Inst::Lea { dst, mem: X64Mem::BaseDisp { base, disp: 16 } }
                if dst == X64Reg::phys(RCX) && base == X64Reg::phys(RAX)),
            "Mov+AddImm must fold into 1-insn Lea: {insts:?}"
        );
        assert!(
            !insts.iter().any(|i| matches!(i, X64Inst::Extend { .. })),
            "redundant 32->64 Extend after 32-bit AluImm must be deleted: {insts:?}"
        );
        assert!(
            !insts.iter().any(|i| matches!(i, X64Inst::Test { .. })),
            "Sub must sink past Lea and delete Test before Jcc(Ne): {insts:?}"
        );
    }
}
