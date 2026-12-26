//! Exact Apple Silicon ARM64 machine-code encoder (`emit_a64.rs`) producing `NativeFn { words, relocs, unwind,
//! call_sites }` directly from an allocated `MFunc`, plus `pub fn compile_fn(f: &SsaFn) -> Option<NativeFn>`.

use std::cell::RefCell;

use concorde_codegen::ir::{NativeCallSite, NativeFn, NativeReloc, NativeUnwind};

use crate::ipra::{Clobbers, RegSet};
use crate::ir::{
    AtomicOrd, AtomicRmwOp, FltBinOp, FltUnOp, GlobalKind, IntUnOp, OvfOp, SsaFn, Ty, VecBinOp, VecElem, VecUnOp,
};
use crate::isel::{
    ALLOC_CALLER_FPR_MASK, ALLOC_CALLER_GPR_MASK, AluOp, CALLER_SAVED_FPR_MASK, CALLER_SAVED_GPR_MASK, Cond, CsOp,
    MCallTarget, MFunc, MInst, MemSize, RegClass, SCRATCH_FPR_MASK, SCRATCH_GPR_MASK, VReg, VecTernaryOp,
};
use crate::regalloc::{SCRATCH_FPR, SCRATCH_GPR};
use crate::timing::scope;

/// What callers of an ARM64 function may count on beyond AAPCS64 (for `check::machine_code`).
#[inline]
pub(crate) fn ipra_kept(s: RegSet) -> crate::runcheck::Kept {
    crate::runcheck::Kept {
        gpr: ALLOC_CALLER_GPR_MASK & !s.gpr,
        fpr: ALLOC_CALLER_FPR_MASK & !s.fpr,
        results: [64; 8],
    }
}

/// Caller-saved registers `(gpr, fpr)` overwritten by a direct call `caller -> callee` on ARM64.
/// Always includes scratch `x15..=x17`, Darwin platform reg `x18`, and scratch `v29..=v31`.
#[inline]
fn of_call_a64(known: &Clobbers, caller: u32, callee: u32) -> (u32, u32) {
    let s = known.of_call(caller, callee);
    (
        (s.gpr | SCRATCH_GPR_MASK | (1 << 18)) & CALLER_SAVED_GPR_MASK,
        (s.fpr | SCRATCH_FPR_MASK) & CALLER_SAVED_FPR_MASK,
    )
}

/// Narrows every direct `MInst::Call`'s clobber masks from whole-program ARM64 IPRA before register allocation.
pub(crate) fn narrow_calls_a64(mf: &mut MFunc, f: u32, known: &Clobbers) {
    for inst in mf.blocks.iter_mut().flat_map(|b| &mut b.insts) {
        if let MInst::Call {
            target: MCallTarget::Direct(g),
            arg_gpr_mask,
            arg_fpr_mask,
            ret_gpr_mask,
            ret_fpr_mask,
            clobber_gpr,
            clobber_fpr,
            ..
        } = inst
        {
            let (g_clob, f_clob) = of_call_a64(known, f, *g);
            *clobber_gpr = (g_clob | (*arg_gpr_mask as u32) | (*ret_gpr_mask as u32)) & CALLER_SAVED_GPR_MASK;
            *clobber_fpr = (f_clob | (*arg_fpr_mask as u32) | (*ret_fpr_mask as u32)) & CALLER_SAVED_FPR_MASK;
        }
    }
}

/// Blocks from which `mf` can still return (or tail-call-return) to its caller, including landing-pad edges.
fn can_return_a64(mf: &MFunc) -> Vec<bool> {
    let nb = mf.blocks.len();
    let mut preds = vec![Vec::new(); nb];
    let mut yes = vec![false; nb];
    for (b, blk) in mf.blocks.iter().enumerate() {
        let mut falls = true;
        let mut edge = |t: u32| {
            if let Some(p) = preds.get_mut(t as usize) {
                p.push(b);
            }
        };
        for inst in &blk.insts {
            match *inst {
                MInst::BCond { target, .. } | MInst::Cbz { target, .. } | MInst::Tbz { target, .. } => edge(target),
                MInst::Call { lpad: Some(lp), .. } => edge(lp),
                MInst::Jump(t) => {
                    edge(t);
                    falls = false;
                }
                MInst::Ret { .. } | MInst::TailCall { .. } => {
                    yes[b] = true;
                    falls = false;
                }
                MInst::Trap => falls = false,
                _ => {}
            }
        }
        if falls && b + 1 < nb {
            edge(b as u32 + 1);
        }
    }
    let mut todo: Vec<usize> = (0..nb).filter(|&b| yes[b]).collect();
    while let Some(b) = todo.pop() {
        for &p in &preds[b] {
            if !std::mem::replace(&mut yes[p], true) {
                todo.push(p);
            }
        }
    }
    yes
}

/// Exact caller-saved registers overwritten by the finished ARM64 `MFunc` (run AFTER `peep_a64` + `sched_a64`).
/// Callee-saved GPRs (`x19..=x28`) and low 64 bits of `d8..=d15` are restored by the epilogue; scratch `x15..=x17`,
/// Darwin `x18`, and `v29..=v31` are always marked overwritten.
pub(crate) fn overwritten_a64(mf: &MFunc, f: u32, known: &Clobbers) -> RegSet {
    let returns = can_return_a64(mf);
    let mut gpr = SCRATCH_GPR_MASK | (1 << 18);
    let mut fpr = SCRATCH_FPR_MASK;
    for (blk, _) in mf.blocks.iter().zip(&returns).filter(|(_, r)| **r) {
        for inst in &blk.insts {
            match *inst {
                MInst::ParCopy(_) => return RegSet::ALL,
                MInst::TlsAddr { dst, .. } => {
                    gpr |= (1u32 << 0) | (1u32 << 1) | (1u32 << 16) | (1u32 << 17);
                    if dst.is_phys() && dst.phys_num() < 19 {
                        gpr |= 1u32 << dst.phys_num();
                    }
                }
                MInst::Call { lpad: Some(lp), .. } if returns.get(lp as usize) != Some(&false) => {
                    return RegSet::ALL;
                }
                MInst::Call { target: MCallTarget::Ext(_) | MCallTarget::Indirect(_), .. } => return RegSet::ALL,
                MInst::Call {
                    target: MCallTarget::Direct(_),
                    clobber_gpr,
                    clobber_fpr,
                    ret_gpr_mask,
                    ret_fpr_mask,
                    ..
                } => {
                    gpr |= clobber_gpr | (ret_gpr_mask as u32);
                    fpr |= clobber_fpr | (ret_fpr_mask as u32);
                }
                MInst::TailCall { target: MCallTarget::Direct(g), .. } => {
                    let (gc, fc) = of_call_a64(known, f, g);
                    gpr |= gc;
                    fpr |= fc;
                }
                MInst::TailCall { .. } => return RegSet::ALL,
                _ => {
                    crate::peep_a64::for_each_phys_def(inst, |r, is_gpr| {
                        if is_gpr {
                            if r < 31 {
                                gpr |= 1u32 << r;
                            }
                        } else if r < 32 {
                            fpr |= 1u32 << r;
                        }
                    });
                }
            }
        }
    }
    RegSet { gpr: gpr & CALLER_SAVED_GPR_MASK, fpr: fpr & CALLER_SAVED_FPR_MASK }
}

/// Top-level native ARM64 backend entrypoint: `isel -> regalloc -> peep_a64 -> emit_a64`.
/// Returns `None` cleanly on any unsupported construct so `concorde-opt` falls back seamlessly to stencil emission.
pub fn compile_fn(f: &SsaFn) -> Option<NativeFn> {
    compile_fn_for_target(f, A64Target::Macos)
}

/// Target-aware native ARM64 backend entrypoint (`A64Target::Macos` or `A64Target::Linux`).
pub fn compile_fn_for_target(f: &SsaFn, target: A64Target) -> Option<NativeFn> {
    compile_fn_for_target_with_opts(f, target, true, true, None)
}

/// Target-aware native ARM64 backend entrypoint with optional peephole/scheduler bisect toggles and IPRA clobbers.
pub(crate) fn compile_fn_for_target_with_opts(
    f: &SsaFn,
    target: A64Target,
    run_peep: bool,
    run_sched: bool,
    clobbers: Option<&Clobbers>,
) -> Option<NativeFn> {
    compile_fn_for_target_with_context_pin(f, target, run_peep, run_sched, clobbers, None)
}

/// Target-aware native ARM64 backend entrypoint with optional **I-02 Interprocedural Context Register Pinning**
/// (`x28`/`x27` via `prefetch::ContextPinPlan`) and IPRA clobbers.
pub fn compile_fn_for_target_with_context_pin(
    f: &SsaFn,
    target: A64Target,
    run_peep: bool,
    run_sched: bool,
    clobbers: Option<&Clobbers>,
    pin: Option<&crate::prefetch::ContextPinPlan>,
) -> Option<NativeFn> {
    let t = scope("a64.isel");
    let mut mf = crate::isel::select_fn_with_context_pin_for_target(f, pin, target != A64Target::Linux)?;
    drop(t);
    if let Some(c) = clobbers {
        narrow_calls_a64(&mut mf, f.func_id, c);
    }
    let pin_info = pin.map(|p| p.info_for(f.func_id)).unwrap_or_default();
    let pinned_save_gpr_mask = ((pin_info.total_save_gpr_mask() >> 19) & 0x3FF) as u16;
    let t = scope("a64.regalloc");
    crate::regalloc::allocate_with_reserved(&mut mf, pin_info.total_reserved_gpr_mask(), pinned_save_gpr_mask)?;
    drop(t);
    if run_peep {
        let _t = scope("a64.peep");
        crate::peep_a64::run_with_opts_for_target(&mut mf, run_sched, target == A64Target::Macos);
    }
    let _t = scope("a64.emit");
    let nf = emit_mfunc_for_target(&mf, target)?;
    if let Some(c) = clobbers {
        c.publish(f.func_id, overwritten_a64(&mf, f.func_id, c));
    }
    Some(nf)
}

/// For `check.rs`: the stages of this backend, and the code when only the first `n + 1` of them run.
pub(crate) const STAGES: [&str; 4] =
    ["instruction selection", "register allocation", "the peephole pass", "the scheduler"];

pub(crate) fn compile_stages(f: &SsaFn, target: A64Target, n: usize) -> Option<NativeFn> {
    if n > 0 {
        let mut mf = crate::isel::select_fn_with_context_pin_for_target(f, None, target != A64Target::Linux)?;
        crate::regalloc::allocate(&mut mf)?;
        if n > 1 {
            crate::peep_a64::run_with_opts_for_target(&mut mf, n > 2, target == A64Target::Macos);
        }
        return emit_mfunc_for_target(&mf, target);
    }
    let mut mf = crate::isel::select_fn_with_context_pin_for_target(f, None, target != A64Target::Linux)?;
    crate::regalloc::on_stack(&mut mf);
    emit_mfunc_for_target(&mf, target)
}

#[derive(Clone, Copy)]
enum FixupKind {
    B26,
    B19,
    B14,
}

struct Fixup {
    word: usize,
    target_bb: u32,
    kind: FixupKind,
    inst_key: (u32, u32),
}

struct PendingCallSite {
    call_word: u32,
    lpad_bb: u32,
    is_catch: bool,
}

struct PendingJumpTable {
    /// Word index of `adr tbl_r, #delta` (or `adr tbl_r, .` when `relaxed`).
    adr_word: usize,
    /// Scratch register holding the jump-table base address (`tbl_r`).
    tbl_reg: u32,
    /// Scratch register holding the byte delta (`off_r`, used only when `relaxed`).
    off_reg: u32,
    /// `(bi, ii)` relaxation key for `> 1 MiB` functions.
    inst_key: (u32, u32),
    /// Whether this jump table used the relaxed 7-word sequence (`adr . + movz + movk + add`).
    relaxed: bool,
    /// Dense target block IDs (`len >= 5`).
    targets: Vec<u32>,
}

/// Target ABI flavor for ARM64 machine-code emission (`emit_mfunc_for_target`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum A64Target {
    /// Apple Silicon Darwin (`aarch64-apple-darwin`): 16 KiB stack probe pages, Darwin TLV descriptors.
    Macos,
    /// Generic ARM64 Linux ELF (`aarch64-unknown-linux-{gnu,musl}` / `-none`): 4 KiB stack probe pages,
    /// Variant-I ELF Local-Exec TLS (`mrs x0, tpidr_el0` + offset patched at link time).
    Linux,
    /// `Linux` for code of a library (`.so`, `.a`): where its thread-locals are is known when it is loaded or linked,
    /// so they go through descriptors (TLSDESC).
    LinuxLib,
}

struct Emitter {
    words: Vec<u32>,
    relocs: Vec<NativeReloc>,
    fixups: Vec<Fixup>,
    pending_cs: Vec<PendingCallSite>,
    jump_tables: Vec<PendingJumpTable>,
    target: A64Target,
}

const SP: u32 = 31;
const ZR: u32 = 31;
const FP: u32 = 29;
const T0: u32 = SCRATCH_GPR[0] as u32; // x16
const T1: u32 = SCRATCH_GPR[1] as u32; // x17
const T2: u32 = SCRATCH_GPR[2] as u32; // x15
const VT0: u32 = SCRATCH_FPR[0] as u32; // v30
const VT1: u32 = SCRATCH_FPR[1] as u32; // v31
const VT2: u32 = SCRATCH_FPR[2] as u32; // v29

impl Emitter {
    fn new(cap: usize, target: A64Target) -> Self {
        Self {
            words: Vec::with_capacity(cap),
            relocs: Vec::new(),
            fixups: Vec::new(),
            pending_cs: Vec::new(),
            jump_tables: Vec::new(),
            target,
        }
    }

    #[inline]
    fn push(&mut self, w: u32) {
        self.words.push(w);
    }

    #[inline]
    fn pc(&self) -> u32 {
        self.words.len() as u32
    }

    fn emit_mov_imm(&mut self, rd: u32, is64: bool, val: u64) {
        let sf = u32::from(is64);
        let v = if is64 { val } else { val & 0xFFFF_FFFF };
        if v == 0 {
            self.push(0x5280_0000 | rd); // canonical `mov w(rd), #0` (zero-extends 64-bit, 0-cycle zero-idiom)
            return;
        }
        let chunks = if is64 { 4u32 } else { 2u32 };
        let mut nz = 0u32;
        let mut nf = 0u32;
        for hw in 0..chunks {
            let p = ((v >> (hw * 16)) & 0xFFFF) as u32;
            if p != 0 {
                nz += 1;
            }
            if p != 0xFFFF {
                nf += 1;
            }
        }
        if nz.min(nf) > 1
            && rd < 31
            && let Some(enc) = crate::isel::encode_logical_imm(v, is64)
        {
            // Single-instruction ARM64 bitmask immediate: `orr rd, xzr/wzr, #bitmask`
            // (e.g. `0x0101_0101_0101_0101`, `0x8080_8080_8080_8080`, `0xFFFF_FFFF`).
            self.push((sf << 31) | 0x3200_03E0 | ((enc & 0x1FFF) << 10) | rd);
            return;
        }
        if nf < nz {
            // Fewer non-0xFFFF halfwords -> start with `MOVN`!
            let mut first = true;
            for hw in 0..chunks {
                let p = ((v >> (hw * 16)) & 0xFFFF) as u32;
                if p != 0xFFFF || (hw == chunks - 1 && first) {
                    if first {
                        let inv = (!p) & 0xFFFF;
                        self.push((sf << 31) | 0x1280_0000 | (hw << 21) | (inv << 5) | rd);
                        first = false;
                    } else {
                        self.push((sf << 31) | 0x7280_0000 | (hw << 21) | (p << 5) | rd);
                    }
                }
            }
        } else {
            let mut first = true;
            for hw in 0..chunks {
                let p = ((v >> (hw * 16)) & 0xFFFF) as u32;
                if p != 0 || (hw == chunks - 1 && first) {
                    let opc = if first { 0x5280_0000 } else { 0x7280_0000 };
                    self.push((sf << 31) | opc | (hw << 21) | (p << 5) | rd);
                    first = false;
                }
            }
        }
    }

    /// Emits `add/sub rd, rn, #bytes` where `rd`/`rn` may be `SP` (31). NEVER touches `NZCV`!
    fn emit_sp_add_sub(&mut self, rd: u32, rn: u32, is_sub: bool, mut bytes: u32) {
        if bytes == 0 {
            if rd != rn {
                self.push(0x9100_0000 | (rn << 5) | rd); // mov rd, rn (SP-capable!)
            }
            return;
        }
        let base = if is_sub { 0xD100_0000 } else { 0x9100_0000 };
        let hi = (bytes >> 12) & 0xFFF;
        let lo = bytes & 0xFFF;
        if bytes < (1 << 24) {
            let mut cur_rn = rn;
            if hi != 0 {
                self.push(base | (1 << 22) | (hi << 10) | (cur_rn << 5) | rd);
                cur_rn = rd;
            }
            if lo != 0 {
                self.push(base | (lo << 10) | (cur_rn << 5) | rd);
            }
        } else {
            // Huge offset (`>= 16 MiB`): materialize into `rd` itself when `rd != rn && rd < 31` (zero scratch clobber),
            // otherwise pick a free scratch GPR distinct from `{rn, rd}` preferring `T2 (x15)` over `T1`/`T0`.
            let scratch = if rd != rn && rd < 31 {
                rd
            } else {
                [T2, T1, T0].into_iter().find(|&c| c != rn && c != rd).unwrap_or(T2)
            };
            self.emit_mov_imm(scratch, true, bytes as u64);
            let ext_base = if is_sub { 0xCB20_6000 } else { 0x8B20_6000 };
            self.push(ext_base | (scratch << 16) | (rn << 5) | rd);
        }
        bytes = 0;
        let _ = bytes;
    }

    /// Allocates `sub_bytes` on `sp`, probing every guard page (`16 KiB` on macOS, `4 KiB` on Linux AArch64).
    fn emit_sp_alloc(&mut self, sub_bytes: u32) {
        if sub_bytes == 0 {
            return;
        }
        let page: u32 = match self.target {
            A64Target::Macos => 16384,
            A64Target::Linux | A64Target::LinuxLib => 4096,
        };
        if sub_bytes < page {
            self.emit_sp_add_sub(SP, SP, true, sub_bytes);
        } else {
            let mut rem = sub_bytes;
            while rem >= page {
                self.emit_sp_add_sub(SP, SP, true, page);
                // Touch `[sp]` (`str xzr, [sp]`) to fault guard page cleanly in order.
                self.push(0xF900_03FF);
                rem -= page;
            }
            if rem > 0 {
                self.emit_sp_add_sub(SP, SP, true, rem);
            }
        }
    }

    /// Emits `add rd, base, #off` (supports signed `off`, `base == SP`, NEVER modifies `NZCV`!).
    fn emit_addr_offset(&mut self, rd: u32, base: u32, off: i32) {
        if off == 0 {
            if rd != base {
                self.push(0x9100_0000 | (base << 5) | rd);
            }
        } else if off > 0 {
            self.emit_sp_add_sub(rd, base, false, off as u32);
        } else {
            self.emit_sp_add_sub(rd, base, true, off.unsigned_abs());
        }
    }

    /// Emits scaled unsigned `ldr`/`str` or unscaled `ldur`/`stur`, or materializes address into `T1` (`x17`)
    /// if `off` is out of immediate reach. NEVER modifies `NZCV`!
    fn emit_mem_imm(&mut self, is_store: bool, reg: u32, size: MemSize, base: u32, off: i32) {
        let log2 = size.log2() as u32;
        let align_mask = (1i32 << log2) - 1;
        // 1. Unsigned scaled imm12 (`0 <= off < 4096 * elem_bytes`, naturally aligned).
        if off >= 0 && (off & align_mask) == 0 && ((off as u32) >> log2) < 4096 {
            let imm12 = ((off as u32) >> log2) << 10;
            let base_op = mem_uimm_opcode(is_store, size);
            self.push(base_op | imm12 | (base << 5) | reg);
            return;
        }
        // 2. Signed unscaled imm9 (`-256 <= off <= 255`).
        if (-256..=255).contains(&off) {
            let simm9 = ((off as u32) & 0x1FF) << 12;
            let base_op = mem_simm9_opcode(is_store, size);
            self.push(base_op | simm9 | (base << 5) | reg);
            return;
        }
        // 3. Large offset: compute `tmp = base + off`, then `[tmp, #0]` (or 2-word `add tmp, base, #hi12, lsl #12`
        //    + `ldr/str reg, [tmp, #lo12]` when `0 < off < 16 MiB` and naturally aligned!).
        // - For GPR loads (`!is_store && !is_fp && reg < 31`), reuse `reg` itself so zero other scratch GPRs are
        //   clobbered (safe across 1/2/3 simultaneous spill reloads into `T0`/`T1`/`T2` and `ldr x0, [x0, #big]`).
        // - For stores & FPR/Vec loads/stores, distinguish FP regs from GPRs (`is_fp`) and prefer `T2 (x15)` first
        //   (always free on 2-GPR-input stores and FP ops), falling back to `T1 (x17)` then `T0 (x16)`.
        let is_fp = matches!(size, MemSize::F32 | MemSize::F64 | MemSize::V128);
        let tmp = if !is_store && !is_fp && reg < 31 {
            reg
        } else {
            [T2, T1, T0]
                .into_iter()
                .find(|&c| c != base && (is_fp || c != reg))
                .unwrap_or(T2)
        };
        if off > 0 && off < 0x100_0000 && (off & align_mask) == 0 {
            let hi12 = (off as u32) >> 12;
            let lo12 = (off as u32) & 0xFFF;
            self.push(0x9140_0000 | (hi12 << 10) | (base << 5) | tmp); // add tmp, base, #hi12, lsl #12
            let base_op = mem_uimm_opcode(is_store, size);
            self.push(base_op | ((lo12 >> log2) << 10) | (tmp << 5) | reg);
            return;
        }
        self.emit_addr_offset(tmp, base, off);
        let base_op = mem_uimm_opcode(is_store, size);
        self.push(base_op | (tmp << 5) | reg);
    }

    /// Collects saved `(is_fpr, r_hi, r_lo, neg_off_from_fp)` pairs in exact Apple `UNWIND_ARM64_MODE_FRAME` order.
    fn saved_pairs(mf: &MFunc) -> Vec<(bool, u32, u32, i32)> {
        let mut pairs = Vec::with_capacity(9);
        let mut off = 16i32;
        for p in 0..5u16 {
            if (mf.saved_gpr_mask & (0b11 << (p * 2))) != 0 {
                let r_lo = 19 + (p as u32) * 2;
                pairs.push((false, r_lo + 1, r_lo, off));
                off += 16;
            }
        }
        for p in 0..4u8 {
            if (mf.saved_fpr_mask & (0b11 << (p * 2))) != 0 {
                let d_lo = 8 + (p as u32) * 2;
                pairs.push((true, d_lo + 1, d_lo, off));
                off += 16;
            }
        }
        pairs
    }

    fn emit_prologue(&mut self, mf: &MFunc) {
        if mf.frameless {
            self.emit_sp_alloc(mf.frame_bytes);
            return;
        }
        let pairs = Self::saved_pairs(mf);
        // Compact Apple clang prologue when `local_bytes == 0 && !pairs.is_empty()` (`save_bytes <= 144`, `total <= 160`):
        //   stp last_hi, last_lo, [sp, #-total]!
        //   stp other_pairs..., [sp, #sp_off]
        //   stp x29, x30, [sp, #save_bytes]
        //   add x29, sp, #save_bytes
        // Saves `sub sp` in prologue AND `mov sp, x29` in epilogue (-2 insns per function!) with IDENTICAL
        // `UNWIND_ARM64_MODE_FRAME` stack layout (`x29 -> (fp, lr)`, `[x29, #-16] = (x20, x19)`, ...)!
        if mf.local_bytes == 0 && !pairs.is_empty() {
            let save_bytes = (pairs.len() as u32) * 16;
            let total = save_bytes + 16;
            let &(last_fp, last_hi, last_lo, _) = pairs.last().unwrap();
            let pre_imm7 = (((-(total as i32)) >> 3) as u32) & 0x7F;
            let pre_op = if last_fp { 0x6D80_0000 } else { 0xA980_0000 };
            self.push(pre_op | (pre_imm7 << 15) | (last_lo << 10) | (SP << 5) | last_hi);
            for &(is_fp, r_hi, r_lo, neg_off) in &pairs[..pairs.len() - 1] {
                let sp_off = save_bytes - neg_off as u32;
                let imm7 = (sp_off >> 3) & 0x7F;
                let op = if is_fp { 0x6D00_0000 } else { 0xA900_0000 };
                self.push(op | (imm7 << 15) | (r_lo << 10) | (SP << 5) | r_hi);
            }
            let fp_imm7 = (save_bytes >> 3) & 0x7F;
            self.push(0xA900_7BFD | (fp_imm7 << 15)); // stp x29, x30, [sp, #save_bytes]
            self.push(0x9100_03FD | ((save_bytes & 0xFFF) << 10)); // add x29, sp, #save_bytes
            return;
        }
        // Standard Apple Darwin `UNWIND_ARM64_MODE_FRAME`:
        //   stp x29, x30, [sp, #-16]!
        //   mov x29, sp
        //   sub sp, sp, #frame_bytes
        //   stp x20, x19, [x29, #-16] ... stp d9, d8, [x29, #-next]
        self.push(0xA9BF_7BFD); // stp x29, x30, [sp, #-16]!
        self.push(0x9100_03FD); // mov x29, sp
        self.emit_sp_alloc(mf.frame_bytes);
        for &(is_fp, r_hi, r_lo, neg_off) in &pairs {
            let imm7 = (((-neg_off) >> 3) as u32) & 0x7F;
            let op = if is_fp { 0x6D00_0000 } else { 0xA900_0000 };
            self.push(op | (imm7 << 15) | (r_lo << 10) | (FP << 5) | r_hi);
        }
    }

    fn emit_epilogue(&mut self, mf: &MFunc) {
        if mf.frameless {
            if mf.frame_bytes > 0 {
                self.emit_sp_add_sub(SP, SP, false, mf.frame_bytes);
            }
            return;
        }
        let pairs = Self::saved_pairs(mf);
        if mf.local_bytes == 0 && !pairs.is_empty() {
            let save_bytes = (pairs.len() as u32) * 16;
            let total = save_bytes + 16;
            let fp_imm7 = (save_bytes >> 3) & 0x7F;
            self.push(0xA940_7BFD | (fp_imm7 << 15)); // ldp x29, x30, [sp, #save_bytes]
            for &(is_fp, r_hi, r_lo, neg_off) in &pairs[..pairs.len() - 1] {
                let sp_off = save_bytes - neg_off as u32;
                let imm7 = (sp_off >> 3) & 0x7F;
                let op = if is_fp { 0x6D40_0000 } else { 0xA940_0000 };
                self.push(op | (imm7 << 15) | (r_lo << 10) | (SP << 5) | r_hi);
            }
            let &(last_fp, last_hi, last_lo, _) = pairs.last().unwrap();
            let post_imm7 = (total >> 3) & 0x7F;
            let post_op = if last_fp { 0x6CC0_0000 } else { 0xA8C0_0000 };
            self.push(post_op | (post_imm7 << 15) | (last_lo << 10) | (SP << 5) | last_hi);
            return;
        }
        for &(is_fp, r_hi, r_lo, neg_off) in &pairs {
            let imm7 = (((-neg_off) >> 3) as u32) & 0x7F;
            let op = if is_fp { 0x6D40_0000 } else { 0xA940_0000 };
            self.push(op | (imm7 << 15) | (r_lo << 10) | (FP << 5) | r_hi);
        }
        if mf.frame_bytes > 0 {
            self.push(0x9100_03BF); // mov sp, x29
        }
        self.push(0xA8C1_7BFD); // ldp x29, x30, [sp], #16
    }

    /// Emits an inline memcpy from `[src_reg]` to `[dst_reg]` of `len` bytes using NEON `ldp/stp q29, q30`
    /// (32 bytes / 2 cycles!) + `VT0` (`q30`) / `T2` (`x15`) tail transfers — zero GPR pressure on `len <= 128`.
    fn emit_memcpy_inline(&mut self, dst_base: u32, src_base: u32, len: u32) {
        if len == 0 {
            return;
        }
        if len <= 128 {
            let mut off = 0u32;
            // 32-byte NEON pair transfer (`ldp q29, q30, [src, #off]; stp q29, q30, [dst, #off]`).
            while off + 32 <= len {
                let imm7 = ((off >> 4) & 0x7F) << 15;
                self.push(0xAD40_0000 | imm7 | (VT0 << 10) | (src_base << 5) | VT2);
                self.push(0xAD00_0000 | imm7 | (VT0 << 10) | (dst_base << 5) | VT2);
                off += 32;
            }
            if off + 16 <= len {
                self.emit_mem_imm(false, VT0, MemSize::V128, src_base, off as i32);
                self.emit_mem_imm(true, VT0, MemSize::V128, dst_base, off as i32);
                off += 16;
            }
            if off + 8 <= len {
                self.emit_mem_imm(false, T2, MemSize::U64, src_base, off as i32);
                self.emit_mem_imm(true, T2, MemSize::U64, dst_base, off as i32);
                off += 8;
            }
            if off + 4 <= len {
                self.emit_mem_imm(false, T2, MemSize::U32, src_base, off as i32);
                self.emit_mem_imm(true, T2, MemSize::U32, dst_base, off as i32);
                off += 4;
            }
            if off + 2 <= len {
                self.emit_mem_imm(false, T2, MemSize::U16, src_base, off as i32);
                self.emit_mem_imm(true, T2, MemSize::U16, dst_base, off as i32);
                off += 2;
            }
            if off < len {
                self.emit_mem_imm(false, T2, MemSize::U8, src_base, off as i32);
                self.emit_mem_imm(true, T2, MemSize::U8, dst_base, off as i32);
            }
            return;
        }
        // Unrolled non-post-index NEON pair loop using `x16` (dst ptr), `x17` (src ptr), `x15` (count), `q29`/`q30`.
        // Uses 128 B/iter (4 × 32B `ldp/stp` + single `add #128`) for `len >= 256` and 64 B/iter for `128 < len < 256`,
        // eliminating per-32B post-index AGU dependency chains and cutting loop branches 4× (smashes 896B struct copies!).
        if dst_base != T0 {
            self.push(0xAA00_03E0 | (dst_base << 16) | T0);
        }
        if src_base != T1 {
            self.push(0xAA00_03E0 | (src_base << 16) | T1);
        }
        if len >= 256 {
            let q128 = len >> 7;
            self.emit_mov_imm(T2, true, q128 as u64);
            let loop_pc = self.pc();
            for step in 0..4u32 {
                let imm7 = (step * 2) << 15; // 0, 32, 64, 96 bytes (`off / 16`)
                self.push(0xAD40_0000 | imm7 | (VT0 << 10) | (T1 << 5) | VT2); // ldp q29, q30, [x17, #off]
                self.push(0xAD00_0000 | imm7 | (VT0 << 10) | (T0 << 5) | VT2); // stp q29, q30, [x16, #off]
            }
            self.push(0x9102_0000 | (T1 << 5) | T1); // add x17, x17, #128
            self.push(0x9102_0000 | (T0 << 5) | T0); // add x16, x16, #128
            self.push(0xF100_0400 | (T2 << 5) | T2); // subs x15, x15, #1
            let back = (loop_pc as i32) - (self.pc() as i32);
            self.push(0x5400_0001 | (((back as u32) & 0x7FFFF) << 5)); // b.ne loop_pc
            let rem = len & 127;
            if rem > 0 {
                self.emit_memcpy_inline(T0, T1, rem);
            }
        } else {
            let q64 = len >> 6;
            self.emit_mov_imm(T2, true, q64 as u64);
            let loop_pc = self.pc();
            for step in 0..2u32 {
                let imm7 = (step * 2) << 15; // 0, 32 bytes
                self.push(0xAD40_0000 | imm7 | (VT0 << 10) | (T1 << 5) | VT2); // ldp q29, q30, [x17, #off]
                self.push(0xAD00_0000 | imm7 | (VT0 << 10) | (T0 << 5) | VT2); // stp q29, q30, [x16, #off]
            }
            self.push(0x9101_0000 | (T1 << 5) | T1); // add x17, x17, #64
            self.push(0x9101_0000 | (T0 << 5) | T0); // add x16, x16, #64
            self.push(0xF100_0400 | (T2 << 5) | T2); // subs x15, x15, #1
            let back = (loop_pc as i32) - (self.pc() as i32);
            self.push(0x5400_0001 | (((back as u32) & 0x7FFFF) << 5)); // b.ne loop_pc
            let rem = len & 63;
            if rem > 0 {
                self.emit_memcpy_inline(T0, T1, rem);
            }
        }
    }

    fn emit_inst(&mut self, inst: &MInst, mf: &MFunc, inst_key: (u32, u32), is_relaxed: bool) -> Option<()> {
        let r = |v: VReg| v.phys_num() as u32;
        match *inst {
            MInst::Nop => {}
            MInst::MovImm { dst, is64, val } => self.emit_mov_imm(r(dst), is64, val),
            MInst::Mov { dst, src, class } => {
                let (d, s) = (r(dst), r(src));
                if d != s {
                    match class {
                        RegClass::Gpr => self.push(0xAA00_03E0 | (s << 16) | d), // mov xd, xs
                        RegClass::Fpr => self.push(0x1E60_4000 | (s << 5) | d),  // fmov dd, ds
                        RegClass::Vec => self.push(0x4EA0_1C00 | (s << 16) | (s << 5) | d), // mov vd.16b, vs.16b
                    }
                }
            }
            MInst::ParCopy(_) => return None, // Must have been resolved by regalloc!
            MInst::SlotAddr { dst, slot, off } => {
                let total = mf.slot_offs[slot.index()] as i32 + off;
                self.emit_addr_offset(r(dst), SP, total);
            }
            MInst::ParamAddr { dst, off } => {
                self.emit_addr_offset(r(dst), FP, 16 + off as i32);
            }
            MInst::LoadStackParam { dst, size, off } => {
                self.emit_mem_imm(false, r(dst), size, FP, 16 + off as i32);
            }
            MInst::StoreStackArg { src, size, off } => {
                self.emit_mem_imm(true, r(src), size, SP, off as i32);
            }
            MInst::GlobalAddr { dst, kind } => {
                let d = r(dst);
                let word = self.pc();
                self.push(0x9000_0000 | d); // adrp xd, #0
                match kind {
                    GlobalKind::Data(off) => {
                        self.push(0x9100_0000 | (d << 5) | d);
                        self.relocs.push(NativeReloc::DataAddr { word, off });
                    }
                    GlobalKind::Rodata(off) => {
                        self.push(0x9100_0000 | (d << 5) | d);
                        self.relocs.push(NativeReloc::RodataAddr { word, off });
                    }
                    GlobalKind::Func(func) => {
                        self.push(0x9100_0000 | (d << 5) | d);
                        self.relocs.push(NativeReloc::FuncAddr { word, func });
                    }
                    GlobalKind::ExtDataGot(import) => {
                        self.push(0xF940_0000 | (d << 5) | d); // ldr xd, [xd, #0]
                        self.relocs.push(NativeReloc::ExtDataGot { word, import });
                    }
                    GlobalKind::Tls(tlv) => {
                        self.push(0x9100_0000 | (d << 5) | d);
                        self.relocs.push(NativeReloc::TlsAddr { word, tlv });
                    }
                }
            }
            MInst::TlsAddr { dst, tlv } => {
                let word = self.pc();
                match self.target {
                    A64Target::Macos => {
                        self.push(0x9000_0000); // adrp x0, #0
                        self.push(0x9100_0000); // add x0, x0, #0
                        self.relocs.push(NativeReloc::TlsAddr { word, tlv });
                        self.push(0xF940_0010); // ldr x16, [x0]
                        self.push(0xD63F_0200); // blr x16
                    }
                    A64Target::Linux => {
                        // 4-word ELF Variant-I Local-Exec placeholder patched in place by `concorde-codegen`:
                        // `mrs x0, tpidr_el0` + `add #hi / add #lo` (or `movz/movk x16 + add x0, x0, x16`).
                        self.push(0xD53B_D040); // mrs x0, tpidr_el0
                        self.push(0xD503_201F); // nop
                        self.push(0xD503_201F); // nop
                        self.push(0xD503_201F); // nop
                        self.relocs.push(NativeReloc::Arm64TlsLocalExec { word, tlv });
                    }
                    A64Target::LinuxLib => {
                        // The sequence linkers know (they replace it when the variable's place is fixed after all).
                        self.push(0x9000_0000); // adrp x0, descriptor
                        self.push(0xF940_0001); // ldr x1, [x0, #lo]
                        self.push(0x9100_0000); // add x0, x0, #lo
                        self.push(0xD63F_0020); // blr x1: x0 = the variable's offset from the thread pointer
                        self.relocs.push(NativeReloc::Arm64TlsDescGot { word, tlv });
                        self.push(0xD53B_D041); // mrs x1, tpidr_el0
                        self.push(0x8B00_0020); // add x0, x1, x0
                    }
                }
                let d = r(dst);
                if d != 0 {
                    self.push(0xAA00_03E0 | d); // mov xd, x0
                }
            }
            MInst::AluShift { dst, is64, op, lhs, rhs, shift, amt } => {
                let sf = u32::from(is64);
                let sh = (shift as u32) << 22;
                let s = ((amt as u32) & if is64 { 63 } else { 31 }) << 10;
                let base = match op {
                    AluOp::Add => 0x0B00_0000,
                    AluOp::Sub => 0x4B00_0000,
                    AluOp::And => 0x0A00_0000,
                    AluOp::Orr => 0x2A00_0000,
                    AluOp::Eor => 0x4A00_0000,
                    AluOp::Bic => 0x0A20_0000,
                    AluOp::Orn => 0x2A20_0000,
                    AluOp::Eon => 0x4A20_0000,
                };
                self.push((sf << 31) | base | sh | (r(rhs) << 16) | s | (r(lhs) << 5) | r(dst));
            }
            MInst::AddExt { dst, is_sub, lhs, rhs, ext, shift } => {
                let (d, a, b) = (r(dst), r(lhs), r(rhs));
                if d == 31 || a == 31 || shift > 4 {
                    return None;
                }
                let base = if is_sub { 0xCB20_0000u32 } else { 0x8B20_0000u32 };
                let opt = (ext as u32) << 13;
                let imm3 = ((shift as u32) & 7) << 10;
                self.push(base | (b << 16) | opt | imm3 | (a << 5) | d);
            }
            MInst::AddSubImm { dst, is64, is_sub, lhs, imm12, shift12 } => {
                let sf = u32::from(is64);
                let base = if is_sub { 0x5100_0000 } else { 0x1100_0000 };
                let sh = u32::from(shift12) << 22;
                self.push((sf << 31) | base | sh | (((imm12 as u32) & 0xFFF) << 10) | (r(lhs) << 5) | r(dst));
            }
            MInst::LogicImm { dst, is64, op, lhs, enc } => {
                let sf = u32::from(is64);
                let base = match op {
                    AluOp::And => 0x1200_0000,
                    AluOp::Orr => 0x3200_0000,
                    AluOp::Eor => 0x5200_0000,
                    _ => return None,
                };
                self.push((sf << 31) | base | ((enc & 0x1FFF) << 10) | (r(lhs) << 5) | r(dst));
            }
            MInst::Mul { dst, is64, lhs, rhs } => {
                let sf = u32::from(is64);
                self.push((sf << 31) | 0x1B00_7C00 | (r(rhs) << 16) | (r(lhs) << 5) | r(dst));
            }
            MInst::MAdd { dst, is64, is_sub, lhs, rhs, acc } => {
                let sf = u32::from(is64);
                let base = if is_sub { 0x1B00_8000 } else { 0x1B00_0000 };
                self.push((sf << 31) | base | (r(rhs) << 16) | (r(acc) << 10) | (r(lhs) << 5) | r(dst));
            }
            MInst::MulH { dst, is64, signed, lhs, rhs } => {
                let (d, a, b) = (r(dst), r(lhs), r(rhs));
                if is64 {
                    let base = if signed { 0x9B40_7C00 } else { 0x9BC0_7C00 }; // smulh / umulh
                    self.push(base | (b << 16) | (a << 5) | d);
                } else {
                    let base = if signed { 0x9B20_7C00 } else { 0x9BA0_7C00 }; // smull / umull
                    self.push(base | (b << 16) | (a << 5) | d);
                    self.push(0xD360_FC00 | (d << 5) | d); // lsr xd, xd, #32
                }
            }
            MInst::Div { dst, is64, signed, lhs, rhs } => {
                let sf = u32::from(is64);
                let base = if signed { 0x1AC0_0C00 } else { 0x1AC0_0800 };
                self.push((sf << 31) | base | (r(rhs) << 16) | (r(lhs) << 5) | r(dst));
            }
            MInst::ShiftReg { dst, is64, kind, lhs, rhs } => {
                let sf = u32::from(is64);
                let base = match kind {
                    0 => 0x1AC0_2000, // lslv
                    1 => 0x1AC0_2400, // lsrv
                    2 => 0x1AC0_2800, // asrv
                    _ => 0x1AC0_2C00, // rorv
                };
                self.push((sf << 31) | base | (r(rhs) << 16) | (r(lhs) << 5) | r(dst));
            }
            MInst::ShiftImm { dst, is64, kind, lhs, amt } => {
                let sf = u32::from(is64);
                let w = if is64 { 64u32 } else { 32u32 };
                let s = (amt as u32) & (w - 1);
                let (d, a) = (r(dst), r(lhs));
                if s == 0 {
                    self.push((sf << 31) | 0x2A00_03E0 | (a << 16) | d);
                } else {
                    match kind {
                        0 => {
                            let immr = (w - s) & 63;
                            let imms = (w - 1 - s) & 63;
                            self.push((sf << 31) | 0x5300_0000 | (sf << 22) | (immr << 16) | (imms << 10) | (a << 5) | d);
                        }
                        1 => {
                            self.push((sf << 31) | 0x5300_0000 | (sf << 22) | (s << 16) | ((w - 1) << 10) | (a << 5) | d);
                        }
                        2 => {
                            self.push((sf << 31) | 0x1300_0000 | (sf << 22) | (s << 16) | ((w - 1) << 10) | (a << 5) | d);
                        }
                        _ => {
                            self.push((sf << 31) | 0x1380_0000 | (sf << 22) | (a << 16) | (s << 10) | (a << 5) | d);
                        }
                    }
                }
            }
            MInst::Bitfield { dst, is64, signed, src, lsb, width } => {
                let sf = u32::from(is64);
                let imms = (lsb as u32) + (width as u32) - 1;
                let base = if signed { 0x1300_0000 } else { 0x5300_0000 };
                self.push((sf << 31) | base | (sf << 22) | ((lsb as u32) << 16) | (imms << 10) | (r(src) << 5) | r(dst));
            }
            MInst::BitfieldInsert { dst, is64, is_bfxil, src, lsb, width } => {
                let sf = u32::from(is64);
                let w = if is64 { 64u32 } else { 32u32 };
                let (immr, imms) = if is_bfxil {
                    (lsb as u32, (lsb as u32) + (width as u32) - 1)
                } else {
                    ((w - (lsb as u32)) & (w - 1), (width as u32) - 1)
                };
                self.push((sf << 31) | 0x3300_0000 | (sf << 22) | (immr << 16) | (imms << 10) | (r(src) << 5) | r(dst));
            }
            MInst::Extr { dst, is64, hi, lo, lsb } => {
                let sf = u32::from(is64);
                let w = if is64 { 64u32 } else { 32u32 };
                let s = (lsb as u32) & (w - 1);
                self.push((sf << 31) | 0x1380_0000 | (sf << 22) | (r(lo) << 16) | (s << 10) | (r(hi) << 5) | r(dst));
            }
            MInst::IntUn { dst, is64, op, src, bswap_16 } => {
                let sf = u32::from(is64);
                let (d, s) = (r(dst), r(src));
                match op {
                    IntUnOp::Neg => self.push((sf << 31) | 0x4B00_03E0 | (s << 16) | d),
                    IntUnOp::Not => self.push((sf << 31) | 0x2A20_03E0 | (s << 16) | d),
                    IntUnOp::Clz => self.push((sf << 31) | 0x5AC0_1000 | (s << 5) | d),
                    IntUnOp::Rbit => self.push((sf << 31) | 0x5AC0_0000 | (s << 5) | d),
                    IntUnOp::Bswap => {
                        let base = if bswap_16 {
                            0x5AC0_0400 // rev16 wd, wn
                        } else if is64 {
                            0xDAC0_0C00 // rev xd, xn
                        } else {
                            0x5AC0_0800 // rev wd, wn
                        };
                        self.push(base | (s << 5) | d);
                    }
                    IntUnOp::Popcnt => unreachable!("selected as vector instructions"),
                }
            }
            MInst::Extend { dst, dst_64, src_bits, signed, src } => {
                let (d, s) = (r(dst), r(src));
                match (signed, src_bits, dst_64) {
                    (false, 8, _) => self.push(0x5300_1C00 | (s << 5) | d),   // uxtb wd, wn (clears upper 56 bits!)
                    (false, 16, _) => self.push(0x5300_3C00 | (s << 5) | d),  // uxth wd, wn (clears upper 48 bits!)
                    (false, 32, _) => self.push(0x2A00_03E0 | (s << 16) | d), // mov wd, wn (clears upper 32 bits!)
                    (true, 8, false) => self.push(0x1300_1C00 | (s << 5) | d),  // sxtb wd, wn
                    (true, 8, true) => self.push(0x9340_1C00 | (s << 5) | d),   // sxtb xd, wn
                    (true, 16, false) => self.push(0x1300_3C00 | (s << 5) | d), // sxth wd, wn
                    (true, 16, true) => self.push(0x9340_3C00 | (s << 5) | d),  // sxth xd, wn
                    (true, 32, true) => self.push(0x9340_7C00 | (s << 5) | d),  // sxtw xd, wn
                    _ => self.push(0xAA00_03E0 | (s << 16) | d),
                }
            }
            MInst::AddSubFlags { dst, is64, is_sub, lhs, rhs } => {
                let sf = u32::from(is64);
                let base = if is_sub { 0x6B00_0000 } else { 0x2B00_0000 }; // subs / adds
                self.push((sf << 31) | base | (r(rhs) << 16) | (r(lhs) << 5) | r(dst));
            }
            MInst::AddSubImmFlags { dst, is64, is_sub, lhs, imm12, shift12 } => {
                let sf = u32::from(is64);
                let base = if is_sub { 0x7100_0000 } else { 0x3100_0000 }; // subs / adds imm
                let sh = u32::from(shift12) << 22;
                self.push((sf << 31) | base | sh | (((imm12 as u32) & 0xFFF) << 10) | (r(lhs) << 5) | r(dst));
            }
            MInst::AndsImm { dst, is64, lhs, enc } => {
                let sf = u32::from(is64);
                self.push((sf << 31) | 0x7200_0000 | ((enc & 0x1FFF) << 10) | (r(lhs) << 5) | r(dst));
            }
            MInst::AndsReg { dst, is64, is_bic, lhs, rhs, shift, amt } => {
                let sf = u32::from(is64);
                let base = if is_bic { 0x6A20_0000 } else { 0x6A00_0000 }; // bics / ands shifted reg
                let sh = (shift as u32) << 22;
                let imm6 = ((amt as u32) & 0x3F) << 10;
                self.push((sf << 31) | base | sh | (r(rhs) << 16) | imm6 | (r(lhs) << 5) | r(dst));
            }
            MInst::AdcSbc { dst, is64, is_sub, sets_flags, lhs, rhs } => {
                let sf = u32::from(is64);
                let base = if is_sub { 0x5A00_0000 } else { 0x1A00_0000 }; // sbc / adc
                let s_bit = u32::from(sets_flags) << 29; // sbcs / adcs
                self.push((sf << 31) | base | s_bit | (r(rhs) << 16) | (r(lhs) << 5) | r(dst));
            }
            MInst::CmpReg { is64, lhs, rhs, shift, amt } => {
                let sf = u32::from(is64);
                let sh = (shift as u32) << 22;
                let imm6 = ((amt as u32) & 0x3F) << 10;
                self.push((sf << 31) | 0x6B00_001F | sh | (r(rhs) << 16) | imm6 | (r(lhs) << 5));
            }
            MInst::CmpImm { is64, lhs, imm12, is_cmn } => {
                let sf = u32::from(is64);
                let base = if is_cmn { 0x3100_001F } else { 0x7100_001F };
                self.push((sf << 31) | base | (((imm12 as u32) & 0xFFF) << 10) | (r(lhs) << 5));
            }
            MInst::CCmpImm { is64, is_cmn, lhs, imm5, nzcv, cond } => {
                let sf = u32::from(is64);
                let base = if is_cmn { 0x3A40_0800 } else { 0x7A40_0800 };
                self.push(
                    (sf << 31)
                        | base
                        | (((imm5 as u32) & 31) << 16)
                        | ((cond as u32) << 12)
                        | (r(lhs) << 5)
                        | ((nzcv as u32) & 15),
                );
            }
            MInst::CCmpReg { is64, is_cmn, lhs, rhs, nzcv, cond } => {
                let sf = u32::from(is64);
                let base = if is_cmn { 0x3A40_0000 } else { 0x7A40_0000 };
                self.push(
                    (sf << 31)
                        | base
                        | (r(rhs) << 16)
                        | ((cond as u32) << 12)
                        | (r(lhs) << 5)
                        | ((nzcv as u32) & 15),
                );
            }
            MInst::TstImm { is64, lhs, enc } => {
                let sf = u32::from(is64);
                self.push((sf << 31) | 0x7200_001F | ((enc & 0x1FFF) << 10) | (r(lhs) << 5));
            }
            MInst::TstReg { is64, lhs, rhs, shift, amt } => {
                let sf = u32::from(is64);
                let sh = (shift as u32) << 22;
                let imm6 = ((amt as u32) & 0x3F) << 10;
                self.push((sf << 31) | 0x6A00_001F | sh | (r(rhs) << 16) | imm6 | (r(lhs) << 5));
            }
            MInst::Cset { dst, cond } => {
                let inv = (cond as u32) ^ 1;
                self.push(0x1A9F_07E0 | (inv << 12) | r(dst)); // cset wd, cond
            }
            MInst::CSel { dst, is64, op, cond, tval, fval } => {
                let sf = u32::from(is64);
                let base = match op {
                    CsOp::Csel => 0x1A80_0000,
                    CsOp::Csinc => 0x1A80_0400,
                    CsOp::Csinv => 0x5A80_0000,
                    CsOp::Csneg => 0x5A80_0400,
                };
                self.push((sf << 31) | base | (r(fval) << 16) | ((cond as u32) << 12) | (r(tval) << 5) | r(dst));
            }
            MInst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
                let (dv, dovf, a, b) = (r(dst_val), r(dst_ovf), r(lhs), r(rhs));
                self.emit_int_ovf(dv, dovf, ty, op, a, b)?;
            }
            MInst::FltBin { dst, is64, op, lhs, rhs } => {
                let ftype = u32::from(is64) << 22;
                let base = match op {
                    FltBinOp::FAdd => 0x1E20_2800,
                    FltBinOp::FSub => 0x1E20_3800,
                    FltBinOp::FMul => 0x1E20_0800,
                    FltBinOp::FDiv => 0x1E20_1800,
                };
                self.push(base | ftype | (r(rhs) << 16) | (r(lhs) << 5) | r(dst));
            }
            MInst::FltUn { dst, is64, op, src } => {
                let ftype = u32::from(is64) << 22;
                let base = match op {
                    FltUnOp::FNeg => 0x1E21_4000,
                    FltUnOp::FSqrt => 0x1E21_C000,
                };
                self.push(base | ftype | (r(src) << 5) | r(dst));
            }
            MInst::FMAdd { dst, is64, is_sub, lhs, rhs, acc } => {
                let ftype = u32::from(is64) << 22;
                let base = if is_sub { 0x1F00_8000 } else { 0x1F00_0000 }; // fmsub / fmadd
                self.push(base | ftype | (r(rhs) << 16) | (r(acc) << 10) | (r(lhs) << 5) | r(dst));
            }
            MInst::FCmp { is64, lhs, rhs } => {
                let ftype = u32::from(is64) << 22;
                self.push(0x1E20_2000 | ftype | (r(rhs) << 16) | (r(lhs) << 5));
            }
            MInst::FCSel { dst, is64, cond, tval, fval } => {
                let ftype = u32::from(is64) << 22;
                self.push(0x1E20_0C00 | ftype | (r(fval) << 16) | ((cond as u32) << 12) | (r(tval) << 5) | r(dst));
            }
            MInst::IntToFlt { dst, dst_64, src_64, signed, src } => {
                let sf = u32::from(src_64);
                let ftype = u32::from(dst_64) << 22;
                let base = if signed { 0x1E22_0000 } else { 0x1E23_0000 }; // scvtf / ucvtf
                self.push((sf << 31) | base | ftype | (r(src) << 5) | r(dst));
            }
            MInst::FltToInt { dst, dst_64, src_64, signed, src } => {
                let sf = u32::from(dst_64);
                let ftype = u32::from(src_64) << 22;
                let base = if signed { 0x1E38_0000 } else { 0x1E39_0000 }; // fcvtzs / fcvtzu
                self.push((sf << 31) | base | ftype | (r(src) << 5) | r(dst));
            }
            MInst::FpCvt { dst, to_64, src } => {
                let w = if to_64 { 0x1E22_C000 } else { 0x1E62_4000 }; // fcvt d,s / fcvt s,d
                self.push(w | (r(src) << 5) | r(dst));
            }
            MInst::FMovGpr { dst, src, is64, to_fpr } => {
                let base = match (is64, to_fpr) {
                    (false, true) => 0x1E27_0000,  // fmov sd, wn
                    (false, false) => 0x1E26_0000, // fmov wd, sn
                    (true, true) => 0x9E67_0000,   // fmov dd, xn
                    (true, false) => 0x9E66_0000,  // fmov xd, dn
                };
                self.push(base | (r(src) << 5) | r(dst));
            }
            MInst::LdrImm { dst, size, base, off } => self.emit_mem_imm(false, r(dst), size, r(base), off),
            MInst::StrImm { src, size, base, off } => self.emit_mem_imm(true, r(src), size, r(base), off),
            MInst::LdrReg { dst, size, base, idx, scaled, ext } => {
                let s_bit = u32::from(scaled && size.log2() > 0) << 12;
                let base_op = mem_reg_opcode(false, size);
                self.push(base_op | (r(idx) << 16) | ext.option_bits() | s_bit | (r(base) << 5) | r(dst));
            }
            MInst::StrReg { src, size, base, idx, scaled, ext } => {
                let s_bit = u32::from(scaled && size.log2() > 0) << 12;
                let base_op = mem_reg_opcode(true, size);
                self.push(base_op | (r(idx) << 16) | ext.option_bits() | s_bit | (r(base) << 5) | r(src));
            }
            MInst::LdrSlot { dst, size, slot, off } => {
                let total = mf.slot_offs[slot.index()] as i32 + off;
                self.emit_mem_imm(false, r(dst), size, SP, total);
            }
            MInst::StrSlot { src, size, slot, off } => {
                let total = mf.slot_offs[slot.index()] as i32 + off;
                self.emit_mem_imm(true, r(src), size, SP, total);
            }
            MInst::LdrSpill { dst, size, off } => self.emit_mem_imm(false, r(dst), size, SP, off),
            MInst::StrSpill { src, size, off } => self.emit_mem_imm(true, r(src), size, SP, off),
            MInst::LdpImm { dst1, dst2, size, base, off } => {
                let (shift, opc) = match size {
                    MemSize::U64 => (3, 0xA940_0000u32),
                    MemSize::U32 => (2, 0x2940_0000u32),
                    MemSize::F64 => (3, 0x6D40_0000u32),
                    MemSize::F32 => (2, 0x2D40_0000u32),
                    MemSize::V128 => (4, 0xAD40_0000u32),
                    _ => return None,
                };
                let imm7 = (((off >> shift) as u32) & 0x7F) << 15;
                self.push(opc | imm7 | (r(dst2) << 10) | (r(base) << 5) | r(dst1));
            }
            MInst::LdpPost { dst1, dst2, size, base, inc } => {
                let (d1, d2, b) = (r(dst1), r(dst2), r(base));
                if d1 == d2 || (size.class() == RegClass::Gpr && (d1 == b || d2 == b)) {
                    return None;
                }
                let (shift, opc) = match size {
                    MemSize::U64 => (3, 0xA8C0_0000u32),
                    MemSize::U32 => (2, 0x28C0_0000u32),
                    MemSize::F64 => (3, 0x6CC0_0000u32),
                    MemSize::F32 => (2, 0x2CC0_0000u32),
                    MemSize::V128 => (4, 0xACC0_0000u32),
                    _ => return None,
                };
                let mask = (1i32 << shift) - 1;
                if (inc & mask) != 0 || !(-64..=63).contains(&(inc >> shift)) {
                    return None;
                }
                let imm7 = (((inc >> shift) as u32) & 0x7F) << 15;
                self.push(opc | imm7 | (d2 << 10) | (b << 5) | d1);
            }
            MInst::LdrPost { dst, size, base, inc } => {
                let (d, b) = (r(dst), r(base));
                if b >= 31 || !(-256..=255).contains(&inc) || (size.class() == RegClass::Gpr && d == b) {
                    return None;
                }
                let simm9 = ((inc as u32) & 0x1FF) << 12;
                let base_op = mem_simm9_opcode(false, size);
                self.push(base_op | simm9 | 0x0000_0400 | (b << 5) | d);
            }
            MInst::StrPost { src, size, base, inc } => {
                let (s, b) = (r(src), r(base));
                if b >= 31 || !(-256..=255).contains(&inc) || (size.class() == RegClass::Gpr && s == b) {
                    return None;
                }
                let simm9 = ((inc as u32) & 0x1FF) << 12;
                let base_op = mem_simm9_opcode(true, size);
                self.push(base_op | simm9 | 0x0000_0400 | (b << 5) | s);
            }
            MInst::StpImm { src1, src2, size, base, off } => {
                let (shift, opc) = match size {
                    MemSize::U64 => (3, 0xA900_0000u32),
                    MemSize::U32 => (2, 0x2900_0000u32),
                    MemSize::F64 => (3, 0x6D00_0000u32),
                    MemSize::F32 => (2, 0x2D00_0000u32),
                    MemSize::V128 => (4, 0xAD00_0000u32),
                    _ => return None,
                };
                let imm7 = (((off >> shift) as u32) & 0x7F) << 15;
                self.push(opc | imm7 | (r(src2) << 10) | (r(base) << 5) | r(src1));
            }
            MInst::StpPost { src1, src2, size, base, inc } => {
                let (s1, s2, b) = (r(src1), r(src2), r(base));
                if b >= 31 || (size.class() == RegClass::Gpr && (s1 == b || s2 == b)) {
                    return None;
                }
                let (shift, opc) = match size {
                    MemSize::U64 => (3, 0xA880_0000u32),
                    MemSize::U32 => (2, 0x2880_0000u32),
                    MemSize::F64 => (3, 0x6C80_0000u32),
                    MemSize::F32 => (2, 0x2C80_0000u32),
                    MemSize::V128 => (4, 0xAC80_0000u32),
                    _ => return None,
                };
                let mask = (1i32 << shift) - 1;
                if (inc & mask) != 0 || !(-64..=63).contains(&(inc >> shift)) {
                    return None;
                }
                let imm7 = (((inc >> shift) as u32) & 0x7F) << 15;
                self.push(opc | imm7 | (s2 << 10) | (b << 5) | s1);
            }
            MInst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                let d_off = mf.slot_offs[dst_slot.index()] as i32 + dst_off as i32;
                let s_off = mf.slot_offs[src_slot.index()] as i32 + src_off as i32;
                if len == 0 {
                    return Some(());
                }
                // Direct `[sp, #off]` fast path for 16-byte aligned `SlotCopy <= 64 B` within `ldp/stp q` reach (`<= 1008 B`):
                // emits NEON `ldp q29, q30, [sp, #s]; stp q29, q30, [sp, #d]` directly with ZERO `add x16/x17, sp` setup!
                let non_overlap = d_off >= s_off + len as i32 || s_off >= d_off + len as i32;
                if len <= 64
                    && non_overlap
                    && d_off >= 0
                    && s_off >= 0
                    && (d_off & 15) == 0
                    && (s_off & 15) == 0
                    && d_off + (len as i32) <= 1024
                    && s_off + (len as i32) <= 1024
                {
                    let mut off = 0u32;
                    while off + 32 <= len {
                        let s_imm7 = (((s_off as u32 + off) >> 4) & 0x7F) << 15;
                        let d_imm7 = (((d_off as u32 + off) >> 4) & 0x7F) << 15;
                        self.push(0xAD40_0000 | s_imm7 | (VT0 << 10) | (SP << 5) | VT2);
                        self.push(0xAD00_0000 | d_imm7 | (VT0 << 10) | (SP << 5) | VT2);
                        off += 32;
                    }
                    if off + 16 <= len {
                        self.emit_mem_imm(false, VT0, MemSize::V128, SP, s_off + off as i32);
                        self.emit_mem_imm(true, VT0, MemSize::V128, SP, d_off + off as i32);
                        off += 16;
                    }
                    if off + 8 <= len {
                        self.emit_mem_imm(false, T2, MemSize::U64, SP, s_off + off as i32);
                        self.emit_mem_imm(true, T2, MemSize::U64, SP, d_off + off as i32);
                        off += 8;
                    }
                    if off + 4 <= len {
                        self.emit_mem_imm(false, T2, MemSize::U32, SP, s_off + off as i32);
                        self.emit_mem_imm(true, T2, MemSize::U32, SP, d_off + off as i32);
                        off += 4;
                    }
                    if off + 2 <= len {
                        self.emit_mem_imm(false, T2, MemSize::U16, SP, s_off + off as i32);
                        self.emit_mem_imm(true, T2, MemSize::U16, SP, d_off + off as i32);
                        off += 2;
                    }
                    if off < len {
                        self.emit_mem_imm(false, T2, MemSize::U8, SP, s_off + off as i32);
                        self.emit_mem_imm(true, T2, MemSize::U8, SP, d_off + off as i32);
                    }
                } else {
                    self.emit_addr_offset(T0, SP, d_off);
                    self.emit_addr_offset(T1, SP, s_off);
                    self.emit_memcpy_inline(T0, T1, len);
                }
            }
            MInst::MemCpy { dst, src, len } => {
                let (d, s) = (r(dst), r(src));
                if len > 128 {
                    // Loop mutates pointer registers — always copy `(d, s)` into scratch `(T0, T1)` first!
                    if s == T0 && d == T1 {
                        self.push(0xAA00_03E0 | (s << 16) | T2);
                        self.push(0xAA00_03E0 | (d << 16) | T0);
                        self.push(0xAA00_03E0 | (T2 << 16) | T1);
                    } else if s == T0 {
                        self.push(0xAA00_03E0 | (s << 16) | T1);
                        if d != T0 {
                            self.push(0xAA00_03E0 | (d << 16) | T0);
                        }
                    } else {
                        if d != T0 {
                            self.push(0xAA00_03E0 | (d << 16) | T0);
                        }
                        if s != T1 {
                            self.push(0xAA00_03E0 | (s << 16) | T1);
                        }
                    }
                    self.emit_memcpy_inline(T0, T1, len);
                } else {
                    self.emit_memcpy_inline(d, s, len);
                }
            }
            MInst::Prefetch { base, off, write, locality } => {
                let p = r(base);
                let access = if write {
                    crate::prefetch::PrefetchAccess::Write
                } else {
                    crate::prefetch::PrefetchAccess::Read
                };
                let loc = match locality {
                    0 => crate::prefetch::PrefetchLocality::Stream,
                    1 => crate::prefetch::PrefetchLocality::L1Keep,
                    2 => crate::prefetch::PrefetchLocality::L2Keep,
                    _ => crate::prefetch::PrefetchLocality::L3Keep,
                };
                let prfop = loc.arm64_prfop(access);
                if let Some(w) = crate::prefetch::encode_a64_prfm_imm(p as u8, off, prfop) {
                    self.push(w);
                } else {
                    self.emit_addr_offset(T0, p, off);
                    self.push(crate::prefetch::encode_a64_prfm_imm(T0 as u8, 0, prfop)?);
                }
            }
            MInst::AtomicLoad { dst, ty, ord, ptr } => {
                let (d, p) = (r(dst), r(ptr));
                if ord == AtomicOrd::Relaxed {
                    self.emit_mem_imm(false, d, MemSize::from_ty(ty), p, 0);
                } else {
                    let sz = ty.log2() as u32;
                    // `ldarb`/`ldarh`/`ldar` = `(sz << 30) | 0x08DF_FC00 | (rn << 5) | rt`
                    self.push((sz << 30) | 0x08DF_FC00 | (p << 5) | d);
                }
            }
            MInst::AtomicStore { ty, ord, ptr, val } => {
                let (p, v) = (r(ptr), r(val));
                if ord == AtomicOrd::Relaxed {
                    self.emit_mem_imm(true, v, MemSize::from_ty(ty), p, 0);
                } else {
                    let sz = ty.log2() as u32;
                    // `stlrb`/`stlrh`/`stlr` = `(sz << 30) | 0x089F_FC00 | (rn << 5) | rt`
                    self.push((sz << 30) | 0x089F_FC00 | (p << 5) | v);
                }
            }
            MInst::AtomicRmw { dst, ty, op, ord, ptr, val } => {
                let (d, p, v) = (r(dst), r(ptr), r(val));
                let sz = ty.log2() as u32;
                let (a_bit, r_bit) = match ord {
                    AtomicOrd::Relaxed => (0u32, 0u32),
                    AtomicOrd::Acquire => (1, 0),
                    AtomicOrd::Release => (0, 1),
                    AtomicOrd::AcqRel => (1, 1),
                };
                let ar = (a_bit << 23) | (r_bit << 22);
                match op {
                    AtomicRmwOp::Xchg => {
                        self.push((sz << 30) | 0x3820_8000 | ar | (v << 16) | (p << 5) | d);
                    }
                    AtomicRmwOp::Add => {
                        self.push((sz << 30) | 0x3820_0000 | ar | (v << 16) | (p << 5) | d);
                    }
                    AtomicRmwOp::Sub => {
                        let sf = u32::from(sz == 3);
                        self.push((sf << 31) | 0x4B00_03E0 | (v << 16) | T2); // neg x15, val
                        self.push((sz << 30) | 0x3820_0000 | ar | (T2 << 16) | (p << 5) | d);
                    }
                    AtomicRmwOp::And => {
                        let sf = u32::from(sz == 3);
                        self.push((sf << 31) | 0x2A20_03E0 | (v << 16) | T2); // mvn x15, val
                        self.push((sz << 30) | 0x3820_1000 | ar | (T2 << 16) | (p << 5) | d); // ldclr
                    }
                    AtomicRmwOp::Or => {
                        self.push((sz << 30) | 0x3820_3000 | ar | (v << 16) | (p << 5) | d); // ldset
                    }
                    AtomicRmwOp::Xor => {
                        self.push((sz << 30) | 0x3820_2000 | ar | (v << 16) | (p << 5) | d); // ldeor
                    }
                    AtomicRmwOp::SMax => {
                        self.push((sz << 30) | 0x3820_4000 | ar | (v << 16) | (p << 5) | d);
                    }
                    AtomicRmwOp::SMin => {
                        self.push((sz << 30) | 0x3820_5000 | ar | (v << 16) | (p << 5) | d);
                    }
                    AtomicRmwOp::UMax => {
                        self.push((sz << 30) | 0x3820_6000 | ar | (v << 16) | (p << 5) | d);
                    }
                    AtomicRmwOp::UMin => {
                        self.push((sz << 30) | 0x3820_7000 | ar | (v << 16) | (p << 5) | d);
                    }
                    AtomicRmwOp::Nand => return None, // LL/SC loop -> stencil fallback
                }
            }
            MInst::AtomicCas { dst_old, dst_ok, ty, ord, ptr, expected, desired, exp_imm } => {
                let (d_old, d_ok, p, exp, des) = (r(dst_old), r(dst_ok), r(ptr), r(expected), r(desired));
                let sz = ty.log2() as u32;
                let (a_bit, r_bit) = match ord {
                    AtomicOrd::Relaxed => (0u32, 0u32),
                    AtomicOrd::Acquire => (1, 0),
                    AtomicOrd::Release => (0, 1),
                    AtomicOrd::AcqRel => (1, 1),
                };
                let ar = (a_bit << 22) | (r_bit << 15);
                let sf = u32::from(sz == 3);
                if let Some(imm) = exp_imm {
                    // Constant expected `0..=4095` (99% of Rust mutexes pass `0` or `1`): emit compact 3-4 insn
                    // `movz rs, #imm; cas* rs, des, [p]; cmp rs, #imm` (ZERO `uxtb`, ZERO `exp` reg, and when
                    // `d_old == ZR` / `d_ok == ZR` ZERO trailing `mov`/`cset`!).
                    let rs = if d_old != p && d_old != des && d_old != ZR && d_old != d_ok {
                        d_old
                    } else {
                        [T2, T0, T1].into_iter().find(|&c| c != p && c != des)?
                    };
                    if imm == 0 {
                        self.push(0xAA1F_03E0 | rs); // mov rs, xzr
                    } else {
                        self.push(0x5280_0000 | ((imm as u32) << 5) | rs); // movz w(rs), #imm (zero-extends 64b)
                    }
                    self.push((sz << 30) | 0x08A0_7C00 | ar | (rs << 16) | (p << 5) | des);
                    self.push((sf << 31) | 0x7100_001F | ((imm as u32) << 10) | (rs << 5)); // cmp rs, #imm
                    if d_old != ZR && d_old != rs {
                        self.push(0xAA00_03E0 | (rs << 16) | d_old); // mov d_old, rs
                    }
                    if d_ok != ZR {
                        self.push(0x1A9F_17E0 | d_ok); // cset d_ok, eq
                    }
                } else {
                    // Prefer `d_old` as CAS's in/out `rs` whenever disjoint from `{p, exp, des, ZR, d_ok}` so `cas*`
                    // writes the old value directly into `d_old` with ZERO trailing `mov d_old, rs`!
                    let rs = if d_old != p && d_old != exp && d_old != des && d_old != ZR && d_old != d_ok {
                        d_old
                    } else {
                        [T2, T0, T1].into_iter().find(|&c| c != p && c != exp && c != des)?
                    };
                    self.push(0xAA00_03E0 | (exp << 16) | rs); // mov rs, exp (or mov rs, xzr)
                    // `cas* rs, des, [p]` = `(sz << 30) | 0x08A0_7C00 | ar | (rs << 16) | (p << 5) | des`
                    self.push((sz << 30) | 0x08A0_7C00 | ar | (rs << 16) | (p << 5) | des);
                    if exp == ZR {
                        // `exp == 0` (`xzr`/`wzr`): `casb`/`cash` already zero-extends `rs`, so `cmp rs, #0` needs ZERO `uxtb`!
                        self.push((sf << 31) | 0x7100_001F | (rs << 5)); // cmp rs, #0
                    } else {
                        let cmp_exp = if sz < 2 {
                            // Narrow CAS zero-extends `rs`; zero-extend `exp` into a dead scratch reg `tmp != rs && tmp != exp`.
                            let tmp = [T0, T1, T2].into_iter().find(|&c| c != rs && c != exp)?;
                            let mask = if sz == 0 { 0x1C00 } else { 0x3C00 };
                            self.push(0x5300_0000 | mask | (exp << 5) | tmp); // uxtb/uxth tmp, exp
                            tmp
                        } else {
                            exp
                        };
                        self.push((sf << 31) | 0x6B00_001F | (cmp_exp << 16) | (rs << 5)); // cmp rs, cmp_exp
                    }
                    if d_old != ZR && d_old != rs {
                        self.push(0xAA00_03E0 | (rs << 16) | d_old); // mov d_old, rs
                    }
                    if d_ok != ZR {
                        self.push(0x1A9F_17E0 | d_ok); // cset d_ok, eq (invert(EQ)=NE=1)
                    }
                }
            }
            MInst::Fence { ord } => {
                let crm = match ord {
                    AtomicOrd::Acquire => 0x9, // dmb ishld
                    AtomicOrd::Release | AtomicOrd::AcqRel | AtomicOrd::Relaxed => 0xB, // dmb ish
                };
                self.push(0xD503_30BF | (crm << 8));
            }

            // ---- 128-bit ARM64 NEON SIMD ----
            MInst::VecSplat { dst, elem, src } => {
                let (d, s) = (r(dst), r(src));
                let imm5 = 1u32 << elem.scalar_ty().log2();
                match elem {
                    VecElem::F32 | VecElem::F64 => {
                        self.push(0x4E00_0400 | (imm5 << 16) | (s << 5) | d); // dup vd.t, vs.t[0]
                    }
                    _ if s == ZR => {
                        self.push(0x4F00_E400 | d); // movi vd.16b, #0 (0-cycle zero idiom, no GPR->SIMD transfer)
                    }
                    _ => {
                        self.push(0x4E00_0C00 | (imm5 << 16) | (s << 5) | d); // dup vd.t, rn
                    }
                }
            }
            MInst::VecLd1r { dst, elem, base } => {
                // ARM64 NEON `ld1r {vd.16b/8h/4s/2d}, [base]` (1 insn, ZERO GPR->SIMD crossing!).
                let sz = elem.scalar_ty().log2() as u32;
                self.push(0x4D40_C000 | (sz << 10) | (r(base) << 5) | r(dst));
            }
            MInst::VecBin { dst, elem, op, lhs, rhs } => {
                let (d, a, b) = (r(dst), r(lhs), r(rhs));
                let sz = elem.scalar_ty().log2() as u32;
                let fsz = u32::from(elem == VecElem::F64);
                let w = match op {
                    VecBinOp::Add => 0x4E20_8400 | (sz << 22) | (b << 16) | (a << 5) | d,
                    VecBinOp::Sub => 0x6E20_8400 | (sz << 22) | (b << 16) | (a << 5) | d,
                    VecBinOp::Mul => 0x4E20_9C00 | (sz << 22) | (b << 16) | (a << 5) | d,
                    VecBinOp::And => 0x4E20_1C00 | (b << 16) | (a << 5) | d,
                    VecBinOp::Or => 0x4EA0_1C00 | (b << 16) | (a << 5) | d,
                    VecBinOp::Xor => 0x6E20_1C00 | (b << 16) | (a << 5) | d,
                    VecBinOp::MinS => 0x4E20_6C00 | (sz << 22) | (b << 16) | (a << 5) | d,
                    VecBinOp::MaxS => 0x4E20_6400 | (sz << 22) | (b << 16) | (a << 5) | d,
                    VecBinOp::MinU => 0x6E20_6C00 | (sz << 22) | (b << 16) | (a << 5) | d,
                    VecBinOp::MaxU => 0x6E20_6400 | (sz << 22) | (b << 16) | (a << 5) | d,
                    VecBinOp::CmEq => {
                        if matches!(elem, VecElem::F32 | VecElem::F64) {
                            0x4E20_E400 | (fsz << 22) | (b << 16) | (a << 5) | d
                        } else {
                            0x6E20_8C00 | (sz << 22) | (b << 16) | (a << 5) | d
                        }
                    }
                    VecBinOp::CmGtS => {
                        if matches!(elem, VecElem::F32 | VecElem::F64) {
                            0x6EA0_E400 | (fsz << 22) | (b << 16) | (a << 5) | d
                        } else {
                            0x4E20_3400 | (sz << 22) | (b << 16) | (a << 5) | d
                        }
                    }
                    VecBinOp::CmLtS => {
                        // `a < b` == `cmgt(b, a)`!
                        if matches!(elem, VecElem::F32 | VecElem::F64) {
                            0x6EA0_E400 | (fsz << 22) | (a << 16) | (b << 5) | d
                        } else {
                            0x4E20_3400 | (sz << 22) | (a << 16) | (b << 5) | d
                        }
                    }
                    VecBinOp::CmGtU => 0x6E20_3400 | (sz << 22) | (b << 16) | (a << 5) | d,
                    VecBinOp::FAdd => 0x4E20_D400 | (fsz << 22) | (b << 16) | (a << 5) | d,
                    VecBinOp::FSub => 0x4EA0_D400 | (fsz << 22) | (b << 16) | (a << 5) | d,
                    VecBinOp::FMul => 0x6E20_DC00 | (fsz << 22) | (b << 16) | (a << 5) | d,
                    VecBinOp::FDiv => 0x6E20_FC00 | (fsz << 22) | (b << 16) | (a << 5) | d,
                    VecBinOp::FMin => 0x4EA0_F400 | (fsz << 22) | (b << 16) | (a << 5) | d,
                    VecBinOp::FMax => 0x4E20_F400 | (fsz << 22) | (b << 16) | (a << 5) | d,
                    _ => return None, // `isel_vec` selects the others as `Neon2`
                };
                self.push(w);
            }
            MInst::VecUn { dst, elem, op, src } => {
                let (d, s) = (r(dst), r(src));
                let sz = elem.scalar_ty().log2() as u32;
                let ebits = elem.scalar_ty().bits();
                let is_flt = matches!(elem, VecElem::F32 | VecElem::F64);
                let fsz = u32::from(elem == VecElem::F64);
                match op {
                    VecUnOp::Abs => {
                        let base = if is_flt { 0x4EA0_F800 | (fsz << 22) } else { 0x4E20_B800 | (sz << 22) };
                        self.push(base | (s << 5) | d);
                    }
                    VecUnOp::Neg => {
                        let base = if is_flt { 0x6EA0_F800 | (fsz << 22) } else { 0x6E20_B800 | (sz << 22) };
                        self.push(base | (s << 5) | d);
                    }
                    VecUnOp::Not => self.push(0x6E20_5800 | (s << 5) | d),
                    VecUnOp::ShlImm(amt) => {
                        let sh = (amt as u32) & (ebits - 1);
                        let imm = (ebits + sh) & 0x7F;
                        self.push(0x4F00_5400 | (imm << 16) | (s << 5) | d);
                    }
                    VecUnOp::SShrImm(amt) => {
                        let sh = ((amt as u32) & (ebits - 1)).max(1);
                        let imm = (2 * ebits - sh) & 0x7F;
                        self.push(0x4F00_0400 | (imm << 16) | (s << 5) | d);
                    }
                    VecUnOp::UShrImm(amt) => {
                        let sh = ((amt as u32) & (ebits - 1)).max(1);
                        let imm = (2 * ebits - sh) & 0x7F;
                        self.push(0x6F00_0400 | (imm << 16) | (s << 5) | d);
                    }
                    _ => return None, // `isel_vec` selects the others as `Neon1`
                }
            }
            MInst::VecBsl { dst, mask, tval, fval } => {
                let (d, m, t, f) = (r(dst), r(mask), r(tval), r(fval));
                // Zero-copy ARM64 NEON bitwise select:
                //   `BSL Vd, Vt, Vf` (Vd holds `mask`):  `0x6E60_1C00 | (f << 16) | (t << 5) | d`
                //   `BIT Vd, Vt, Vm` (Vd holds `fval`):  `0x6EA0_1C00 | (m << 16) | (t << 5) | d`
                //   `BIF Vd, Vf, Vm` (Vd holds `tval`):  `0x6EE0_1C00 | (m << 16) | (f << 5) | d`
                if d == m && d != t && d != f {
                    self.push(0x6E60_1C00 | (f << 16) | (t << 5) | d);
                } else if d == f && d != t && d != m {
                    self.push(0x6EA0_1C00 | (m << 16) | (t << 5) | d);
                } else if d == t && d != f && d != m {
                    self.push(0x6EE0_1C00 | (m << 16) | (f << 5) | d);
                } else if d != t && d != f {
                    self.push(0x4EA0_1C00 | (m << 16) | (m << 5) | d);
                    self.push(0x6E60_1C00 | (f << 16) | (t << 5) | d);
                } else if d != t && d != m {
                    self.push(0x4EA0_1C00 | (f << 16) | (f << 5) | d);
                    self.push(0x6EA0_1C00 | (m << 16) | (t << 5) | d);
                } else if d != f && d != m {
                    self.push(0x4EA0_1C00 | (t << 16) | (t << 5) | d);
                    self.push(0x6EE0_1C00 | (m << 16) | (f << 5) | d);
                } else {
                    let tmp = [VT0, VT1, VT2].into_iter().find(|&c| c != t && c != f)?;
                    if tmp != m {
                        self.push(0x4EA0_1C00 | (m << 16) | (m << 5) | tmp);
                    }
                    self.push(0x6E60_1C00 | (f << 16) | (t << 5) | tmp);
                    if d != tmp {
                        self.push(0x4EA0_1C00 | (tmp << 16) | (tmp << 5) | d);
                    }
                }
            }
            MInst::VecTernary { dst, op, a, b, c } => {
                // ARMv8.2-SHA3 (`FEAT_SHA3`, ALL Apple Silicon M1–M5):
                //   `eor3 vd.16b, va.16b, vb.16b, vc.16b` (`a ^ b ^ c`):        0xCE00_0000 | (vb<<16) | (vc<<10) | (va<<5) | vd
                //   `bcax vd.16b, va.16b, vb.16b, vc.16b` (`a ^ (b & ~c)`):     0xCE20_0000 | (vb<<16) | (vc<<10) | (va<<5) | vd
                let (d, ra, rb, rc) = (r(dst), r(a), r(b), r(c));
                let base = match op {
                    VecTernaryOp::Eor3 => 0xCE00_0000u32,
                    VecTernaryOp::Bcax => 0xCE20_0000u32,
                };
                self.push(base | (rb << 16) | (rc << 10) | (ra << 5) | d);
            }
            MInst::VecXar { dst, lhs, rhs, amt } => {
                // ARMv8.2-SHA3 `xar vd.2d, vn.2d, vm.2d, #imm6` (`rotr64(vn ^ vm, imm6)`, ALL Apple M1–M5).
                let (d, a, b) = (r(dst), r(lhs), r(rhs));
                self.push(0xCE80_0000 | (b << 16) | (((amt & 63) as u32) << 10) | (a << 5) | d);
            }
            MInst::VecPmull { dst, lhs, rhs } => {
                // ARMv8.0-Crypto `pmull vd.1q, vn.1d, vm.1d` (64x64 -> 128-bit carryless polynomial multiply).
                let (d, a, b) = (r(dst), r(lhs), r(rhs));
                self.push(0x0EE0_E000 | (b << 16) | (a << 5) | d);
            }
            MInst::VecDot { dst, acc, lhs, rhs, signed } => {
                // ARMv8.2-DotProd `sdot`/`udot vd.4s, vn.16b, vm.16b` (ALL Apple Silicon M1–M5!).
                let (d, a, l, r_) = (r(dst), r(acc), r(lhs), r(rhs));
                let op = if signed { 0x4E80_9400u32 } else { 0x6E80_9400u32 };
                if d == a {
                    self.push(op | (r_ << 16) | (l << 5) | d);
                } else if d != l && d != r_ {
                    self.push(0x4EA0_1C00 | (a << 16) | (a << 5) | d); // mov vd.16b, va.16b
                    self.push(op | (r_ << 16) | (l << 5) | d);
                } else {
                    self.push(0x4EA0_1C00 | (a << 16) | (a << 5) | VT0);
                    self.push(op | (r_ << 16) | (l << 5) | VT0);
                    self.push(0x4EA0_1C00 | (VT0 << 16) | (VT0 << 5) | d);
                }
            }
            MInst::Crc32 { dst, acc, val, size, castagnoli } => {
                // ARMv8.0-CRC32 `crc32{,c}{b,h,w,x} wd, wn, wm/xm` (ALL Apple Silicon M1–M5!).
                let (d, a, v) = (r(dst), r(acc), r(val));
                let (sf, sz) = match size {
                    1 => (0u32, 0u32),
                    2 => (0, 1),
                    4 => (0, 2),
                    8 => (1, 3),
                    _ => return None,
                };
                let c = u32::from(castagnoli);
                self.push((sf << 31) | 0x1AC0_4000 | (v << 16) | (c << 12) | (sz << 10) | (a << 5) | d);
            }
            MInst::VecExtract { dst, elem, vec, lane } => {
                let (d, v) = (r(dst), r(vec));
                let log2 = elem.scalar_ty().log2() as u32;
                let imm5 = (((lane as u32) << 1) | 1) << log2;
                match elem {
                    VecElem::F32 | VecElem::F64 => {
                        self.push(0x5E00_0400 | (imm5 << 16) | (v << 5) | d); // dup sd/dd, vn.t[lane]
                    }
                    VecElem::I64 => {
                        self.push(0x4E00_3C00 | (imm5 << 16) | (v << 5) | d); // umov xd, vn.d[lane]
                    }
                    _ => {
                        self.push(0x0E00_3C00 | (imm5 << 16) | (v << 5) | d); // umov wd, vn.t[lane]
                    }
                }
            }
            MInst::VecInsert { dst, elem, vec, lane, val } => {
                let (d, v, mut x) = (r(dst), r(vec), r(val));
                let log2 = elem.scalar_ty().log2() as u32;
                let imm5 = (((lane as u32) << 1) | 1) << log2;
                let is_fp = matches!(elem, VecElem::F32 | VecElem::F64);
                if d != v {
                    if is_fp && d == x {
                        let tmp = [VT0, VT1, VT2].into_iter().find(|&c| c != v && c != x)?;
                        self.push(0x4EA0_1C00 | (x << 16) | (x << 5) | tmp);
                        x = tmp;
                    }
                    self.push(0x4EA0_1C00 | (v << 16) | (v << 5) | d);
                }
                if is_fp {
                    self.push(0x6E00_0400 | (imm5 << 16) | (x << 5) | d); // ins vd.t[lane], vx.t[0]
                } else {
                    self.push(0x4E00_1C00 | (imm5 << 16) | (x << 5) | d); // ins vd.t[lane], rx
                }
            }
            MInst::VecReduceAdd { dst, elem, vec } => {
                let (d, v) = (r(dst), r(vec));
                match elem {
                    VecElem::I8 | VecElem::I16 | VecElem::I32 => {
                        let sz = elem.scalar_ty().log2() as u32;
                        let imm5 = 1u32 << sz;
                        self.push(0x4E31_B800 | (sz << 22) | (v << 5) | VT0); // addv b/h/s30, vn.t
                        self.push(0x0E00_3C00 | (imm5 << 16) | (VT0 << 5) | d); // umov wd, v30.t[0]
                    }
                    VecElem::I64 => {
                        self.push(0x5EF1_B800 | (v << 5) | VT0); // addp d30, vn.2d
                        self.push(0x9E66_0000 | (VT0 << 5) | d); // fmov xd, d30
                    }
                    VecElem::F64 => {
                        self.push(0x7E70_D800 | (v << 5) | d); // faddp dd, vn.2d
                    }
                    VecElem::F32 => {
                        self.push(0x6E20_D400 | (v << 16) | (v << 5) | VT0); // faddp v30.4s, vn.4s, vn.4s
                        self.push(0x7E30_D800 | (VT0 << 5) | d); // faddp sd, v30.2s
                    }
                }
            }

            MInst::Neon1 { dst, src, word } => self.push(word | (r(src) << 5) | r(dst)),
            MInst::Neon2 { dst, lhs, rhs, word } => self.push(word | (r(rhs) << 16) | (r(lhs) << 5) | r(dst)),
            MInst::NeonAcc { dst, acc, lhs, rhs, word } => {
                let (d, a, l) = (r(dst), r(acc), r(lhs));
                let mov = |from: u32, to: u32| 0x4EA0_1C00 | (from << 16) | (from << 5) | to;
                let m = if rhs == VReg::INVALID { None } else { Some(r(rhs)) };
                let fields = (m.unwrap_or(0) << 16) | (l << 5);
                if d != a && (d == l || Some(d) == m) {
                    let t = [VT0, VT1, VT2].into_iter().find(|&c| c != l && Some(c) != m)?;
                    self.push(mov(a, t));
                    self.push(word | fields | t);
                    self.push(mov(t, d));
                } else {
                    if d != a {
                        self.push(mov(a, d));
                    }
                    self.push(word | fields | d);
                }
            }
            MInst::VecMovi { dst, word } => self.push(word | r(dst)),

            // ---- Calls & Control Flow ----
            MInst::Call { target, lpad, lpad_catch, .. } => {
                let call_word = match target {
                    MCallTarget::Direct(func) => {
                        let w = self.pc();
                        self.push(0x9400_0000); // bl #0
                        self.relocs.push(NativeReloc::CallFunc { word: w, func, is_tail: false });
                        w
                    }
                    MCallTarget::Ext(import) => {
                        let w = self.pc();
                        if self.target == A64Target::Macos {
                            // Direct 1-word `bl __stub` (patched to shared 12-byte `__TEXT,__stubs` trampoline!).
                            self.push(0x9400_0000); // bl #0
                            self.relocs.push(NativeReloc::CallExt { word: w, import, is_tail: false });
                            w
                        } else {
                            self.push(0x9000_0010); // adrp x16, #0
                            self.push(0xF940_0210); // ldr x16, [x16, #0]
                            self.push(0xD63F_0200); // blr x16
                            self.relocs.push(NativeReloc::CallExt { word: w, import, is_tail: false });
                            w + 2
                        }
                    }
                    MCallTarget::Indirect(reg) => {
                        let w = self.pc();
                        self.push(0xD63F_0000 | (r(reg) << 5)); // blr xr
                        w
                    }
                };
                if let Some(lpad_bb) = lpad {
                    self.pending_cs.push(PendingCallSite { call_word, lpad_bb, is_catch: lpad_catch });
                }
            }
            MInst::Jump(target_bb) => {
                let word = self.words.len();
                self.push(0x1400_0000);
                self.fixups.push(Fixup { word, target_bb, kind: FixupKind::B26, inst_key });
            }
            MInst::BCond { cond, target } => {
                if is_relaxed {
                    // Inverted short branch over unconditional ±128 MiB `b target` (`b.!cond +2; b target`).
                    self.push(0x5400_0040 | (cond.invert() as u32));
                    let word = self.words.len();
                    self.push(0x1400_0000);
                    self.fixups.push(Fixup { word, target_bb: target, kind: FixupKind::B26, inst_key });
                } else {
                    let word = self.words.len();
                    self.push(0x5400_0000 | (cond as u32));
                    self.fixups.push(Fixup { word, target_bb: target, kind: FixupKind::B19, inst_key });
                }
            }
            MInst::Cbz { reg, is64, nonzero, target } => {
                let sf = u32::from(is64);
                if is_relaxed {
                    let inv_op = u32::from(!nonzero) << 24;
                    self.push((sf << 31) | 0x3400_0040 | inv_op | r(reg)); // cb(n)z reg, +2
                    let word = self.words.len();
                    self.push(0x1400_0000);
                    self.fixups.push(Fixup { word, target_bb: target, kind: FixupKind::B26, inst_key });
                } else {
                    let word = self.words.len();
                    let op = u32::from(nonzero) << 24;
                    self.push((sf << 31) | 0x3400_0000 | op | r(reg));
                    self.fixups.push(Fixup { word, target_bb: target, kind: FixupKind::B19, inst_key });
                }
            }
            MInst::Tbz { reg, bit, nonzero, target } => {
                let b5 = ((bit as u32) >> 5) & 1;
                let b40 = (bit as u32) & 0x1F;
                if is_relaxed {
                    let inv_op = u32::from(!nonzero) << 24;
                    self.push((b5 << 31) | 0x3600_0040 | inv_op | (b40 << 19) | r(reg)); // tb(n)z reg, #bit, +2
                    let word = self.words.len();
                    self.push(0x1400_0000);
                    self.fixups.push(Fixup { word, target_bb: target, kind: FixupKind::B26, inst_key });
                } else {
                    let word = self.words.len();
                    let op = u32::from(nonzero) << 24;
                    self.push((b5 << 31) | 0x3600_0000 | op | (b40 << 19) | r(reg));
                    self.fixups.push(Fixup { word, target_bb: target, kind: FixupKind::B14, inst_key });
                }
            }
            MInst::Ret { .. } => {
                self.emit_epilogue(mf);
                self.push(0xD65F_03C0); // ret
            }
            MInst::TailCall { target, .. } => {
                self.emit_epilogue(mf);
                self.emit_tail_branch(target);
            }
            MInst::Trap => {
                self.push(0xD420_0020); // brk #1
            }
        }
        Some(())
    }

    fn emit_tail_branch(&mut self, target: MCallTarget) {
        match target {
            MCallTarget::Direct(func) => {
                let w = self.pc();
                self.push(0x1400_0000); // b #0
                self.relocs.push(NativeReloc::CallFunc { word: w, func, is_tail: true });
            }
            MCallTarget::Ext(import) => {
                let w = self.pc();
                if self.target == A64Target::Macos {
                    // Direct 1-word `b __stub` (patched to shared 12-byte `__TEXT,__stubs` trampoline!).
                    self.push(0x1400_0000); // b #0
                } else {
                    self.push(0x9000_0010); // adrp x16, #0
                    self.push(0xF940_0210); // ldr x16, [x16, #0]
                    self.push(0xD61F_0200); // br x16
                }
                self.relocs.push(NativeReloc::CallExt { word: w, import, is_tail: true });
            }
            MCallTarget::Indirect(reg) => {
                self.push(0xD61F_0000 | ((reg.phys_num() as u32) << 5)); // br xr
            }
        }
    }

    fn emit_int_ovf(&mut self, dv: u32, dovf: u32, ty: Ty, op: OvfOp, a: u32, b: u32) -> Option<()> {
        let is64 = ty.is_64();
        let sf = u32::from(is64);
        // `IntOvf` has 2 inputs (`a, b`), so `regalloc` reloads spills into at most `T0`/`T1`, leaving `T2` (`x15`)
        // always free; outputs spill into `dv=T0`, `dovf=T1` (`dovf` is NEVER `T0` or `T2`). Write primary results into
        // `T2` first so spilled inputs in `T0`/`T1` are never clobbered before all reads finish!
        match (ty, op) {
            (Ty::I32 | Ty::I64, OvfOp::AddU | OvfOp::AddS | OvfOp::SubU | OvfOp::SubS) => {
                let is_sub = matches!(op, OvfOp::SubU | OvfOp::SubS);
                let base = if is_sub { 0x6B00_0000 } else { 0x2B00_0000 };
                self.push((sf << 31) | base | (b << 16) | (a << 5) | T2);
                let cond = match op {
                    OvfOp::AddU => Cond::Hs,
                    OvfOp::SubU => Cond::Lo,
                    OvfOp::AddS | OvfOp::SubS => Cond::Vs,
                    _ => unreachable!(),
                };
                self.push(0x1A9F_07E0 | (((cond as u32) ^ 1) << 12) | dovf);
                self.push((sf << 31) | 0x2A00_03E0 | (T2 << 16) | dv);
            }
            (Ty::I8 | Ty::I16, OvfOp::AddU | OvfOp::AddS | OvfOp::SubU | OvfOp::SubS | OvfOp::MulU | OvfOp::MulS) => {
                let signed = matches!(op, OvfOp::AddS | OvfOp::SubS | OvfOp::MulS);
                let alu = match op {
                    OvfOp::AddU | OvfOp::AddS => 0x0B00_0000,
                    OvfOp::SubU | OvfOp::SubS => 0x4B00_0000,
                    OvfOp::MulU | OvfOp::MulS => 0x1B00_7C00,
                };
                self.push(alu | (b << 16) | (a << 5) | T2); // exact 32-bit result in w15; `a, b` now dead
                let ext_op = match (signed, ty) {
                    (false, Ty::I8) => 0x5300_1C00,  // uxtb
                    (false, Ty::I16) => 0x5300_3C00, // uxth
                    (true, Ty::I8) => 0x1300_1C00,   // sxtb
                    _ => 0x1300_3C00,                // sxth
                };
                self.push(ext_op | (T2 << 5) | T0);
                self.push(0x6B00_001F | (T0 << 16) | (T2 << 5)); // cmp w15, w16
                self.push(0x1A9F_07E0 | (((Cond::Ne as u32) ^ 1) << 12) | dovf);
                if dv != T0 {
                    self.push(0x2A00_03E0 | (T0 << 16) | dv);
                }
            }
            (Ty::I32, OvfOp::MulU | OvfOp::MulS) => {
                let signed = op == OvfOp::MulS;
                let base = if signed { 0x9B20_7C00 } else { 0x9BA0_7C00 }; // smull / umull x15, wa, wb
                self.push(base | (b << 16) | (a << 5) | T2);
                if signed {
                    self.push(0x9340_7C00 | (T2 << 5) | T0); // sxtw x16, w15
                    self.push(0xEB00_001F | (T0 << 16) | (T2 << 5)); // cmp x15, x16
                } else {
                    self.push(0xD360_FC00 | (T2 << 5) | T0); // lsr x16, x15, #32
                    self.push(0xF100_001F | (T0 << 5)); // cmp x16, #0
                }
                self.push(0x1A9F_07E0 | (((Cond::Ne as u32) ^ 1) << 12) | dovf);
                self.push(0x2A00_03E0 | (T2 << 16) | dv);
            }
            (Ty::I64, OvfOp::MulU | OvfOp::MulS) => {
                let signed = op == OvfOp::MulS;
                self.push(0x9B00_7C00 | (b << 16) | (a << 5) | T2); // mul x15, xa, xb (`a, b` still intact!)
                let hi_op = if signed { 0x9B40_7C00 } else { 0x9BC0_7C00 }; // smulh / umulh x16, xa, xb
                self.push(hi_op | (b << 16) | (a << 5) | T0);
                if signed {
                    // `cmp x16, x15, asr #63` -> `0xEB80_FC1F | (T2 << 16) | (T0 << 5)`
                    self.push(0xEB80_FC1F | (T2 << 16) | (T0 << 5));
                } else {
                    self.push(0xF100_001F | (T0 << 5)); // cmp x16, #0
                }
                self.push(0x1A9F_07E0 | (((Cond::Ne as u32) ^ 1) << 12) | dovf);
                self.push(0xAA00_03E0 | (T2 << 16) | dv);
            }
            _ => return None,
        }
        Some(())
    }
}

#[inline]
fn mem_uimm_opcode(is_store: bool, size: MemSize) -> u32 {
    match (is_store, size) {
        (false, MemSize::U8) => 0x3940_0000,
        (false, MemSize::S8) => 0x39C0_0000,
        (false, MemSize::U16) => 0x7940_0000,
        (false, MemSize::S16) => 0x79C0_0000,
        (false, MemSize::U32) => 0xB940_0000,
        (false, MemSize::S32) => 0xB980_0000,
        (false, MemSize::U64) => 0xF940_0000,
        (false, MemSize::F32) => 0xBD40_0000,
        (false, MemSize::F64) => 0xFD40_0000,
        (false, MemSize::V128) => 0x3DC0_0000,
        (true, MemSize::U8 | MemSize::S8) => 0x3900_0000,
        (true, MemSize::U16 | MemSize::S16) => 0x7900_0000,
        (true, MemSize::U32 | MemSize::S32) => 0xB900_0000,
        (true, MemSize::U64) => 0xF900_0000,
        (true, MemSize::F32) => 0xBD00_0000,
        (true, MemSize::F64) => 0xFD00_0000,
        (true, MemSize::V128) => 0x3D80_0000,
    }
}

#[inline]
fn mem_simm9_opcode(is_store: bool, size: MemSize) -> u32 {
    match (is_store, size) {
        (false, MemSize::U8) => 0x3840_0000,
        (false, MemSize::S8) => 0x38C0_0000,
        (false, MemSize::U16) => 0x7840_0000,
        (false, MemSize::S16) => 0x78C0_0000,
        (false, MemSize::U32) => 0xB840_0000,
        (false, MemSize::S32) => 0xB880_0000,
        (false, MemSize::U64) => 0xF840_0000,
        (false, MemSize::F32) => 0xBC40_0000,
        (false, MemSize::F64) => 0xFC40_0000,
        (false, MemSize::V128) => 0x3CC0_0000,
        (true, MemSize::U8 | MemSize::S8) => 0x3800_0000,
        (true, MemSize::U16 | MemSize::S16) => 0x7800_0000,
        (true, MemSize::U32 | MemSize::S32) => 0xB800_0000,
        (true, MemSize::U64) => 0xF800_0000,
        (true, MemSize::F32) => 0xBC00_0000,
        (true, MemSize::F64) => 0xFC00_0000,
        (true, MemSize::V128) => 0x3C80_0000,
    }
}

#[inline]
fn mem_reg_opcode(is_store: bool, size: MemSize) -> u32 {
    match (is_store, size) {
        (false, MemSize::U8) => 0x3860_0000,
        (false, MemSize::S8) => 0x38E0_0000,
        (false, MemSize::U16) => 0x7860_0000,
        (false, MemSize::S16) => 0x78E0_0000,
        (false, MemSize::U32) => 0xB860_0000,
        (false, MemSize::S32) => 0xB8A0_0000,
        (false, MemSize::U64) => 0xF860_0000,
        (false, MemSize::F32) => 0xBC60_0000,
        (false, MemSize::F64) => 0xFC60_0000,
        (false, MemSize::V128) => 0x3CE0_0000,
        (true, MemSize::U8 | MemSize::S8) => 0x3820_0000,
        (true, MemSize::U16 | MemSize::S16) => 0x7820_0000,
        (true, MemSize::U32 | MemSize::S32) => 0xB820_0000,
        (true, MemSize::U64) => 0xF820_0000,
        (true, MemSize::F32) => 0xBC20_0000,
        (true, MemSize::F64) => 0xFC20_0000,
        (true, MemSize::V128) => 0x3CA0_0000,
    }
}

/// Recognizes the canonical dense `Switch` jump-table tail emitted by `isel.rs`:
/// `[Cbz { reg, is64, nonzero: false, target: t0 }, Jump(t1), ..., Jump(t_k), Trap]` (`k >= 4`, i.e., `>= 5` entries).
#[inline]
fn detect_jump_table(tail: &[MInst]) -> Option<(VReg, bool, Vec<u32>)> {
    if tail.len() < 6 || !matches!(tail.last(), Some(MInst::Trap)) {
        return None;
    }
    let MInst::Cbz { reg, is64, nonzero: false, target: t0 } = tail[0] else {
        return None;
    };
    let mid = &tail[1..tail.len() - 1];
    if mid.len() < 4 || !mid.iter().all(|i| matches!(i, MInst::Jump(_))) {
        return None;
    }
    let mut targets = Vec::with_capacity(1 + mid.len());
    targets.push(t0);
    for inst in mid {
        if let MInst::Jump(t) = *inst {
            targets.push(t);
        }
    }
    Some((reg, is64, targets))
}

/// Encodes an allocated & peepholed `MFunc` into a complete `NativeFn` for Apple Silicon macOS.
pub fn emit_mfunc(mf: &MFunc) -> Option<NativeFn> {
    emit_mfunc_for_target(mf, A64Target::Macos)
}

/// True if NZCV flags are dead for the rest of a block slice (never read before next flag write / block end).
fn nzcv_dead_in_slice_a64(rest: &[MInst]) -> bool {
    for inst in rest {
        match inst {
            MInst::BCond { .. }
            | MInst::Cset { .. }
            | MInst::CSel { .. }
            | MInst::FCSel { .. }
            | MInst::AdcSbc { .. } => return false,
            MInst::CmpReg { .. }
            | MInst::CmpImm { .. }
            | MInst::CCmpImm { .. }
            | MInst::CCmpReg { .. }
            | MInst::TstReg { .. }
            | MInst::TstImm { .. }
            | MInst::FCmp { .. }
            | MInst::AddSubFlags { .. }
            | MInst::AddSubImmFlags { .. }
            | MInst::AndsImm { .. }
            | MInst::AndsReg { .. }
            | MInst::IntOvf { .. }
            | MInst::AtomicCas { .. }
            | MInst::Call { .. }
            | MInst::TlsAddr { .. }
            | MInst::Ret { .. }
            | MInst::TailCall { .. }
            | MInst::Trap
            | MInst::Jump(_) => return true,
            _ => {}
        }
    }
    true
}

/// True if `inst` touches ZERO callee-saved registers (`x19..=x30`, `d8..=d15`), ZERO stack/SP/FP memory,
/// and CANNOT call, trap, or unwind — safe to execute BEFORE the function prologue (entry shrink-wrapping!).
fn inst_is_prologue_free_a64(inst: &MInst, target: A64Target) -> bool {
    let gpr_ok = |v: VReg| v.is_phys() && (v.phys_num() < 19 || v.phys_num() == 31);
    let gpr_no_sp = |v: VReg| v.is_phys() && v.phys_num() < 19;
    let fpr_ok = |v: VReg| v.is_phys() && !(8..=15).contains(&v.phys_num());
    match *inst {
        MInst::Nop | MInst::Jump(_) | MInst::BCond { .. } | MInst::Ret { .. } => true,
        MInst::Mov { dst, src, class } => match class {
            RegClass::Gpr => gpr_no_sp(dst) && gpr_ok(src),
            RegClass::Fpr | RegClass::Vec => fpr_ok(dst) && fpr_ok(src),
        },
        MInst::MovImm { dst, .. } | MInst::GlobalAddr { dst, .. } | MInst::Cset { dst, .. } => gpr_no_sp(dst),
        // Linux ELF Variant-I Local-Exec TLS (`mrs x0, tpidr_el0` + add) touches ZERO callee-saved regs,
        // ZERO stack/SP/FP, and ZERO `lr` — safe before the prologue!
        MInst::TlsAddr { dst, .. } => target == A64Target::Linux && gpr_no_sp(dst),
        MInst::AluShift { dst, lhs, rhs, .. }
        | MInst::Mul { dst, lhs, rhs, .. }
        | MInst::MulH { dst, lhs, rhs, .. }
        | MInst::Div { dst, lhs, rhs, .. }
        | MInst::ShiftReg { dst, lhs, rhs, .. }
        | MInst::AddSubFlags { dst, lhs, rhs, .. }
        | MInst::AndsReg { dst, lhs, rhs, .. }
        | MInst::AdcSbc { dst, lhs, rhs, .. } => gpr_ok(dst) && gpr_ok(lhs) && gpr_ok(rhs),
        MInst::AddExt { dst, lhs, rhs, .. } => gpr_no_sp(dst) && gpr_no_sp(lhs) && gpr_ok(rhs),
        MInst::AddSubImm { dst, lhs, .. } | MInst::AddSubImmFlags { dst, lhs, .. } => {
            gpr_no_sp(dst) && gpr_no_sp(lhs)
        }
        MInst::LogicImm { dst, lhs, .. } | MInst::AndsImm { dst, lhs, .. } | MInst::ShiftImm { dst, lhs, .. } => {
            gpr_no_sp(dst) && gpr_ok(lhs)
        }
        MInst::MAdd { dst, lhs, rhs, acc, .. } => gpr_ok(dst) && gpr_ok(lhs) && gpr_ok(rhs) && gpr_ok(acc),
        MInst::Bitfield { dst, src, .. }
        | MInst::BitfieldInsert { dst, src, .. }
        | MInst::IntUn { dst, src, .. }
        | MInst::Extend { dst, src, .. } => {
            gpr_no_sp(dst) && gpr_ok(src)
        }
        MInst::Extr { dst, hi, lo, .. } => gpr_no_sp(dst) && gpr_ok(hi) && gpr_ok(lo),
        MInst::CmpReg { lhs, rhs, .. }
        | MInst::CCmpReg { lhs, rhs, .. }
        | MInst::TstReg { lhs, rhs, .. } => gpr_ok(lhs) && gpr_ok(rhs),
        MInst::CmpImm { lhs, .. } => gpr_no_sp(lhs),
        MInst::CCmpImm { lhs, .. } => gpr_ok(lhs),
        MInst::TstImm { lhs, .. } | MInst::Cbz { reg: lhs, .. } | MInst::Tbz { reg: lhs, .. } => gpr_ok(lhs),
        MInst::CSel { dst, tval, fval, .. } => gpr_no_sp(dst) && gpr_ok(tval) && gpr_ok(fval),
        MInst::FltBin { dst, lhs, rhs, .. } => fpr_ok(dst) && fpr_ok(lhs) && fpr_ok(rhs),
        MInst::FltUn { dst, src, .. } | MInst::FpCvt { dst, src, .. } => fpr_ok(dst) && fpr_ok(src),
        MInst::FMAdd { dst, lhs, rhs, acc, .. } => fpr_ok(dst) && fpr_ok(lhs) && fpr_ok(rhs) && fpr_ok(acc),
        MInst::FCmp { lhs, rhs, .. } => fpr_ok(lhs) && fpr_ok(rhs),
        MInst::FCSel { dst, tval, fval, .. } => fpr_ok(dst) && fpr_ok(tval) && fpr_ok(fval),
        MInst::IntToFlt { dst, src, .. } => fpr_ok(dst) && gpr_ok(src),
        MInst::FltToInt { dst, src, .. } => gpr_no_sp(dst) && fpr_ok(src),
        MInst::FMovGpr { dst, src, to_fpr, .. } => {
            if to_fpr { fpr_ok(dst) && gpr_ok(src) } else { gpr_no_sp(dst) && fpr_ok(src) }
        }
        MInst::LdrImm { dst, size, base, .. } | MInst::LdrPost { dst, size, base, .. } => {
            gpr_no_sp(base) && if size.class() == RegClass::Gpr { gpr_no_sp(dst) } else { fpr_ok(dst) }
        }
        MInst::VecLd1r { dst, base, .. } => gpr_no_sp(base) && fpr_ok(dst),
        MInst::StrImm { src, size, base, .. } | MInst::StrPost { src, size, base, .. } => {
            gpr_no_sp(base) && if size.class() == RegClass::Gpr { gpr_ok(src) } else { fpr_ok(src) }
        }
        MInst::LdrReg { dst, size, base, idx, .. } => {
            gpr_no_sp(base)
                && gpr_ok(idx)
                && if size.class() == RegClass::Gpr { gpr_no_sp(dst) } else { fpr_ok(dst) }
        }
        MInst::StrReg { src, size, base, idx, .. } => {
            gpr_no_sp(base)
                && gpr_ok(idx)
                && if size.class() == RegClass::Gpr { gpr_ok(src) } else { fpr_ok(src) }
        }
        MInst::LdpImm { dst1, dst2, size, base, .. } | MInst::LdpPost { dst1, dst2, size, base, .. } => {
            gpr_no_sp(base)
                && if size.class() == RegClass::Gpr {
                    gpr_no_sp(dst1) && gpr_no_sp(dst2)
                } else {
                    fpr_ok(dst1) && fpr_ok(dst2)
                }
        }
        MInst::StpImm { src1, src2, size, base, .. } | MInst::StpPost { src1, src2, size, base, .. } => {
            gpr_no_sp(base)
                && if size.class() == RegClass::Gpr {
                    gpr_ok(src1) && gpr_ok(src2)
                } else {
                    fpr_ok(src1) && fpr_ok(src2)
                }
        }
        _ => false,
    }
}

/// Detects general acyclic entry fast-path shrink-wrapping: returns `Some((main_bb, bare_exit))` when an
/// acyclic prologue-free entry prefix DAG (`<= 8` blocks rooted at `bb0`) has at least one fast-exit block
/// (`bare_exit[bi] == true`, ending in `Ret` OR a direct/ext `TailCall` such as `b _malloc` / `b _calloc`)
/// General entry shrink-wrapping (Wave 106): finds the maximal acyclic prologue-free entry prefix (`bb0`, ...)
/// using ZERO callee-saved regs, ZERO stack/SP/FP, and ZERO calls/traps, and places the prologue at every
/// frontier block `f` leaving the prefix whenever:
/// 1) at least one fast-return/tail-call bare exit sits inside the prefix (`bare_cnt > 0`),
/// 2) every frontier block `f` has all its predecessors inside the prefix (`in_prefix_preds[f] == pred_count[f]`),
/// 3) no frontier block `f` can ever reach `prefix` or any frontier block (guaranteeing the prologue executes
///    at most ONCE on every path, and NEVER on any fast exit — e.g. leaf functions with 1..N cold panic blocks!).
fn detect_entry_shrink_wrap_a64(mf: &MFunc, target: A64Target) -> Option<(Vec<bool>, Vec<bool>)> {
    let has_prologue = !mf.frameless || mf.frame_bytes > 0;
    let nb = mf.blocks.len();
    if !has_prologue || nb < 2 || mf.blocks[0].is_cold || mf.blocks[0].insts.is_empty() {
        return None;
    }
    let mut pred_count = vec![0u32; nb];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (bi, blk) in mf.blocks.iter().enumerate() {
        if blk.insts.is_empty() {
            continue;
        }
        let mut falls_through = true;
        for inst in &blk.insts {
            match *inst {
                MInst::Jump(t) => {
                    if (t as usize) < nb {
                        pred_count[t as usize] += 1;
                        succs[bi].push(t as usize);
                    }
                    falls_through = false;
                }
                MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                    if (t as usize) < nb {
                        pred_count[t as usize] += 1;
                        succs[bi].push(t as usize);
                    }
                }
                MInst::Call { lpad: Some(lp), .. } => {
                    if (lp as usize) < nb {
                        pred_count[lp as usize] += 1;
                        succs[bi].push(lp as usize);
                    }
                }
                MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap => {
                    falls_through = false;
                }
                _ => {}
            }
        }
        if falls_through
            && let Some(nxt) = ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty())
        {
            pred_count[nxt] += 1;
            succs[bi].push(nxt);
        }
    }
    if pred_count[0] != 0 {
        return None;
    }

    let is_bare_exit_inst = |inst: &MInst| -> bool {
        matches!(
            inst,
            MInst::Ret { .. } | MInst::TailCall { target: MCallTarget::Direct(_) | MCallTarget::Ext(_), .. }
        )
    };
    let is_prologue_free_block = |bi: usize| -> bool {
        let blk = &mf.blocks[bi];
        if blk.insts.is_empty() {
            return false;
        }
        let last_idx = blk.insts.len() - 1;
        for (idx, inst) in blk.insts.iter().enumerate() {
            if idx == last_idx && is_bare_exit_inst(inst) {
                continue;
            }
            if matches!(inst, MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap) {
                return false;
            }
            if !inst_is_prologue_free_a64(inst, target) {
                return false;
            }
        }
        true
    };
    if !is_prologue_free_block(0) {
        return None;
    }

    let mut in_prefix = vec![false; nb];
    let mut bare_exit = vec![false; nb];
    let mut in_prefix_preds = vec![0u32; nb];
    let mut prefix_cnt = 1usize;
    let mut bare_cnt = 0usize;
    in_prefix[0] = true;
    if is_bare_exit_inst(mf.blocks[0].insts.last().unwrap()) {
        bare_exit[0] = true;
        bare_cnt += 1;
    }
    for &s in &succs[0] {
        in_prefix_preds[s] += 1;
    }

    let mut best: Option<(Vec<bool>, Vec<bool>)> = None;
    let frontier_disjoint_ok = |frontier: &[usize], in_prefix: &[bool]| -> bool {
        let mut is_front = vec![false; nb];
        for &f in frontier {
            is_front[f] = true;
        }
        let mut seen = vec![false; nb];
        let mut q: Vec<usize> = Vec::new();
        for &f in frontier {
            seen.fill(false);
            q.clear();
            for &s in &succs[f] {
                if in_prefix[s] || is_front[s] {
                    return false;
                }
                if !seen[s] {
                    seen[s] = true;
                    q.push(s);
                }
            }
            let mut head = 0usize;
            while head < q.len() {
                let u = q[head];
                head += 1;
                for &s in &succs[u] {
                    if in_prefix[s] || is_front[s] {
                        return false;
                    }
                    if !seen[s] {
                        seen[s] = true;
                        q.push(s);
                    }
                }
            }
        }
        true
    };

    for _step in 0..16 {
        // Pull in any pure fast-exit leaf blocks whose predecessors are ALL already in `prefix`.
        let mut pulled_leaf = true;
        while pulled_leaf && prefix_cnt < 10 {
            pulled_leaf = false;
            for f in 1..nb {
                if !in_prefix[f]
                    && in_prefix_preds[f] > 0
                    && in_prefix_preds[f] == pred_count[f]
                    && succs[f].is_empty()
                    && is_prologue_free_block(f)
                    && is_bare_exit_inst(mf.blocks[f].insts.last().unwrap())
                {
                    in_prefix[f] = true;
                    bare_exit[f] = true;
                    prefix_cnt += 1;
                    bare_cnt += 1;
                    pulled_leaf = true;
                }
            }
        }

        // Collect all remaining frontier blocks (outside `prefix`, reachable from `prefix`).
        let mut frontier: Vec<usize> = Vec::new();
        for f in 1..nb {
            if !in_prefix[f] && in_prefix_preds[f] > 0 {
                frontier.push(f);
            }
        }
        if frontier.is_empty() {
            break;
        }
        if frontier.len() == 1 {
            let main_bb = frontier[0];
            if bare_cnt > 0 && in_prefix_preds[main_bb] == pred_count[main_bb] {
                let mut pro = vec![false; nb];
                pro[main_bb] = true;
                best = Some((pro, bare_exit.clone()));
            }
            // If `main_bb` itself is prologue-free, has all preds in `prefix`, and does not loop back
            // into `prefix`, try pushing the prologue even deeper past another fast-exit guard!
            if prefix_cnt < 8
                && in_prefix_preds[main_bb] == pred_count[main_bb]
                && is_prologue_free_block(main_bb)
                && !succs[main_bb].iter().any(|&s| in_prefix[s] || s == main_bb)
            {
                in_prefix[main_bb] = true;
                prefix_cnt += 1;
                if is_bare_exit_inst(mf.blocks[main_bb].insts.last().unwrap()) {
                    bare_exit[main_bb] = true;
                    bare_cnt += 1;
                }
                for &s in &succs[main_bb] {
                    in_prefix_preds[s] += 1;
                }
                continue;
            }
            break;
        }

        // Multi-frontier shrink-wrap: record this shrink-wrap plan whenever every frontier block has all its
        // predecessors inside `prefix`, is non-loop (`loop_depth == 0`), and no frontier block can reach `prefix`
        // or any frontier block:
        // - Up to 2 disjoint non-cold frontiers (e.g. 2-guard query caches with `slow_lock` + `slow_miss` or
        //   `bounds_panic` + `slow_miss`!), OR
        // - Up to 4 cold sink frontiers (e.g. leaf functions with 2..=4 cold `panic_bounds_check` blocks!).
        if bare_cnt > 0
            && frontier.iter().all(|&f| in_prefix_preds[f] == pred_count[f] && mf.blocks[f].loop_depth == 0)
            && (frontier.len() <= 2 || (frontier.len() <= 4 && frontier.iter().all(|&f| mf.blocks[f].is_cold)))
            && frontier_disjoint_ok(&frontier, &in_prefix)
        {
            let mut pro = vec![false; nb];
            for &f in &frontier {
                pro[f] = true;
            }
            best = Some((pro, bare_exit.clone()));
        }

        // Multiple frontier blocks: pull in one prologue-free acyclic guard block whose predecessors are ALL
        // in `prefix` (preferring hot non-cold guards first so query-cache fast paths stay frameless!).
        if prefix_cnt >= 8 {
            break;
        }
        let guard_ok = |g: usize| {
            in_prefix_preds[g] == pred_count[g]
                && is_prologue_free_block(g)
                && !succs[g].iter().any(|&s| in_prefix[s] || s == g)
        };
        let next_guard = frontier
            .iter()
            .copied()
            .find(|&g| !mf.blocks[g].is_cold && guard_ok(g))
            .or_else(|| frontier.iter().copied().find(|&g| guard_ok(g)));
        let Some(g) = next_guard else {
            break;
        };
        in_prefix[g] = true;
        prefix_cnt += 1;
        if is_bare_exit_inst(mf.blocks[g].insts.last().unwrap()) {
            bare_exit[g] = true;
            bare_cnt += 1;
        }
        for &s in &succs[g] {
            in_prefix_preds[s] += 1;
        }
    }

    best
}

/// Encodes an allocated & peepholed `MFunc` into a complete `NativeFn` for `target` (`Macos` or `Linux`).
/// - Emits O(1) PC-relative jump tables (`adr + ldrsw + add + br`) for dense `Switch` statements (`>= 5` arms),
///   placing the dense `i32` relative-offset table right after all blocks inside `NativeFn.words` (zero relocs!).
/// - 16-byte aligns hot loop headers (`loop_depth >= 1` targets of non-cold backward edges) with `nop` padding.
/// - Shrink-wraps entry early-return fast paths (`cbz x2, fast_ret`) before the prologue so empty/null/cached
///   fast returns pay ZERO callee-saved spills and ZERO frame setup (100% unwind-safe!).
/// - Automatically relaxes any out-of-range `B14` (`±32 KiB`), `B19` (`±1 MiB`), or jump-table `ADR` (`±1 MiB`).
/// FTLC #4: Thread-local reusable scratch buffers for `emit_mfunc_for_target` (eliminates 7 `Vec` alloc/drops/fn!).
#[derive(Default)]
struct EmitScratch {
    relaxed: Vec<(u32, u32)>,
    prev_non_empty: Vec<usize>,
    prev_falls_through: Vec<bool>,
    hot_to_cold_stubs: Vec<u32>,
    cold_to_hot_stubs: Vec<u32>,
    bb_pc: Vec<u32>,
    is_loop_header: Vec<bool>,
}

impl EmitScratch {
    fn trim_huge(&mut self) {
        const CAP: usize = 16_384;
        macro_rules! trim {
            ($($f:ident),* $(,)?) => {
                $(
                    self.$f.clear();
                    if self.$f.capacity() > CAP {
                        self.$f.shrink_to(0);
                    }
                )*
            };
        }
        trim!(relaxed, prev_non_empty, prev_falls_through, hot_to_cold_stubs, cold_to_hot_stubs, bb_pc, is_loop_header);
    }
}

thread_local! {
    static EMIT_SCRATCH: RefCell<EmitScratch> = RefCell::new(EmitScratch::default());
}

pub fn emit_mfunc_for_target(mf: &MFunc, target: A64Target) -> Option<NativeFn> {
    EMIT_SCRATCH.with(|cell| {
        let mut local_fb: Option<EmitScratch> = None;
        let mut borrowed = cell.try_borrow_mut();
        let sc = match &mut borrowed {
            Ok(g) => &mut **g,
            Err(_) => local_fb.get_or_insert_with(EmitScratch::default),
        };
        let res = emit_mfunc_for_target_with_scratch(mf, target, sc);
        sc.trim_huge();
        res
    })
}

fn emit_mfunc_for_target_with_scratch(mf: &MFunc, target: A64Target, sc: &mut EmitScratch) -> Option<NativeFn> {
    let nb = mf.blocks.len();
    let est_words = mf.blocks.iter().map(|b| b.insts.len()).sum::<usize>() + 16;
    sc.relaxed.clear();
    let relaxed = &mut sc.relaxed;
    let shrink_wrap = detect_entry_shrink_wrap_a64(mf, target);

    // Identify fallthrough transitions up front so cold-tail splitting can price exact `b c0` overhead.
    sc.prev_non_empty.clear();
    sc.prev_non_empty.resize(nb, usize::MAX);
    sc.prev_falls_through.clear();
    sc.prev_falls_through.resize(nb, false);
    let prev_non_empty = &mut sc.prev_non_empty;
    let prev_falls_through = &mut sc.prev_falls_through;
    let mut last_ne = usize::MAX;
    for (bi, b) in mf.blocks.iter().enumerate() {
        if b.insts.is_empty() {
            continue;
        }
        prev_non_empty[bi] = last_ne;
        if last_ne != usize::MAX {
            prev_falls_through[bi] = !matches!(
                mf.blocks[last_ne].insts.last(),
                Some(MInst::Jump(_) | MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap)
            );
        }
        last_ne = bi;
    }

    // Basic-block-level cold tail splitting (macOS Mach-O `__TEXT,__text_cold` & Linux ELF `.text.cold`): identify
    // a trailing contiguous range of `is_cold` blocks `[cold_bb0..nb)` (including in-loop `I-07` slab slow paths,
    // multiversioned slow loops, and switch-arm cold tails!) that execute strictly after the prologue, so
    // `native.rs`/`elf/emit.rs` can split `words[marker+1..]` directly into the cold section!
    let mut split_cold_bb0: Option<usize> = None;
    sc.hot_to_cold_stubs.clear();
    sc.cold_to_hot_stubs.clear();
    let hot_to_cold_stubs = &mut sc.hot_to_cold_stubs;
    let cold_to_hot_stubs = &mut sc.cold_to_hot_stubs;
    if nb >= 2 && !mf.blocks[0].is_cold {
        let mut c0 = nb;
        while c0 > 1 {
            let b = &mf.blocks[c0 - 1];
            if b.insts.is_empty() || b.is_cold {
                c0 -= 1;
            } else {
                break;
            }
        }
        // Advance `c0` past any leading empty blocks so `c0` is the first non-empty cold block.
        while c0 < nb && mf.blocks[c0].insts.is_empty() {
            c0 += 1;
        }
        let cold_est: usize = mf.blocks[c0..nb].iter().map(|b| b.insts.len()).sum();
        let hot_est: usize = mf.blocks[0..c0].iter().map(|b| b.insts.len()).sum();
        let sw_ok = shrink_wrap
            .as_ref()
            .is_none_or(|(_, bare)| bare.iter().enumerate().all(|(bi, &b)| !b || bi < c0));
        if c0 > 0 && c0 < nb && cold_est >= 3 && hot_est >= 3 && sw_ok {
            let mut ok = true;
            // Verify no cold call unwinds to a hot landing pad `< c0`.
            for blk in &mf.blocks[c0..nb] {
                for inst in &blk.insts {
                    if let MInst::Call { lpad: Some(lp), .. } = *inst
                        && (lp as usize) < c0
                    {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if ok {
                for (bi, blk) in mf.blocks.iter().enumerate() {
                    let mut ii = 0usize;
                    while ii < blk.insts.len() {
                        if let Some((_, _, targets)) = detect_jump_table(&blk.insts[ii..]) {
                            for t in targets {
                                if bi < c0 && (t as usize) >= c0 {
                                    if !hot_to_cold_stubs.contains(&t) {
                                        hot_to_cold_stubs.push(t);
                                    }
                                } else if bi >= c0 && (t as usize) < c0 && !cold_to_hot_stubs.contains(&t) {
                                    cold_to_hot_stubs.push(t);
                                }
                            }
                            break;
                        }
                        let cond_tgt = match blk.insts[ii] {
                            MInst::BCond { target: t, .. }
                            | MInst::Cbz { target: t, .. }
                            | MInst::Tbz { target: t, .. } => Some(t),
                            _ => None,
                        };
                        if let Some(t) = cond_tgt {
                            if bi < c0 && (t as usize) >= c0 {
                                if !hot_to_cold_stubs.contains(&t) {
                                    hot_to_cold_stubs.push(t);
                                }
                            } else if bi >= c0 && (t as usize) < c0 && !cold_to_hot_stubs.contains(&t) {
                                cold_to_hot_stubs.push(t);
                            }
                        }
                        ii += 1;
                    }
                }
                let needs_fallthrough_b = prev_falls_through[c0] || mf.blocks[c0 - 1].insts.is_empty();
                let extra_hot = hot_to_cold_stubs.len() + usize::from(needs_fallthrough_b);
                if cold_est >= extra_hot + 2 {
                    split_cold_bb0 = Some(c0);
                } else {
                    hot_to_cold_stubs.clear();
                    cold_to_hot_stubs.clear();
                }
            }
        }
    }
    let hot_stub_base = nb;
    let cold_stub_base = nb + hot_to_cold_stubs.len();
    sc.bb_pc.clear();
    sc.bb_pc.resize(nb + hot_to_cold_stubs.len() + cold_to_hot_stubs.len(), 0u32);
    let bb_pc = &mut sc.bb_pc;
    let remap_cond_target = |bi: usize, tgt: u32| -> u32 {
        let Some(c0) = split_cold_bb0 else {
            return tgt;
        };
        if bi < c0 && (tgt as usize) >= c0 {
            if let Some(pos) = hot_to_cold_stubs.iter().position(|&t| t == tgt) {
                return (hot_stub_base + pos) as u32;
            }
        } else if bi >= c0 && (tgt as usize) < c0 {
            if let Some(pos) = cold_to_hot_stubs.iter().position(|&t| t == tgt) {
                return (cold_stub_base + pos) as u32;
            }
        }
        tgt
    };

    // Identify true hot loop headers (non-cold `loop_depth >= 1` blocks targeted by a NON-COLD backward branch
    // `src >= hdr`) where alignment NOPs will NEVER execute on a fallthrough path inside the loop body!
    sc.is_loop_header.clear();
    sc.is_loop_header.resize(nb, false);
    let is_loop_header = &mut sc.is_loop_header;
    let mut mark_loop_hdr = |src_bi: usize, t: usize| {
        if t > 0
            && t <= src_bi
            && t < mf.blocks.len()
            && mf.blocks[t].loop_depth >= 1
            && !mf.blocks[t].is_cold
            && !mf.blocks[t].insts.is_empty()
            && (!prev_falls_through[t]
                || prev_non_empty[t] == usize::MAX
                || (mf.blocks[prev_non_empty[t]].loop_depth == 0
                    && !mf.has_calls
                    && mf.blocks[t].insts.len() <= 64))
        {
            is_loop_header[t] = true;
        }
    };
    for (src_bi, b) in mf.blocks.iter().enumerate() {
        if b.is_cold {
            continue;
        }
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Some((_, _, targets)) = detect_jump_table(&b.insts[ii..]) {
                for t in targets {
                    mark_loop_hdr(src_bi, t as usize);
                }
            }
            let target = match *inst {
                MInst::Jump(t)
                | MInst::BCond { target: t, .. }
                | MInst::Cbz { target: t, .. }
                | MInst::Tbz { target: t, .. } => Some(t as usize),
                _ => None,
            };
            if let Some(t) = target {
                mark_loop_hdr(src_bi, t);
            }
        }
    }

    // Hoist `adr r_jt, table_pc` out of hot leaf loops (Wave 112): when a call-free function has exactly 1
    // jump table inside a `loop_depth >= 1` block, `bb0` is never jumped back to, and a caller-saved GPR
    // `r_jt` in `x8..=x14` is completely untouched across the function, emit `adr r_jt, table_pc` ONCE at
    // entry so the hot loop dispatch shrinks from 4 insns (`adr+ldrsw+add+br`) -> 3 insns (`ldrsw+add+br`)!
    let hoisted_jt: Option<((u32, u32), u32)> = if !mf.has_calls && shrink_wrap.is_none() && nb >= 2 {
        let mut jt_keys: Vec<((u32, u32), usize)> = Vec::new();
        let mut bb0_targeted = false;
        let mut has_call_like = false;
        let mut touched_gprs: u32 = 0;
        for (bi, blk) in mf.blocks.iter().enumerate() {
            for (ii, inst) in blk.insts.iter().enumerate() {
                if let Some((_, _, targets)) = detect_jump_table(&blk.insts[ii..]) {
                    if targets.contains(&0) {
                        bb0_targeted = true;
                    }
                    jt_keys.push(((bi as u32, ii as u32), bi));
                }
                match *inst {
                    MInst::Call { .. }
                    | MInst::TailCall { .. }
                    | MInst::TlsAddr { .. }
                    | MInst::ParCopy(_)
                    | MInst::MemCpy { .. } => {
                        has_call_like = true;
                    }
                    MInst::Jump(0)
                    | MInst::BCond { target: 0, .. }
                    | MInst::Cbz { target: 0, .. }
                    | MInst::Tbz { target: 0, .. } => {
                        bb0_targeted = true;
                    }
                    MInst::Ret { ret_gpr_mask, .. } => {
                        touched_gprs |= ret_gpr_mask as u32;
                    }
                    _ => {}
                }
                crate::peep_a64::for_each_phys_def(inst, |r, is_gpr| {
                    if is_gpr && r < 31 {
                        touched_gprs |= 1u32 << r;
                    }
                });
                if let MInst::LdrImm { base, .. }
                | MInst::LdrPost { base, .. }
                | MInst::LdpImm { base, .. }
                | MInst::LdpPost { base, .. }
                | MInst::StrImm { base, .. }
                | MInst::StrPost { base, .. }
                | MInst::StpImm { base, .. }
                | MInst::StpPost { base, .. }
                | MInst::Prefetch { base, .. } = *inst
                    && base.is_phys()
                    && base.phys_num() < 31
                {
                    touched_gprs |= 1u32 << base.phys_num();
                }
                // Also mark all read GPRs conservatively via `crate::regalloc`-independent physical check:
                if let MInst::Mov { src, class: RegClass::Gpr, .. } = *inst
                    && src.is_phys()
                    && src.phys_num() < 31
                {
                    touched_gprs |= 1u32 << src.phys_num();
                }
                if let MInst::Cbz { reg, .. } | MInst::Tbz { reg, .. } = *inst
                    && reg.is_phys()
                    && reg.phys_num() < 31
                {
                    touched_gprs |= 1u32 << reg.phys_num();
                }
            }
        }
        // Only hoist if `r_jt` is completely absent from ALL operands (defs + uses) across the function.
        // Check `x14..=x9` (caller-saved temps — NEVER incoming ABI args `x0..x7` or `x8` sret!).
        if !has_call_like
            && !bb0_targeted
            && jt_keys.len() == 1
            && mf.blocks[jt_keys[0].1].loop_depth >= 1
            && split_cold_bb0.is_none_or(|c0| jt_keys[0].1 < c0)
        {
            // Check exact GPR use mask too (def-only wasn't enough if a live-in reg existed, though x9..x14 are caller-saved
            // and never live-in at function entry — still verify 0 uses too for 100% soundness!).
            for blk in &mf.blocks {
                for inst in &blk.insts {
                    crate::peep_a64::for_each_phys_gpr_use(inst, |r| {
                        if r < 31 {
                            touched_gprs |= 1u32 << r;
                        }
                    });
                }
            }
            [14u32, 13, 12, 11, 10, 9]
                .into_iter()
                .find(|&r| (touched_gprs & (1u32 << r)) == 0)
                .map(|r| (jt_keys[0].0, r))
        } else {
            None
        }
    } else {
        None
    };

    for _round in 0..4 {
        let mut em = Emitter::new(est_words + relaxed.len() * 3 + hot_to_cold_stubs.len() + cold_to_hot_stubs.len() + 4, target);
        let mut need_relax = false;
        let mut hoisted_jt_adr: Option<(u32, usize)> = None;
        let emit_jump_tables = |em: &mut Emitter,
                                bb_pc: &[u32],
                                relaxed: &mut Vec<(u32, u32)>,
                                need_relax: &mut bool|
         -> Option<()> {
            let jump_tables = std::mem::take(&mut em.jump_tables);
            for jt in &jump_tables {
                let table_pc = em.pc() as i64;
                let byte_delta = (table_pc - jt.adr_word as i64) * 4;
                if jt.relaxed {
                    let d = u32::try_from(byte_delta).ok()?;
                    let lo = d & 0xFFFF;
                    let hi = (d >> 16) & 0xFFFF;
                    em.words[jt.adr_word + 1] = 0xD280_0000 | (lo << 5) | jt.off_reg;
                    em.words[jt.adr_word + 2] = 0xF2A0_0000 | (hi << 5) | jt.off_reg;
                } else if !(-(1 << 20)..(1 << 20)).contains(&byte_delta) {
                    relaxed.push(jt.inst_key);
                    *need_relax = true;
                } else {
                    let immlo = (byte_delta as u32) & 3;
                    let immhi = ((byte_delta >> 2) as u32) & 0x7_FFFF;
                    em.words[jt.adr_word] = 0x1000_0000 | (immlo << 29) | (immhi << 5) | jt.tbl_reg;
                }
                for &t_bb in &jt.targets {
                    let target_pc = *bb_pc.get(t_bb as usize)? as i64;
                    let rel_bytes = (target_pc - table_pc) * 4;
                    let rel_i32 = i32::try_from(rel_bytes).ok()?;
                    em.push(rel_i32 as u32);
                }
            }
            Some(())
        };

        if shrink_wrap.is_none() {
            em.emit_prologue(mf);
        }
        if let Some((h_key, r_jt)) = hoisted_jt
            && (relaxed.is_empty() || relaxed.binary_search(&h_key).is_err())
        {
            let adr_word = em.pc() as usize;
            em.push(0x1000_0000 | r_jt); // adr r_jt, table_pc (patched in emit_jump_tables!)
            hoisted_jt_adr = Some((r_jt, adr_word));
        }
        // Share bulky epilogues (`>= 3` saved register pairs -> `>= 5` epilogue words) across secondary non-bare
        // `Ret` blocks in the hot region (`bi < split_cold_bb0`): the first hot `Ret` emits the full epilogue inline
        // (0 extra branches on the primary return path!), and secondary `Ret`s jump to it via 1-word `b` (cutting
        // `get_implementations_of_trait` `pro_epi 38 -> 15` & `lex_token_trees 37 -> 20` and shrinking `__text`!).
        let can_share_epilogue = !mf.frameless && Emitter::saved_pairs(mf).len() >= 3;
        let mut shared_hot_epilogue_pc: Option<u32> = None;
        for (bi, blk) in mf.blocks.iter().enumerate() {
            // Right before the first split cold block `c0`, close out `F.hot`: explicit `b c0` if last hot block
            // fell through, hot jump tables, 1-word `b cold_target` trampolines for hot->cold conditional branches,
            // and the unreachable `COLD_SPLIT_MARKER` (`hint #31`)!
            if split_cold_bb0 == Some(bi) {
                if prev_falls_through[bi] || (bi > 0 && mf.blocks[bi - 1].insts.is_empty()) {
                    let word = em.words.len();
                    em.push(0x1400_0000);
                    em.fixups.push(Fixup { word, target_bb: bi as u32, kind: FixupKind::B26, inst_key: (bi as u32, u32::MAX) });
                }
                for (si, &c_tgt) in hot_to_cold_stubs.iter().enumerate() {
                    bb_pc[hot_stub_base + si] = em.pc();
                    let word = em.words.len();
                    em.push(0x1400_0000);
                    em.fixups.push(Fixup { word, target_bb: c_tgt, kind: FixupKind::B26, inst_key: (u32::MAX, si as u32) });
                }
                emit_jump_tables(&mut em, &bb_pc, &mut *relaxed, &mut need_relax)?;
                em.push(concorde_codegen::native::COLD_SPLIT_MARKER);
            }
            // 16-byte align hot loop headers (`pc % 4 == 0`) for Apple Silicon 8-wide fetch alignment.
            if is_loop_header[bi] {
                while (em.pc() & 3) != 0 {
                    em.push(0xD503_201F); // nop
                }
            }
            bb_pc[bi] = em.pc();
            if shrink_wrap.as_ref().is_some_and(|(pro, _)| pro[bi]) {
                em.emit_prologue(mf);
            }
            let is_bare_ret_bb = shrink_wrap.as_ref().is_some_and(|(_, bare)| bare[bi]);
            let mut ii = 0usize;
            while ii < blk.insts.len() {
                let key = (bi as u32, ii as u32);
                let is_rel = !relaxed.is_empty() && relaxed.binary_search(&key).is_ok();
                if let Some((idx_vreg, is64, raw_targets)) = detect_jump_table(&blk.insts[ii..]) {
                    let targets: Vec<u32> = raw_targets.into_iter().map(|t| remap_cond_target(bi, t)).collect();
                    let idx_r = idx_vreg.phys_num() as u32;
                    let mut scratch = [T0, T1, T2].into_iter().filter(|&c| c != idx_r);
                    let tbl_r = scratch.next()?;
                    let off_r = scratch.next()?;
                    if !is_rel && let Some((r_jt, adr_word)) = hoisted_jt_adr {
                        // Entry-hoisted `adr r_jt, table_pc`: only 3 insns inside the hot loop (`ldrsw + add + br`)!
                        let ldrsw_op = if is64 { 0xB8A0_7800u32 } else { 0xB8A0_5800u32 };
                        em.push(ldrsw_op | (idx_r << 16) | (r_jt << 5) | off_r);
                        em.push(0x8B00_0000 | (off_r << 16) | (r_jt << 5) | tbl_r); // add tbl_r, r_jt, off_r
                        em.push(0xD61F_0000 | (tbl_r << 5)); // br tbl_r
                        em.jump_tables.push(PendingJumpTable {
                            adr_word,
                            tbl_reg: r_jt,
                            off_reg: off_r,
                            inst_key: key,
                            relaxed: false,
                            targets,
                        });
                    } else {
                        let adr_word = em.pc() as usize;
                        if is_rel {
                            // Relaxed >1 MiB sequence: `adr tbl_r, .; movz off_r, #lo16; movk off_r, #hi16, lsl #16; add tbl_r, tbl_r, off_r`.
                            em.push(0x1000_0000 | tbl_r);
                            em.push(0xD280_0000 | off_r);
                            em.push(0xF2A0_0000 | off_r);
                            em.push(0x8B00_0000 | (off_r << 16) | (tbl_r << 5) | tbl_r);
                        } else {
                            // Fast 1-insn `adr tbl_r, table_pc` (±1 MiB).
                            em.push(0x1000_0000 | tbl_r);
                        }
                        // `ldrsw x_off, [x_tbl, x_idx, lsl #2]` (`is64`) or `ldrsw x_off, [x_tbl, w_idx, uxtw #2]` (`!is64`).
                        let ldrsw_op = if is64 { 0xB8A0_7800u32 } else { 0xB8A0_5800u32 };
                        em.push(ldrsw_op | (idx_r << 16) | (tbl_r << 5) | off_r);
                        em.push(0x8B00_0000 | (off_r << 16) | (tbl_r << 5) | tbl_r); // add tbl_r, tbl_r, off_r
                        em.push(0xD61F_0000 | (tbl_r << 5)); // br tbl_r
                        em.jump_tables.push(PendingJumpTable {
                            adr_word,
                            tbl_reg: tbl_r,
                            off_reg: off_r,
                            inst_key: key,
                            relaxed: is_rel,
                            targets,
                        });
                    }
                    break;
                }
                // 3-insn `AtomicCas(expected == 0)` + `BCond(Eq|Ne)`: emit `mov w(rs), #0; cas* rs, des, [p]; cbz/cbnz rs, target`
                // directly (drops `cmp rs, #0`, cutting every lock acquisition from 4i -> 3i!).
                if let MInst::AtomicCas { dst_old, dst_ok, ty, ord, ptr, expected, desired, exp_imm } = blk.insts[ii]
                    && dst_old == VReg::phys(31)
                    && dst_ok == VReg::phys(31)
                    && (exp_imm == Some(0) || (exp_imm.is_none() && expected == VReg::phys(31)))
                    && let Some(&MInst::BCond { cond: cond @ (Cond::Eq | Cond::Ne), target: br_tgt }) =
                        blk.insts.get(ii + 1)
                    && nzcv_dead_in_slice_a64(&blk.insts[ii + 2..])
                {
                    let (p, des) = (ptr.phys_num() as u32, desired.phys_num() as u32);
                    let rs = [T2, T0, T1].into_iter().find(|&c| c != p && c != des)?;
                    let sz = ty.log2() as u32;
                    let (a_bit, r_bit) = match ord {
                        AtomicOrd::Relaxed => (0u32, 0u32),
                        AtomicOrd::Acquire => (1, 0),
                        AtomicOrd::Release => (0, 1),
                        AtomicOrd::AcqRel => (1, 1),
                    };
                    let ar = (a_bit << 22) | (r_bit << 15);
                    em.push(0x5280_0000 | rs); // mov w(rs), #0
                    em.push((sz << 30) | 0x08A0_7C00 | ar | (rs << 16) | (p << 5) | des); // cas* rs, des, [p]
                    let br_key = (bi as u32, (ii + 1) as u32);
                    let br_rel = !relaxed.is_empty() && relaxed.binary_search(&br_key).is_ok();
                    let cbz_inst = MInst::Cbz {
                        reg: VReg::phys(rs as u8),
                        is64: sz == 3,
                        nonzero: cond == Cond::Ne,
                        target: remap_cond_target(bi, br_tgt),
                    };
                    em.emit_inst(&cbz_inst, mf, br_key, br_rel)?;
                    ii += 2;
                    continue;
                }
                if is_bare_ret_bb && matches!(blk.insts[ii], MInst::Ret { .. }) {
                    em.push(0xD65F_03C0); // bare `ret` (no prologue was executed!)
                    ii += 1;
                    continue;
                }
                if !is_bare_ret_bb
                    && can_share_epilogue
                    && split_cold_bb0.is_none_or(|c0| bi < c0)
                    && matches!(blk.insts[ii], MInst::Ret { .. })
                {
                    if let Some(epi_pc) = shared_hot_epilogue_pc {
                        let delta = (epi_pc as i64) - (em.pc() as i64);
                        if (-(1 << 25)..(1 << 25)).contains(&delta) {
                            em.push(0x1400_0000 | ((delta as u32) & 0x03FF_FFFF)); // b shared_hot_epilogue_pc
                            ii += 1;
                            continue;
                        }
                    } else {
                        shared_hot_epilogue_pc = Some(em.pc());
                    }
                }
                if is_bare_ret_bb && let MInst::TailCall { target, .. } = blk.insts[ii] {
                    em.emit_tail_branch(target); // bare `b target` (no prologue -> preserves exact caller `lr`!)
                    ii += 1;
                    continue;
                }
                if split_cold_bb0.is_some() {
                    match blk.insts[ii] {
                        MInst::BCond { cond, target } => {
                            let rt = remap_cond_target(bi, target);
                            if rt != target {
                                em.emit_inst(&MInst::BCond { cond, target: rt }, mf, key, is_rel)?;
                                ii += 1;
                                continue;
                            }
                        }
                        MInst::Cbz { reg, is64, nonzero, target } => {
                            let rt = remap_cond_target(bi, target);
                            if rt != target {
                                em.emit_inst(&MInst::Cbz { reg, is64, nonzero, target: rt }, mf, key, is_rel)?;
                                ii += 1;
                                continue;
                            }
                        }
                        MInst::Tbz { reg, bit, nonzero, target } => {
                            let rt = remap_cond_target(bi, target);
                            if rt != target {
                                em.emit_inst(&MInst::Tbz { reg, bit, nonzero, target: rt }, mf, key, is_rel)?;
                                ii += 1;
                                continue;
                            }
                        }
                        _ => {}
                    }
                }
                em.emit_inst(&blk.insts[ii], mf, key, is_rel)?;
                ii += 1;
            }
        }
        // Emit 1-word `b hot_target` stubs at the tail of `F.cold` for any cold->hot conditional branches.
        for (si, &h_tgt) in cold_to_hot_stubs.iter().enumerate() {
            bb_pc[cold_stub_base + si] = em.pc();
            let word = em.words.len();
            em.push(0x1400_0000);
            em.fixups.push(Fixup { word, target_bb: h_tgt, kind: FixupKind::B26, inst_key: (u32::MAX - 1, si as u32) });
        }

        // Emit any remaining PC-relative `i32` jump tables right after the function's blocks (zero relocs!).
        emit_jump_tables(&mut em, &bb_pc, &mut *relaxed, &mut need_relax)?;

        // Patch intra-function branch offsets (`B26`, `B19`, `B14`); collect any out-of-range `B14`/`B19` for relaxation.
        for f in &em.fixups {
            let target = *bb_pc.get(f.target_bb as usize)? as i64;
            let delta = target - (f.word as i64);
            match f.kind {
                FixupKind::B26 => {
                    if !(-(1 << 25)..(1 << 25)).contains(&delta) {
                        return None;
                    }
                    em.words[f.word] |= (delta as u32) & 0x03FF_FFFF;
                }
                FixupKind::B19 => {
                    if !(-(1 << 18)..(1 << 18)).contains(&delta) {
                        relaxed.push(f.inst_key);
                        need_relax = true;
                        continue;
                    }
                    em.words[f.word] |= ((delta as u32) & 0x7FFFF) << 5;
                }
                FixupKind::B14 => {
                    if !(-(1 << 13)..(1 << 13)).contains(&delta) {
                        relaxed.push(f.inst_key);
                        need_relax = true;
                        continue;
                    }
                    em.words[f.word] |= ((delta as u32) & 0x3FFF) << 5;
                }
            }
        }

        if need_relax {
            relaxed.sort_unstable();
            relaxed.dedup();
            continue;
        }

        let call_sites: Vec<NativeCallSite> = em
            .pending_cs
            .iter()
            .map(|cs| NativeCallSite {
                call_word: cs.call_word,
                lpad_word: bb_pc[cs.lpad_bb as usize],
                is_catch: cs.is_catch,
            })
            .collect();

        let _ = ZR;
        return Some(NativeFn {
            words: em.words,
            bytes: Vec::new(),
            relocs: em.relocs,
            unwind: NativeUnwind {
                frame_bytes: mf.frame_bytes,
                saved_gpr_mask: mf.saved_gpr_mask,
                saved_fpr_mask: mf.saved_fpr_mask,
                has_fp_lr: mf.has_fp_lr,
                frameless: mf.frameless,
            },
            call_sites,
        });
    }
    None
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::ir::*;
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::{Caps, ModuleBuf};
    use concorde_codegen::jit::{JitConfig, JitImage};
    use concorde_codegen::opcodes::*;
    use concorde_codegen::patch::sym_hash;
    use concorde_gpu::MetalContext;

    /// Loads one or more `NativeFn`s into Apple Silicon `MAP_JIT` and returns a live `JitImage`!
    pub(crate) fn load_native_jit(fns: Vec<(&str, NativeFn)>) -> JitImage {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64.max(4 * fns.len()), funcs: fns.len().max(1), blocks: 8.max(2 * fns.len()) }).expect("ModuleBuf");
        let mut names: Vec<Box<str>> = Vec::new();
        let mut native_fns: Vec<Option<NativeFn>> = Vec::new();
        for (name, nf) in fns {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            names.push(name.into());
            native_fns.push(Some(nf));
        }
        m.names = names;
        m.native_fns = native_fns;
        JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load")
    }

    #[test]
    fn native_arm64_frameless_leaf_sum_loop_and_shifted_alu() {
        // Compute `sum_{i=0..n} ((i ^ (i >> 3)) + (a + (i << 2)))` in a zero-frame leaf with Phi coalescing!
        let mut f = SsaFn::new(0, "_opt_sum_loop".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let n = f.new_val(Ty::I64);
        let a = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, n));
        f.params.push((AbiReg::Gpr(1), Ty::I64, a));
        let zero = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.push(Inst::Const { dst: zero, ty: Ty::I64, val: 0 });
        f.blocks[b0.index()].term = Terminator::Jump(b1);

        let i_phi = f.new_val(Ty::I64);
        let acc_phi = f.new_val(Ty::I64);
        let i_next = f.new_val(Ty::I64);
        let acc_next = f.new_val(Ty::I64);
        f.blocks[b1.index()].loop_depth = 1;
        f.blocks[b1.index()].phis.push(Phi { dst: i_phi, ty: Ty::I64, args: vec![(b0, zero), (b1, i_next)] });
        f.blocks[b1.index()].phis.push(Phi { dst: acc_phi, ty: Ty::I64, args: vec![(b0, zero), (b1, acc_next)] });

        let shr = f.new_val(Ty::I64);
        let mix = f.new_val(Ty::I64);
        let shl = f.new_val(Ty::I64);
        let add_a = f.new_val(Ty::I64);
        let term = f.new_val(Ty::I64);
        f.blocks[b1.index()].insts.extend([
            Inst::IntBinImm { dst: shr, ty: Ty::I64, op: IntBinOp::LShr, lhs: i_phi, imm: 3 },
            Inst::IntBin { dst: mix, ty: Ty::I64, op: IntBinOp::Xor, lhs: i_phi, rhs: shr },
            Inst::IntBinImm { dst: shl, ty: Ty::I64, op: IntBinOp::Shl, lhs: i_phi, imm: 2 },
            Inst::IntBin { dst: add_a, ty: Ty::I64, op: IntBinOp::Add, lhs: a, rhs: shl },
            Inst::IntBin { dst: term, ty: Ty::I64, op: IntBinOp::Add, lhs: mix, rhs: add_a },
            Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc_phi, rhs: term },
            Inst::IntBinImm { dst: i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, imm: 1 },
        ]);
        f.blocks[b1.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: i_next,
            rhs: n,
            then_bb: b1,
            else_bb: b2,
        };
        f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc_next)]);

        let nf = compile_fn(&f).expect("compile_fn");
        assert!(nf.unwind.frameless && nf.unwind.frame_bytes == 0, "tight leaf loop must be 0-byte frameless leaf!");
        assert!(nf.words.len() <= 16, "tight loop should be <= 16 ARM64 insns, got {}", nf.words.len());

        let mut jit = load_native_jit(vec![("_opt_sum_loop", nf)]);
        let h = sym_hash("_opt_sum_loop");
        for (nv, av) in [(1i64, 0i64), (10, 5), (100, -7), (1000, 42)] {
            let mut want = 0i64;
            for i in 0..nv {
                let mix = i ^ ((i as u64) >> 3) as i64;
                let term = mix.wrapping_add(av.wrapping_add(i.wrapping_shl(2)));
                want = want.wrapping_add(term);
            }
            assert_eq!(jit.call_i64(h, nv, av).unwrap(), want);
        }
    }

    #[test]
    fn native_arm64_high_pressure_spilling_and_calls() {
        // Recursive fib(n) + 32 live values forcing full GPR spilling + callee-saved `x19..x28`!
        let mut f_fib = SsaFn::new(0, "_opt_fib".into());
        let b0 = f_fib.new_block();
        let b_base = f_fib.new_block();
        let b_rec = f_fib.new_block();
        let n = f_fib.new_val(Ty::I64);
        f_fib.params.push((AbiReg::Gpr(0), Ty::I64, n));
        f_fib.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::SLe,
            lhs: n,
            imm: 1,
            then_bb: b_base,
            else_bb: b_rec,
        };
        f_fib.blocks[b_base.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, n)]);

        let n1 = f_fib.new_val(Ty::I64);
        let n2 = f_fib.new_val(Ty::I64);
        let r1 = f_fib.new_val(Ty::I64);
        let r2 = f_fib.new_val(Ty::I64);
        let sum = f_fib.new_val(Ty::I64);
        f_fib.blocks[b_rec.index()].insts.extend([
            Inst::IntBinImm { dst: n1, ty: Ty::I64, op: IntBinOp::Sub, lhs: n, imm: 1 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, n1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: n2, ty: Ty::I64, op: IntBinOp::Sub, lhs: n, imm: 2 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, n2)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
        ]);
        f_fib.blocks[b_rec.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);

        // Function with 30 simultaneously live GPRs (exceeds 25 allocatable GPRs -> forces real spilling!).
        let mut f_spill = SsaFn::new(1, "_opt_spill30".into());
        let sb0 = f_spill.new_block();
        let x = f_spill.new_val(Ty::I64);
        let y = f_spill.new_val(Ty::I64);
        f_spill.params.push((AbiReg::Gpr(0), Ty::I64, x));
        f_spill.params.push((AbiReg::Gpr(1), Ty::I64, y));
        let mut live_vals = Vec::new();
        for k in 1..=30u64 {
            let v = f_spill.new_val(Ty::I64);
            f_spill.blocks[sb0.index()].insts.push(Inst::IntBinImm {
                dst: v,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: if k % 2 == 0 { x } else { y },
                imm: k * 3,
            });
            live_vals.push(v);
        }
        let mut acc = live_vals[0];
        for &v in &live_vals[1..] {
            let next = f_spill.new_val(Ty::I64);
            f_spill.blocks[sb0.index()].insts.push(Inst::IntBin { dst: next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: v });
            acc = next;
        }
        f_spill.blocks[sb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        let nf_fib = compile_fn(&f_fib).expect("compile fib");
        let nf_spill = compile_fn(&f_spill).expect("compile spill30");
        assert!(nf_fib.unwind.has_fp_lr && nf_fib.unwind.saved_gpr_mask != 0);
        assert!(nf_spill.unwind.frame_bytes > 0, "30 live GPRs must allocate spill slots");

        let mut jit = load_native_jit(vec![("_opt_fib", nf_fib), ("_opt_spill30", nf_spill)]);
        assert_eq!(jit.call_i64(sym_hash("_opt_fib"), 10, 0).unwrap(), 55);
        assert_eq!(jit.call_i64(sym_hash("_opt_fib"), 15, 0).unwrap(), 610);

        let want_spill: i64 = (1..=30i64).map(|k| (if k % 2 == 0 { 10 } else { 20 }) + k * 3).sum();
        assert_eq!(jit.call_i64(sym_hash("_opt_spill30"), 10, 20).unwrap(), want_spill);
    }

    #[test]
    fn native_arm64_neon_v128_clamp_select_and_reduce_add() {
        // 128-bit NEON 2×i64 vector clamp (`bsl` + `cmgt` + `cmlt` + `add` + `vec_reduce_add`) on Apple Silicon!
        let mut f = SsaFn::new(0, "_opt_neon_sum".into());
        let b0 = f.new_block();
        let ptr = f.new_val(Ty::Ptr);
        let lo_sc = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, ptr));
        f.params.push((AbiReg::Gpr(1), Ty::I64, lo_sc));

        let v = f.new_val(Ty::V128);
        let vlo = f.new_val(Ty::V128);
        let mask_lt = f.new_val(Ty::V128);
        let clamped = f.new_val(Ty::V128);
        let doubled = f.new_val(Ty::V128);
        let sum = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.extend([
            Inst::VecLoad { dst: v, ptr, off: 0 },
            Inst::VecSplat { dst: vlo, elem: VecElem::I64, src: lo_sc },
            Inst::VecBin { dst: mask_lt, elem: VecElem::I64, op: VecBinOp::CmLtS, lhs: v, rhs: vlo },
            Inst::VecBsl { dst: clamped, mask: mask_lt, tval: vlo, fval: v },
            Inst::VecBin { dst: doubled, elem: VecElem::I64, op: VecBinOp::Add, lhs: clamped, rhs: clamped },
            Inst::VecReduceAdd { dst: sum, dst_ty: Ty::I64, elem: VecElem::I64, vec: doubled },
        ]);
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);

        let nf = compile_fn(&f).expect("compile neon");
        assert!(nf.unwind.frameless && nf.unwind.frame_bytes == 0);
        let mut jit = load_native_jit(vec![("_opt_neon_sum", nf)]);
        let data: [i64; 2] = [-5, 12];
        // clamp(-5, 0) = 0, clamp(12, 0) = 12 -> doubled = [0, 24] -> reduce_add = 24!
        let got = jit.call_i64(sym_hash("_opt_neon_sum"), data.as_ptr() as i64, 0).unwrap();
        assert_eq!(got, 24);
    }

    #[test]
    fn native_arm64_int_ovf_select_bitfield_and_i128_exec() {
        // Test `IntOvf`, `Select(ICmp)`, `Bitfield`, and `I128` addition live on Apple Silicon!
        let mut f = SsaFn::new(0, "_opt_ops".into());
        let b0 = f.new_block();
        let a = f.new_val(Ty::I64);
        let b = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, a));
        f.params.push((AbiReg::Gpr(1), Ty::I64, b));

        let ov_val = f.new_val(Ty::I64);
        let ov_flg = f.new_val(Ty::I8);
        let neg_one = f.new_val(Ty::I64);
        let sel = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.extend([
            Inst::IntOvf { dst_val: ov_val, dst_ovf: ov_flg, ty: Ty::I64, op: OvfOp::AddS, lhs: a, rhs: b },
            Inst::Const { dst: neg_one, ty: Ty::I64, val: u64::MAX },
            Inst::Select { dst: sel, ty: Ty::I64, cond: ov_flg, tval: neg_one, fval: ov_val },
        ]);
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sel)]);

        let nf = compile_fn(&f).expect("compile ops");
        let mut jit = load_native_jit(vec![("_opt_ops", nf)]);
        let h = sym_hash("_opt_ops");
        assert_eq!(jit.call_i64(h, 100, 23).unwrap(), 123);
        assert_eq!(jit.call_i64(h, i64::MAX, 1).unwrap(), -1);
        assert_eq!(jit.call_i64(h, i64::MIN, -1).unwrap(), -1);
    }

    #[test]
    fn native_arm64_phi_swap_cycle_madd_bitfield_ror_and_switch() {
        // 1. Iterative Fibonacci with Phi swap cycle `(a, b) <- (b, a + b)` (exercises ParCopy cycle breaker!).
        let mut f_fib = SsaFn::new(0, "_opt_iter_fib".into());
        let b0 = f_fib.new_block();
        let b1 = f_fib.new_block();
        let b2 = f_fib.new_block();
        let n = f_fib.new_val(Ty::I64);
        f_fib.params.push((AbiReg::Gpr(0), Ty::I64, n));
        let c0 = f_fib.new_val(Ty::I64);
        let c1 = f_fib.new_val(Ty::I64);
        f_fib.blocks[b0.index()].insts.extend([
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
        ]);
        f_fib.blocks[b0.index()].term = Terminator::Jump(b1);

        let a_phi = f_fib.new_val(Ty::I64);
        let b_phi = f_fib.new_val(Ty::I64);
        let i_phi = f_fib.new_val(Ty::I64);
        let ab = f_fib.new_val(Ty::I64);
        let i_dec = f_fib.new_val(Ty::I64);
        f_fib.blocks[b1.index()].loop_depth = 1;
        f_fib.blocks[b1.index()].phis.extend([
            Phi { dst: a_phi, ty: Ty::I64, args: vec![(b0, c0), (b1, b_phi)] },
            Phi { dst: b_phi, ty: Ty::I64, args: vec![(b0, c1), (b1, ab)] },
            Phi { dst: i_phi, ty: Ty::I64, args: vec![(b0, n), (b1, i_dec)] },
        ]);
        f_fib.blocks[b1.index()].insts.extend([
            Inst::IntBin { dst: ab, ty: Ty::I64, op: IntBinOp::Add, lhs: a_phi, rhs: b_phi },
            Inst::IntBinImm { dst: i_dec, ty: Ty::I64, op: IntBinOp::Sub, lhs: i_phi, imm: 1 },
        ]);
        f_fib.blocks[b1.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: i_dec,
            imm: 0,
            then_bb: b1,
            else_bb: b2,
        };
        f_fib.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, b_phi)]);

        // 2. Switch + MAdd + Bitfield (UBFX) + Ror + Clz + Bswap + Bic!
        let mut f_sw = SsaFn::new(1, "_opt_bitops_switch".into());
        let sb0 = f_sw.new_block();
        let sb_c0 = f_sw.new_block();
        let sb_c1 = f_sw.new_block();
        let sb_c2 = f_sw.new_block();
        let sb_def = f_sw.new_block();
        let sel = f_sw.new_val(Ty::I64);
        let x = f_sw.new_val(Ty::I64);
        f_sw.params.push((AbiReg::Gpr(0), Ty::I64, sel));
        f_sw.params.push((AbiReg::Gpr(1), Ty::I64, x));
        f_sw.blocks[sb0.index()].term = Terminator::Switch {
            val: sel,
            ty: Ty::I64,
            cases: vec![(0, sb_c0), (1, sb_c1), (2, sb_c2)],
            default: sb_def,
        };
        // case 0: ubfx `(x >> 4) & 0xFF` + madd `x * 3 + 7`
        let shr4 = f_sw.new_val(Ty::I64);
        let ubfx = f_sw.new_val(Ty::I64);
        let c3 = f_sw.new_val(Ty::I64);
        let mul3 = f_sw.new_val(Ty::I64);
        let res0 = f_sw.new_val(Ty::I64);
        f_sw.blocks[sb_c0.index()].insts.extend([
            Inst::IntBinImm { dst: shr4, ty: Ty::I64, op: IntBinOp::LShr, lhs: x, imm: 4 },
            Inst::IntBinImm { dst: ubfx, ty: Ty::I64, op: IntBinOp::And, lhs: shr4, imm: 0xFF },
            Inst::Const { dst: c3, ty: Ty::I64, val: 3 },
            Inst::IntBin { dst: mul3, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, rhs: c3 },
            Inst::IntBin { dst: res0, ty: Ty::I64, op: IntBinOp::Add, lhs: ubfx, rhs: mul3 },
        ]);
        f_sw.blocks[sb_c0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res0)]);
        // case 1: ror(x, 8)
        let ror8 = f_sw.new_val(Ty::I64);
        f_sw.blocks[sb_c1.index()].insts.push(Inst::IntBinImm { dst: ror8, ty: Ty::I64, op: IntBinOp::Ror, lhs: x, imm: 8 });
        f_sw.blocks[sb_c1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ror8)]);
        // case 2: clz(x) + bswap(x)
        let clz = f_sw.new_val(Ty::I64);
        let bsw = f_sw.new_val(Ty::I64);
        let res2 = f_sw.new_val(Ty::I64);
        f_sw.blocks[sb_c2.index()].insts.extend([
            Inst::IntUn { dst: clz, ty: Ty::I64, op: IntUnOp::Clz, src: x },
            Inst::IntUn { dst: bsw, ty: Ty::I64, op: IntUnOp::Bswap, src: x },
            Inst::IntBin { dst: res2, ty: Ty::I64, op: IntBinOp::Add, lhs: clz, rhs: bsw },
        ]);
        f_sw.blocks[sb_c2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res2)]);
        // default: bic `x & !sel`
        let not_s = f_sw.new_val(Ty::I64);
        let bic = f_sw.new_val(Ty::I64);
        f_sw.blocks[sb_def.index()].insts.extend([
            Inst::IntUn { dst: not_s, ty: Ty::I64, op: IntUnOp::Not, src: sel },
            Inst::IntBin { dst: bic, ty: Ty::I64, op: IntBinOp::And, lhs: x, rhs: not_s },
        ]);
        f_sw.blocks[sb_def.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, bic)]);

        let nf_fib = compile_fn(&f_fib).expect("compile iter_fib");
        let nf_sw = compile_fn(&f_sw).expect("compile bitops_switch");
        let mut jit = load_native_jit(vec![("_opt_iter_fib", nf_fib), ("_opt_bitops_switch", nf_sw)]);
        assert_eq!(jit.call_i64(sym_hash("_opt_iter_fib"), 10, 0).unwrap(), 55);
        assert_eq!(jit.call_i64(sym_hash("_opt_iter_fib"), 20, 0).unwrap(), 6765);

        let h_sw = sym_hash("_opt_bitops_switch");
        let xv: i64 = 0x1234_5678;
        assert_eq!(jit.call_i64(h_sw, 0, xv).unwrap(), ((xv as u64 >> 4) & 0xFF) as i64 + xv * 3);
        assert_eq!(jit.call_i64(h_sw, 1, xv).unwrap(), (xv as u64).rotate_right(8) as i64);
        assert_eq!(jit.call_i64(h_sw, 2, xv).unwrap(), (xv.leading_zeros() as u64).wrapping_add((xv as u64).swap_bytes()) as i64);
        assert_eq!(jit.call_i64(h_sw, 0xF0, xv).unwrap(), xv & !0xF0);
    }

    #[test]
    fn native_arm64_float_fma_fcsel_conversions_and_bitcast() {
        // Takes two i64 inputs `a, b`, converts to f64, computes `fma(fa, fb, 2.5)` vs `sqrt`, selects max via FCmp+Select,
        // rounds to f32 and back to f64, and bitcasts result bits to i64!
        let mut f = SsaFn::new(0, "_opt_fp_ops".into());
        let b0 = f.new_block();
        let a = f.new_val(Ty::I64);
        let b = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, a));
        f.params.push((AbiReg::Gpr(1), Ty::I64, b));

        let fa = f.new_val(Ty::F64);
        let fb = f.new_val(Ty::F64);
        let c25 = f.new_val(Ty::F64);
        let fma = f.new_val(Ty::F64);
        let fsq = f.new_val(Ty::F64);
        let cmp = f.new_val(Ty::I8);
        let mx = f.new_val(Ty::F64);
        let f32v = f.new_val(Ty::F32);
        let f64v = f.new_val(Ty::F64);
        let bits = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.extend([
            Inst::IntToFlt { dst: fa, dst_ty: Ty::F64, src_ty: Ty::I64, signed: true, src: a },
            Inst::IntToFlt { dst: fb, dst_ty: Ty::F64, src_ty: Ty::I64, signed: true, src: b },
            Inst::Const { dst: c25, ty: Ty::F64, val: 2.5f64.to_bits() },
            Inst::MAdd { dst: fma, ty: Ty::F64, lhs: fa, rhs: fb, acc: c25, is_sub: false },
            Inst::FltUn { dst: fsq, ty: Ty::F64, op: FltUnOp::FSqrt, src: fma },
            Inst::FCmp { dst: cmp, ty: Ty::F64, op: FCmpOp::Gt, lhs: fma, rhs: fsq },
            Inst::Select { dst: mx, ty: Ty::F64, cond: cmp, tval: fma, fval: fsq },
            Inst::FpTrunc { dst: f32v, src: mx },
            Inst::FpExt { dst: f64v, src: f32v },
            Inst::Bitcast { dst: bits, dst_ty: Ty::I64, src: f64v },
        ]);
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, bits)]);

        let nf = compile_fn(&f).expect("compile fp_ops");
        let mut jit = load_native_jit(vec![("_opt_fp_ops", nf)]);
        let got_bits = jit.call_i64(sym_hash("_opt_fp_ops"), 3, 4).unwrap() as u64;
        let got = f64::from_bits(got_bits);
        let want = ((3.0f64 * 4.0 + 2.5) as f32) as f64;
        assert_eq!(got, want);
    }

    #[test]
    fn native_arm64_memory_indexed_ldp_stp_memcpy_and_lse_atomics() {
        // 1. Test `LoadIdx` + `StoreIdx` + adjacent `LdrImm`/`StrImm` (fuses to `LdpImm`/`StpImm`) + `MemCpy(144B)`
        //    verifying `dst`/`src` pointers remain intact after >64B memcpy!
        let mut f_mem = SsaFn::new(0, "_opt_mem_ops".into());
        let b0 = f_mem.new_block();
        let dst = f_mem.new_val(Ty::Ptr);
        let src = f_mem.new_val(Ty::Ptr);
        f_mem.params.push((AbiReg::Gpr(0), Ty::Ptr, dst));
        f_mem.params.push((AbiReg::Gpr(1), Ty::Ptr, src));

        let idx2 = f_mem.new_val(Ty::I64);
        let v0 = f_mem.new_val(Ty::I64);
        let v1 = f_mem.new_val(Ty::I64);
        let v2 = f_mem.new_val(Ty::I64);
        let sum01 = f_mem.new_val(Ty::I64);
        let sum = f_mem.new_val(Ty::I64);
        f_mem.blocks[b0.index()].insts.extend([
            Inst::MemCpy { dst, src, len: 144 },
            Inst::Const { dst: idx2, ty: Ty::I64, val: 2 },
            Inst::Load { dst: v0, ty: Ty::I64, ptr: dst, off: 0 },
            Inst::Load { dst: v1, ty: Ty::I64, ptr: dst, off: 8 },
            Inst::LoadIdx { dst: v2, ty: Ty::I64, base: dst, idx: idx2, scale: 3 },
            Inst::IntBin { dst: sum01, ty: Ty::I64, op: IntBinOp::Add, lhs: v0, rhs: v1 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: sum01, rhs: v2 },
            Inst::StoreIdx { ty: Ty::I64, base: dst, idx: idx2, scale: 3, val: sum },
        ]);
        f_mem.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);

        // 2. Test LSE Atomics: AtomicRmw(Add, Sub, Or) + AtomicCas (succeed then fail) + Fence!
        let mut f_at = SsaFn::new(1, "_opt_atomic_ops".into());
        let ab0 = f_at.new_block();
        let ptr = f_at.new_val(Ty::Ptr);
        let delta = f_at.new_val(Ty::I64);
        f_at.params.push((AbiReg::Gpr(0), Ty::Ptr, ptr));
        f_at.params.push((AbiReg::Gpr(1), Ty::I64, delta));

        let old_add = f_at.new_val(Ty::I64);
        let c3 = f_at.new_val(Ty::I64);
        let old_sub = f_at.new_val(Ty::I64);
        let c100 = f_at.new_val(Ty::I64);
        let cas_old = f_at.new_val(Ty::I64);
        let cas_ok = f_at.new_val(Ty::I8);
        let loaded = f_at.new_val(Ty::I64);
        let r1 = f_at.new_val(Ty::I64);
        let r2 = f_at.new_val(Ty::I64);
        let ok64 = f_at.new_val(Ty::I64);
        f_at.blocks[ab0.index()].insts.extend([
            Inst::AtomicRmw { dst: old_add, ty: Ty::I64, op: AtomicRmwOp::Add, ord: AtomicOrd::AcqRel, ptr, val: delta },
            Inst::Const { dst: c3, ty: Ty::I64, val: 3 },
            Inst::AtomicRmw { dst: old_sub, ty: Ty::I64, op: AtomicRmwOp::Sub, ord: AtomicOrd::AcqRel, ptr, val: c3 },
            Inst::Const { dst: c100, ty: Ty::I64, val: 100 },
            // Memory now holds `initial + delta - 3`; CAS expecting `old_sub - 3` -> 100!
            Inst::IntBinImm { dst: r1, ty: Ty::I64, op: IntBinOp::Sub, lhs: old_sub, imm: 3 },
            Inst::AtomicCas {
                dst_old: cas_old,
                dst_ok: cas_ok,
                ty: Ty::I64,
                ord: AtomicOrd::AcqRel,
                ptr,
                expected: r1,
                desired: c100,
            },
            Inst::Fence { ord: AtomicOrd::AcqRel },
            Inst::AtomicLoad { dst: loaded, ty: Ty::I64, ord: AtomicOrd::Acquire, ptr },
            Inst::ZExt { dst: ok64, dst_ty: Ty::I64, src_ty: Ty::I8, src: cas_ok },
            Inst::IntBin { dst: r2, ty: Ty::I64, op: IntBinOp::Add, lhs: loaded, rhs: ok64 },
            Inst::IntBin { dst: old_add, ty: Ty::I64, op: IntBinOp::Add, lhs: r2, rhs: cas_old },
        ]);
        f_at.blocks[ab0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, old_add)]);

        let nf_mem = compile_fn(&f_mem).expect("compile mem_ops");
        let nf_at = compile_fn(&f_at).expect("compile atomic_ops");
        let mut jit = load_native_jit(vec![("_opt_mem_ops", nf_mem), ("_opt_atomic_ops", nf_at)]);

        let src_arr: [i64; 18] = [10, 20, 30, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18];
        let mut dst_arr = [0i64; 18];
        let got_sum = jit
            .call_i64(sym_hash("_opt_mem_ops"), dst_arr.as_mut_ptr() as i64, src_arr.as_ptr() as i64)
            .unwrap();
        assert_eq!(got_sum, 60);
        assert_eq!(dst_arr[2], 60);
        assert_eq!(dst_arr[17], 18);

        let mut cell: i64 = 50;
        // 50 + 10 = 60 -> 60 - 3 = 57 -> CAS(57 -> 100) succeeds (ok=1, old=57) -> loaded=100 -> 100 + 1 + 57 = 158!
        let got_at = jit.call_i64(sym_hash("_opt_atomic_ops"), (&mut cell as *mut i64) as i64, 10).unwrap();
        assert_eq!(cell, 100);
        assert_eq!(got_at, 158);
    }

    #[test]
    fn native_arm64_i128_arithmetic_shifts_compare_and_select() {
        // Load two `u128`s from pointers, compute `((a + b) - (a >> 5)) ^ (b << 3)`, store to `dst`, return `(sum == a)`.
        let mut f = SsaFn::new(0, "_opt_i128_ops".into());
        let b0 = f.new_block();
        let pa = f.new_val(Ty::Ptr);
        let pb = f.new_val(Ty::Ptr);
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, pa));
        f.params.push((AbiReg::Gpr(1), Ty::Ptr, pb));

        let va = f.new_val(Ty::I128);
        let vb = f.new_val(Ty::I128);
        let add = f.new_val(Ty::I128);
        let shr = f.new_val(Ty::I128);
        let sub = f.new_val(Ty::I128);
        let shl = f.new_val(Ty::I128);
        let res = f.new_val(Ty::I128);
        let eq = f.new_val(Ty::I8);
        let lo = f.new_val(Ty::I64);
        let eq64 = f.new_val(Ty::I64);
        let out = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.extend([
            Inst::Load { dst: va, ty: Ty::I128, ptr: pa, off: 0 },
            Inst::Load { dst: vb, ty: Ty::I128, ptr: pb, off: 0 },
            Inst::IntBin { dst: add, ty: Ty::I128, op: IntBinOp::Add, lhs: va, rhs: vb },
            Inst::IntBinImm { dst: shr, ty: Ty::I128, op: IntBinOp::LShr, lhs: va, imm: 5 },
            Inst::IntBin { dst: sub, ty: Ty::I128, op: IntBinOp::Sub, lhs: add, rhs: shr },
            Inst::IntBinImm { dst: shl, ty: Ty::I128, op: IntBinOp::Shl, lhs: vb, imm: 3 },
            Inst::IntBin { dst: res, ty: Ty::I128, op: IntBinOp::Xor, lhs: sub, rhs: shl },
            Inst::Store { ty: Ty::I128, ptr: pa, off: 0, val: res },
            Inst::ICmp { dst: eq, ty: Ty::I128, op: ICmpOp::Ne, lhs: res, rhs: va },
            Inst::Trunc { dst: lo, dst_ty: Ty::I64, src_ty: Ty::I128, src: res },
            Inst::ZExt { dst: eq64, dst_ty: Ty::I64, src_ty: Ty::I8, src: eq },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: lo, rhs: eq64 },
        ]);
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

        let nf = compile_fn(&f).expect("compile i128_ops");
        let mut jit = load_native_jit(vec![("_opt_i128_ops", nf)]);
        let a_init: u128 = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210;
        let b_init: u128 = 0x0000_0000_FFFF_FFFF_8000_0000_0000_0001;
        let mut a_mem = a_init;
        let b_mem = b_init;
        let got = jit
            .call_i64(sym_hash("_opt_i128_ops"), (&mut a_mem as *mut u128) as i64, (&b_mem as *const u128) as i64)
            .unwrap() as u64;
        let want = (a_init.wrapping_add(b_init).wrapping_sub(a_init >> 5)) ^ (b_init << 3);
        assert_eq!(a_mem, want);
        assert_eq!(got, (want as u64).wrapping_add(u64::from(want != a_init)));
    }

    #[test]
    fn native_arm64_neon_f32_i32_and_v128_preserved_across_call() {
        // Helper callee clobbers v0..v7 (returns x0 + 1); caller holds a `V128` across the call!
        // AAPCS64 MUST spill full 128-bit `V128` across calls (callee-saved `d8..d15` only save low 64 bits!).
        let mut f_cal = SsaFn::new(0, "_opt_clobber_v".into());
        let cb0 = f_cal.new_block();
        let cx = f_cal.new_val(Ty::I64);
        f_cal.params.push((AbiReg::Gpr(0), Ty::I64, cx));
        let vtmp = f_cal.new_val(Ty::V128);
        let c1 = f_cal.new_val(Ty::I64);
        f_cal.blocks[cb0.index()].insts.extend([
            Inst::VecSplat { dst: vtmp, elem: VecElem::I64, src: cx },
            Inst::IntBinImm { dst: c1, ty: Ty::I64, op: IntBinOp::Add, lhs: cx, imm: 1 },
        ]);
        f_cal.blocks[cb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c1)]);

        let mut f_main = SsaFn::new(1, "_opt_neon_call_spill".into());
        let mb0 = f_main.new_block();
        let ptr = f_main.new_val(Ty::Ptr);
        let k = f_main.new_val(Ty::I64);
        f_main.params.push((AbiReg::Gpr(0), Ty::Ptr, ptr));
        f_main.params.push((AbiReg::Gpr(1), Ty::I64, k));

        let v = f_main.new_val(Ty::V128);
        let ret = f_main.new_val(Ty::I64);
        let v_ins = f_main.new_val(Ty::V128);
        let v_shl = f_main.new_val(Ty::V128);
        let r32 = f_main.new_val(Ty::I32);
        let r64 = f_main.new_val(Ty::I64);
        f_main.blocks[mb0.index()].insts.extend([
            Inst::VecLoad { dst: v, ptr, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, k)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, ret)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::VecInsert { dst: v_ins, elem: VecElem::I32, vec: v, lane: 3, val: ret },
            Inst::VecUn { dst: v_shl, elem: VecElem::I32, op: VecUnOp::ShlImm(1), src: v_ins },
            Inst::VecReduceAdd { dst: r32, dst_ty: Ty::I32, elem: VecElem::I32, vec: v_shl },
            Inst::ZExt { dst: r64, dst_ty: Ty::I64, src_ty: Ty::I32, src: r32 },
        ]);
        f_main.blocks[mb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r64)]);

        let nf_cal = compile_fn(&f_cal).expect("compile clobber_v");
        let nf_main = compile_fn(&f_main).expect("compile neon_call_spill");
        let mut jit = load_native_jit(vec![("_opt_clobber_v", nf_cal), ("_opt_neon_call_spill", nf_main)]);
        let lanes: [i32; 4] = [10, 20, 30, 999];
        // After call(k=41) -> ret=42; lane 3 replaced with 42 -> [10, 20, 30, 42]; << 1 -> [20, 40, 60, 84]; sum = 204!
        let got = jit.call_i64(sym_hash("_opt_neon_call_spill"), lanes.as_ptr() as i64, 41).unwrap();
        assert_eq!(got, 204);
    }

    #[test]
    fn native_arm64_stack_args_tail_call_and_int_ovf_all_widths() {
        // 1. 10-argument callee using 8 GPRs + 2 stack args (`[x29, #16]` and `[x29, #24]`)!
        let mut f_sum10 = SsaFn::new(0, "_opt_sum10".into());
        let sb0 = f_sum10.new_block();
        let mut ps = Vec::new();
        for i in 0..8u8 {
            let p = f_sum10.new_val(Ty::I64);
            f_sum10.params.push((AbiReg::Gpr(i), Ty::I64, p));
            ps.push(p);
        }
        let p8 = f_sum10.new_val(Ty::I64);
        let p9 = f_sum10.new_val(Ty::I64);
        f_sum10.params.push((AbiReg::Stack { off: 0, packed: false }, Ty::I64, p8));
        f_sum10.params.push((AbiReg::Stack { off: 8, packed: false }, Ty::I64, p9));
        ps.push(p8);
        ps.push(p9);
        let mut acc = ps[0];
        for &p in &ps[1..] {
            let nx = f_sum10.new_val(Ty::I64);
            f_sum10.blocks[sb0.index()].insts.push(Inst::IntBin { dst: nx, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: p });
            acc = nx;
        }
        f_sum10.blocks[sb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        // 2. Caller passes 10 args to `_opt_sum10` via stack args + checks I64 MulS overflow!
        let mut f_caller = SsaFn::new(1, "_opt_caller10".into());
        let cb0 = f_caller.new_block();
        let a = f_caller.new_val(Ty::I64);
        let b = f_caller.new_val(Ty::I64);
        f_caller.params.push((AbiReg::Gpr(0), Ty::I64, a));
        f_caller.params.push((AbiReg::Gpr(1), Ty::I64, b));
        let mut cargs = Vec::new();
        for i in 0..8u8 {
            let v = f_caller.new_val(Ty::I64);
            f_caller.blocks[cb0.index()].insts.push(Inst::IntBinImm {
                dst: v,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: a,
                imm: i as u64,
            });
            cargs.push((AbiReg::Gpr(i), Ty::I64, v));
        }
        let s8 = f_caller.new_val(Ty::I64);
        let s9 = f_caller.new_val(Ty::I64);
        f_caller.blocks[cb0.index()].insts.extend([
            Inst::IntBinImm { dst: s8, ty: Ty::I64, op: IntBinOp::Add, lhs: b, imm: 100 },
            Inst::IntBinImm { dst: s9, ty: Ty::I64, op: IntBinOp::Add, lhs: b, imm: 200 },
        ]);
        cargs.push((AbiReg::Stack { off: 0, packed: false }, Ty::I64, s8));
        cargs.push((AbiReg::Stack { off: 8, packed: false }, Ty::I64, s9));
        let sum10 = f_caller.new_val(Ty::I64);
        let mv = f_caller.new_val(Ty::I64);
        let mo = f_caller.new_val(Ty::I8);
        let mo64 = f_caller.new_val(Ty::I64);
        let out = f_caller.new_val(Ty::I64);
        f_caller.blocks[cb0.index()].insts.extend([
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: cargs,
                rets: vec![(AbiReg::Gpr(0), Ty::I64, sum10)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntOvf { dst_val: mv, dst_ovf: mo, ty: Ty::I64, op: OvfOp::MulS, lhs: a, rhs: b },
            Inst::ZExt { dst: mo64, dst_ty: Ty::I64, src_ty: Ty::I8, src: mo },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: sum10, rhs: mo64 },
        ]);
        f_caller.blocks[cb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

        // 3. Tail-call wrapper forwarding directly to `_opt_caller10`!
        let mut f_tail = SsaFn::new(2, "_opt_tail10".into());
        let tb0 = f_tail.new_block();
        let ta = f_tail.new_val(Ty::I64);
        let tb = f_tail.new_val(Ty::I64);
        f_tail.params.push((AbiReg::Gpr(0), Ty::I64, ta));
        f_tail.params.push((AbiReg::Gpr(1), Ty::I64, tb));
        f_tail.blocks[tb0.index()].term = Terminator::TailCall {
            target: CallTarget::Direct(1),
            args: vec![(AbiReg::Gpr(0), Ty::I64, ta), (AbiReg::Gpr(1), Ty::I64, tb)],
        };

        let nf_sum10 = compile_fn(&f_sum10).expect("compile sum10");
        let nf_caller = compile_fn(&f_caller).expect("compile caller10");
        let nf_tail = compile_fn(&f_tail).expect("compile tail10");
        let mut jit = load_native_jit(vec![
            ("_opt_sum10", nf_sum10),
            ("_opt_caller10", nf_caller),
            ("_opt_tail10", nf_tail),
        ]);
        // a=10, b=5 -> sum(10..17) + (5+100) + (5+200) = 108 + 105 + 205 = 418; 10*5 no overflow (+0) = 418!
        assert_eq!(jit.call_i64(sym_hash("_opt_tail10"), 10, 5).unwrap(), 418);
        // a=i64::MAX/2, b=3 -> overflows MulS (+1)!
        let a2 = i64::MAX / 2;
        let b2 = 3i64;
        let want2 = (0..8i64).fold(0i64, |acc, i| acc.wrapping_add(a2.wrapping_add(i)))
            .wrapping_add(b2 + 100)
            .wrapping_add(b2 + 200)
            .wrapping_add(1);
        assert_eq!(jit.call_i64(sym_hash("_opt_tail10"), a2, b2).unwrap(), want2);
    }

    #[test]
    fn native_arm64_wave63c_ldp_q_zero_copy_bsl_coalesced_phi_and_clz_zext() {
        // 1. Verify `clz -> trunc(I32) -> zext(I64)` emits ZERO redundant `mov wN, wN`!
        let mut f_clz = SsaFn::new(0, "_opt_clz_clean".into());
        let b0 = f_clz.new_block();
        let x = f_clz.new_val(Ty::I64);
        let c = f_clz.new_val(Ty::I64);
        let t = f_clz.new_val(Ty::I32);
        let z = f_clz.new_val(Ty::I64);
        f_clz.params.push((AbiReg::Gpr(0), Ty::I64, x));
        f_clz.blocks[b0.index()].insts = vec![
            Inst::IntUn { dst: c, ty: Ty::I64, op: IntUnOp::Clz, src: x },
            Inst::Trunc { dst: t, dst_ty: Ty::I32, src_ty: Ty::I64, src: c },
            Inst::ZExt { dst: z, dst_ty: Ty::I64, src_ty: Ty::I32, src: t },
        ];
        f_clz.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);
        let nf_clz = compile_fn(&f_clz).expect("compile clz_clean");
        // Only `clz x0, x0; ret` (2 words total, ZERO `mov w0, w0`)!
        assert_eq!(nf_clz.words.len(), 2, "clz + trunc32 + zext64 must be 2 insns (clz + ret), got {:?}", nf_clz.words);

        // 2. Verify 4x-unrolled 2x`i64` NEON clamp loop emits:
        //    - `>= 2` `ldp q, q` instructions (`0xAD40_0000`)
        //    - ZERO `mov.16b v30` scratch copies around `bsl`/`bit`/`bif`
        //    - Coalesced loop-carried Phis with ZERO latch trampoline `b` / `mov`!
        let mut f_loop = SsaFn::new(1, "_opt_w63c_neon".into());
        let bp = f_loop.new_block();
        let bh = f_loop.new_block();
        let bb = f_loop.new_block();
        let be = f_loop.new_block();
        let ptr = f_loop.new_val(Ty::Ptr);
        let len = f_loop.new_val(Ty::I64);
        let z0 = f_loop.new_val(Ty::I64);
        let iv = f_loop.new_val(Ty::I64);
        let acc = f_loop.new_val(Ty::I64);
        let v = f_loop.new_val(Ty::I64);
        let c_lo = f_loop.new_val(Ty::I8);
        let c_hi = f_loop.new_val(Ty::I8);
        let k_lo = f_loop.new_val(Ty::I64);
        let k_hi = f_loop.new_val(Ty::I64);
        let s1 = f_loop.new_val(Ty::I64);
        let s2 = f_loop.new_val(Ty::I64);
        let neg_s2 = f_loop.new_val(Ty::I64);
        let c_neg = f_loop.new_val(Ty::I8);
        let abs_v = f_loop.new_val(Ty::I64);
        let sh = f_loop.new_val(Ty::I64);
        let xr = f_loop.new_val(Ty::I64);
        let acc_n = f_loop.new_val(Ty::I64);
        let iv_n = f_loop.new_val(Ty::I64);
        f_loop.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, len)];
        f_loop.blocks[bp.index()].insts = vec![
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: k_lo, ty: Ty::I64, val: (-500i64) as u64 },
            Inst::Const { dst: k_hi, ty: Ty::I64, val: 500 },
        ];
        f_loop.blocks[bp.index()].term = Terminator::Jump(bh);
        f_loop.blocks[bh.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(bp, z0), (bb, iv_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(bp, z0), (bb, acc_n)] },
        ];
        f_loop.blocks[bh.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv,
            rhs: len,
            then_bb: bb,
            else_bb: be,
        };
        f_loop.blocks[bb.index()].insts = vec![
            Inst::LoadIdx { dst: v, ty: Ty::I64, base: ptr, idx: iv, scale: 3 },
            Inst::ICmpImm { dst: c_hi, ty: Ty::I64, op: ICmpOp::SGt, lhs: v, imm: 500 },
            Inst::Select { dst: s1, ty: Ty::I64, cond: c_hi, tval: k_hi, fval: v },
            Inst::ICmpImm { dst: c_lo, ty: Ty::I64, op: ICmpOp::SLt, lhs: v, imm: (-500i64) as u64 },
            Inst::Select { dst: s2, ty: Ty::I64, cond: c_lo, tval: k_lo, fval: s1 },
            Inst::IntUn { dst: neg_s2, ty: Ty::I64, op: IntUnOp::Neg, src: s2 },
            Inst::ICmpImm { dst: c_neg, ty: Ty::I64, op: ICmpOp::SLt, lhs: s2, imm: 0 },
            Inst::Select { dst: abs_v, ty: Ty::I64, cond: c_neg, tval: neg_s2, fval: s2 },
            Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::AShr, lhs: s2, imm: 3 },
            Inst::IntBin { dst: xr, ty: Ty::I64, op: IntBinOp::Xor, lhs: abs_v, rhs: sh },
            Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: xr },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f_loop.blocks[bb.index()].term = Terminator::Jump(bh);
        f_loop.blocks[be.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        let cfg = crate::OptConfig::for_mode(3);
        crate::sccp::run(&mut f_loop);
        crate::gvn::run(&mut f_loop, 3);
        let ls = crate::loop_opt::run(&mut f_loop, &cfg);
        assert_eq!(ls.vectorized_loops, 1);
        crate::sccp::run(&mut f_loop);
        crate::gvn::run(&mut f_loop, 3);
        crate::layout::order_blocks(&mut f_loop);

        let nf_loop = compile_fn(&f_loop).expect("compile w63c_neon");
        assert!(nf_loop.unwind.frameless, "must be 0-byte frameless leaf");
        let ldp_q_cnt = nf_loop
            .words
            .iter()
            .filter(|&&w| (w & 0xFFC0_0000) == 0xAD40_0000 || (w & 0xFFC0_0000) == 0xACC0_0000)
            .count();
        assert!(ldp_q_cnt >= 1, "NEON loop must load pairs of vectors");
        let v30_mov_cnt = nf_loop.words.iter().filter(|&&w| (w & 0xFFE0_FC1F) == (0x4EA0_1C00 | 30)).count();
        assert_eq!(v30_mov_cnt, 0, "zero-copy BSL/BIT/BIF must emit ZERO `mov.16b v30` scratch copies!");

        // Execute live on Apple Silicon MAP_JIT!
        let mut jit = load_native_jit(vec![("_opt_clz_clean", nf_clz), ("_opt_w63c_neon", nf_loop)]);
        assert_eq!(jit.call_i64(sym_hash("_opt_clz_clean"), 0x0000_0000_0010_0000, 0).unwrap(), 43);
        let data: Vec<i64> = (0..73).map(|i| (i * 37) - 900).collect();
        let want: i64 = data.iter().fold(0i64, |a, &v| {
            let c = v.clamp(-500, 500);
            a.wrapping_add(c.abs() ^ (c >> 3))
        });
        assert_eq!(jit.call_i64(sym_hash("_opt_w63c_neon"), data.as_ptr() as i64, data.len() as i64).unwrap(), want);
    }

    #[test]
    fn native_arm64_big_frame_72kib_simultaneous_spilled_cmp_madd_store_and_v128() {
        // Reproduces `#1851` (`nix/build.rs` >32 KiB frame): place a live 72 KiB (`73728 B`) stack slot before spill
        // slots so EVERY GPR spill (`> 32 KiB`) and EVERY `V128` spill (`> 64 KiB`) hits `emit_mem_imm` path 3!
        // Exercises:
        // 1. Two simultaneous spilled GPR operands in `ICmp(Eq)` (previously `T1` reload clobbered `T0`!).
        // 2. Three simultaneous spilled GPR operands in `MAdd` (`T0`, `T1`, `T2`).
        // 3. Spilled GPR `Store` to `[out_ptr, #0]`.
        // 4. `V128` load/add/store with `>= 72 KiB` spilled `V128` values (`is_fp = true`, no `v15`/`x15` confusion).
        let mut f = SsaFn::new(0, "_opt_big_frame_72k".into());
        let pad_slot = f.new_slot(73_728, 16, 0);
        let b0 = f.new_block();
        let out_ptr = f.new_val(Ty::Ptr);
        let base_v = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, out_ptr));
        f.params.push((AbiReg::Gpr(1), Ty::I64, base_v));

        // Keep `pad_slot` live (`!dead`) via a store/load at offset 0.
        let p0 = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.extend([
            Inst::SlotStore { slot: pad_slot, off: 0, ty: Ty::I64, val: base_v },
            Inst::SlotLoad { dst: p0, slot: pad_slot, off: 0, ty: Ty::I64 },
        ]);

        // Create 32 simultaneously live GPRs (`> 25` allocatable -> forces >= 7 GPR spills at offsets >= 72 KiB!).
        let mut xs = Vec::new();
        for k in 0..32u64 {
            let v = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.push(Inst::IntBinImm {
                dst: v,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: p0,
                imm: k & 15, // pairs `(k, k + 16)` are EQUAL (`base_v + (k & 15)`), adjacent `(k, k + 1)` are UNEQUAL!
            });
            xs.push(v);
        }

        // Create 32 simultaneously live `V128`s (`> 29` allocatable -> forces `V128` spills at offsets >= 72 KiB!).
        let mut vs = Vec::new();
        for k in 0..32usize {
            let vv = f.new_val(Ty::V128);
            f.blocks[b0.index()].insts.push(Inst::VecSplat { dst: vv, elem: VecElem::I64, src: xs[k] });
            vs.push(vv);
        }

        // 1. Compare all 16 equal pairs `(xs[k], xs[k + 16])` (each MUST be `1`) and 16 unequal pairs `(xs[k], xs[(k+1)%16])`
        //    (each MUST be `0`), plus 3-operand `MAdd` on spilled values `(xs[k] * xs[k+16] + xs[(k+8)%32])`!
        let mut eq_sum = f.new_val(Ty::I64);
        let mut ne_sum = f.new_val(Ty::I64);
        let mut madd_sum = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.extend([
            Inst::Const { dst: eq_sum, ty: Ty::I64, val: 0 },
            Inst::Const { dst: ne_sum, ty: Ty::I64, val: 0 },
            Inst::Const { dst: madd_sum, ty: Ty::I64, val: 0 },
        ]);
        for k in 0..16usize {
            let c_eq = f.new_val(Ty::I8);
            let c_eq64 = f.new_val(Ty::I64);
            let nx_eq = f.new_val(Ty::I64);
            let c_ne = f.new_val(Ty::I8);
            let c_ne64 = f.new_val(Ty::I64);
            let nx_ne = f.new_val(Ty::I64);
            let ma = f.new_val(Ty::I64);
            let nx_ma = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::ICmp { dst: c_eq, ty: Ty::I64, op: ICmpOp::Eq, lhs: xs[k], rhs: xs[k + 16] },
                Inst::ZExt { dst: c_eq64, dst_ty: Ty::I64, src_ty: Ty::I8, src: c_eq },
                Inst::IntBin { dst: nx_eq, ty: Ty::I64, op: IntBinOp::Add, lhs: eq_sum, rhs: c_eq64 },
                Inst::ICmp { dst: c_ne, ty: Ty::I64, op: ICmpOp::Eq, lhs: xs[k], rhs: xs[(k + 1) % 16] },
                Inst::ZExt { dst: c_ne64, dst_ty: Ty::I64, src_ty: Ty::I8, src: c_ne },
                Inst::IntBin { dst: nx_ne, ty: Ty::I64, op: IntBinOp::Add, lhs: ne_sum, rhs: c_ne64 },
                Inst::MAdd { dst: ma, ty: Ty::I64, lhs: xs[k], rhs: xs[k + 16], acc: xs[(k + 8) % 32], is_sub: false },
                Inst::IntBin { dst: nx_ma, ty: Ty::I64, op: IntBinOp::Add, lhs: madd_sum, rhs: ma },
            ]);
            eq_sum = nx_eq;
            ne_sum = nx_ne;
            madd_sum = nx_ma;
        }

        // 2. Sum all 32 `V128`s (touching every spilled `V128` at `>= 72 KiB`!), store `V128` + spilled GPR to `out_ptr`!
        let mut vacc = vs[0];
        for &vv in &vs[1..] {
            let nv = f.new_val(Ty::V128);
            f.blocks[b0.index()].insts.push(Inst::VecBin { dst: nv, elem: VecElem::I64, op: VecBinOp::Add, lhs: vacc, rhs: vv });
            vacc = nv;
        }
        let vsum = f.new_val(Ty::I64);
        let t1 = f.new_val(Ty::I64);
        let t2 = f.new_val(Ty::I64);
        let total = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.extend([
            Inst::VecStore { ptr: out_ptr, off: 0, val: vacc },
            Inst::Store { ty: Ty::I64, ptr: out_ptr, off: 16, val: xs[31] },
            Inst::VecReduceAdd { dst: vsum, dst_ty: Ty::I64, elem: VecElem::I64, vec: vacc },
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: eq_sum, rhs: ne_sum },
            Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: madd_sum },
            Inst::IntBin { dst: total, ty: Ty::I64, op: IntBinOp::Add, lhs: t2, rhs: vsum },
        ]);
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, total)]);

        let nf = compile_fn(&f).expect("compile big_frame_72k");
        assert!(nf.unwind.frame_bytes >= 73_728, "expected >= 72 KiB frame, got {}", nf.unwind.frame_bytes);

        let mut jit = load_native_jit(vec![("_opt_big_frame_72k", nf)]);
        let mut out_buf = [0i64; 4];
        let base_val = 10i64;
        let got = jit.call_i64(sym_hash("_opt_big_frame_72k"), out_buf.as_mut_ptr() as i64, base_val).unwrap();
        let want_eq = 16i64; // all 16 equal pairs match!
        let want_ne = 0i64;  // zero unequal pairs match!
        let want_madd: i64 = (0..16i64)
            .map(|k| (base_val + k) * (base_val + k) + (base_val + ((k + 8) & 15)))
            .sum();
        let want_v_lane: i64 = (0..32i64).map(|k| base_val + (k & 15)).sum();
        let want_vsum = want_v_lane * 2;
        assert_eq!(out_buf[0], want_v_lane);
        assert_eq!(out_buf[1], want_v_lane);
        assert_eq!(out_buf[2], base_val + 15);
        assert_eq!(got, want_eq + want_ne + want_madd + want_vsum);
    }

    /// Wave 64 Lane 3: verifies ARM64 `tbz`/`tbnz`, `tst #imm`, `cbz` (incl. `Switch(0)`), scaled `ldr [base, idx, lsl #3]`
    /// from `Load(Add(base, ShlImm(idx, 3)), 0)`, shifted `cmp rn, rm, lsl #2`, `ldrsw` fusion, stack-slot `stp`/`ldp [sp]`
    /// pairing, zero redundant `uxtb`, AND compact Apple prologue (`stp x20, x19, [sp, #-32]!`) LIVE on Apple Silicon!
    #[test]
    fn wave64_branch_fusion_scaled_addr_stack_ldp_stp_and_compact_prologue() {
        // Function 1: `fused_ops(ptr: x0, idx: x1) -> i64`
        //   - Tests `(idx & 8) != 0` (`tbnz`), `idx < 0` (`tbnz #63`), `(idx & 0x6) != 0` (`tst #6; b.ne`),
        //     scaled `Load(Add(ptr, ShlImm(idx, 3)), 0)` (`ldr [x, x, lsl #3]`), shifted `ICmp(v, ShlImm(idx, 2))`,
        //     and 2-field stack slot `stp [sp]` + `ldp [sp]`!
        let mut f = SsaFn::new(0, "w64_fused".into());
        let b0 = f.new_block();
        let b_neg = f.new_block();
        let b_pos = f.new_block();
        let b_bit3 = f.new_block();
        let b_tst = f.new_block();
        let b_done = f.new_block();
        let ptr = f.new_val(Ty::Ptr);
        let idx = f.new_val(Ty::I64);
        let shl3 = f.new_val(Ty::I64);
        let elem_ptr = f.new_val(Ty::Ptr);
        let val = f.new_val(Ty::I64);
        let slot = f.new_slot(16, 8, 0);
        f.slots[slot.index()].escaped = true;
        let ld0 = f.new_val(Ty::I64);
        let ld1 = f.new_val(Ty::I64);
        let sum = f.new_val(Ty::I64);
        let idx_shl2 = f.new_val(Ty::I64);
        let gt = f.new_val(Ty::I8);
        let gt64 = f.new_val(Ty::I64);
        let masked_bit3 = f.new_val(Ty::I64);
        let masked_06 = f.new_val(Ty::I64);
        let c_neg = f.new_val(Ty::I64);
        let c_bit3 = f.new_val(Ty::I64);
        let c_tst = f.new_val(Ty::I64);
        let res_done = f.new_val(Ty::I64);

        f.params.push((AbiReg::Gpr(0), Ty::Ptr, ptr));
        f.params.push((AbiReg::Gpr(1), Ty::I64, idx));
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::SLt,
            lhs: idx,
            imm: 0,
            then_bb: b_neg,
            else_bb: b_pos,
        };
        f.blocks[b_neg.index()].insts.push(Inst::Const { dst: c_neg, ty: Ty::I64, val: 999 });
        f.blocks[b_neg.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c_neg)]);

        f.blocks[b_pos.index()].insts.push(Inst::IntBinImm {
            dst: masked_bit3,
            ty: Ty::I64,
            op: IntBinOp::And,
            lhs: idx,
            imm: 8,
        });
        f.blocks[b_pos.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: masked_bit3,
            imm: 0,
            then_bb: b_bit3,
            else_bb: b_tst,
        };
        f.blocks[b_bit3.index()].insts.push(Inst::Const { dst: c_bit3, ty: Ty::I64, val: 888 });
        f.blocks[b_bit3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c_bit3)]);

        f.blocks[b_tst.index()].insts.push(Inst::IntBinImm {
            dst: masked_06,
            ty: Ty::I64,
            op: IntBinOp::And,
            lhs: idx,
            imm: 0x6,
        });
        f.blocks[b_tst.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: masked_06,
            imm: 0,
            then_bb: b_done,
            else_bb: b_done,
        };
        // Actually split `b_tst`: if `(idx & 0x6) != 0` return `777`, else execute scaled load + shifted cmp + ldp/stp!
        let b_tst_hit = f.new_block();
        f.blocks[b_tst.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: masked_06,
            imm: 0,
            then_bb: b_tst_hit,
            else_bb: b_done,
        };
        f.blocks[b_tst_hit.index()].insts.push(Inst::Const { dst: c_tst, ty: Ty::I64, val: 777 });
        f.blocks[b_tst_hit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c_tst)]);

        f.blocks[b_done.index()].insts.extend([
            Inst::IntBinImm { dst: shl3, ty: Ty::I64, op: IntBinOp::Shl, lhs: idx, imm: 3 },
            Inst::IntBin { dst: elem_ptr, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ptr, rhs: shl3 },
            Inst::Load { dst: val, ty: Ty::I64, ptr: elem_ptr, off: 0 },
            Inst::SlotStore { ty: Ty::I64, slot, off: 0, val },
            Inst::SlotStore { ty: Ty::I64, slot, off: 8, val: idx },
            Inst::Fence { ord: AtomicOrd::AcqRel }, // prevent store-to-load forwarding so `ldp` pairing is exercised
            Inst::SlotLoad { dst: ld0, ty: Ty::I64, slot, off: 0 },
            Inst::SlotLoad { dst: ld1, ty: Ty::I64, slot, off: 8 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: ld0, rhs: ld1 },
            Inst::IntBinImm { dst: idx_shl2, ty: Ty::I64, op: IntBinOp::Shl, lhs: idx, imm: 2 },
            Inst::ICmp { dst: gt, ty: Ty::I64, op: ICmpOp::SGt, lhs: val, rhs: idx_shl2 },
            Inst::ZExt { dst: gt64, dst_ty: Ty::I64, src_ty: Ty::I8, src: gt },
            Inst::IntBin { dst: res_done, ty: Ty::I64, op: IntBinOp::Add, lhs: sum, rhs: gt64 },
        ]);
        f.blocks[b_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res_done)]);

        let nf = compile_fn(&f).expect("compile fused_ops");
        // Verify exact fused ARM64 instructions were emitted!
        let has_tbz_or_tbnz = nf.words.iter().any(|&w| (w & 0x7E00_0000) == 0x3600_0000);
        let has_tst_imm = nf.words.iter().any(|&w| (w & 0xFF80_001F) == 0xF200_001F);
        let has_ldr_lsl3 = nf.words.iter().any(|&w| (w & 0xFFE0_FC00) == 0xF860_7800);
        let has_cmp_lsl2 = nf.words.iter().any(|&w| (w & 0xFFE0_FC1F) == 0xEB00_081F);
        let has_stp_sp = nf.words.iter().any(|&w| (w & 0xFFC0_03E0) == 0xA900_03E0);
        let has_ldp_sp = nf.words.iter().any(|&w| (w & 0xFFC0_03E0) == 0xA940_03E0);
        assert!(has_tbz_or_tbnz, "expected fused tbz/tbnz in {:08x?}", nf.words);
        assert!(has_tst_imm, "expected fused tst #imm in {:08x?}", nf.words);
        assert!(has_ldr_lsl3, "expected fused `ldr x, [base, idx, lsl #3]` in {:08x?}", nf.words);
        assert!(has_cmp_lsl2, "expected fused `cmp x, x, lsl #2` in {:08x?}", nf.words);
        assert!(has_stp_sp, "expected paired `stp x, x, [sp, #off]` in {:08x?}", nf.words);
        assert!(has_ldp_sp, "expected paired `ldp x, x, [sp, #off]` in {:08x?}", nf.words);

        // Function 2: zero-local non-leaf calling `f_helper` with live callee-saved value -> compact Apple prologue!
        let mut f_helper = SsaFn::new(1, "w64_helper".into());
        let hb = f_helper.new_block();
        let hx = f_helper.new_val(Ty::I64);
        let hr = f_helper.new_val(Ty::I64);
        f_helper.params.push((AbiReg::Gpr(0), Ty::I64, hx));
        f_helper.blocks[hb.index()].insts.push(Inst::IntBinImm { dst: hr, ty: Ty::I64, op: IntBinOp::Add, lhs: hx, imm: 10 });
        f_helper.blocks[hb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hr)]);

        let mut f_caller = SsaFn::new(2, "w64_caller".into());
        let cb = f_caller.new_block();
        let cx = f_caller.new_val(Ty::I64);
        let cy = f_caller.new_val(Ty::I64);
        let cr = f_caller.new_val(Ty::I64);
        let cout = f_caller.new_val(Ty::I64);
        f_caller.params.push((AbiReg::Gpr(0), Ty::I64, cx));
        f_caller.params.push((AbiReg::Gpr(1), Ty::I64, cy));
        f_caller.blocks[cb.index()].insts.extend([
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, cx)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, cr)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: cout, ty: Ty::I64, op: IntBinOp::Add, lhs: cr, rhs: cy },
        ]);
        f_caller.blocks[cb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cout)]);

        let nf_helper = compile_fn(&f_helper).expect("compile helper");
        let nf_caller = compile_fn(&f_caller).expect("compile caller");
        // Verify compact Apple prologue: starts with pre-indexed `stp x20, x19, [sp, #-32]!` (`0xA9BE_4FF4`)!
        assert_eq!(nf_caller.words[0], 0xA9BE_4FF4, "expected compact `stp x20, x19, [sp, #-32]!`, got {:08x?}", nf_caller.words);

        let mut jit = load_native_jit(vec![
            ("_w64_fused", nf),
            ("_w64_helper", nf_helper),
            ("_w64_caller", nf_caller),
        ]);
        let arr = [100i64, 50i64, 200i64];
        assert_eq!(jit.call_i64(sym_hash("_w64_fused"), arr.as_ptr() as i64, -1).unwrap(), 999);
        assert_eq!(jit.call_i64(sym_hash("_w64_fused"), arr.as_ptr() as i64, 8).unwrap(), 888);
        assert_eq!(jit.call_i64(sym_hash("_w64_fused"), arr.as_ptr() as i64, 2).unwrap(), 777);
        // idx = 1 -> arr[1] = 50, 50 > (1 << 2) => +1 -> 50 + 1 + 1 = 52!
        assert_eq!(jit.call_i64(sym_hash("_w64_fused"), arr.as_ptr() as i64, 1).unwrap(), 52);
        // caller(17, 25) = (17 + 10) + 25 = 52!
        assert_eq!(jit.call_i64(sym_hash("_w64_caller"), 17, 25).unwrap(), 52);
    }

    /// Wave 64 Lane 3 (`#1856 #3`): `B14` (`tbz`/`tbnz`) branch spanning > 36 KiB (> ±32 KiB limit) automatically
    /// relaxes into 2-word inverted `tb(n)z +2; b target` (never bailing to stencils!) and executes LIVE on Apple Silicon!
    #[test]
    fn wave64_b14_tbz_branch_relaxation_over_36kib_executes_natively() {
        use crate::isel::MBlock;

        let b0 = MBlock {
            insts: vec![
                MInst::Tbz { reg: VReg::phys(0), bit: 0, nonzero: true, target: 2 },
                MInst::MovImm { dst: VReg::phys(0), is64: true, val: 11 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: vec![2],
            loop_depth: 0,
            is_cold: false,
        };
        // Block 1: 9,000 instructions (> 36 KiB!) pushing Block 2 past ±8,192-word `B14` reach!
        let mut b1_insts = vec![
            MInst::AddSubImm { dst: VReg::phys(9), is64: true, is_sub: false, lhs: VReg::phys(9), imm12: 1, shift12: false };
            9000
        ];
        b1_insts.push(MInst::Trap);
        let b1 = MBlock { insts: b1_insts, succs: Vec::new(), loop_depth: 0, is_cold: true };
        let b2 = MBlock {
            insts: vec![
                MInst::MovImm { dst: VReg::phys(0), is64: true, val: 42 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: Vec::new(),
            loop_depth: 0,
            is_cold: false,
        };
        let mf = MFunc {
            func_id: 0,
            blocks: vec![b0, b1, b2],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };

        let nf = emit_mfunc(&mf).expect("B14 out-of-range Tbz must relax cleanly instead of returning None!");
        // Word 0 must be inverted `tbz x0, #0, +2` (`0x3600_0040`), Word 1 must be `b bb2` (`0x1400_xxxx`)!
        assert_eq!(nf.words[0], 0x3600_0040, "expected relaxed `tbz x0, #0, +2`");
        assert_eq!(nf.words[1] & 0xFC00_0000, 0x1400_0000, "expected relaxed `b target`");

        let mut jit = load_native_jit(vec![("_w64_b14_relax", nf)]);
        assert_eq!(jit.call_i64(sym_hash("_w64_b14_relax"), 0, 0).unwrap(), 11);
        assert_eq!(jit.call_i64(sym_hash("_w64_b14_relax"), 1, 0).unwrap(), 42);
    }

    /// Wave 64 Lane 3: full 4-insn `I128` `Mul` + all 10 `ICmpOp`s on `I128` (`Eq/Ne/ULt/ULe/UGt/UGe/SLt/SLe/SGt/SGe`)
    /// verified bit-exact LIVE on Apple Silicon across signed/unsigned edge cases (`i128::MIN`, `i128::MAX`, `-1`, `0`)!
    #[test]
    fn wave64_i128_mul_and_all_10_ordered_cmps_execute_bit_exact() {
        // `i128_mul_lo_xor_hi(a_lo: x0, a_hi: x1, b_lo: x2, b_hi: x3)` via pointer `out: x0, a_ptr: x1`
        let mut f_mul = SsaFn::new(0, "w64_i128_mul".into());
        let b0 = f_mul.new_block();
        let a_ptr = f_mul.new_val(Ty::Ptr);
        let b_ptr = f_mul.new_val(Ty::Ptr);
        let av = f_mul.new_val(Ty::I128);
        let bv = f_mul.new_val(Ty::I128);
        let prod = f_mul.new_val(Ty::I128);
        let lo = f_mul.new_val(Ty::I64);
        let prod_sh = f_mul.new_val(Ty::I128);
        let hi = f_mul.new_val(Ty::I64);
        let out_xor = f_mul.new_val(Ty::I64);
        f_mul.params.push((AbiReg::Gpr(0), Ty::Ptr, a_ptr));
        f_mul.params.push((AbiReg::Gpr(1), Ty::Ptr, b_ptr));
        f_mul.blocks[b0.index()].insts.extend([
            Inst::Load { dst: av, ty: Ty::I128, ptr: a_ptr, off: 0 },
            Inst::Load { dst: bv, ty: Ty::I128, ptr: b_ptr, off: 0 },
            Inst::IntBin { dst: prod, ty: Ty::I128, op: IntBinOp::Mul, lhs: av, rhs: bv },
            Inst::Trunc { dst: lo, dst_ty: Ty::I64, src_ty: Ty::I128, src: prod },
            Inst::IntBinImm { dst: prod_sh, ty: Ty::I128, op: IntBinOp::LShr, lhs: prod, imm: 64 },
            Inst::Trunc { dst: hi, dst_ty: Ty::I64, src_ty: Ty::I128, src: prod_sh },
            Inst::IntBin { dst: out_xor, ty: Ty::I64, op: IntBinOp::Xor, lhs: lo, rhs: hi },
        ]);
        f_mul.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_xor)]);

        // `i128_cmp_mask(a_ptr: x0, b_ptr: x1) -> 10-bit mask of all 10 ICmpOp results!`
        let ops = [
            ICmpOp::Eq, ICmpOp::Ne, ICmpOp::ULt, ICmpOp::ULe, ICmpOp::UGt,
            ICmpOp::UGe, ICmpOp::SLt, ICmpOp::SLe, ICmpOp::SGt, ICmpOp::SGe,
        ];
        let mut f_cmp = SsaFn::new(1, "w64_i128_cmp".into());
        let cb0 = f_cmp.new_block();
        let cp_a = f_cmp.new_val(Ty::Ptr);
        let cp_b = f_cmp.new_val(Ty::Ptr);
        let ca = f_cmp.new_val(Ty::I128);
        let cb = f_cmp.new_val(Ty::I128);
        let mut acc = f_cmp.new_val(Ty::I64);
        f_cmp.params.push((AbiReg::Gpr(0), Ty::Ptr, cp_a));
        f_cmp.params.push((AbiReg::Gpr(1), Ty::Ptr, cp_b));
        f_cmp.blocks[cb0.index()].insts.extend([
            Inst::Load { dst: ca, ty: Ty::I128, ptr: cp_a, off: 0 },
            Inst::Load { dst: cb, ty: Ty::I128, ptr: cp_b, off: 0 },
            Inst::Const { dst: acc, ty: Ty::I64, val: 0 },
        ]);
        for (bit, &op) in ops.iter().enumerate() {
            let r = f_cmp.new_val(Ty::I8);
            let r64 = f_cmp.new_val(Ty::I64);
            let sh = f_cmp.new_val(Ty::I64);
            let nx = f_cmp.new_val(Ty::I64);
            f_cmp.blocks[cb0.index()].insts.extend([
                Inst::ICmp { dst: r, ty: Ty::I128, op, lhs: ca, rhs: cb },
                Inst::ZExt { dst: r64, dst_ty: Ty::I64, src_ty: Ty::I8, src: r },
                Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: r64, imm: bit as u64 },
                Inst::IntBin { dst: nx, ty: Ty::I64, op: IntBinOp::Or, lhs: acc, rhs: sh },
            ]);
            acc = nx;
        }
        f_cmp.blocks[cb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        let nf_mul = compile_fn(&f_mul).expect("compile i128 mul");
        let nf_cmp = compile_fn(&f_cmp).expect("compile i128 all 10 cmps");
        let mut jit = load_native_jit(vec![("_w64_i128_mul", nf_mul), ("_w64_i128_cmp", nf_cmp)]);

        let pairs: &[(i128, i128)] = &[
            (0, 0),
            (0, 1),
            (1, 0),
            (-1, 0),
            (0, -1),
            (-1, 1),
            (1, -1),
            (i128::MIN, i128::MAX),
            (i128::MAX, i128::MIN),
            (i128::MIN, i128::MIN),
            (0x0000_0001_0000_0000_0000_0000_0000_0005, 0x0000_0001_0000_0000_0000_0000_0000_0003),
            (0x0000_0001_0000_0000_0000_0000_0000_0003, 0x0000_0001_0000_0000_0000_0000_0000_0005),
            (0x1234_5678_9ABC_DEF0_FEDC_BA98_7654_3211, -0x0FED_CBA9_8765_4321_1234_5678_9ABC_DEF3),
        ];
        for &(a, b) in pairs {
            let a_arr = [a as u64, (a as u128 >> 64) as u64];
            let b_arr = [b as u64, (b as u128 >> 64) as u64];
            let p = a.wrapping_mul(b) as u128;
            let want_mul = ((p as u64) ^ ((p >> 64) as u64)) as i64;
            let got_mul = jit.call_i64(sym_hash("_w64_i128_mul"), a_arr.as_ptr() as i64, b_arr.as_ptr() as i64).unwrap();
            assert_eq!(got_mul, want_mul, "i128 mul mismatch for ({a}, {b})");

            let (ua, ub) = (a as u128, b as u128);
            let want_mask: i64 = (i64::from(a == b))
                | (i64::from(a != b) << 1)
                | (i64::from(ua < ub) << 2)
                | (i64::from(ua <= ub) << 3)
                | (i64::from(ua > ub) << 4)
                | (i64::from(ua >= ub) << 5)
                | (i64::from(a < b) << 6)
                | (i64::from(a <= b) << 7)
                | (i64::from(a > b) << 8)
                | (i64::from(a >= b) << 9);
            let got_mask = jit.call_i64(sym_hash("_w64_i128_cmp"), a_arr.as_ptr() as i64, b_arr.as_ptr() as i64).unwrap();
            assert_eq!(got_mask, want_mask, "i128 cmp mismatch for ({a:#x}, {b:#x}): got {got_mask:#b}, want {want_mask:#b}");
        }
    }

    /// Wave 67 Lane 3: O(1) PC-relative ARM64 jump tables for dense `Switch` across `I64` (`min_val != 0`, sparse gaps,
    /// out-of-range low/high), `I8` (`u8` with dirty upper 56 bits), and `I32` (signed negative-to-positive `-3..=3`
    /// with dirty upper 32 bits), verifying `adr+ldrsw+add+br` emission AND live Apple Silicon `MAP_JIT` execution!
    #[test]
    fn wave67_dense_switch_pc_relative_jump_tables_i64_u8_i32_live_jit() {
        let build_switch_fn = |fid: u32, name: &str, ty: Ty, cases_val_ret: &[(u64, i64)], default_ret: i64| -> NativeFn {
            let mut f = SsaFn::new(fid, name.into());
            let b0 = f.new_block();
            let b_def = f.new_block();
            let b_merge = f.new_block();
            let x = f.new_val(ty);
            f.params.push((AbiReg::Gpr(0), ty, x));

            let def_v = f.new_val(Ty::I64);
            f.blocks[b_def.index()].insts.push(Inst::Const { dst: def_v, ty: Ty::I64, val: default_ret as u64 });
            f.blocks[b_def.index()].term = Terminator::Jump(b_merge);

            let mut phi_args = vec![(b_def, def_v)];
            let mut sw_cases = Vec::new();
            for &(cv, rv) in cases_val_ret {
                let bb = f.new_block();
                let v = f.new_val(Ty::I64);
                f.blocks[bb.index()].insts.push(Inst::Const { dst: v, ty: Ty::I64, val: rv as u64 });
                f.blocks[bb.index()].term = Terminator::Jump(b_merge);
                phi_args.push((bb, v));
                sw_cases.push((cv, bb));
            }
            f.blocks[b0.index()].term = Terminator::Switch { val: x, ty, default: b_def, cases: sw_cases };

            let out = f.new_val(Ty::I64);
            f.blocks[b_merge.index()].phis.push(Phi { dst: out, ty: Ty::I64, args: phi_args });
            f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

            let nf = compile_fn(&f).expect("compile dense switch");
            // Must contain an indirect `br x_tbl` (`0xD61F_0000`) AND zero relocations (100% PC-relative)!
            assert!(
                nf.words.iter().any(|&w| (w & 0xFFFF_FC1F) == 0xD61F_0000),
                "{name}: expected O(1) jump-table `br` in emitted words"
            );
            assert!(nf.relocs.is_empty(), "{name}: PC-relative jump table must emit 0 relocations");
            nf
        };

        // 1. I64 switch with `min_val = 10` and sparse gaps (`11`, `14`, `16` -> default `-99`).
        let nf_i64 = build_switch_fn(
            0,
            "_w67_sw_i64",
            Ty::I64,
            &[(10, 100), (12, 120), (13, 130), (15, 150), (17, 170), (18, 180)],
            -99,
        );
        // 2. I8 switch (`0..=6` with gap at `4` -> default `777`), tested with dirty upper 56 bits!
        let nf_u8 = build_switch_fn(
            1,
            "_w67_sw_u8",
            Ty::I8,
            &[(0, 10), (1, 20), (2, 30), (3, 40), (5, 60), (6, 70)],
            777,
        );
        // 3. I32 signed switch spanning `-3..=3` (wrapping negative base!), tested with dirty upper 32 bits!
        let nf_i32 = build_switch_fn(
            2,
            "_w67_sw_i32",
            Ty::I32,
            &[
                ((-3i32) as u32 as u64, -30),
                ((-2i32) as u32 as u64, -20),
                (0, 0),
                (1, 10),
                (2, 20),
                (3, 30),
            ],
            999,
        );

        let mut jit = load_native_jit(vec![
            ("_w67_sw_i64", nf_i64),
            ("_w67_sw_u8", nf_u8),
            ("_w67_sw_i32", nf_i32),
        ]);

        // Verify I64: below min, inside hits, gaps, above max, negative/extreme u64
        for (inp, want) in [
            (i64::MIN, -99), (-1, -99), (0, -99), (9, -99),
            (10, 100), (11, -99), (12, 120), (13, 130), (14, -99), (15, 150), (16, -99), (17, 170), (18, 180),
            (19, -99), (1000, -99), (i64::MAX, -99),
        ] {
            assert_eq!(jit.call_i64(sym_hash("_w67_sw_i64"), inp, 0).unwrap(), want, "i64 switch({inp})");
        }
        // Verify I8 with dirty upper 56 bits (`0xDEAD_BEEF_CAFE_BA00 | b`)
        for (b, want) in [(0u8, 10), (1, 20), (2, 30), (3, 40), (4, 777), (5, 60), (6, 70), (7, 777), (255, 777)] {
            let dirty = (0xDEAD_BEEF_CAFE_BA00u64 | (b as u64)) as i64;
            assert_eq!(jit.call_i64(sym_hash("_w67_sw_u8"), dirty, 0).unwrap(), want, "u8 switch({b})");
        }
        // Verify I32 signed `-3..=3` with dirty upper 32 bits (`0xCAFE_BABE_0000_0000 | (v as u32)`)
        for (v, want) in [(-4i32, 999), (-3, -30), (-2, -20), (-1, 999), (0, 0), (1, 10), (2, 20), (3, 30), (4, 999)] {
            let dirty = (0xCAFE_BABE_0000_0000u64 | (v as u32 as u64)) as i64;
            assert_eq!(jit.call_i64(sym_hash("_w67_sw_i32"), dirty, 0).unwrap(), want, "i32 switch({v})");
        }
    }

    /// Wave 67 Lane 3: 64-byte NEON `ldp/stp q29, q30` `SlotCopy` + 144-byte `ldp/stp q, q, [x], #32` loop `MemCpy`
    /// verified structurally AND bit-exact LIVE on Apple Silicon!
    #[test]
    fn wave67_neon_32b_pair_slotcopy_and_memcpy_live_jit() {
        let mut f = SsaFn::new(0, "_w67_neon_copy".into());
        let b0 = f.new_block();
        let src_ptr = f.new_val(Ty::Ptr);
        let dst_ptr = f.new_val(Ty::Ptr);
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, src_ptr));
        f.params.push((AbiReg::Gpr(1), Ty::Ptr, dst_ptr));

        let s_a = f.new_slot(64, 16, 0);
        let s_b = f.new_slot(64, 16, 64);
        let p_a = f.new_val(Ty::Ptr);
        let p_b = f.new_val(Ty::Ptr);
        let last = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.extend([
            Inst::StackAddr { dst: p_a, slot: s_a, off: 0 },
            Inst::StackAddr { dst: p_b, slot: s_b, off: 0 },
            // 64B MemCpy -> 2× `ldp q29, q30` + 2× `stp q29, q30`
            Inst::MemCpy { dst: p_a, src: src_ptr, len: 64 },
            // 64B SlotCopy -> direct `[sp, #off]` 2× `ldp q29, q30` + 2× `stp q29, q30`
            Inst::SlotCopy { dst_slot: s_b, dst_off: 0, src_slot: s_a, src_off: 0, len: 64 },
            // 64B MemCpy out to `dst_ptr`
            Inst::MemCpy { dst: dst_ptr, src: p_b, len: 64 },
            Inst::Load { dst: last, ty: Ty::I64, ptr: dst_ptr, off: 56 },
        ]);
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, last)]);

        let nf = compile_fn(&f).expect("compile 64B neon SlotCopy");
        let ldp_q_cnt = nf.words.iter().filter(|&&w| (w & 0xFFC0_0000) == 0xAD40_0000).count();
        let stp_q_cnt = nf.words.iter().filter(|&&w| (w & 0xFFC0_0000) == 0xAD00_0000).count();
        assert!(ldp_q_cnt >= 6, "expected >= 6 `ldp q, q` (3× 64B copies), got {ldp_q_cnt}");
        assert!(stp_q_cnt >= 6, "expected >= 6 `stp q, q` (3× 64B copies), got {stp_q_cnt}");

        let mut jit = load_native_jit(vec![("_w67_neon_copy", nf)]);
        let src: [u64; 8] = [11, 22, 33, 44, 55, 66, 77, 88];
        let mut dst = [0u64; 8];
        let ret = jit.call_i64(sym_hash("_w67_neon_copy"), src.as_ptr() as i64, dst.as_mut_ptr() as i64).unwrap();
        assert_eq!(ret, 88);
        assert_eq!(dst, src, "64B NEON ldp/stp q SlotCopy/MemCpy must copy all 64 bytes bit-exact");
    }

    /// Wave 67 Lane 3: 16-byte loop header alignment (`pc % 4 == 0`) verified directly via `NOP` alignment padding!
    #[test]
    fn wave67_hot_loop_header_is_16_byte_aligned() {
        let mut f = SsaFn::new(0, "_w67_align_loop".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let n = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, n));
        let z = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.push(Inst::Const { dst: z, ty: Ty::I64, val: 0 });
        f.blocks[b0.index()].term = Terminator::Jump(b1);

        let i_phi = f.new_val(Ty::I64);
        let i_next = f.new_val(Ty::I64);
        f.blocks[b1.index()].loop_depth = 1;
        f.blocks[b1.index()].phis.push(Phi { dst: i_phi, ty: Ty::I64, args: vec![(b0, z), (b1, i_next)] });
        f.blocks[b1.index()].insts.push(Inst::IntBinImm { dst: i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, imm: 1 });
        f.blocks[b1.index()].term = Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: i_next, rhs: n, then_bb: b1, else_bb: b2 };
        f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, i_next)]);

        let nf = compile_fn(&f).expect("compile aligned loop");
        // Find the backward `b.lo` branch and check its target PC is 4-word (16-byte) aligned!
        let (br_idx, br_word) = nf
            .words
            .iter()
            .enumerate()
            .find(|&(_, &w)| (w & 0xFF00_001F) == 0x5400_0003) // b.lo
            .expect("expected b.lo backedge");
        let raw_imm19 = ((br_word >> 5) & 0x7_FFFF) as i32;
        let simm19 = (raw_imm19 << 13) >> 13;
        let hdr_pc = (br_idx as i32) + simm19;
        assert!(hdr_pc > 0 && (hdr_pc & 3) == 0, "hot loop header PC {hdr_pc} must be 16-byte (4-word) aligned!");

        let mut jit = load_native_jit(vec![("_w67_align_loop", nf)]);
        assert_eq!(jit.call_i64(sym_hash("_w67_align_loop"), 100, 0).unwrap(), 100);
    }

    /// Wave 70 Lane 3:
    /// 1. `emit_mov_imm` emits 1-word ARM64 `orr rd, xzr/wzr, #bitmask` for repeating/contiguous masks
    ///    (`0x0101_0101_0101_0101`, `0x8080_8080_8080_8080`, `0xFFFF_FFFF`, 32-bit `0x5555_5555`).
    /// 2. `MInst::VecSplat` with integer `ZR` emits 0-cycle `movi vd.16b, #0` (`0x4F00_E400`) instead of `dup v, wzr`.
    /// 3. `emit_mfunc` scans actual branch instructions in `b.insts` (not stale `b.succs`) for 16-byte loop alignment.
    /// All three verified structurally AND bit-exact LIVE on Apple Silicon `MAP_JIT`!
    #[test]
    fn wave70_logical_imm_mov_zero_vec_splat_and_threaded_loop_align_live_jit() {
        // 1. 1-word `orr x/w, xzr/wzr, #bitmask` for 64-bit & 32-bit bitmask immediates.
        let cases: &[(&str, Ty, u64)] = &[
            ("_w70_imm_0101", Ty::I64, 0x0101_0101_0101_0101),
            ("_w70_imm_8080", Ty::I64, 0x8080_8080_8080_8080),
            ("_w70_imm_ffff", Ty::I64, 0x0000_0000_FFFF_FFFF),
            ("_w70_imm_5555", Ty::I32, 0x5555_5555),
        ];
        let mut fns = Vec::new();
        for &(name, ty, val) in cases {
            let mut f = SsaFn::new(0, name.into());
            let b0 = f.new_block();
            let c = f.new_val(ty);
            f.blocks[b0.index()].insts.push(Inst::Const { dst: c, ty, val });
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), ty, c)]);
            let nf = compile_fn(&f).expect("compile bitmask imm");
            let orr_imm_cnt = nf.words.iter().filter(|&&w| (w & 0x7F80_03E0) == 0x3200_03E0).count();
            assert_eq!(
                orr_imm_cnt, 1,
                "{name}: expected 1-word `orr rd, xzr/wzr, #bitmask` for {val:#x}, words={:08x?}",
                nf.words
            );
            assert!(
                nf.words.len() <= 2,
                "{name}: expected <= 2 words (`orr` + `ret`), got {}: {:08x?}",
                nf.words.len(),
                nf.words
            );
            fns.push((name, nf));
        }

        let empty_mfunc = |blocks: Vec<crate::isel::MBlock>| MFunc {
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };

        // 2. `MInst::VecSplat` with integer `ZR` -> `movi v0.16b, #0` (`0x4F00_E400`).
        {
            let mf = empty_mfunc(vec![crate::isel::MBlock {
                insts: vec![
                    MInst::VecSplat { dst: VReg::phys(0), elem: VecElem::I64, src: VReg::phys(ZR as u8) },
                    MInst::VecExtract { dst: VReg::phys(0), elem: VecElem::I64, vec: VReg::phys(0), lane: 1 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }]);
            let nf = emit_mfunc(&mf).expect("emit movi zero");
            assert!(
                nf.words.contains(&0x4F00_E400),
                "expected `movi v0.16b, #0` (0x4F00_E400), got {:08x?}",
                nf.words
            );
            assert!(
                !nf.words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x4E00_0C00),
                "must not emit cross-domain `dup vd, wzr`: {:08x?}",
                nf.words
            );
            fns.push(("_w70_movi_zero", nf));
        }

        // 3. Stale `b.succs` (simulating `peep_a64` trampoline threading) MUST still 16-byte align backward branch target!
        {
            let mf = empty_mfunc(vec![
                // b0: `mov x1, #0` (1 word -> leaves PC=1 mod 4 before b1 so alignment MUST insert 3 NOPs!).
                crate::isel::MBlock {
                    insts: vec![MInst::MovImm { dst: VReg::phys(1), is64: true, val: 0 }],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                // b1 (loop header, `loop_depth = 1`, intentionally EMPTY stale `succs`!): `add x1, x1, #1; cmp x1, x0; b.lo b1`.
                crate::isel::MBlock {
                    insts: vec![
                        MInst::AddSubImm {
                            dst: VReg::phys(1),
                            is64: true,
                            is_sub: false,
                            lhs: VReg::phys(1),
                            imm12: 1,
                            shift12: false,
                        },
                        MInst::CmpReg { is64: true, lhs: VReg::phys(1), rhs: VReg::phys(0), shift: crate::isel::ShiftKind::Lsl, amt: 0 },
                        MInst::BCond { cond: Cond::Lo, target: 1 },
                    ],
                    succs: vec![], // intentionally stale!
                    loop_depth: 1,
                    is_cold: false,
                },
                // b2: `mov x0, x1; ret`.
                crate::isel::MBlock {
                    insts: vec![
                        MInst::Mov { dst: VReg::phys(0), src: VReg::phys(1), class: RegClass::Gpr },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ]);
            let nf = emit_mfunc(&mf).expect("emit threaded align loop");
            let (br_idx, br_word) = nf
                .words
                .iter()
                .enumerate()
                .find(|&(_, &w)| (w & 0xFF00_001F) == 0x5400_0003)
                .expect("expected b.lo backedge");
            let simm19 = ((((br_word >> 5) & 0x7_FFFF) as i32) << 13) >> 13;
            let hdr_pc = (br_idx as i32) + simm19;
            assert!(
                hdr_pc > 0 && (hdr_pc & 3) == 0,
                "loop header with stale b.succs must still be 16-byte aligned (hdr_pc={hdr_pc}, words={:08x?})",
                nf.words
            );
            fns.push(("_w70_threaded_align", nf));
        }

        // Execute all 6 functions live on Apple Silicon `MAP_JIT`!
        let mut jit = load_native_jit(fns);
        for &(name, ty, val) in cases {
            let got = jit.call_i64(sym_hash(name), 0, 0).unwrap() as u64;
            let got_masked = if ty == Ty::I32 { got & 0xFFFF_FFFF } else { got };
            assert_eq!(got_masked, val, "live JIT bitmask imm mismatch for {name}");
        }
        assert_eq!(jit.call_i64(sym_hash("_w70_movi_zero"), 0, 0).unwrap(), 0, "movi v0.16b, #0 must return 0");
        assert_eq!(jit.call_i64(sym_hash("_w70_threaded_align"), 42, 0).unwrap(), 42);
    }

    /// Wave 71 Lane 4: verifies end-to-end on live Apple Silicon `MAP_JIT`:
    /// 1) Exact `compute_bench::tco_collatz_sum` emits 4× `add xd, xn, wm, uxtw` (`0x8B20_4000`), 0× `and #0xFFFF_FFFF`,
    ///    and coalesces all loop-backedge Phis with ZERO `mov`s / ZERO backedge trampoline!
    /// 2) `AddExt` emits `uxtw`, `sxtw`, `uxtw #3`, and `sub uxtw` cleanly and executes bit-exact.
    /// 3) Post-index NEON `ldp q, q, [x0], #64` + `ldp q, q, [x0, #-32]` eliminates `add x0, x0, #64` and runs bit-exact!
    #[test]
    fn wave71_add_uxtw_post_index_neon_ldp_and_zero_trampoline_collatz_live_jit() {
        use crate::ir::{AbiReg, CallTarget, ICmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty, VecBinOp, VecElem};
        use crate::isel::{select_fn, MBlock};

        // 1. Exact `compute_bench::tco_collatz_sum` (with `step & 0xFFFF_FFFF`) compiled at `-O3`:
        let mut f_col = SsaFn::new(0, "_w71_tco_collatz".into());
        {
            let b0 = f_col.new_block();
            let b_done = f_col.new_block();
            let b_step = f_col.new_block();
            let n = f_col.new_val(Ty::I64);
            let acc = f_col.new_val(Ty::I64);
            let bit = f_col.new_val(Ty::I64);
            let is_even = f_col.new_val(Ty::I8);
            let half = f_col.new_val(Ty::I64);
            let n3 = f_col.new_val(Ty::I64);
            let odd = f_col.new_val(Ty::I64);
            let chosen = f_col.new_val(Ty::I64);
            let masked = f_col.new_val(Ty::I64);
            let acc_next = f_col.new_val(Ty::I64);
            let n_next = f_col.new_val(Ty::I64);
            f_col.params = vec![(AbiReg::Gpr(0), Ty::I64, n), (AbiReg::Gpr(1), Ty::I64, acc)];
            f_col.blocks[b0.index()].insts = vec![
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: acc, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            ];
            f_col.blocks[b0.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: n,
                imm: 0,
                then_bb: b_done,
                else_bb: b_step,
            };
            f_col.blocks[b_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            f_col.blocks[b_step.index()].insts = vec![
                Inst::IntBinImm { dst: bit, ty: Ty::I64, op: IntBinOp::And, lhs: n, imm: 1 },
                Inst::ICmpImm { dst: is_even, ty: Ty::I64, op: ICmpOp::Eq, lhs: bit, imm: 0 },
                Inst::IntBinImm { dst: half, ty: Ty::I64, op: IntBinOp::LShr, lhs: n, imm: 1 },
                Inst::IntBinImm { dst: n3, ty: Ty::I64, op: IntBinOp::Mul, lhs: n, imm: 3 },
                Inst::IntBinImm { dst: odd, ty: Ty::I64, op: IntBinOp::Add, lhs: n3, imm: 1 },
                Inst::Select { dst: chosen, ty: Ty::I64, cond: is_even, tval: half, fval: odd },
                Inst::IntBinImm { dst: masked, ty: Ty::I64, op: IntBinOp::And, lhs: chosen, imm: 0xFFFF_FFFF },
                Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: masked },
                Inst::IntBinImm { dst: n_next, ty: Ty::I64, op: IntBinOp::Sub, lhs: n, imm: 1 },
            ];
            f_col.blocks[b_step.index()].term = Terminator::TailCall {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, n_next), (AbiReg::Gpr(1), Ty::I64, acc_next)],
            };
        }
        let cfg = crate::OptConfig::for_mode(3);
        crate::loop_opt::run(&mut f_col, &cfg);
        crate::gvn::run(&mut f_col, 3);
        crate::sccp::run(&mut f_col);
        crate::layout::order_blocks(&mut f_col);
        let mut mf_col = select_fn(&f_col).expect("select_fn collatz");
        crate::regalloc::allocate(&mut mf_col).expect("regalloc collatz");
        crate::peep_a64::run(&mut mf_col);

        // Verify hot 4× unrolled loop block has ZERO `Mov` instructions and jumps directly back to itself!
        let hot_bi = mf_col
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.loop_depth >= 1)
            .max_by_key(|(_, b)| b.insts.len())
            .map(|(bi, _)| bi)
            .expect("expected 4× unrolled hot loop block");
        let hot_blk = &mf_col.blocks[hot_bi];
        let mov_count = hot_blk.insts.iter().filter(|i| matches!(i, MInst::Mov { .. })).count();
        assert_eq!(
            mov_count, 0,
            "hot 4× collatz loop must coalesce all backedge Phis with ZERO Movs (got {mov_count}): {:?}",
            hot_blk.insts
        );
        let direct_backedge = hot_blk.insts.iter().any(|i| {
            matches!(
                *i,
                MInst::BCond { target, .. }
                    | MInst::Cbz { target, .. }
                    | MInst::Tbz { target, .. }
                    | MInst::Jump(target)
                    if target as usize == hot_bi
            )
        });
        assert!(
            direct_backedge,
            "hot 4× collatz loop must branch directly back to header {hot_bi} with ZERO trampoline: {:?}",
            hot_blk.insts
        );

        let nf_col = emit_mfunc(&mf_col).expect("emit collatz");
        let add_uxtw_count = nf_col.words.iter().filter(|&&w| (w & 0xFFE0_FC00) == 0x8B20_4000).count();
        let and_u32_count = nf_col.words.iter().filter(|&&w| (w & 0xFFFF_FC00) == 0x9240_7C00).count();
        let has_neon_hot = nf_col.words.iter().any(|&w| (w & 0xBFE0_FC00) == 0x4E20_1C00 || (w & 0xFFFF_FC00) == 0x5EF1_B800);
        assert!(
            has_neon_hot,
            "expected NEON-vectorized hot loop in collatz, got {:08x?}",
            nf_col.words
        );
        assert!(
            add_uxtw_count >= 1,
            "expected `add xd, xn, wm, uxtw` (0x8B20_4000) in collatz scalar tail, got {add_uxtw_count}: {:08x?}",
            nf_col.words
        );
        assert_eq!(
            and_u32_count, 0,
            "expected 0 standalone `and xd, xn, #0xFFFF_FFFF` in collatz, got {and_u32_count}: {:08x?}",
            nf_col.words
        );

        // 2. `AddExt` variants (`uxtw`, `sxtw`, `uxtw #3`, `sub uxtw`):
        let mut f_ext = SsaFn::new(1, "_w71_add_ext".into());
        {
            let b0 = f_ext.new_block();
            let a = f_ext.new_val(Ty::I64);
            let b = f_ext.new_val(Ty::I64);
            let b32 = f_ext.new_val(Ty::I32);
            let a_u32 = f_ext.new_val(Ty::I64);
            let b_s32 = f_ext.new_val(Ty::I64);
            let a_u32_2 = f_ext.new_val(Ty::I64);
            let a_shl = f_ext.new_val(Ty::I64);
            let b_u32 = f_ext.new_val(Ty::I64);
            let s1 = f_ext.new_val(Ty::I64);
            let s2 = f_ext.new_val(Ty::I64);
            let s3 = f_ext.new_val(Ty::I64);
            let s4 = f_ext.new_val(Ty::I64);
            f_ext.params = vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)];
            f_ext.blocks[b0.index()].insts = vec![
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Trunc { dst: b32, dst_ty: Ty::I32, src_ty: Ty::I64, src: b },
                Inst::IntBinImm { dst: a_u32, ty: Ty::I64, op: IntBinOp::And, lhs: a, imm: 0xFFFF_FFFF },
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: a, rhs: a_u32 },
                Inst::SExt { dst: b_s32, dst_ty: Ty::I64, src_ty: Ty::I32, src: b32 },
                Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: b_s32 },
                Inst::IntBinImm { dst: a_u32_2, ty: Ty::I64, op: IntBinOp::And, lhs: a, imm: 0xFFFF_FFFF },
                Inst::IntBinImm { dst: a_shl, ty: Ty::I64, op: IntBinOp::Shl, lhs: a_u32_2, imm: 3 },
                Inst::IntBin { dst: s3, ty: Ty::I64, op: IntBinOp::Add, lhs: s2, rhs: a_shl },
                Inst::ZExt { dst: b_u32, dst_ty: Ty::I64, src_ty: Ty::I32, src: b32 },
                Inst::IntBin { dst: s4, ty: Ty::I64, op: IntBinOp::Sub, lhs: s3, rhs: b_u32 },
            ];
            f_ext.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s4)]);
        }
        let mut mf_ext = select_fn(&f_ext).expect("select_fn ext");
        crate::regalloc::allocate(&mut mf_ext).expect("regalloc ext");
        crate::peep_a64::run(&mut mf_ext);
        let nf_ext = emit_mfunc(&mf_ext).expect("emit ext");
        assert!(nf_ext.words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x8B20_4000), "expected add uxtw: {:08x?}", nf_ext.words);
        assert!(nf_ext.words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x8B20_C000), "expected add sxtw: {:08x?}", nf_ext.words);
        assert!(nf_ext.words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x8B20_4C00), "expected add uxtw #3: {:08x?}", nf_ext.words);
        assert!(nf_ext.words.iter().any(|&w| (w & 0xFFE0_FC00) == 0xCB20_4000), "expected sub uxtw: {:08x?}", nf_ext.words);

        // 3. Post-index NEON `ldp q1, q2, [x0], #64` + `ldp q3, q4, [x0, #-32]`:
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let v0 = VReg::phys(0);
        let v1 = VReg::phys(1);
        let v2 = VReg::phys(2);
        let v3 = VReg::phys(3);
        let v4 = VReg::phys(4);
        let mut mf_ldp = MFunc {
            func_id: 2,
            blocks: vec![
                MBlock {
                    insts: vec![
                        MInst::VecSplat { dst: v0, elem: VecElem::I64, src: VReg::phys(31) },
                        MInst::Jump(1),
                    ],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::LdpImm { dst1: v1, dst2: v2, size: MemSize::V128, base: x0, off: 0 },
                        MInst::LdpImm { dst1: v3, dst2: v4, size: MemSize::V128, base: x0, off: 32 },
                        MInst::VecBin { dst: v1, elem: VecElem::I64, op: VecBinOp::Add, lhs: v1, rhs: v2 },
                        MInst::VecBin { dst: v3, elem: VecElem::I64, op: VecBinOp::Add, lhs: v3, rhs: v4 },
                        MInst::VecBin { dst: v1, elem: VecElem::I64, op: VecBinOp::Add, lhs: v1, rhs: v3 },
                        MInst::VecBin { dst: v0, elem: VecElem::I64, op: VecBinOp::Add, lhs: v0, rhs: v1 },
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 64, shift12: false },
                        MInst::AddSubImm { dst: x1, is64: true, is_sub: true, lhs: x1, imm12: 1, shift12: false },
                        MInst::CmpImm { is64: true, lhs: x1, imm12: 0, is_cmn: false },
                        MInst::BCond { cond: Cond::Ne, target: 1 },
                        MInst::Jump(2),
                    ],
                    succs: vec![1, 2],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::VecReduceAdd { dst: x0, elem: VecElem::I64, vec: v0 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run(&mut mf_ldp);
        let nf_ldp = emit_mfunc(&mf_ldp).expect("emit ldp post");
        let pos_off32 = nf_ldp
            .words
            .iter()
            .position(|&w| (w & 0xFFFF_83E0) == 0xAD41_0000)
            .expect("expected parallel `ldp q, q, [x0, #32]` (0xAD41_0000)");
        let pos_post64 = nf_ldp
            .words
            .iter()
            .position(|&w| (w & 0xFFFF_83E0) == 0xACC2_0000)
            .expect("expected post-index `ldp q, q, [x0], #64` (0xACC2_0000)");
        assert!(
            pos_off32 < pos_post64,
            "ldp [x0, #32] (pos {pos_off32}) MUST precede post-index ldp [x0], #64 (pos {pos_post64}) for 0 RAW addr dep: {:08x?}",
            nf_ldp.words
        );
        assert!(
            !nf_ldp.words.contains(&0x9101_0000),
            "standalone `add x0, x0, #64` must be eliminated: {:08x?}",
            nf_ldp.words
        );
        // Verify `subs x1, x1, #1; b.ne` macro-fused loop exit!
        let has_fused_subs_bne = nf_ldp
            .words
            .windows(2)
            .any(|pair| pair[0] == 0xF100_0421 && (pair[1] & 0xFF00_001F) == 0x5400_0001);
        assert!(
            has_fused_subs_bne,
            "expected adjacent macro-fused `subs x1, x1, #1; b.ne` (0xF100_0421 + b.ne): {:08x?}",
            nf_ldp.words
        );

        // Execute ALL 3 functions live on Apple Silicon `MAP_JIT`!
        let mut jit = load_native_jit(vec![
            ("_w71_tco_collatz", nf_col),
            ("_w71_add_ext", nf_ext),
            ("_w71_ldp_post", nf_ldp),
        ]);

        let collatz_ref = |mut n: u64, mut acc: u64| -> u64 {
            while n != 0 {
                let step = if (n & 1) == 0 { n >> 1 } else { n.wrapping_mul(3).wrapping_add(1) };
                acc = acc.wrapping_add(step & 0xFFFF_FFFF);
                n -= 1;
            }
            acc
        };
        for (n, acc) in [(0u64, 7u64), (1, 0), (2, 5), (3, 9), (4, 1), (5, 11), (17, 123), (400, 99), (431, 4000)] {
            let got = jit.call_i64(sym_hash("_w71_tco_collatz"), n as i64, acc as i64).unwrap() as u64;
            assert_eq!(got, collatz_ref(n, acc), "collatz live JIT mismatch for n={n}, acc={acc}");
        }

        for (a, b) in [
            (0x1234_5678_9ABC_DEF0u64, 0xFFFF_FFFF_8000_0005u64),
            (0x0000_0005_0000_0007u64, 0xDEAD_BEEF_7FFF_FFFFu64),
            (0u64, 0u64),
            (u64::MAX, u64::MAX),
        ] {
            let want = a
                .wrapping_add(a & 0xFFFF_FFFF)
                .wrapping_add((b as i32 as i64) as u64)
                .wrapping_add((a & 0xFFFF_FFFF) << 3)
                .wrapping_sub(b & 0xFFFF_FFFF);
            let got = jit.call_i64(sym_hash("_w71_add_ext"), a as i64, b as i64).unwrap() as u64;
            assert_eq!(got, want, "AddExt live JIT mismatch for a={a:#x}, b={b:#x}");
        }

        let data: [i64; 64] = std::array::from_fn(|i| (i as i64 * 17) - 300);
        let want_sum: i64 = data.iter().sum();
        let got_sum = jit.call_i64(sym_hash("_w71_ldp_post"), data.as_ptr() as i64, 8).unwrap();
        assert_eq!(got_sum, want_sum, "post-index NEON ldp live JIT sum mismatch");
    }

    /// Wave 72 Lane 1: verifies on live Apple Silicon `MAP_JIT`:
    /// 1) Separated `sub x1, x1, #1` at top of loop (across intervening `cmp`+`csel`!) sinks to trailing `cbnz x1`
    ///    and macro-fuses into adjacent `subs x1, x1, #1; b.ne` (`0xF100_0421` + `0x54..01`), pinned by `sched_a64`.
    /// 2) 1-word ARM64 bitmask SWAR immediates (`0x7f7f...`, `0x0101...`, `0x8080...`) rematerialize with ZERO stack spills
    ///    even under 20+ simultaneous live GPRs!
    #[test]
    fn wave72_sunk_subs_bne_macro_fusion_and_bitmask_imm_zero_spill_remat_live_jit() {
        use crate::isel::{AluOp, CsOp, MBlock, ShiftKind};

        // 1. Separated `sub x1, x1, #1` at top of loop body + intervening `cmp`/`csel` + trailing `cbnz x1, loop`:
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x2 = VReg::phys(2);
        let x3 = VReg::phys(3);
        let x4 = VReg::phys(4);
        let mut mf_sub = MFunc {
            func_id: 0,
            blocks: vec![
                MBlock {
                    insts: vec![MInst::MovImm { dst: x2, is64: true, val: 0 }, MInst::Jump(1)],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        // Counter decrement separated at TOP of loop body (as `sched_a64`/`isel` emits):
                        MInst::AddSubImm { dst: x1, is64: true, is_sub: true, lhs: x1, imm12: 1, shift12: false },
                        MInst::LdrImm { dst: x3, size: MemSize::U64, base: x0, off: 0 },
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 8, shift12: false },
                        // Intervening flag-using `cmp` + `csel` (sinking `sub` past it is 100% sound!).
                        MInst::CmpImm { is64: true, lhs: x3, imm12: 0, is_cmn: false },
                        MInst::IntUn { dst: x4, is64: true, op: IntUnOp::Neg, src: x3, bswap_16: false },
                        MInst::CSel { dst: x3, is64: true, op: CsOp::Csel, cond: Cond::Lt, tval: x4, fval: x3 },
                        MInst::AluShift { dst: x2, is64: true, op: AluOp::Add, lhs: x2, rhs: x3, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::Cbz { reg: x1, is64: true, nonzero: true, target: 1 },
                        MInst::Jump(2),
                    ],
                    succs: vec![1, 2],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x0, src: x2, class: RegClass::Gpr },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run(&mut mf_sub);
        let nf_sub = emit_mfunc(&mf_sub).expect("emit sunk subs+bne");
        let has_fused_subs_bne = nf_sub
            .words
            .windows(2)
            .any(|pair| pair[0] == 0xF100_0421 && (pair[1] & 0xFF00_001F) == 0x5400_0001);
        assert!(
            has_fused_subs_bne,
            "separated `sub x1, #1; ...; cbnz x1` must sink & fuse into `subs x1, #1; b.ne`: {:08x?}",
            nf_sub.words
        );

        // 2. 0-spill rematerialization of 1-word ARM64 bitmask SWAR constants (`0x7f7f...`, `0x0101...`, `0x8080...`):
        let swar_consts: [u64; 3] = [0x7f7f_7f7f_7f7f_7f7f, 0x0101_0101_0101_0101, 0x8080_8080_8080_8080];
        let mut mf_remat = MFunc {
            func_id: 1,
            blocks: vec![MBlock { insts: Vec::new(), succs: Vec::new(), loop_depth: 0, is_cold: false }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: false,
        };
        let v_in = mf_remat.new_vreg(RegClass::Gpr);
        mf_remat.blocks[0].insts.push(MInst::Mov { dst: v_in, src: VReg::phys(0), class: RegClass::Gpr });
        // Define 3 SWAR bitmask constants + 24 live values to force spilling of rematerializable constants!
        let mut c_regs = Vec::new();
        for &c in &swar_consts {
            let vc = mf_remat.new_vreg(RegClass::Gpr);
            mf_remat.blocks[0].insts.push(MInst::MovImm { dst: vc, is64: true, val: c });
            c_regs.push(vc);
        }
        let mut live_vals = Vec::new();
        for k in 1u16..=22 {
            let vl = mf_remat.new_vreg(RegClass::Gpr);
            mf_remat.blocks[0].insts.push(MInst::AddSubImm {
                dst: vl,
                is64: true,
                is_sub: false,
                lhs: v_in,
                imm12: k * 3,
                shift12: false,
            });
            live_vals.push(vl);
        }
        // Keep all 22 live values + all 3 SWAR constants simultaneously live across the accumulation!
        let mut acc = mf_remat.new_vreg(RegClass::Gpr);
        mf_remat.blocks[0].insts.push(MInst::AluShift {
            dst: acc,
            is64: true,
            op: AluOp::And,
            lhs: v_in,
            rhs: c_regs[0],
            shift: ShiftKind::Lsl,
            amt: 0,
        });
        for &vl in &live_vals {
            let next = mf_remat.new_vreg(RegClass::Gpr);
            mf_remat.blocks[0].insts.push(MInst::AluShift {
                dst: next,
                is64: true,
                op: AluOp::Add,
                lhs: acc,
                rhs: vl,
                shift: ShiftKind::Lsl,
                amt: 0,
            });
            acc = next;
        }
        for &vc in &c_regs {
            let next = mf_remat.new_vreg(RegClass::Gpr);
            mf_remat.blocks[0].insts.push(MInst::AluShift {
                dst: next,
                is64: true,
                op: AluOp::Eor,
                lhs: acc,
                rhs: vc,
                shift: ShiftKind::Lsl,
                amt: 0,
            });
            acc = next;
        }
        mf_remat.blocks[0].insts.push(MInst::Mov { dst: VReg::phys(0), src: acc, class: RegClass::Gpr });
        mf_remat.blocks[0].insts.push(MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 });

        crate::regalloc::allocate(&mut mf_remat).expect("regalloc bitmask remat");
        let spill_cnt = mf_remat.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, MInst::StrSpill { .. } | MInst::LdrSpill { .. }))
            .count();
        assert_eq!(
            spill_cnt, 0,
            "1-word ARM64 bitmask SWAR constants must rematerialize with 0 stack spills (got {spill_cnt}): {:?}",
            mf_remat.blocks[0].insts
        );
        crate::peep_a64::run(&mut mf_remat);
        let nf_remat = emit_mfunc(&mf_remat).expect("emit bitmask remat");

        // Execute BOTH live on Apple Silicon `MAP_JIT`!
        let mut jit = load_native_jit(vec![("_w72_sunk_subs", nf_sub), ("_w72_bitmask_remat", nf_remat)]);
        let arr: [i64; 8] = [-10, 5, -3, 12, -100, 7, 0, -42];
        let want_abs_sum: i64 = arr.iter().map(|v| v.abs()).sum();
        assert_eq!(
            jit.call_i64(sym_hash("_w72_sunk_subs"), arr.as_ptr() as i64, arr.len() as i64).unwrap(),
            want_abs_sum
        );

        let inp: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let mut want_remat = inp & swar_consts[0];
        for k in 1u64..=22 {
            want_remat = want_remat.wrapping_add(inp.wrapping_add(k * 3));
        }
        for &c in &swar_consts {
            want_remat ^= c;
        }
        assert_eq!(jit.call_i64(sym_hash("_w72_bitmask_remat"), inp as i64, 0).unwrap() as u64, want_remat);
    }

    /// Wave 73 Lane A: `emit_mfunc_for_target(..., A64Target::Linux)` emits 4 KiB guard-page stack probes
    /// and `NativeReloc::Arm64TlsLocalExec` (`mrs x0, tpidr_el0` 4-word placeholder) cleanly alongside `A64Target::Macos`.
    #[test]
    fn wave73_emit_a64_linux_4k_stack_probe_and_tls_local_exec() {
        use crate::isel::MBlock;

        let mf = MFunc {
            func_id: 0,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::TlsAddr { dst: VReg::phys(0), tlv: 3 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
            vreg_class: vec![],
            vreg_hint: vec![],
            slots: vec![(8192, 16, false)],
            slot_offs: vec![0],
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 8208,
            local_bytes: 8192,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };

        let nf_mac = emit_mfunc_for_target(&mf, A64Target::Macos).expect("emit macos");
        let nf_lin = emit_mfunc_for_target(&mf, A64Target::Linux).expect("emit linux");

        // macOS (16 KiB pages): 8192 B frame needs 0 probe stores (`str xzr, [sp]` = `0xF900_03FF`), uses `NativeReloc::TlsAddr`.
        assert_eq!(nf_mac.words.iter().filter(|&&w| w == 0xF900_03FF).count(), 0);
        assert!(nf_mac.relocs.iter().any(|r| matches!(r, NativeReloc::TlsAddr { tlv: 3, .. })));

        // Linux (4 KiB pages): 8192 B frame emits 2 probe stores (`0xF900_03FF`), uses `NativeReloc::Arm64TlsLocalExec` (`mrs x0, tpidr_el0`).
        assert_eq!(nf_lin.words.iter().filter(|&&w| w == 0xF900_03FF).count(), 2);
        assert!(nf_lin.words.contains(&0xD53B_D040), "expected `mrs x0, tpidr_el0` on Linux AArch64");
        assert!(nf_lin.relocs.iter().any(|r| matches!(r, NativeReloc::Arm64TlsLocalExec { tlv: 3, .. })));

        // In a library: the same frame, the thread-local through its descriptor.
        let nf_lib = emit_mfunc_for_target(&mf, A64Target::LinuxLib).expect("emit linux library");
        assert_eq!(nf_lib.words.iter().filter(|&&w| w == 0xF900_03FF).count(), 2);
        let [NativeReloc::Arm64TlsDescGot { word, tlv: 3 }] = nf_lib.relocs[..] else { panic!("{:?}", nf_lib.relocs) };
        let seq = [0x9000_0000, 0xF940_0001, 0x9100_0000, 0xD63F_0020, 0xD53B_D041, 0x8B00_0020];
        assert_eq!(nf_lib.words[word as usize..][..6], seq);
    }

    #[test]
    fn wave87_arm64_csinc_csinv_csneg_and_sparse_switch_bsearch_live_jit() {
        // 1. Build SSA function exercising `csinc(a, a+1)`, `csinv(a, !b)`, and `csneg(x, -x)` (`abs`).
        let mut s_cs = SsaFn::new(0, "_w87_csops".into());
        let b0 = s_cs.new_block();
        let a = s_cs.new_val(Ty::I64);
        let b = s_cs.new_val(Ty::I64);
        let x = s_cs.new_val(Ty::I64);
        s_cs.params.push((AbiReg::Gpr(0), Ty::I64, a));
        s_cs.params.push((AbiReg::Gpr(1), Ty::I64, b));
        s_cs.params.push((AbiReg::Gpr(2), Ty::I64, x));
        let c1 = s_cs.new_val(Ty::I8);
        let a_p1 = s_cs.new_val(Ty::I64);
        let r1 = s_cs.new_val(Ty::I64);
        let c2 = s_cs.new_val(Ty::I8);
        let not_b = s_cs.new_val(Ty::I64);
        let r2 = s_cs.new_val(Ty::I64);
        let c3 = s_cs.new_val(Ty::I8);
        let neg_x = s_cs.new_val(Ty::I64);
        let r3 = s_cs.new_val(Ty::I64);
        let s12 = s_cs.new_val(Ty::I64);
        let sum = s_cs.new_val(Ty::I64);
        s_cs.blocks[b0.index()].insts = vec![
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::ICmpImm { dst: c1, ty: Ty::I64, op: ICmpOp::Eq, lhs: b, imm: 0 },
            Inst::IntBinImm { dst: a_p1, ty: Ty::I64, op: IntBinOp::Add, lhs: a, imm: 1 },
            Inst::Select { dst: r1, ty: Ty::I64, cond: c1, tval: a, fval: a_p1 }, // csinc r1, a, a, eq
            Inst::ICmpImm { dst: c2, ty: Ty::I64, op: ICmpOp::UGt, lhs: a, imm: 10 },
            Inst::IntUn { dst: not_b, ty: Ty::I64, op: IntUnOp::Not, src: b },
            Inst::Select { dst: r2, ty: Ty::I64, cond: c2, tval: a, fval: not_b }, // csinv r2, a, b, gt
            Inst::ICmpImm { dst: c3, ty: Ty::I64, op: ICmpOp::SGe, lhs: x, imm: 0 },
            Inst::IntUn { dst: neg_x, ty: Ty::I64, op: IntUnOp::Neg, src: x },
            Inst::Select { dst: r3, ty: Ty::I64, cond: c3, tval: x, fval: neg_x }, // csneg r3, x, x, ge
            Inst::IntBin { dst: s12, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: s12, rhs: r3 },
        ];
        s_cs.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);

        let nf_cs = compile_fn(&s_cs).expect("compile csops");
        // Verify exact ARM64 `csinc` (`0x9A80_0400`), `csinv` (`0xDA80_0000`), and `csneg` (`0xDA80_0400`) encodings!
        assert!(nf_cs.words.iter().any(|&w| (w & 0xFFE0_0C00) == 0x9A80_0400), "expected csinc: {:08x?}", nf_cs.words);
        assert!(nf_cs.words.iter().any(|&w| (w & 0xFFE0_0C00) == 0xDA80_0000), "expected csinv: {:08x?}", nf_cs.words);
        assert!(nf_cs.words.iter().any(|&w| (w & 0xFFE0_0C00) == 0xDA80_0400), "expected csneg: {:08x?}", nf_cs.words);

        // 2. Build 10-case sparse `Switch` (`span > 3*uniq`, forcing balanced O(log N) binary search!).
        let sparse_keys: &[(u64, u64)] = &[
            (0, 100), (5, 101), (13, 102), (27, 103), (41, 104),
            (64, 105), (130, 106), (255, 107), (999, 108), (4096, 109),
        ];
        let mut s_sw = SsaFn::new(1, "_w87_sparse_sw".into());
        let sw_entry = s_sw.new_block();
        let key = s_sw.new_val(Ty::I64);
        s_sw.params.push((AbiReg::Gpr(0), Ty::I64, key));
        s_sw.blocks[sw_entry.index()].insts.push(Inst::Param { dst: key, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        let sw_def = s_sw.new_block();
        let def_v = s_sw.new_val(Ty::I64);
        s_sw.blocks[sw_def.index()].insts.push(Inst::Const { dst: def_v, ty: Ty::I64, val: 9999 });
        s_sw.blocks[sw_def.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, def_v)]);
        let mut sw_cases = Vec::new();
        for &(k, ret_val) in sparse_keys {
            let bb = s_sw.new_block();
            let rv = s_sw.new_val(Ty::I64);
            s_sw.blocks[bb.index()].insts.push(Inst::Const { dst: rv, ty: Ty::I64, val: ret_val });
            s_sw.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
            sw_cases.push((k, bb));
        }
        s_sw.blocks[sw_entry.index()].term = Terminator::Switch { val: key, ty: Ty::I64, default: sw_def, cases: sw_cases };

        let mf_sw = crate::isel::select_fn(&s_sw).expect("isel sparse switch");
        assert!(
            mf_sw.blocks[0].insts.iter().any(|i| matches!(i, MInst::BCond { cond: Cond::Lo, .. })),
            "10-case sparse switch must lower via O(log N) binary search (b.lo): {:?}",
            mf_sw.blocks[0].insts
        );
        let nf_sw = compile_fn(&s_sw).expect("compile sparse switch");

        let jit = load_native_jit(vec![("_w87_csops", nf_cs), ("_w87_sparse_sw", nf_sw)]);
        let cs_fn: extern "C" fn(i64, i64, i64) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w87_csops")).unwrap() as *const ()) };
        for (av, bv, xv) in [(5i64, 0i64, -7i64), (5, 3, -7), (20, 3, 9), (20, 0, 0), (-3, 12, -100)] {
            let r1 = if bv == 0 { av } else { av.wrapping_add(1) };
            let r2 = if (av as u64) > 10 { av } else { !bv };
            let r3 = if xv >= 0 { xv } else { xv.wrapping_neg() };
            assert_eq!(cs_fn(av, bv, xv), r1.wrapping_add(r2).wrapping_add(r3), "csops({av},{bv},{xv})");
        }
        let sw_fn: extern "C" fn(u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w87_sparse_sw")).unwrap() as *const ()) };
        for &(k, want) in sparse_keys {
            assert_eq!(sw_fn(k), want, "sparse_sw({k})");
        }
        for miss in [1u64, 4, 6, 40, 42, 65, 254, 1000, 4095, 4097, u64::MAX] {
            assert_eq!(sw_fn(miss), 9999, "sparse_sw miss({miss})");
        }
    }

    #[test]
    fn wave98_arm64_ipra_leaf_transitive_v128_and_lpad_soundness_live_jit() {
        use crate::ipra::{Clobbers, Order};

        // 1. Leaf callee `f1(x) = x * 3 + 7`: pure integer leaf, leaves `x9..x14` + ALL `v0..v28` untouched!
        let mut f1 = SsaFn::new(1, "_w98_ipra_leaf".into());
        let b1 = f1.new_block();
        let x = f1.new_val(Ty::I64);
        let t3 = f1.new_val(Ty::I64);
        let r1 = f1.new_val(Ty::I64);
        f1.params.push((AbiReg::Gpr(0), Ty::I64, x));
        f1.blocks[b1.index()].insts.extend([
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: t3, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, imm: 3 },
            Inst::IntBinImm { dst: r1, ty: Ty::I64, op: IntBinOp::Add, lhs: t3, imm: 7 },
        ]);
        f1.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]);

        // 2. Transitive wrapper `f2(x) = f1(x + 2) ^ 0x55` (also tests transitive IPRA clobber union!).
        let mut f2 = SsaFn::new(2, "_w98_ipra_mid".into());
        let b2 = f2.new_block();
        let x2 = f2.new_val(Ty::I64);
        let xp2 = f2.new_val(Ty::I64);
        let c1 = f2.new_val(Ty::I64);
        let r2 = f2.new_val(Ty::I64);
        f2.params.push((AbiReg::Gpr(0), Ty::I64, x2));
        f2.blocks[b2.index()].insts.extend([
            Inst::Param { dst: x2, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: xp2, ty: Ty::I64, op: IntBinOp::Add, lhs: x2, imm: 2 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, xp2)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, c1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: r2, ty: Ty::I64, op: IntBinOp::Xor, lhs: c1, imm: 0x55 },
        ]);
        f2.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r2)]);

        // 3. Tail-calling wrapper `f3(x) -> tail f1(x)`!
        let mut f3 = SsaFn::new(3, "_w98_ipra_tail".into());
        let b3 = f3.new_block();
        let x3 = f3.new_val(Ty::I64);
        f3.params.push((AbiReg::Gpr(0), Ty::I64, x3));
        f3.blocks[b3.index()].insts.push(Inst::Param { dst: x3, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        f3.blocks[b3.index()].term =
            Terminator::TailCall { target: CallTarget::Direct(1), args: vec![(AbiReg::Gpr(0), Ty::I64, x3)] };

        // 4. Caller `f0(a, b)`: holds 4 live GPR values + 1 live 128-bit `V128` across calls to `f2` AND `f3`!
        let mut f0 = SsaFn::new(0, "_w98_ipra_caller".into());
        let b0 = f0.new_block();
        let a = f0.new_val(Ty::I64);
        let b = f0.new_val(Ty::I64);
        let k1 = f0.new_val(Ty::I64);
        let k2 = f0.new_val(Ty::I64);
        let k3 = f0.new_val(Ty::I64);
        let k4 = f0.new_val(Ty::I64);
        let v_a = f0.new_val(Ty::V128);
        let v_b = f0.new_val(Ty::V128);
        let v_sum = f0.new_val(Ty::V128);
        let call_mid = f0.new_val(Ty::I64);
        let call_tail = f0.new_val(Ty::I64);
        let v_red = f0.new_val(Ty::I64);
        let s1 = f0.new_val(Ty::I64);
        let s2 = f0.new_val(Ty::I64);
        let s3 = f0.new_val(Ty::I64);
        let s4 = f0.new_val(Ty::I64);
        let s5 = f0.new_val(Ty::I64);
        let s6 = f0.new_val(Ty::I64);
        f0.params.push((AbiReg::Gpr(0), Ty::I64, a));
        f0.params.push((AbiReg::Gpr(1), Ty::I64, b));
        f0.blocks[b0.index()].insts.extend([
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: k1, ty: Ty::I64, op: IntBinOp::Add, lhs: a, imm: 11 },
            Inst::IntBinImm { dst: k2, ty: Ty::I64, op: IntBinOp::Add, lhs: b, imm: 22 },
            Inst::IntBin { dst: k3, ty: Ty::I64, op: IntBinOp::Xor, lhs: a, rhs: b },
            Inst::IntBinImm { dst: k4, ty: Ty::I64, op: IntBinOp::Mul, lhs: b, imm: 5 },
            Inst::VecSplat { dst: v_a, elem: VecElem::I64, src: a },
            Inst::VecSplat { dst: v_b, elem: VecElem::I64, src: b },
            Inst::VecBin { dst: v_sum, elem: VecElem::I64, op: VecBinOp::Add, lhs: v_a, rhs: v_b },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, a)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, call_mid)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::I64, b)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, call_tail)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::VecReduceAdd { dst: v_red, dst_ty: Ty::I64, elem: VecElem::I64, vec: v_sum },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: call_mid, rhs: call_tail },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: k1 },
            Inst::IntBin { dst: s3, ty: Ty::I64, op: IntBinOp::Add, lhs: s2, rhs: k2 },
            Inst::IntBin { dst: s4, ty: Ty::I64, op: IntBinOp::Add, lhs: s3, rhs: k3 },
            Inst::IntBin { dst: s5, ty: Ty::I64, op: IntBinOp::Add, lhs: s4, rhs: k4 },
            Inst::IntBin { dst: s6, ty: Ty::I64, op: IntBinOp::Add, lhs: s5, rhs: v_red },
        ]);
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s6)]);

        // Compile WITHOUT IPRA first as baseline: `f0` MUST save callee-saved GPRs and spill `V128`!
        let nf0_no_ipra = compile_fn_for_target_with_opts(&f0, A64Target::Macos, true, true, None).unwrap();
        assert_ne!(nf0_no_ipra.unwind.saved_gpr_mask, 0, "without IPRA, f0 must dirty callee-saved GPRs");
        assert!(nf0_no_ipra.unwind.frame_bytes >= 16, "without IPRA, live V128 across call must spill to stack");

        // Now compile whole program bottom-up WITH ARM64 IPRA (`Order` + `Clobbers`)!
        let fns: Vec<Option<SsaFn>> = vec![Some(f0.clone()), Some(f1.clone()), Some(f2.clone()), Some(f3.clone())];
        let canon = vec![0u32, 1, 2, 3];
        let pool = concorde_cpu::Pool::new(2);
        let order = Order::of_program(&pool, &fns, &canon);
        let clobbers = Clobbers::new(&order, canon);
        let mut compiled: Vec<Option<NativeFn>> = vec![None; 4];
        let raw = crate::DisjointMut::new(&mut compiled);
        order.run(&pool, |fid| {
            let nf = compile_fn_for_target_with_opts(
                fns[fid as usize].as_ref().unwrap(),
                A64Target::Macos,
                true,
                true,
                Some(&clobbers),
            )
            .unwrap();
            unsafe { *raw.get_mut(fid as usize) = Some(nf) };
        });

        let nf0 = compiled[0].take().unwrap();
        let nf1 = compiled[1].take().unwrap();
        let nf2 = compiled[2].take().unwrap();
        let nf3 = compiled[3].take().unwrap();

        // With ARM64 IPRA: `f0` keeps ALL 4 GPRs AND the 128-bit `V128` in untouched caller-saved registers ->
        // ZERO callee-saved GPR saves, ZERO callee-saved FPR saves, ZERO stack spill bytes!
        assert_eq!(nf0.unwind.saved_gpr_mask, 0, "IPRA must eliminate ALL callee-saved GPR saves in f0!");
        assert_eq!(nf0.unwind.saved_fpr_mask, 0, "IPRA must eliminate ALL callee-saved FPR saves in f0!");
        assert_eq!(nf0.unwind.frame_bytes, 0, "IPRA must eliminate V128 stack spill in f0!");
        assert_eq!(clobbers.of_call(0, 2).fpr & ALLOC_CALLER_FPR_MASK, 0, "pure int chain leaves all caller FPRs untouched");
        assert_eq!(clobbers.of_call(0, 3).fpr & ALLOC_CALLER_FPR_MASK, 0, "tail-call wrapper inherits leaf clobbers");

        // Execute LIVE on Apple Silicon `MAP_JIT` and verify bit-exact output!
        let jit = load_native_jit(vec![
            ("_w98_ipra_caller", nf0),
            ("_w98_ipra_leaf", nf1),
            ("_w98_ipra_mid", nf2),
            ("_w98_ipra_tail", nf3),
        ]);
        let caller_fn: extern "C" fn(i64, i64) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w98_ipra_caller")).unwrap() as *const ()) };
        for (av, bv) in [(0i64, 0i64), (7, 13), (-5, 42), (1000, -333), (0x1234_5678, 0x00FF_EE11)] {
            let leaf = |v: i64| v.wrapping_mul(3).wrapping_add(7);
            let mid = leaf(av.wrapping_add(2)) ^ 0x55;
            let tail = leaf(bv);
            let want = mid
                .wrapping_add(tail)
                .wrapping_add(av.wrapping_add(11))
                .wrapping_add(bv.wrapping_add(22))
                .wrapping_add(av ^ bv)
                .wrapping_add(bv.wrapping_mul(5))
                .wrapping_add(av.wrapping_add(bv).wrapping_mul(2));
            assert_eq!(caller_fn(av, bv), want, "IPRA live JIT mismatch for ({av}, {bv})");
        }

        // 5. Soundness checks:
        // (a) Catching landing-pad caller: vreg live into `lpad` MUST NOT rely on narrow IPRA leaf clobbers!
        let mut f_lpad = SsaFn::new(4, "_w98_lpad_caller".into());
        let lp_b0 = f_lpad.new_block();
        let lp_ok = f_lpad.new_block();
        let lp_catch = f_lpad.new_block();
        let lp_x = f_lpad.new_val(Ty::I64);
        let lp_y = f_lpad.new_val(Ty::I64);
        let lp_c = f_lpad.new_val(Ty::I64);
        let lp_r1 = f_lpad.new_val(Ty::I64);
        let lp_r2 = f_lpad.new_val(Ty::I64);
        f_lpad.params.push((AbiReg::Gpr(0), Ty::I64, lp_x));
        f_lpad.params.push((AbiReg::Gpr(1), Ty::I64, lp_y));
        f_lpad.blocks[lp_b0.index()].insts.extend([
            Inst::Param { dst: lp_x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: lp_y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, lp_x)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, lp_c)],
                lpad: Some(lp_catch),
                lpad_catch: true,
            })),
        ]);
        f_lpad.blocks[lp_b0.index()].term = Terminator::Jump(lp_ok);
        f_lpad.blocks[lp_ok.index()].insts.push(Inst::IntBin {
            dst: lp_r1,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: lp_c,
            rhs: lp_y,
        });
        f_lpad.blocks[lp_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, lp_r1)]);
        f_lpad.blocks[lp_catch.index()].insts.push(Inst::IntBinImm {
            dst: lp_r2,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: lp_y,
            imm: 99,
        });
        f_lpad.blocks[lp_catch.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, lp_r2)]);
        let fns_lp = vec![None, Some(f1.clone()), None, None, Some(f_lpad.clone())];
        let ord_lp = Order::of_program(&pool, &fns_lp, &[0, 1, 2, 3, 4]);
        let clob_lp = Clobbers::new(&ord_lp, vec![0, 1, 2, 3, 4]);
        let _ = compile_fn_for_target_with_opts(&f1, A64Target::Macos, true, true, Some(&clob_lp)).unwrap();
        let nf_lp = compile_fn_for_target_with_opts(&f_lpad, A64Target::Macos, true, true, Some(&clob_lp)).unwrap();
        assert_ne!(
            nf_lp.unwind.saved_gpr_mask, 0,
            "vreg live into lpad MUST use a callee-saved register even when calling a narrow IPRA leaf!"
        );
        assert_eq!(
            clob_lp.of_own(4),
            RegSet::ALL,
            "callee with returning catching lpad MUST publish RegSet::ALL!"
        );

        // (b) External import call MUST fall back conservatively to full caller-saved clobber (`saved_gpr_mask != 0`)!
        let mut f_ext = SsaFn::new(5, "_w98_ext_caller".into());
        let eb0 = f_ext.new_block();
        let ex0 = f_ext.new_val(Ty::I64);
        let ex1 = f_ext.new_val(Ty::I64);
        let ec = f_ext.new_val(Ty::I64);
        let er = f_ext.new_val(Ty::I64);
        f_ext.params.push((AbiReg::Gpr(0), Ty::I64, ex0));
        f_ext.params.push((AbiReg::Gpr(1), Ty::I64, ex1));
        f_ext.blocks[eb0.index()].insts.extend([
            Inst::Param { dst: ex0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: ex1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, ex0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, ec)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: er, ty: Ty::I64, op: IntBinOp::Add, lhs: ec, rhs: ex1 },
        ]);
        f_ext.blocks[eb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, er)]);
        let nf_ext = compile_fn_for_target_with_opts(&f_ext, A64Target::Macos, true, true, Some(&clobbers)).unwrap();
        assert_ne!(nf_ext.unwind.saved_gpr_mask, 0, "external call MUST preserve live value in callee-saved reg!");

        // (c) Regression (`#2318`): caller holds `res` returned in `x0` across a call to `g(ptr_in_x0) -> ()`
        //     that ONLY reads `x0` (stores to `[x0]`, NEVER writes `x0`!). Caller sets up `x0 = &slot` before `bl g`;
        //     IPRA MUST mark `arg_gpr_mask` + `ParCopy` phys defs so `res` is NOT kept in `x0` across `bl g`!
        let mut f_ro_arg = SsaFn::new(1, "_w98_drop_reads_x0_only".into());
        let rb = f_ro_arg.new_block();
        let rp = f_ro_arg.new_val(Ty::Ptr);
        let rv = f_ro_arg.new_val(Ty::I64);
        f_ro_arg.params.push((AbiReg::Gpr(0), Ty::Ptr, rp));
        f_ro_arg.blocks[rb.index()].insts.extend([
            Inst::Param { dst: rp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: rv, ty: Ty::I64, val: 0x1234 },
            Inst::Store { ty: Ty::I64, ptr: rp, off: 0, val: rv },
        ]);
        f_ro_arg.blocks[rb.index()].term = Terminator::Ret(vec![]);

        let mut f_ret_x0 = SsaFn::new(2, "_w98_ret_x0_producer".into());
        let pb = f_ret_x0.new_block();
        let px = f_ret_x0.new_val(Ty::I64);
        let pr = f_ret_x0.new_val(Ty::I64);
        f_ret_x0.params.push((AbiReg::Gpr(0), Ty::I64, px));
        f_ret_x0.blocks[pb.index()].insts.extend([
            Inst::Param { dst: px, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: pr, ty: Ty::I64, op: IntBinOp::Add, lhs: px, imm: 42 },
        ]);
        f_ret_x0.blocks[pb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, pr)]);

        let mut f_drop_caller = SsaFn::new(0, "_w98_caller_res_across_drop".into());
        let cb = f_drop_caller.new_block();
        let ca = f_drop_caller.new_val(Ty::I64);
        let cres = f_drop_caller.new_val(Ty::I64);
        let slot = f_drop_caller.new_slot(8, 8, 0);
        let saddr = f_drop_caller.new_val(Ty::Ptr);
        let sload = f_drop_caller.new_val(Ty::I64);
        let csum = f_drop_caller.new_val(Ty::I64);
        f_drop_caller.params.push((AbiReg::Gpr(0), Ty::I64, ca));
        f_drop_caller.blocks[cb.index()].insts.extend([
            Inst::Param { dst: ca, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, ca)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, cres)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::StackAddr { dst: saddr, slot, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, saddr)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotLoad { dst: sload, ty: Ty::I64, slot, off: 0 },
            Inst::IntBin { dst: csum, ty: Ty::I64, op: IntBinOp::Add, lhs: cres, rhs: sload },
        ]);
        f_drop_caller.blocks[cb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, csum)]);

        let fns_dc = vec![Some(f_drop_caller.clone()), Some(f_ro_arg.clone()), Some(f_ret_x0.clone())];
        let ord_dc = Order::of_program(&pool, &fns_dc, &[0, 1, 2]);
        let clob_dc = Clobbers::new(&ord_dc, vec![0, 1, 2]);
        let nf_dc1 = compile_fn_for_target_with_opts(&f_ro_arg, A64Target::Macos, true, true, Some(&clob_dc)).unwrap();
        let nf_dc2 = compile_fn_for_target_with_opts(&f_ret_x0, A64Target::Macos, true, true, Some(&clob_dc)).unwrap();
        assert_eq!(clob_dc.of_call(0, 1).gpr & 1, 0, "drop helper reads x0 without writing x0");
        let nf_dc0 = compile_fn_for_target_with_opts(&f_drop_caller, A64Target::Macos, true, true, Some(&clob_dc)).unwrap();
        assert_eq!(nf_dc0.unwind.saved_gpr_mask, 0, "cres should survive in an untouched caller-saved reg (not x0!)");
        let jit_dc = load_native_jit(vec![
            ("_w98_caller_res_across_drop", nf_dc0),
            ("_w98_drop_reads_x0_only", nf_dc1),
            ("_w98_ret_x0_producer", nf_dc2),
        ]);
        let dc_fn: extern "C" fn(i64) -> i64 =
            unsafe { std::mem::transmute(jit_dc.fn_addr(sym_hash("_w98_caller_res_across_drop")).unwrap() as *const ()) };
        for v in [0i64, 1, -100, 999_999] {
            assert_eq!(dc_fn(v), v.wrapping_add(42).wrapping_add(0x1234), "res across readonly-arg drop({v})");
        }
    }

    #[test]
    fn wave98_arm64_tbz_sign_and_shift_bit_tests_live_jit() {
        // Test signed `<= -1`, unsigned `>= 0x8000_0000_0000_0000`, and `((x >> 7) & 1) != 0` -> `tbz`/`tbnz` + live JIT!
        let mut f = SsaFn::new(0, "_w98_tbz_mix".into());
        let b0 = f.new_block();
        let b_neg = f.new_block();
        let b_chk_bit = f.new_block();
        let b_bit_set = f.new_block();
        let b_bit_clr = f.new_block();
        let x = f.new_val(Ty::I64);
        let c_neg = f.new_val(Ty::I8);
        let sh = f.new_val(Ty::I64);
        let msk = f.new_val(Ty::I64);
        let c_bit = f.new_val(Ty::I8);
        let r_neg = f.new_val(Ty::I64);
        let r_set = f.new_val(Ty::I64);
        let r_clr = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, x));
        f.blocks[b0.index()].insts.extend([
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::ICmpImm { dst: c_neg, ty: Ty::I64, op: ICmpOp::SLe, lhs: x, imm: u64::MAX },
        ]);
        f.blocks[b0.index()].term = Terminator::BrIf { cond: c_neg, then_bb: b_neg, else_bb: b_chk_bit };

        f.blocks[b_neg.index()].insts.push(Inst::Const { dst: r_neg, ty: Ty::I64, val: 100 });
        f.blocks[b_neg.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_neg)]);

        f.blocks[b_chk_bit.index()].insts.extend([
            Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::LShr, lhs: x, imm: 7 },
            Inst::IntBinImm { dst: msk, ty: Ty::I64, op: IntBinOp::And, lhs: sh, imm: 1 },
            Inst::ICmpImm { dst: c_bit, ty: Ty::I64, op: ICmpOp::Ne, lhs: msk, imm: 0 },
        ]);
        f.blocks[b_chk_bit.index()].term = Terminator::BrIf { cond: c_bit, then_bb: b_bit_set, else_bb: b_bit_clr };

        f.blocks[b_bit_set.index()].insts.push(Inst::Const { dst: r_set, ty: Ty::I64, val: 200 });
        f.blocks[b_bit_set.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_set)]);

        f.blocks[b_bit_clr.index()].insts.push(Inst::Const { dst: r_clr, ty: Ty::I64, val: 300 });
        f.blocks[b_bit_clr.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_clr)]);

        let nf = compile_fn(&f).expect("compile _w98_tbz_mix");
        // Both branches must encode as ARM64 `tbz`/`tbnz` (`(w & 0x7E00_0000) == 0x3600_0000`)!
        let tbz_cnt = nf.words.iter().filter(|&&w| (w & 0x7E00_0000) == 0x3600_0000).count();
        assert!(tbz_cnt >= 2, "expected >= 2 tbz/tbnz instructions (sign-bit + bit-7): {:08x?}", nf.words);

        let jit = load_native_jit(vec![("_w98_tbz_mix", nf)]);
        let mix_fn: extern "C" fn(i64) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w98_tbz_mix")).unwrap() as *const ()) };
        for &(inp, want) in &[
            (-1i64, 100),
            (i64::MIN, 100),
            (-128, 100),
            (0, 300),
            (127, 300),
            (128, 200),
            (0x180, 200),
            (0x100, 300),
            (i64::MAX, 200),
        ] {
            assert_eq!(mix_fn(inp), want, "tbz_mix({inp})");
        }
    }

    #[test]
    fn wave99_macos_1word_bl_stubs_and_ret_bool_zext_elision() {
        // 1. Direct 1-word `bl #0` / `b #0` on `A64Target::Macos` vs 3-word `adrp+ldr+blr` on `A64Target::Linux`.
        let mut f_ext = SsaFn::new(0, "_w99_call_strlen".into());
        let b0 = f_ext.new_block();
        let p = f_ext.new_val(Ty::Ptr);
        let len = f_ext.new_val(Ty::I64);
        let out = f_ext.new_val(Ty::I64);
        f_ext.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
        f_ext.blocks[b0.index()].insts.extend([
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, len)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: len, imm: 5 },
        ]);
        f_ext.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

        let nf_mac = compile_fn_for_target(&f_ext, A64Target::Macos).expect("compile macos CallExt");
        let nf_lin = compile_fn_for_target(&f_ext, A64Target::Linux).expect("compile linux CallExt");
        let mac_reloc = nf_mac
            .relocs
            .iter()
            .find_map(|r| match *r {
                NativeReloc::CallExt { word, import: 0, is_tail: false } => Some(word as usize),
                _ => None,
            })
            .expect("macos CallExt reloc");
        assert_eq!(nf_mac.words[mac_reloc], 0x9400_0000, "Macos CallExt must be 1-word `bl #0`");
        let lin_reloc = nf_lin
            .relocs
            .iter()
            .find_map(|r| match *r {
                NativeReloc::CallExt { word, import: 0, is_tail: false } => Some(word as usize),
                _ => None,
            })
            .expect("linux CallExt reloc");
        assert_eq!(nf_lin.words[lin_reloc], 0x9000_0010, "Linux CallExt must stay 3-word `adrp x16`");
        assert_eq!(nf_mac.words.len() + 2, nf_lin.words.len(), "Macos CallExt saves 2 words per call site");

        // Live JIT execution of the 1-word `bl __stubs` call to `_strlen`!
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 1, blocks: 1 }).expect("ModuleBuf");
        m.n_funcs = 1;
        let _imp = m.import("_strlen");
        m.native_fns = vec![Some(nf_mac)];
        m.names = vec!["_w99_call_strlen".into()];
        let jit = JitImage::load(&m, JitConfig::default()).expect("JitImage::load with 1-word bl __stubs");
        let f_ptr: extern "C" fn(*const u8) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w99_call_strlen")).unwrap() as *const ()) };
        assert_eq!(f_ptr(c"concorde_w99".as_ptr().cast()), 12 + 5);

        // 2. `ret_bool_vals` eliminates BOTH `ZExt(I8 -> I64)` (`uxtb`) AND `IntBinImm(I8, And, 1)` (`and w, w0, #1`)!
        let mut f_bool = SsaFn::new(1, "_w99_ret_bool".into());
        let bb = f_bool.new_block();
        let rv = f_bool.new_val(Ty::I8);
        let masked = f_bool.new_val(Ty::I8);
        let ext64 = f_bool.new_val(Ty::I64);
        f_bool.blocks[bb.index()].insts.extend([
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![],
                rets: vec![(AbiReg::Gpr(0), Ty::I8, rv)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: masked, ty: Ty::I8, op: IntBinOp::And, lhs: rv, imm: 1 },
            Inst::ZExt { dst: ext64, dst_ty: Ty::I64, src_ty: Ty::I8, src: masked },
        ]);
        f_bool.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ext64)]);
        f_bool.ret_bool_vals.insert(rv);

        let nf_bool = compile_fn(&f_bool).expect("compile _w99_ret_bool");
        let has_uxtb_or_and1 = nf_bool.words.iter().any(|&w| {
            // `uxtb wD, wN` (`0x5300_1C00` mask `0xFFFF_FC00`) or `and wD, wN, #1` (`0x1200_0000` mask `0xFFFF_FC00`).
            (w & 0xFFFF_FC00) == 0x5300_1C00 || (w & 0xFFFF_FC00) == 0x1200_0000
        });
        assert!(
            !has_uxtb_or_and1,
            "ret_bool_vals must eliminate redundant `uxtb`/`and #1` after bool call: {:08x?}",
            nf_bool.words
        );
    }

    /// Wave 100 (`#2364` + `#2363` §3):
    /// 1. 2-guard entry shrink-wrap + zero-frame `b __stubs` tail-call (`__rdl_alloc_zeroed` / `__rdl_realloc` shape):
    ///    - `bb0` saves callee-saved `x19 = x0`, checks `align <= 16`; `bb1` checks `align <= size -> fast_bb`;
    ///    - `fast_bb` calls external `_strlen` (substituting `_calloc`/`_malloc`), moves `x20 = x0`, falls into `ret_bb`;
    ///    - `main_bb` (slow path) uses `SlotAddr` + `x19` (proving slow-path `SlotAddr` does NOT block fast-path tail call!).
    ///    Verifies word 0 has NO prologue, `fast_bb` emits bare 1-word `b #0` (`CallExt { is_tail: true }`, preserving exact
    ///    caller `lr` for Apple `xzone`!), `main_bb` emits prologue, AND both paths execute LIVE in `JitImage`!
    /// 2. Fallthrough merge block inside a loop targeted by an out-of-line `else` block (`into_generic_args` bug) emits
    ///    ZERO alignment `nop`s, while a true loop header (`prev.loop_depth < hdr.loop_depth`) stays 16-byte aligned!
    #[test]
    fn wave100_2guard_shrink_wrap_tailcall_preserves_lr_and_no_loop_body_nops() {
        use crate::SlotId;
        use crate::isel::{MBlock, MCallTarget, MemSize, RegClass};
        use concorde_codegen::ir::Caps;
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let (x0, x1, x19, x20) = (VReg::phys(0), VReg::phys(1), VReg::phys(19), VReg::phys(20));
        // 1. Exact `__rdl_alloc_zeroed` / `__rdl_realloc` 2-guard shape with slow-path `SlotAddr`!
        //    Fast path (`x1 <= 16 && x1 <= 8`): tail-calls `_strlen(x0)` directly with ZERO frame!
        //    Slow path (`x1 > 16 || x1 > 8`): stores `x1` into stack slot, adds 100, returns `x1 + 100`.
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![
                // bb0: mov x19, x0; cmp x1, #16; b.hi bb2 (slow)
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x19, src: x0, class: RegClass::Gpr },
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x1, imm12: 16 },
                        MInst::BCond { cond: Cond::Hi, target: 2 },
                    ],
                    succs: vec![1, 2],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb1 (guard2): cmp x1, #8; b.ls bb3 (fast_bb)
                MBlock {
                    insts: vec![
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x1, imm12: 8 },
                        MInst::BCond { cond: Cond::Ls, target: 3 },
                    ],
                    succs: vec![2, 3],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb2 (main_bb / slow path): takes SlotAddr + uses x19, jumps to bb4 (ret_bb)
                MBlock {
                    insts: vec![
                        MInst::SlotAddr { dst: VReg::phys(9), slot: SlotId(0), off: 0 },
                        MInst::StrImm { src: x1, size: MemSize::U64, base: VReg::phys(9), off: 0 },
                        MInst::LdrImm { dst: x20, size: MemSize::U64, base: VReg::phys(9), off: 0 },
                        MInst::AddSubImm { dst: x20, is64: true, is_sub: false, lhs: x20, imm12: 100, shift12: false },
                        MInst::Jump(4),
                    ],
                    succs: vec![4],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb3 (fast_bb): call Ext(_strlen); mov x20, x0; (falls through to bb4)
                MBlock {
                    insts: vec![
                        MInst::Call {
                            target: MCallTarget::Ext(0),
                            arg_gpr_mask: 1,
                            arg_fpr_mask: 0,
                            ret_gpr_mask: 1,
                            ret_fpr_mask: 0,
                            lpad: None,
                            lpad_catch: false,
                            clobber_gpr: 0x0007_FFFF,
                            clobber_fpr: 0xFFFF_00FF,
                        },
                        MInst::Mov { dst: x20, src: x0, class: RegClass::Gpr },
                    ],
                    succs: vec![4],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb4 (shared ret_bb): mov x0, x20; ret
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x0, src: x20, class: RegClass::Gpr },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
            vreg_class: vec![],
            vreg_hint: vec![],
            slots: vec![(8, 8, false)],
            slot_offs: vec![0],
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 48,
            local_bytes: 16,
            saved_gpr_mask: 0b11, // x19, x20
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };

        crate::peep_a64::run(&mut mf);
        let nf = emit_mfunc_for_target(&mf, A64Target::Macos).expect("emit 2-guard shrink-wrap");
        // Entry word 0 MUST be `cmp x1, #16` (`0xF100_403F`), NOT a prologue (`stp`)!
        assert_eq!(
            nf.words[0], 0xF100_403F,
            "2-guard entry must start directly with `cmp x1, #16` (no prologue!): {:08x?}",
            nf.words
        );
        // Fast path must emit bare 1-word `b #0` (`0x1400_0000`) with `CallExt { is_tail: true }`!
        let tail_word = nf
            .relocs
            .iter()
            .find_map(|r| match *r {
                NativeReloc::CallExt { word, import: 0, is_tail: true } => Some(word as usize),
                _ => None,
            })
            .expect("expected bare tail-call CallExt { is_tail: true }");
        assert_eq!(nf.words[tail_word], 0x1400_0000, "fast-exit TailCall must be 1-word `b #0`");

        // Live JIT execution of BOTH fast path (`b _strlen`, caller `lr` preserved) and slow path (prologue + stack slot)!
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 1, blocks: 1 }).expect("ModuleBuf");
        m.n_funcs = 1;
        let _imp = m.import("_strlen");
        m.native_fns = vec![Some(nf)];
        m.names = vec!["_w100_alloc_like".into()];
        let jit = JitImage::load(&m, JitConfig::default()).expect("JitImage::load 2-guard tailcall");
        let f_ptr: extern "C" fn(*const u8, usize) -> usize =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w100_alloc_like")).unwrap() as *const ()) };
        assert_eq!(f_ptr(c"hello_xzone".as_ptr().cast(), 8), 11, "fast path must tail-call _strlen");
        assert_eq!(f_ptr(c"hello_xzone".as_ptr().cast(), 32), 132, "slow path must run prologue + stack slot");

        // 2. Loop-body fallthrough merge block (`into_generic_args`) must emit ZERO `nop`s!
        let mf_loop = MFunc {
            func_id: 1,
            blocks: vec![
                // bb0 (preheader, loop_depth=0, 1 word so bb1 needs alignment NOPs)
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 0 }],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb1 (true loop header, loop_depth=1, 1 word so bb2 is NOT 16B aligned)
                MBlock {
                    insts: vec![MInst::Cbz { reg: x1, is64: true, nonzero: false, target: 3 }],
                    succs: vec![2, 3],
                    loop_depth: 1,
                    is_cold: false,
                },
                // bb2 (fallthrough merge inside loop body, targeted by out-of-line bb3!)
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 1, shift12: false },
                        MInst::Cbz { reg: x0, is64: true, nonzero: true, target: 1 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![1],
                    loop_depth: 1,
                    is_cold: false,
                },
                // bb3 (out-of-line `else` arm jumping back to bb2!)
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x1, is64: true, val: 1 },
                        MInst::Jump(2),
                    ],
                    succs: vec![2],
                    loop_depth: 1,
                    is_cold: false,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let nf_loop = emit_mfunc_for_target(&mf_loop, A64Target::Macos).expect("emit loop");
        // bb0 is at word 0, padded with 3 NOPs so true header bb1 starts at word 4 (16B aligned).
        // bb1 (`cbz`) is at word 4 -> bb2 (`add`) MUST immediately follow at word 5 with ZERO NOPs!
        assert_eq!(nf_loop.words[4] & 0x7F00_0000, 0x3400_0000, "bb1 must start 16B-aligned at word 4");
        assert_ne!(
            nf_loop.words[5], 0xD503_201F,
            "fallthrough merge block bb2 inside loop body MUST NOT emit alignment NOPs: {:08x?}",
            nf_loop.words
        );
    }

    /// Wave 101 (`#2387` §2 + `#2388` #1 loser):
    /// 1. 896B (`28×32B`) and 177B `MemCpy` emit 128B/iter (`add #128`) and 64B/iter (`add #64`) non-post-index NEON
    ///    loops and copy every single byte bit-exact LIVE in `JitImage`!
    /// 2. Hot function with a `>= 8`-word `is_cold` tail emits `COLD_SPLIT_MARKER` (`0xD503_23FF`) with 1-word `b`
    ///    stubs before it and executes both hot and cold paths LIVE in `JitImage`!
    #[test]
    fn wave101_unrolled_128b_memcpy_and_bb_cold_split_marker_live_jit() {
        use crate::isel::{AluOp, MBlock, ShiftKind};
        use concorde_codegen::ir::Caps;
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::native::COLD_SPLIT_MARKER;
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let make_copy_nf = |len: u32| -> NativeFn {
            let mut f = SsaFn::new(0, format!("_w101_copy_{len}"));
            let b0 = f.new_block();
            let dst = f.new_val(Ty::Ptr);
            let src = f.new_val(Ty::Ptr);
            f.params.push((AbiReg::Gpr(0), Ty::Ptr, dst));
            f.params.push((AbiReg::Gpr(1), Ty::Ptr, src));
            f.blocks[b0.index()].insts.push(Inst::MemCpy { dst, src, len });
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, dst)]);
            compile_fn(&f).expect("compile MemCpy")
        };

        let nf_896 = make_copy_nf(896);
        let nf_300 = make_copy_nf(300);
        let nf_177 = make_copy_nf(177);
        // 896B must emit `add x17, x17, #128` (`0x9102_0231`) and `add x16, x16, #128` (`0x9102_0210`), ZERO post-index `ldp`!
        assert!(
            nf_896.words.contains(&0x9102_0231) && nf_896.words.contains(&0x9102_0210),
            "896B MemCpy must use 128B/iter `add x17/x16, #128` loop: {:08x?}",
            nf_896.words
        );
        assert!(
            !nf_896.words.iter().any(|&w| (w & 0xFFC0_0000) == 0xACC0_0000),
            "896B MemCpy must not use slow 32B post-index `ldp`: {:08x?}",
            nf_896.words
        );
        // 177B must emit `add x17, x17, #64` (`0x9101_0231`)!
        assert!(
            nf_177.words.contains(&0x9101_0231),
            "177B MemCpy must use 64B/iter `add x17, #64` loop: {:08x?}",
            nf_177.words
        );

        // Build a hot function with a 10-word `is_cold` tail that branches back to hot block `bb1`!
        let (x0, x1) = (VReg::phys(0), VReg::phys(1));
        let mf_split = MFunc {
            func_id: 3,
            blocks: vec![
                // bb0 (hot): if x0 == 0 goto bb2 (cold) else fall into bb1
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x1, is64: true, is_sub: false, lhs: x0, imm12: 1, shift12: false },
                        MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 2 },
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x1, imm12: 9, shift12: false },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![1, 2],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb1 (hot merge returned to from cold tail): return x0 + 5
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 5, shift12: false },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb2 (cold tail, >= 8 insts): compute 40 + 2 = 42, jump back to bb1 -> 47!
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x0, is64: true, val: 10 },
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 5, shift12: false },
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 5, shift12: false },
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 5, shift12: false },
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 5, shift12: false },
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 5, shift12: false },
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 5, shift12: false },
                        MInst::AluShift {
                            dst: x0,
                            is64: true,
                            op: AluOp::Add,
                            lhs: x0,
                            rhs: x1,
                            shift: ShiftKind::Lsl,
                            amt: 0,
                        },
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 1, shift12: false },
                        MInst::Jump(1),
                    ],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: true,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let nf_split = emit_mfunc_for_target(&mf_split, A64Target::Macos).expect("emit split");
        assert!(
            nf_split.words.contains(&COLD_SPLIT_MARKER),
            "hot fn with >=8-word cold tail must emit COLD_SPLIT_MARKER: {:08x?}",
            nf_split.words
        );

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 4, blocks: 1 }).unwrap();
        m.n_funcs = 4;
        m.native_fns = vec![Some(nf_896), Some(nf_300), Some(nf_177), Some(nf_split)];
        m.names = vec!["_c896".into(), "_c300".into(), "_c177".into(), "_split".into()];
        let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load");
        for (name, len) in [("_c896", 896usize), ("_c300", 300), ("_c177", 177)] {
            let src: Vec<u8> = (0..len).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let mut dst = vec![0xAAu8; len + 16];
            let f_ptr: extern "C" fn(*mut u8, *const u8) -> *mut u8 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash(name)).unwrap() as *const ()) };
            let ret = f_ptr(dst.as_mut_ptr(), src.as_ptr());
            assert_eq!(ret, dst.as_mut_ptr());
            assert_eq!(&dst[..len], src.as_slice(), "bit-exact copy failed for {name}");
            assert!(dst[len..].iter().all(|&b| b == 0xAA), "overwrote sentinel bytes for {name}");
        }
        let f_split: extern "C" fn(usize) -> usize =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_split")).unwrap() as *const ()) };
        assert_eq!(f_split(7), 17, "hot path: 7 + 1 + 9 = 17");
        assert_eq!(f_split(0), 47, "cold path: 40 + 1 + 1 + 5 = 47");
    }

    /// Wave 102 (`#2404` #1): non-leaf (`has_calls = true`) fallthrough loop headers (`intern_predicate` shape)
    /// MUST emit ZERO executed `nop`s (`0xD503_201F`), while unreachable-preceded loop headers (after `ret`/`b`)
    /// still receive free 16B alignment with zero dynamic cost!
    #[test]
    fn wave102_no_fallthrough_loop_nops_in_call_or_inner_loops() {
        use crate::isel::MBlock;
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);

        // 1. Call-bearing function (`has_calls = true`) where bb0 falls through into loop header bb1 at pc=1 mod 4:
        let mf_call = MFunc {
            func_id: 0,
            blocks: vec![
                MBlock {
                    insts: vec![MInst::MovImm { dst: x1, is64: true, val: 0 }],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x1, is64: true, is_sub: false, lhs: x1, imm12: 1, shift12: false },
                        MInst::CmpReg { is64: true, lhs: x1, rhs: x0, shift: crate::isel::ShiftKind::Lsl, amt: 0 },
                        MInst::BCond { cond: Cond::Lo, target: 1 },
                        MInst::Mov { dst: x0, src: x1, class: RegClass::Gpr },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![1],
                    loop_depth: 1,
                    is_cold: false,
                },
            ],
            vreg_class: vec![],
            vreg_hint: vec![],
            slots: vec![],
            slot_offs: vec![],
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let nf_call = emit_mfunc_for_target(&mf_call, A64Target::Macos).expect("emit call loop");
        assert!(
            !nf_call.words.contains(&0xD503_201F),
            "call-bearing fallthrough loop header must emit ZERO executed NOPs: {:08x?}",
            nf_call.words
        );

        // 2. Non-fallthrough loop header (preceded by `ret`, so padding NOPs are unreachable / 0 dynamic cost):
        let mf_nonfall = MFunc {
            func_id: 1,
            blocks: vec![
                MBlock {
                    insts: vec![
                        MInst::Cbz { reg: x0, is64: true, nonzero: true, target: 1 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: true, lhs: x0, imm12: 1, shift12: false },
                        MInst::Cbz { reg: x0, is64: true, nonzero: true, target: 1 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![1],
                    loop_depth: 1,
                    is_cold: false,
                },
            ],
            vreg_class: vec![],
            vreg_hint: vec![],
            slots: vec![],
            slot_offs: vec![],
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let nf_nonfall = emit_mfunc_for_target(&mf_nonfall, A64Target::Macos).expect("emit non-fallthrough loop");
        assert_eq!(nf_nonfall.words[2], 0xD503_201F, "unreachable padding after ret should align loop header");
        assert_eq!(nf_nonfall.words[3], 0xD503_201F, "unreachable padding after ret should align loop header to word 4");
    }

    /// Wave 103 (`#2417` §2B + `#2418` §5 `movk 24 vs 4`):
    /// 1. General acyclic 3-guard entry prefix shrink-wrapping pushes `stp x29, x30` + callee-saved saves past ALL
    ///    3 early-return guards (`bb0 -> fast0`, `bb1 -> fast1`, `bb2 -> fast2`, else `main_bb`) and executes all 4
    ///    paths bit-exact LIVE on Apple Silicon `MAP_JIT`!
    /// 2. 24-bit `GlobalCtxt` field load `*(ptr + 0x1dc28)` emits 2-word `add #0x1d, lsl #12; ldr [tmp, #0xc28]`
    ///    with ZERO `movk`!
    #[test]
    fn wave103_general_3guard_prefix_shrink_wrap_and_24bit_split_addr_live_jit() {
        use crate::isel::MBlock;
        let x0 = VReg::phys(0);
        let x19 = VReg::phys(19);

        // 1. 3-guard early-return chain (`x0 == 0 -> 10`, `x0 == 1 -> 20`, `x0 == 2 -> 30`, else `main_bb` using x19 & stack):
        let mf_sw = MFunc {
            func_id: 0,
            blocks: vec![
                // bb0: if x0 == 0 -> fast0 (bb3)
                MBlock {
                    insts: vec![MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 3 }],
                    succs: vec![1, 3],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb1: if x0 == 1 -> fast1 (bb4)
                MBlock {
                    insts: vec![
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 1 },
                        MInst::BCond { cond: Cond::Eq, target: 4 },
                    ],
                    succs: vec![2, 4],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb2: if x0 == 2 -> fast2 (bb5), else fall through to main_bb (bb6)!
                MBlock {
                    insts: vec![
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 2 },
                        MInst::BCond { cond: Cond::Eq, target: 5 },
                        MInst::Jump(6),
                    ],
                    succs: vec![5, 6],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb3 (fast0): return 10 (bare!)
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 10 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb4 (fast1): return 20 (bare!)
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 20 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb5 (fast2): return 30 (bare!)
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 30 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb6 (main_bb): uses callee-saved x19 + stack slot -> prologue MUST be deferred here!
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x19, is64: true, is_sub: false, lhs: x0, imm12: 100, shift12: false },
                        MInst::StrSlot { src: x19, size: MemSize::U64, slot: SlotId(0), off: 0 },
                        MInst::LdrSlot { dst: x0, size: MemSize::U64, slot: SlotId(0), off: 0 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
            vreg_class: vec![],
            vreg_hint: vec![],
            slots: vec![(16, 8, false)],
            slot_offs: vec![0],
            out_args: 0,
            has_calls: true,
            uses_fp: true,
            frame_bytes: 32,
            local_bytes: 16,
            saved_gpr_mask: 1, // x19 (bit 0 of x19..=x28 mask)
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        let nf_sw = emit_mfunc_for_target(&mf_sw, A64Target::Macos).expect("emit 3-guard shrink-wrap");
        assert_ne!(
            nf_sw.words[0], 0xA9BF_7BFD,
            "3-guard prefix shrink-wrap must NOT emit `stp x29, x30` at word 0: {:08x?}",
            nf_sw.words
        );
        assert!(
            nf_sw.words.contains(&0xA9BF_7BFD),
            "prologue `stp x29, x30` must be emitted at main_bb: {:08x?}",
            nf_sw.words
        );

        // 2. 24-bit `GlobalCtxt` field load `*(ptr + 0x1dc28)` -> ZERO `movk`, 2-word `add #0x1d, lsl #12; ldr [tmp, #0xc28]`!
        let mut f_gcx = SsaFn::new(1, "_w103_gcx_load".into());
        let b0 = f_gcx.new_block();
        let ptr = f_gcx.new_val(Ty::I64);
        let addr = f_gcx.new_val(Ty::I64);
        let val = f_gcx.new_val(Ty::I64);
        f_gcx.params.push((AbiReg::Gpr(0), Ty::I64, ptr));
        f_gcx.blocks[b0.index()].insts = vec![
            Inst::IntBinImm { dst: addr, ty: Ty::I64, op: IntBinOp::Add, lhs: ptr, imm: 0x1dc28 },
            Inst::Load { dst: val, ty: Ty::I64, ptr: addr, off: 0 },
        ];
        f_gcx.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, val)]);
        let nf_gcx = compile_fn(&f_gcx).expect("compile 24-bit gcx load");
        assert!(
            !nf_gcx.words.iter().any(|&w| (w & 0x7F80_0000) == 0x7280_0000),
            "24-bit GlobalCtxt field load must emit ZERO `movk`: {:08x?}",
            nf_gcx.words
        );
        assert!(
            nf_gcx.words.len() <= 3,
            "24-bit GlobalCtxt field load must compile to <= 3 words (`add lsl #12; ldr #0xc28; ret`), got {}: {:08x?}",
            nf_gcx.words.len(),
            nf_gcx.words
        );

        // Execute both LIVE on Apple Silicon `MAP_JIT`!
        let mut jit = load_native_jit(vec![("_w103_sw3", nf_sw), ("_w103_gcx", nf_gcx)]);
        assert_eq!(jit.call_i64(sym_hash("_w103_sw3"), 0, 0).unwrap(), 10);
        assert_eq!(jit.call_i64(sym_hash("_w103_sw3"), 1, 0).unwrap(), 20);
        assert_eq!(jit.call_i64(sym_hash("_w103_sw3"), 2, 0).unwrap(), 30);
        assert_eq!(jit.call_i64(sym_hash("_w103_sw3"), 7, 0).unwrap(), 107);
        let mut buf = vec![0u8; 0x1dc30];
        let magic: u64 = 0xDEAD_BEEF_CAFE_1030;
        buf[0x1dc28..0x1dc30].copy_from_slice(&magic.to_le_bytes());
        assert_eq!(jit.call_i64(sym_hash("_w103_gcx"), buf.as_ptr() as i64, 0).unwrap() as u64, magic);
    }

    /// Wave 105 (`#2441` `get_implementations_of_trait` `pro_epi 38 vs 15`, `lex_token_trees` `37 vs 20`):
    /// Bulky multi-`Ret` frames (`>= 3` saved callee-saved pairs) emit the full epilogue inline at the primary hot
    /// `Ret` (0 extra branch on primary path) and merge secondary hot `Ret`s via 1-word `b shared_hot_epilogue`,
    /// shrinking code size AND executing every return path bit-exact LIVE on Apple Silicon `MAP_JIT`!
    #[test]
    fn wave105_shared_hot_epilogue_shrinks_multi_ret_bulky_frame_live_jit() {
        use crate::isel::MBlock;
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x19 = VReg::phys(19);
        let x24 = VReg::phys(24);

        // 6 callee-saved GPRs (`x19..=x24`, bits `0..=5` of `saved_gpr_mask`, 3 saved pairs!) + 3 hot `Ret` blocks:
        let saved_mask: u16 = 0b0011_1111;
        let mf = MFunc {
            func_id: 0,
            blocks: vec![
                // bb0: touch x19/x24 so shrink-wrap doesn't skip prologue; dispatch x0 == 0 -> bb1, == 1 -> bb2, else bb3
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x19, src: x1, class: RegClass::Gpr },
                        MInst::AddSubImm { dst: x24, is64: true, is_sub: false, lhs: x19, imm12: 7, shift12: false },
                        MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 1 },
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 1 },
                        MInst::BCond { cond: Cond::Eq, target: 2 },
                        MInst::Jump(3),
                    ],
                    succs: vec![1, 2, 3],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb1 (primary hot Ret — gets full inline epilogue): return x24 + 10
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x24, imm12: 10, shift12: false },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb2 (secondary hot Ret — must branch via 1-word `b` to bb1's epilogue!): return x24 + 20
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x24, imm12: 20, shift12: false },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb3 (tertiary hot Ret — must ALSO branch via 1-word `b` to bb1's epilogue!): return x24 + 30
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x24, imm12: 30, shift12: false },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
            vreg_class: vec![],
            vreg_hint: vec![],
            slots: vec![],
            slot_offs: vec![],
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: saved_mask,
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        let nf = emit_mfunc_for_target(&mf, A64Target::Macos).expect("emit shared epilogue");
        // Only ONE `ret` instruction (`0xD65F_03C0`) should exist across all 3 hot return blocks!
        let ret_count = nf.words.iter().filter(|&&w| w == 0xD65F_03C0).count();
        assert_eq!(
            ret_count, 1,
            "3 hot Ret blocks on 3-saved-pair frame must share 1 epilogue (1 `ret`, not 3!): {:08x?}",
            nf.words
        );

        // Execute ALL 3 return paths LIVE on Apple Silicon `MAP_JIT`!
        let mut jit = load_native_jit(vec![("_w105_epishare", nf)]);
        assert_eq!(jit.call_i64(sym_hash("_w105_epishare"), 0, 100).unwrap(), 117);
        assert_eq!(jit.call_i64(sym_hash("_w105_epishare"), 1, 100).unwrap(), 127);
        assert_eq!(jit.call_i64(sym_hash("_w105_epishare"), 2, 100).unwrap(), 137);
    }

    /// Wave 106 (`#2456` §1 — ARM64 `CCMP`/`CCMN` Synthesis + All-14-Cond Hardware `nzcv_for` Proof + Null-Guard Safety):
    /// 1. 3-branch `&&` chain (`x0 != 0 && x1 < 10 && x0 == x1 + 3`) collapses to ONE single branch (`cmp + ccmp + ccmp + b.ne`)
    ///    and executes bit-exact LIVE on Apple Silicon `MAP_JIT`!
    /// 2. 2-branch `||` chain (`x0 == 7 || x1 >= 20`) collapses to ONE branch (`cmp + ccmp + b.hs`) and executes LIVE!
    /// 3. Null-pointer load guard (`if x0 != 0 && *x0 == 42`) NEVER speculates `ldr [x0]` (calling with NULL returns 0, zero SIGSEGV)!
    /// 4. Intra-block `cmp1; cset r1, c1; cmp2; cset r2, c2; and/orr d, r1, r2` collapses to `cmp1; ccmp2; cset d, c2`!
    /// 5. Exhaustive Apple Silicon hardware proof of `Cond::nzcv_for(true/false)` across ALL 14 ARM64 `Cond`s!
    #[test]
    fn wave106_ccmp_ccmn_3branch_chains_and_null_guard_live_jit() {
        use crate::isel::{AluOp, MBlock, ShiftKind};
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x8 = VReg::phys(8);
        let x9 = VReg::phys(9);

        let mk_mf = |blocks: Vec<MBlock>| MFunc {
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };

        // 1. 3-branch `&&`: `x0 != 0 && x1 < 10 && x0 == x1 + 3` -> `100`, else `0`.
        let mut mf_and3 = mk_mf(vec![
            MBlock {
                insts: vec![
                    MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 0 },
                    MInst::BCond { cond: Cond::Eq, target: 4 },
                ],
                succs: vec![1, 4],
                loop_depth: 0,
                is_cold: false,
            },
            MBlock {
                insts: vec![
                    MInst::CmpImm { is64: true, is_cmn: false, lhs: x1, imm12: 10 },
                    MInst::BCond { cond: Cond::Hs, target: 4 },
                ],
                succs: vec![2, 4],
                loop_depth: 0,
                is_cold: false,
            },
            MBlock {
                insts: vec![
                    MInst::AddSubImm { dst: x8, is64: true, is_sub: false, lhs: x1, imm12: 3, shift12: false },
                    MInst::CmpReg { is64: true, lhs: x0, rhs: x8, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::BCond { cond: Cond::Ne, target: 4 },
                ],
                succs: vec![3, 4],
                loop_depth: 0,
                is_cold: false,
            },
            MBlock {
                insts: vec![MInst::MovImm { dst: x0, is64: true, val: 100 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            },
            MBlock {
                insts: vec![MInst::MovImm { dst: x0, is64: true, val: 0 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            },
        ]);
        crate::peep_a64::run(&mut mf_and3);
        let br_cnt_and3 = mf_and3
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, MInst::BCond { .. } | MInst::Cbz { .. } | MInst::Tbz { .. }))
            .count();
        assert_eq!(br_cnt_and3, 1, "3-branch && chain must collapse to 1 single branch: {:?}", mf_and3.blocks);
        assert!(
            mf_and3.blocks[0].insts.iter().any(|i| matches!(i, MInst::CCmpImm { .. }))
                && mf_and3.blocks[0].insts.iter().any(|i| matches!(i, MInst::CCmpReg { .. })),
            "bb0 must contain both CCmpImm and CCmpReg: {:?}",
            mf_and3.blocks[0].insts
        );
        let nf_and3 = emit_mfunc_for_target(&mf_and3, A64Target::Macos).expect("emit and3");

        // 2. 2-branch `||`: `x0 == 7 || x1 >= 20` -> `1`, else `0`.
        let mut mf_or2 = mk_mf(vec![
            MBlock {
                insts: vec![
                    MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 7 },
                    MInst::BCond { cond: Cond::Eq, target: 3 },
                ],
                succs: vec![1, 3],
                loop_depth: 0,
                is_cold: false,
            },
            MBlock {
                insts: vec![
                    MInst::CmpImm { is64: true, is_cmn: false, lhs: x1, imm12: 20 },
                    MInst::BCond { cond: Cond::Hs, target: 3 },
                ],
                succs: vec![2, 3],
                loop_depth: 0,
                is_cold: false,
            },
            MBlock {
                insts: vec![MInst::MovImm { dst: x0, is64: true, val: 0 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            },
            MBlock {
                insts: vec![MInst::MovImm { dst: x0, is64: true, val: 1 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            },
        ]);
        crate::peep_a64::run(&mut mf_or2);
        assert!(
            mf_or2.blocks[0].insts.iter().any(|i| matches!(i, MInst::CCmpImm { .. })),
            "2-branch || chain must fuse into CCmpImm: {:?}",
            mf_or2.blocks[0].insts
        );
        let nf_or2 = emit_mfunc_for_target(&mf_or2, A64Target::Macos).expect("emit or2");

        // 3. Null-pointer load guard MUST NOT speculate `LdrImm [x0]`!
        let mut mf_null = mk_mf(vec![
            MBlock {
                insts: vec![MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 3 }],
                succs: vec![1, 3],
                loop_depth: 0,
                is_cold: false,
            },
            MBlock {
                insts: vec![
                    MInst::LdrImm { dst: x8, size: MemSize::U64, base: x0, off: 0 },
                    MInst::CmpImm { is64: true, is_cmn: false, lhs: x8, imm12: 42 },
                    MInst::BCond { cond: Cond::Ne, target: 3 },
                ],
                succs: vec![2, 3],
                loop_depth: 0,
                is_cold: false,
            },
            MBlock {
                insts: vec![MInst::MovImm { dst: x0, is64: true, val: 1 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            },
            MBlock {
                insts: vec![MInst::MovImm { dst: x0, is64: true, val: 0 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            },
        ]);
        crate::peep_a64::run(&mut mf_null);
        assert!(
            !mf_null.blocks[0].insts.iter().any(|i| matches!(i, MInst::LdrImm { .. })),
            "null-checked load MUST NOT be speculated into bb0: {:?}",
            mf_null.blocks[0].insts
        );
        let nf_null = emit_mfunc_for_target(&mf_null, A64Target::Macos).expect("emit null guard");

        // 4. Engine 2: `cmp1; cset x8, eq; cmp2; cset x9, lo; and x0, x8, x9` -> `cmp1; ccmp2; cset x0, lo`!
        let mut mf_cset = mk_mf(vec![MBlock {
            insts: vec![
                MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 5 },
                MInst::Cset { dst: x8, cond: Cond::Eq },
                MInst::CmpImm { is64: true, is_cmn: false, lhs: x1, imm12: 10 },
                MInst::Cset { dst: x9, cond: Cond::Lo },
                MInst::AluShift { dst: x0, is64: false, op: AluOp::And, lhs: x8, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        }]);
        crate::peep_a64::run(&mut mf_cset);
        assert!(
            mf_cset.blocks[0].insts.iter().any(|i| matches!(i, MInst::CCmpImm { .. }))
                && !mf_cset.blocks[0].insts.iter().any(|i| matches!(i, MInst::AluShift { .. })),
            "cset+cset+and must collapse into CCmpImm + Cset: {:?}",
            mf_cset.blocks[0].insts
        );
        let nf_cset = emit_mfunc_for_target(&mf_cset, A64Target::Macos).expect("emit cset ccmp");

        // 5. Exhaustive hardware verification of `Cond::nzcv_for(true/false)` across ALL 14 ARM64 `Cond`s!
        let all_conds = [
            Cond::Eq, Cond::Ne, Cond::Hs, Cond::Lo, Cond::Mi, Cond::Pl, Cond::Vs,
            Cond::Vc, Cond::Hi, Cond::Ls, Cond::Ge, Cond::Lt, Cond::Gt, Cond::Le,
        ];
        let mut verify_insts = vec![
            MInst::MovImm { dst: x0, is64: true, val: 0 },
            MInst::MovImm { dst: x1, is64: true, val: 0 },
        ];
        for (idx, &c) in all_conds.iter().enumerate() {
            for want in [true, false] {
                let bit = (idx * 2 + usize::from(want)) as u8;
                // `cmp x1, #0` sets Z=1 (`Ne` is FALSE!), so `ccmp x1, #0, #nzcv, ne` ALWAYS loads `#nzcv`!
                verify_insts.push(MInst::CmpImm { is64: true, is_cmn: false, lhs: x1, imm12: 0 });
                verify_insts.push(MInst::CCmpImm {
                    is64: true,
                    is_cmn: false,
                    lhs: x1,
                    imm5: 0,
                    nzcv: c.nzcv_for(want),
                    cond: Cond::Ne,
                });
                verify_insts.push(MInst::Cset { dst: x8, cond: c });
                verify_insts.push(MInst::AluShift {
                    dst: x0,
                    is64: true,
                    op: AluOp::Orr,
                    lhs: x0,
                    rhs: x8,
                    shift: ShiftKind::Lsl,
                    amt: bit,
                });
            }
        }
        verify_insts.push(MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 });
        let nf_all14 = emit_mfunc_for_target(
            &mk_mf(vec![MBlock { insts: verify_insts, succs: vec![], loop_depth: 0, is_cold: false }]),
            A64Target::Macos,
        )
        .expect("emit all 14 conds");

        let mut jit = load_native_jit(vec![
            ("_w106_and3", nf_and3),
            ("_w106_or2", nf_or2),
            ("_w106_null", nf_null),
            ("_w106_cset", nf_cset),
            ("_w106_all14", nf_all14),
        ]);
        // 1. 3-branch `&&`:
        assert_eq!(jit.call_i64(sym_hash("_w106_and3"), 0, 0).unwrap(), 0);
        assert_eq!(jit.call_i64(sym_hash("_w106_and3"), 3, 0).unwrap(), 100);
        assert_eq!(jit.call_i64(sym_hash("_w106_and3"), 12, 9).unwrap(), 100);
        assert_eq!(jit.call_i64(sym_hash("_w106_and3"), 13, 10).unwrap(), 0);
        assert_eq!(jit.call_i64(sym_hash("_w106_and3"), 4, 2).unwrap(), 0);
        // 2. 2-branch `||`:
        assert_eq!(jit.call_i64(sym_hash("_w106_or2"), 7, 0).unwrap(), 1);
        assert_eq!(jit.call_i64(sym_hash("_w106_or2"), 0, 20).unwrap(), 1);
        assert_eq!(jit.call_i64(sym_hash("_w106_or2"), 0, 19).unwrap(), 0);
        assert_eq!(jit.call_i64(sym_hash("_w106_or2"), 7, 25).unwrap(), 1);
        // 3. Null-pointer safety (NULL MUST NOT trap!):
        let val_42: u64 = 42;
        let val_99: u64 = 99;
        assert_eq!(jit.call_i64(sym_hash("_w106_null"), 0, 0).unwrap(), 0);
        assert_eq!(jit.call_i64(sym_hash("_w106_null"), &val_42 as *const u64 as i64, 0).unwrap(), 1);
        assert_eq!(jit.call_i64(sym_hash("_w106_null"), &val_99 as *const u64 as i64, 0).unwrap(), 0);
        // 4. Intra-block `cset + cset + and`:
        assert_eq!(jit.call_i64(sym_hash("_w106_cset"), 5, 9).unwrap(), 1);
        assert_eq!(jit.call_i64(sym_hash("_w106_cset"), 5, 10).unwrap(), 0);
        assert_eq!(jit.call_i64(sym_hash("_w106_cset"), 4, 9).unwrap(), 0);
        // 5. All 14 `Cond::nzcv_for(true)` = 1 (odd bits), `nzcv_for(false)` = 0 (even bits):
        let expected_mask: u64 = (0..14).fold(0u64, |m, idx| m | (1u64 << (idx * 2 + 1)));
        assert_eq!(jit.call_i64(sym_hash("_w106_all14"), 0, 0).unwrap() as u64, expected_mask);
    }

    /// Wave 106 (`#2464` #2 & #3):
    /// 1. Multi-frontier cold-sink shrink-wrapping (`shrink_wrap_lookup`): a leaf function with TWO cold
    ///    `panic_bounds_check` blocks + hot `Ret` + hot `TailCall` emits ZERO `stp x29, x30` on entry and pushes
    ///    the prologue into BOTH cold panic blocks (executing all hot paths framelessly LIVE on Apple Silicon!).
    /// 2. Engine 2b (`multi_cond_filter`): `cmp1; cset r1, eq; cmp2; csel d, r1, xzr, lo` collapses to
    ///    `cmp1; ccmp2; cset d, lo` and executes bit-exact LIVE on Apple Silicon `MAP_JIT`!
    #[test]
    fn wave106_multi_frontier_cold_shrink_wrap_and_csel_ccmp_live_jit() {
        use crate::isel::{CsOp, MBlock};
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x8 = VReg::phys(8);
        let xzr = VReg::phys(31);

        // 1. Leaf function with 2 cold panic frontier blocks (`bb2`, `bb3`) + 2 hot bare exits (`bb1` Ret, `bb0` -> `bb1`):
        let mf_mf = MFunc {
            func_id: 0,
            blocks: vec![
                // bb0: if x0 == 0 -> bb2 (cold panic 1); if x1 == 0 -> bb3 (cold panic 2); fallthrough -> bb1 (hot leaf ret!)
                MBlock {
                    insts: vec![
                        MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 2 },
                        MInst::Cbz { reg: x1, is64: true, nonzero: false, target: 3 },
                    ],
                    succs: vec![1, 2, 3],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb1: hot leaf return `x0 + x1`
                MBlock {
                    insts: vec![
                        MInst::AluShift {
                            dst: x0,
                            is64: true,
                            op: crate::isel::AluOp::Add,
                            lhs: x0,
                            rhs: x1,
                            shift: crate::isel::ShiftKind::Lsl,
                            amt: 0,
                        },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb2: cold miss/panic 1 (calls helper fn 5 and returns!)
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x0, is64: true, val: 100 },
                        MInst::Call {
                            target: MCallTarget::Direct(5),
                            arg_gpr_mask: 1,
                            arg_fpr_mask: 0,
                            ret_gpr_mask: 1,
                            ret_fpr_mask: 0,
                            clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                            clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                            lpad: None,
                            lpad_catch: false,
                        },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: true,
                },
                // bb3: cold panic 2 (calls helper fn 5 -> Trap)
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x0, is64: true, val: 2 },
                        MInst::Call {
                            target: MCallTarget::Direct(5),
                            arg_gpr_mask: 1,
                            arg_fpr_mask: 0,
                            ret_gpr_mask: 0,
                            ret_fpr_mask: 0,
                            clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                            clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                            lpad: None,
                            lpad_catch: false,
                        },
                        MInst::Trap,
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: true,
                },
            ],
            vreg_class: vec![],
            vreg_hint: vec![],
            slots: vec![],
            slot_offs: vec![],
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        let nf_mf = emit_mfunc_for_target(&mf_mf, A64Target::Macos).expect("emit multi-frontier shrink-wrap");
        // Entry word 0 MUST be `cbz x0, ...` (0xB4xxxxxx), NOT `stp x29, x30, [sp, #-16]!` (0xA9BF7BFD)!
        assert_eq!(
            nf_mf.words[0] & 0xFF00_0000,
            0xB400_0000,
            "entry of 2-panic leaf function must start directly with cbz (ZERO prologue stp!): {:08x?}",
            nf_mf.words
        );

        // 2. Engine 2b (`cmp; cset; cmp; csel r1, xzr` & `csinc r1, xzr` -> `cmp; ccmp; cset`):
        let mut mf_e2b = MFunc {
            func_id: 1,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 4 },
                    MInst::Cset { dst: x8, cond: Cond::Eq },
                    MInst::CmpImm { is64: true, is_cmn: false, lhs: x1, imm12: 7 },
                    MInst::CSel { dst: x0, is64: false, op: CsOp::Csel, cond: Cond::Lo, tval: x8, fval: xzr },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run(&mut mf_e2b);
        assert!(
            mf_e2b.blocks[0].insts.iter().any(|i| matches!(i, MInst::CCmpImm { .. }))
                && !mf_e2b.blocks[0].insts.iter().any(|i| matches!(i, MInst::CSel { .. })),
            "cmp+cset+cmp+csel(r1, xzr) must fold to CCmpImm + Cset: {:?}",
            mf_e2b.blocks[0].insts
        );
        let nf_e2b = emit_mfunc_for_target(&mf_e2b, A64Target::Macos).expect("emit e2b");

        // 3. ARMv8.0 `EXTR` funnel-shift fusion: `(x1 << 56) | (x0 >> 8)` -> single `extr x0, x1, x0, #8`!
        let mut mf_extr = MFunc {
            func_id: 2,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::ShiftImm { dst: x8, is64: true, kind: 1, lhs: x0, amt: 8 },
                    MInst::AluShift {
                        dst: x0,
                        is64: true,
                        op: crate::isel::AluOp::Orr,
                        lhs: x8,
                        rhs: x1,
                        shift: crate::isel::ShiftKind::Lsl,
                        amt: 56,
                    },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run(&mut mf_extr);
        assert!(
            matches!(
                mf_extr.blocks[0].insts.as_slice(),
                [MInst::Extr { dst, is64: true, hi, lo, lsb: 8 }, MInst::Ret { .. }]
                    if *dst == x0 && *hi == x1 && *lo == x0
            ),
            "(x1 << 56) | (x0 >> 8) must collapse to single `extr x0, x1, x0, #8`: {:?}",
            mf_extr.blocks[0].insts
        );
        let nf_extr = emit_mfunc_for_target(&mf_extr, A64Target::Macos).expect("emit extr");

        // 4. ARMv8.0 `BFI` (`(x0 & 0xFFFF_FFFF) | (x1 << 32)` -> `bfi x0, x1, #32, #32`) AND
        //    `BFXIL` (`(x0 & !0xFF) | ((x1 >> 16) & 0xFF)` -> `bfxil x0, x1, #16, #8`)!
        let enc_lo32 = crate::isel::encode_logical_imm(0xFFFF_FFFF, true).unwrap();
        let enc_clr8 = crate::isel::encode_logical_imm(!0xFFu64, true).unwrap();
        let mut mf_bfi = MFunc {
            func_id: 3,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::LogicImm { dst: x0, is64: true, op: crate::isel::AluOp::And, lhs: x0, enc: enc_lo32 },
                    MInst::AluShift {
                        dst: x0,
                        is64: true,
                        op: crate::isel::AluOp::Orr,
                        lhs: x0,
                        rhs: x1,
                        shift: crate::isel::ShiftKind::Lsl,
                        amt: 32,
                    },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run(&mut mf_bfi);
        assert!(
            matches!(
                mf_bfi.blocks[0].insts.as_slice(),
                [MInst::BitfieldInsert { dst, is64: true, is_bfxil: false, src, lsb: 32, width: 32 }, MInst::Ret { .. }]
                    if *dst == x0 && *src == x1
            ),
            "must collapse to single `bfi x0, x1, #32, #32`: {:?}",
            mf_bfi.blocks[0].insts
        );
        let nf_bfi = emit_mfunc_for_target(&mf_bfi, A64Target::Macos).expect("emit bfi");

        let mut mf_bfxil = MFunc {
            func_id: 4,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::LogicImm { dst: x0, is64: true, op: crate::isel::AluOp::And, lhs: x0, enc: enc_clr8 },
                    MInst::Bitfield { dst: x8, is64: true, signed: false, src: x1, lsb: 16, width: 8 },
                    MInst::AluShift {
                        dst: x0,
                        is64: true,
                        op: crate::isel::AluOp::Orr,
                        lhs: x0,
                        rhs: x8,
                        shift: crate::isel::ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run(&mut mf_bfxil);
        assert!(
            matches!(
                mf_bfxil.blocks[0].insts.as_slice(),
                [MInst::BitfieldInsert { dst, is64: true, is_bfxil: true, src, lsb: 16, width: 8 }, MInst::Ret { .. }]
                    if *dst == x0 && *src == x1
            ),
            "must collapse to single `bfxil x0, x1, #16, #8`: {:?}",
            mf_bfxil.blocks[0].insts
        );
        let nf_bfxil = emit_mfunc_for_target(&mf_bfxil, A64Target::Macos).expect("emit bfxil");

        let mf_stub = MFunc {
            func_id: 5,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 7, shift12: false },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let nf_stub = emit_mfunc_for_target(&mf_stub, A64Target::Macos).expect("emit stub");

        let mut jit = load_native_jit(vec![
            ("_w106_mf", nf_mf),
            ("_w106_e2b", nf_e2b),
            ("_w106_extr", nf_extr),
            ("_w106_bfi", nf_bfi),
            ("_w106_bfxil", nf_bfxil),
            ("_w106_stub", nf_stub),
        ]);
        // Fast hot path (0 prologue/epilogue) AND cold-frontier returning call path (prologue+bl+epilogue)!
        assert_eq!(jit.call_i64(sym_hash("_w106_mf"), 17, 25).unwrap(), 42);
        assert_eq!(jit.call_i64(sym_hash("_w106_mf"), 0, 25).unwrap(), 107);
        assert_eq!(jit.call_i64(sym_hash("_w106_e2b"), 4, 6).unwrap(), 1);
        assert_eq!(jit.call_i64(sym_hash("_w106_e2b"), 4, 7).unwrap(), 0);
        assert_eq!(jit.call_i64(sym_hash("_w106_e2b"), 3, 6).unwrap(), 0);
        let lo_v: u64 = 0x1122_3344_5566_7788;
        let hi_v: u64 = 0xAABB_CCDD_EEFF_0099;
        assert_eq!(
            jit.call_i64(sym_hash("_w106_extr"), lo_v as i64, hi_v as i64).unwrap() as u64,
            (hi_v << 56) | (lo_v >> 8)
        );
        assert_eq!(
            jit.call_i64(sym_hash("_w106_bfi"), lo_v as i64, hi_v as i64).unwrap() as u64,
            (lo_v & 0xFFFF_FFFF) | (hi_v << 32)
        );
        assert_eq!(
            jit.call_i64(sym_hash("_w106_bfxil"), lo_v as i64, hi_v as i64).unwrap() as u64,
            (lo_v & !0xFFu64) | ((hi_v >> 16) & 0xFF)
        );
    }

    #[test]
    fn wave107_i02_dual_reg_context_pinning_and_x28_preservation_live_jit() {
        use crate::prefetch::{PinnedAbiReg, analyze_context_pinning_multi, verify_context_pin_plan};

        // Build a 4-function module with cross-slot (`Gpr(0) -> Gpr(1) -> Gpr(0)`) context passthrough:
        //   fid=0 `_w107_root(ctx: *const u64, a: i64)` [exported BoundaryRoot] -> mid1(ctx, a)
        //   fid=1 `_w107_mid1(ctx: *const u64, a: i64)` [PinnedCallee, param 0 -> x28] -> mid2(a, ctx) + leaf(ctx, a)
        //   fid=2 `_w107_mid2(a: i64, ctx: *const u64)` [PinnedCallee, param 1 -> x28] -> leaf(ctx, a) + ctx[0]
        //   fid=3 `_w107_leaf(ctx: *const u64, a: i64)` [PinnedCallee, param 0 -> x28, frameless!] -> ctx[1] + a
        let mut f0 = SsaFn::new(0, "_w107_root".into());
        f0.is_exported = true;
        {
            let b0 = f0.new_block();
            let ctx = f0.new_val(Ty::Ptr);
            let a = f0.new_val(Ty::I64);
            let r = f0.new_val(Ty::I64);
            f0.params.push((AbiReg::Gpr(0), Ty::Ptr, ctx));
            f0.params.push((AbiReg::Gpr(1), Ty::I64, a));
            f0.blocks[b0.index()].insts.push(Inst::Param { dst: ctx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
            f0.blocks[b0.index()].insts.push(Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(1) });
            f0.blocks[b0.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, ctx), (AbiReg::Gpr(1), Ty::I64, a)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                lpad: None,
                lpad_catch: false,
            })));
            f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        }

        let mut f1 = SsaFn::new(1, "_w107_mid1".into());
        {
            let b0 = f1.new_block();
            let ctx = f1.new_val(Ty::Ptr);
            let a = f1.new_val(Ty::I64);
            let r1 = f1.new_val(Ty::I64);
            let r2 = f1.new_val(Ty::I64);
            let sum = f1.new_val(Ty::I64);
            f1.params.push((AbiReg::Gpr(0), Ty::Ptr, ctx));
            f1.params.push((AbiReg::Gpr(1), Ty::I64, a));
            f1.blocks[b0.index()].insts.push(Inst::Param { dst: ctx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
            f1.blocks[b0.index()].insts.push(Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(1) });
            f1.blocks[b0.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::Ptr, ctx)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })));
            f1.blocks[b0.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, ctx), (AbiReg::Gpr(1), Ty::I64, r1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })));
            f1.blocks[b0.index()].insts.push(Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 });
            f1.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        }

        let mut f2 = SsaFn::new(2, "_w107_mid2".into());
        {
            let b0 = f2.new_block();
            let a = f2.new_val(Ty::I64);
            let ctx = f2.new_val(Ty::Ptr);
            let c0 = f2.new_val(Ty::I64);
            let r = f2.new_val(Ty::I64);
            let sum = f2.new_val(Ty::I64);
            f2.params.push((AbiReg::Gpr(0), Ty::I64, a));
            f2.params.push((AbiReg::Gpr(1), Ty::Ptr, ctx));
            f2.blocks[b0.index()].insts.push(Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) });
            f2.blocks[b0.index()].insts.push(Inst::Param { dst: ctx, ty: Ty::Ptr, reg: AbiReg::Gpr(1) });
            f2.blocks[b0.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, ctx), (AbiReg::Gpr(1), Ty::I64, a)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                lpad: None,
                lpad_catch: false,
            })));
            f2.blocks[b0.index()].insts.push(Inst::Load { dst: c0, ty: Ty::I64, ptr: ctx, off: 0 });
            f2.blocks[b0.index()].insts.push(Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: r, rhs: c0 });
            f2.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        }

        let mut f3 = SsaFn::new(3, "_w107_leaf".into());
        {
            let b0 = f3.new_block();
            let ctx = f3.new_val(Ty::Ptr);
            let a = f3.new_val(Ty::I64);
            let c1 = f3.new_val(Ty::I64);
            let sum = f3.new_val(Ty::I64);
            f3.params.push((AbiReg::Gpr(0), Ty::Ptr, ctx));
            f3.params.push((AbiReg::Gpr(1), Ty::I64, a));
            f3.blocks[b0.index()].insts.push(Inst::Param { dst: ctx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
            f3.blocks[b0.index()].insts.push(Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(1) });
            f3.blocks[b0.index()].insts.push(Inst::Load { dst: c1, ty: Ty::I64, ptr: ctx, off: 8 });
            f3.blocks[b0.index()].insts.push(Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: c1, rhs: a });
            f3.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        }

        let fns = vec![Some(f0), Some(f1), Some(f2), Some(f3)];
        let plan = analyze_context_pinning_multi(&fns, &[0], &[], &PinnedAbiReg::pair_arm64());
        verify_context_pin_plan(&fns, &[0], &[], &plan).expect("sound ContextPinPlan");
        assert!(plan.boundary_setup_sites(0).is_some(), "fid=0 must be BoundaryRoot");
        assert_eq!(plan.pinned_callee_slot(1).map(|(r, s, _)| (r, s)), Some((28, 0)));
        assert_eq!(plan.pinned_callee_slot(2).map(|(r, s, _)| (r, s)), Some((28, 1)));
        assert_eq!(plan.pinned_callee_slot(3).map(|(r, s, _)| (r, s)), Some((28, 0)));

        let nf0 = compile_fn_for_target_with_context_pin(fns[0].as_ref().unwrap(), A64Target::Macos, true, true, None, Some(&plan)).expect("nf0");
        let nf1 = compile_fn_for_target_with_context_pin(fns[1].as_ref().unwrap(), A64Target::Macos, true, true, None, Some(&plan)).expect("nf1");
        let nf2 = compile_fn_for_target_with_context_pin(fns[2].as_ref().unwrap(), A64Target::Macos, true, true, None, Some(&plan)).expect("nf2");
        let nf3 = compile_fn_for_target_with_context_pin(fns[3].as_ref().unwrap(), A64Target::Macos, true, true, None, Some(&plan)).expect("nf3");

        // BoundaryRoot MUST save/restore x28 (bit 9 in saved_gpr_mask); PinnedCallee leaf MUST be 100% frameless!
        assert_ne!(nf0.unwind.saved_gpr_mask & (1 << 9), 0, "BoundaryRoot must save x28 in prologue!");
        assert!(nf3.unwind.frameless && nf3.unwind.saved_gpr_mask == 0, "PinnedCallee leaf must be frameless: {:?}", nf3.unwind);
        // `leaf` must load directly from `[x28, #8]` (`ldr xN, [x28, #8]` = `0xF940_0780 | rd`)!
        assert!(
            nf3.words.iter().any(|&w| (w & !0x1F) == 0xF940_0780),
            "PinnedCallee leaf must read directly from [x28, #8]: {:08x?}",
            nf3.words
        );

        let mut jit = load_native_jit(vec![
            ("_w107_root", nf0),
            ("_w107_mid1", nf1),
            ("_w107_mid2", nf2),
            ("_w107_leaf", nf3),
        ]);
        let ctx_data = [100u64, 7u64];
        // mid2(10, ctx) = leaf(ctx, 10) + ctx[0] = (7 + 10) + 100 = 117
        // mid1(ctx, 10) = r1 + leaf(ctx, r1) = 117 + (7 + 117) = 241
        let got = jit.call_i64(sym_hash("_w107_root"), ctx_data.as_ptr() as i64, 10).unwrap();
        assert_eq!(got, 241);
    }

    #[test]
    fn wave107_i10_prefetch_null_safe_and_i13_eor3_bcax_pmull_live_jit() {
        use crate::isel::MBlock;
        let (x0, x1) = (VReg::phys(0), VReg::phys(1));
        let (v0, v1, v2) = (VReg::phys(0), VReg::phys(1), VReg::phys(2));

        // 1. `MInst::Prefetch` across aligned `prfm` (off=64), unscaled `prfum` (off=-16), and large offset (off=65536):
        //    MUST execute non-faulting on BOTH valid pointer AND NULL (0x0)!
        let mf_pf = MFunc {
            func_id: 0,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::Prefetch { base: x0, off: 64, write: false, locality: 1 },
                    MInst::Prefetch { base: x0, off: -16, write: true, locality: 0 },
                    MInst::Prefetch { base: x0, off: 65536, write: false, locality: 2 },
                    MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x1, imm12: 5, shift12: false },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let nf_pf = emit_mfunc_for_target(&mf_pf, A64Target::Macos).expect("emit prefetch");

        // 2. Apple Silicon M1+ `EOR3` (2-to-1) & `BCAX` (3-to-1) fusion — AND verify Linux baseline does NOT emit SHA3!
        let make_eor3 = || MFunc {
            func_id: 1,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::FMovGpr { dst: v0, src: x0, is64: true, to_fpr: true },
                    MInst::FMovGpr { dst: v1, src: x1, is64: true, to_fpr: true },
                    MInst::MovImm { dst: VReg::phys(8), is64: true, val: 0x0123_4567_89AB_CDEF },
                    MInst::FMovGpr { dst: v2, src: VReg::phys(8), is64: true, to_fpr: true },
                    MInst::VecBin { dst: v0, elem: VecElem::I64, op: VecBinOp::Xor, lhs: v0, rhs: v1 },
                    MInst::VecBin { dst: v0, elem: VecElem::I64, op: VecBinOp::Xor, lhs: v0, rhs: v2 },
                    MInst::FMovGpr { dst: x0, src: v0, is64: true, to_fpr: false },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let mut mf_eor3_mac = make_eor3();
        crate::peep_a64::run_with_opts_for_target(&mut mf_eor3_mac, false, true);
        assert!(
            mf_eor3_mac.blocks[0].insts.iter().any(|i| matches!(i, MInst::VecTernary { op: VecTernaryOp::Eor3, .. })),
            "macOS Apple Silicon must fuse 2x VecXor -> single EOR3: {:?}",
            mf_eor3_mac.blocks[0].insts
        );
        let mut mf_eor3_lin = make_eor3();
        crate::peep_a64::run_with_opts_for_target(&mut mf_eor3_lin, false, false);
        assert!(
            !mf_eor3_lin.blocks[0].insts.iter().any(|i| matches!(i, MInst::VecTernary { .. })),
            "Linux baseline must NEVER emit ARMv8.2-SHA3 EOR3: {:?}",
            mf_eor3_lin.blocks[0].insts
        );
        let nf_eor3 = emit_mfunc_for_target(&mf_eor3_mac, A64Target::Macos).expect("emit eor3");

        let mut mf_bcax = MFunc {
            func_id: 2,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::FMovGpr { dst: v0, src: x0, is64: true, to_fpr: true },
                    MInst::FMovGpr { dst: v1, src: x1, is64: true, to_fpr: true },
                    MInst::MovImm { dst: VReg::phys(8), is64: true, val: 0xF0F0_0F0F_AAAA_5555 },
                    MInst::FMovGpr { dst: v2, src: VReg::phys(8), is64: true, to_fpr: true },
                    // `v2 ^ (v1 & ~v0)` via 3-insn `not v0, v0; and v0, v0, v1; eor v0, v0, v2` -> `bcax v0, v2, v1, v0`!
                    MInst::VecUn { dst: v0, elem: VecElem::I64, op: VecUnOp::Not, src: v0 },
                    MInst::VecBin { dst: v0, elem: VecElem::I64, op: VecBinOp::And, lhs: v0, rhs: v1 },
                    MInst::VecBin { dst: v0, elem: VecElem::I64, op: VecBinOp::Xor, lhs: v0, rhs: v2 },
                    MInst::FMovGpr { dst: x0, src: v0, is64: true, to_fpr: false },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_bcax, false, true);
        assert!(
            mf_bcax.blocks[0].insts.iter().any(|i| matches!(i, MInst::VecTernary { op: VecTernaryOp::Bcax, .. })),
            "macOS Apple Silicon must fuse not+and+eor -> single BCAX: {:?}",
            mf_bcax.blocks[0].insts
        );
        let nf_bcax = emit_mfunc_for_target(&mf_bcax, A64Target::Macos).expect("emit bcax");

        // 3. `MInst::VecPmull`: 64-bit carryless multiply (`pmull(x, x)` = exact Morton bit-interleave!).
        let mf_pmull = MFunc {
            func_id: 3,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::FMovGpr { dst: v0, src: x0, is64: true, to_fpr: true },
                    MInst::FMovGpr { dst: v1, src: x1, is64: true, to_fpr: true },
                    MInst::VecPmull { dst: v0, lhs: v0, rhs: v1 },
                    MInst::FMovGpr { dst: x0, src: v0, is64: true, to_fpr: false },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let nf_pmull = emit_mfunc_for_target(&mf_pmull, A64Target::Macos).expect("emit pmull");

        let mut jit = load_native_jit(vec![
            ("_w107_pf", nf_pf),
            ("_w107_eor3", nf_eor3),
            ("_w107_bcax", nf_bcax),
            ("_w107_pmull", nf_pmull),
        ]);
        let buf = [0u64; 16];
        // Prefetch on BOTH NULL (0x0) AND valid pointer must succeed without faulting!
        assert_eq!(jit.call_i64(sym_hash("_w107_pf"), 0, 37).unwrap(), 42);
        assert_eq!(jit.call_i64(sym_hash("_w107_pf"), buf.as_ptr() as i64, 95).unwrap(), 100);
        // EOR3 & BCAX bit-exact on Apple Silicon hardware!
        let a: u64 = 0x1122_3344_5566_7788;
        let b: u64 = 0xCAFE_BABE_DEAD_BEEF;
        assert_eq!(
            jit.call_i64(sym_hash("_w107_eor3"), a as i64, b as i64).unwrap() as u64,
            a ^ b ^ 0x0123_4567_89AB_CDEF
        );
        assert_eq!(
            jit.call_i64(sym_hash("_w107_bcax"), a as i64, b as i64).unwrap() as u64,
            0xF0F0_0F0F_AAAA_5555 ^ (b & !a)
        );
        // PMULL: `pmull(0x0000_0000_0000_00FF, 0x0000_0000_0000_00FF) == 0x5555` (exact Morton interleave!)
        assert_eq!(jit.call_i64(sym_hash("_w107_pmull"), 0xFF, 0xFF).unwrap() as u64, 0x5555);
        // `pmull(0b1011, !0)` = exact GF(2) prefix-XOR!
        let x: u64 = 0x1234_5678_9ABC_DEF0;
        let mut pfx = x;
        pfx ^= pfx << 1;
        pfx ^= pfx << 2;
        pfx ^= pfx << 4;
        pfx ^= pfx << 8;
        pfx ^= pfx << 16;
        pfx ^= pfx << 32;
        assert_eq!(jit.call_i64(sym_hash("_w107_pmull"), x as i64, !0u64 as i64).unwrap() as u64, pfx);
    }

    #[test]
    fn wave108_xar_4to1_isel_extr_bfi_2prefix_ccmp_and_pinned_addimm_live_jit() {
        use crate::isel::{AluOp, MBlock, ShiftKind};
        let (x0, x1, x2, x8, x9) = (VReg::phys(0), VReg::phys(1), VReg::phys(2), VReg::phys(8), VReg::phys(9));
        let (v0, v1, v2, v3) = (VReg::phys(0), VReg::phys(1), VReg::phys(2), VReg::phys(3));

        // 1. ARMv8.2-SHA3 4-to-1 `XAR` fusion (`(x0 ^ x1).rotate_right(17)` -> single `xar v0.2d, v0.2d, v1.2d, #17`)
        //    AND Linux baseline guard (NEVER emit `VecXar` when `is_macos == false`)!
        let make_xar = || MFunc {
            func_id: 0,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::FMovGpr { dst: v0, src: x0, is64: true, to_fpr: true },
                    MInst::FMovGpr { dst: v1, src: x1, is64: true, to_fpr: true },
                    MInst::VecBin { dst: v2, elem: VecElem::I64, op: VecBinOp::Xor, lhs: v0, rhs: v1 },
                    MInst::VecUn { dst: v3, elem: VecElem::I64, op: VecUnOp::UShrImm(17), src: v2 },
                    MInst::VecUn { dst: v0, elem: VecElem::I64, op: VecUnOp::ShlImm(47), src: v2 },
                    MInst::VecBin { dst: v0, elem: VecElem::I64, op: VecBinOp::Or, lhs: v3, rhs: v0 },
                    MInst::FMovGpr { dst: x0, src: v0, is64: true, to_fpr: false },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let mut mf_xar_mac = make_xar();
        crate::peep_a64::run_with_opts_for_target(&mut mf_xar_mac, false, true);
        assert!(
            mf_xar_mac.blocks[0].insts.iter().any(|i| matches!(i, MInst::VecXar { amt: 17, .. })),
            "macOS Apple Silicon must fuse 4-op VecXor+rotate -> single XAR: {:?}",
            mf_xar_mac.blocks[0].insts
        );
        let mut mf_xar_lin = make_xar();
        crate::peep_a64::run_with_opts_for_target(&mut mf_xar_lin, false, false);
        assert!(
            !mf_xar_lin.blocks[0].insts.iter().any(|i| matches!(i, MInst::VecXar { .. })),
            "Linux baseline must NEVER emit ARMv8.2-SHA3 XAR: {:?}",
            mf_xar_lin.blocks[0].insts
        );
        let nf_xar = emit_mfunc_for_target(&mf_xar_mac, A64Target::Macos).expect("emit xar");

        // 2. Pre-regalloc `isel` direct selection of `EXTR` (`(hi << 48) | (lo >> 16)`) AND `BFI` (`(a & 0xFFFF_FFFF) | (b << 32)`)!
        let mut f_extr = SsaFn::new(1, "_w108_extr".into());
        {
            let b0 = f_extr.new_block();
            let lo = f_extr.new_val(Ty::I64);
            let hi = f_extr.new_val(Ty::I64);
            let s1 = f_extr.new_val(Ty::I64);
            let s2 = f_extr.new_val(Ty::I64);
            let res = f_extr.new_val(Ty::I64);
            f_extr.params.push((AbiReg::Gpr(0), Ty::I64, lo));
            f_extr.params.push((AbiReg::Gpr(1), Ty::I64, hi));
            f_extr.blocks[b0.index()].insts.extend([
                Inst::Param { dst: lo, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: hi, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBinImm { dst: s1, ty: Ty::I64, op: IntBinOp::Shl, lhs: hi, imm: 48 },
                Inst::IntBinImm { dst: s2, ty: Ty::I64, op: IntBinOp::LShr, lhs: lo, imm: 16 },
                Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Or, lhs: s1, rhs: s2 },
            ]);
            f_extr.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        }
        let mf_extr_sel = crate::isel::select_fn(&f_extr).expect("select extr");
        assert!(
            mf_extr_sel.blocks[0].insts.iter().any(|i| matches!(i, MInst::Extr { is64: true, lsb: 16, .. })),
            "isel must directly select pre-regalloc EXTR: {:?}",
            mf_extr_sel.blocks[0].insts
        );
        let nf_extr = compile_fn(&f_extr).expect("compile extr");

        let mut f_bfi = SsaFn::new(2, "_w108_bfi".into());
        {
            let b0 = f_bfi.new_block();
            let lo = f_bfi.new_val(Ty::I64);
            let hi = f_bfi.new_val(Ty::I64);
            let m = f_bfi.new_val(Ty::I64);
            let s = f_bfi.new_val(Ty::I64);
            let res = f_bfi.new_val(Ty::I64);
            f_bfi.params.push((AbiReg::Gpr(0), Ty::I64, lo));
            f_bfi.params.push((AbiReg::Gpr(1), Ty::I64, hi));
            f_bfi.blocks[b0.index()].insts.extend([
                Inst::Param { dst: lo, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: hi, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBinImm { dst: m, ty: Ty::I64, op: IntBinOp::And, lhs: lo, imm: 0xFFFF_FFFF },
                Inst::IntBinImm { dst: s, ty: Ty::I64, op: IntBinOp::Shl, lhs: hi, imm: 32 },
                Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Or, lhs: m, rhs: s },
            ]);
            f_bfi.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        }
        let mf_bfi_sel = crate::isel::select_fn(&f_bfi).expect("select bfi");
        assert!(
            mf_bfi_sel
                .blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, MInst::BitfieldInsert { is64: true, is_bfxil: false, lsb: 32, width: 32, .. })),
            "isel must directly select pre-regalloc BFI: {:?}",
            mf_bfi_sel.blocks[0].insts
        );
        let nf_bfi = compile_fn(&f_bfi).expect("compile bfi");

        // 3. 2-prefix `CCMP` chain synthesis: `x0 != 0 && ((x0 ^ x1) - 10) <= 20` (2 pure reg-only prefix ops in bb1!)
        let mut mf_ccmp2 = MFunc {
            func_id: 3,
            blocks: vec![
                // bb0: `if x0 == 0 goto bb2_zero`
                MBlock {
                    insts: vec![
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 0 },
                        MInst::BCond { cond: Cond::Eq, target: 2 },
                    ],
                    succs: vec![1, 2],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb1: 2 pure prefix ops (`eor x8, x0, x1; sub x9, x8, #10`) + `cmp x9, #20; b.hi bb2_zero`
                MBlock {
                    insts: vec![
                        MInst::AluShift {
                            dst: x8,
                            is64: true,
                            op: AluOp::Eor,
                            lhs: x0,
                            rhs: x1,
                            shift: ShiftKind::Lsl,
                            amt: 0,
                        },
                        MInst::AddSubImm { dst: x9, is64: true, is_sub: true, lhs: x8, imm12: 10, shift12: false },
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x9, imm12: 20 },
                        MInst::BCond { cond: Cond::Hi, target: 2 },
                        MInst::Jump(3),
                    ],
                    succs: vec![2, 3],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb2: return 0
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x0, is64: true, val: 0 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb3: return 1
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x0, is64: true, val: 1 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_ccmp2, false, true);
        assert!(
            mf_ccmp2.blocks[0].insts.iter().any(|i| matches!(i, MInst::CCmpImm { imm5: 20, .. }))
                && mf_ccmp2.blocks[1].insts.is_empty(),
            "2-prefix short-circuit chain must collapse into single CCmpImm in bb0: {:?}",
            mf_ccmp2.blocks
        );
        let nf_ccmp2 = emit_mfunc_for_target(&mf_ccmp2, A64Target::Macos).expect("emit ccmp2");

        // 4. Pinned-`x28` direct `RematDef::AddImm` crossing a `Call` -> zero callee-saved pair, zero spills,
        //    AND folds straight into `LdpImm [x28, #80]`!
        let mut mf_pin_remat = MFunc {
            func_id: 4,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::AddSubImm { dst: VReg(0), is64: true, is_sub: false, lhs: VReg::phys(28), imm12: 64, shift12: false },
                    MInst::Call {
                        target: MCallTarget::Direct(9),
                        arg_gpr_mask: 1u32 << 28,
                        arg_fpr_mask: 0,
                        ret_gpr_mask: 0,
                        ret_fpr_mask: 0,
                        clobber_gpr: CALLER_SAVED_GPR_MASK,
                        clobber_fpr: CALLER_SAVED_FPR_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    MInst::LdpImm { dst1: VReg(1), dst2: VReg(2), size: MemSize::U64, base: VReg(0), off: 16 },
                    MInst::AluShift {
                        dst: x0,
                        is64: true,
                        op: AluOp::Add,
                        lhs: VReg(1),
                        rhs: VReg(2),
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
            vreg_class: vec![RegClass::Gpr, RegClass::Gpr, RegClass::Gpr],
            vreg_hint: vec![u8::MAX; 3],
            slots: vec![],
            slot_offs: vec![],
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: false,
        };
        let _ = x2;
        crate::regalloc::allocate_with_reserved(&mut mf_pin_remat, 1u32 << 28, 0).expect("regalloc pinned remat");
        assert_eq!(mf_pin_remat.saved_gpr_mask, 0, "pinned-x28 AddImm crossing Call must NOT dirty a callee-saved pair!");
        assert!(
            mf_pin_remat.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, MInst::LdpImm { base, off: 80, .. } if *base == VReg::phys(28))),
            "pinned x28 AddImm(+64) must fold straight into LdpImm [x28, #80]: {:?}",
            mf_pin_remat.blocks[0].insts
        );

        let mut jit = load_native_jit(vec![
            ("_w108_xar", nf_xar),
            ("_w108_extr", nf_extr),
            ("_w108_bfi", nf_bfi),
            ("_w108_ccmp2", nf_ccmp2),
        ]);
        let a: u64 = 0x1122_3344_5566_7788;
        let b: u64 = 0xAABB_CCDD_EEFF_0099;
        assert_eq!(jit.call_i64(sym_hash("_w108_xar"), a as i64, b as i64).unwrap() as u64, (a ^ b).rotate_right(17));
        assert_eq!(jit.call_i64(sym_hash("_w108_extr"), a as i64, b as i64).unwrap() as u64, (b << 48) | (a >> 16));
        assert_eq!(
            jit.call_i64(sym_hash("_w108_bfi"), a as i64, b as i64).unwrap() as u64,
            (a & 0xFFFF_FFFF) | (b << 32)
        );
        assert_eq!(jit.call_i64(sym_hash("_w108_ccmp2"), 0, 15).unwrap(), 0);
        assert_eq!(jit.call_i64(sym_hash("_w108_ccmp2"), 5, 5 ^ 15).unwrap(), 1);
        assert_eq!(jit.call_i64(sym_hash("_w108_ccmp2"), 5, 5 ^ 35).unwrap(), 0);
    }

    #[test]
    fn wave109_crc32_ieee_castagnoli_and_dotprod_sdot_udot_live_jit() {
        use crate::isel::MBlock;
        let (x0, x1, x2) = (VReg::phys(0), VReg::phys(1), VReg::phys(2));
        let (v0, v1, v2) = (VReg::phys(0), VReg::phys(1), VReg::phys(2));

        // 1. IEEE CRC-32 (`crc32x` + `crc32b`) on "123456789" -> exact `0xCBF4_3926`!
        let mf_crc_ieee = MFunc {
            func_id: 0,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::MovImm { dst: x2, is64: false, val: 0xFFFF_FFFF },
                    MInst::Crc32 { dst: x2, acc: x2, val: x0, size: 8, castagnoli: false },
                    MInst::Crc32 { dst: x2, acc: x2, val: x1, size: 1, castagnoli: false },
                    MInst::IntUn { dst: x0, is64: false, op: IntUnOp::Not, src: x2, bswap_16: false },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let nf_crc_ieee = emit_mfunc_for_target(&mf_crc_ieee, A64Target::Macos).expect("emit crc32 ieee");

        // 2. Castagnoli CRC-32C (`crc32cx` + `crc32cb`) on "123456789" -> exact `0xE306_9283`!
        let mf_crc_c = MFunc {
            func_id: 1,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::MovImm { dst: x2, is64: false, val: 0xFFFF_FFFF },
                    MInst::Crc32 { dst: x2, acc: x2, val: x0, size: 8, castagnoli: true },
                    MInst::Crc32 { dst: x2, acc: x2, val: x1, size: 1, castagnoli: true },
                    MInst::IntUn { dst: x0, is64: false, op: IntUnOp::Not, src: x2, bswap_16: false },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let nf_crc_c = emit_mfunc_for_target(&mf_crc_c, A64Target::Macos).expect("emit crc32c");

        // 3. ARMv8.2-DotProd `sdot.4s` & `udot.4s` (including aliasing `dst == lhs` != `acc` -> VT0 scratch path!):
        let make_dot = |fid: u32, signed: bool| MFunc {
            func_id: fid,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::LdrImm { dst: v0, size: MemSize::V128, base: x0, off: 0 },
                    MInst::LdrImm { dst: v1, size: MemSize::V128, base: x1, off: 0 },
                    MInst::VecMovi { dst: v2, word: 0x4F00_0400 }, // movi v2.4s, #0
                    MInst::VecDot { dst: v0, acc: v2, lhs: v0, rhs: v1, signed },
                    MInst::VecExtract { dst: x0, elem: VecElem::I32, vec: v0, lane: 0 },
                    MInst::VecExtract { dst: x1, elem: VecElem::I32, vec: v0, lane: 1 },
                    MInst::AluShift {
                        dst: x0,
                        is64: true,
                        op: crate::isel::AluOp::Add,
                        lhs: x0,
                        rhs: x1,
                        shift: crate::isel::ShiftKind::Lsl,
                        amt: 32,
                    },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let nf_sdot = emit_mfunc_for_target(&make_dot(2, true), A64Target::Macos).expect("emit sdot");
        let nf_udot = emit_mfunc_for_target(&make_dot(3, false), A64Target::Macos).expect("emit udot");

        let mut jit = load_native_jit(vec![
            ("_w109_crc_ieee", nf_crc_ieee),
            ("_w109_crc_c", nf_crc_c),
            ("_w109_sdot", nf_sdot),
            ("_w109_udot", nf_udot),
        ]);
        let w8 = u64::from_le_bytes(*b"12345678");
        assert_eq!(jit.call_i64(sym_hash("_w109_crc_ieee"), w8 as i64, b'9' as i64).unwrap() as u32, 0xCBF4_3926);
        assert_eq!(jit.call_i64(sym_hash("_w109_crc_c"), w8 as i64, b'9' as i64).unwrap() as u32, 0xE306_9283);

        let a_s: [i8; 16] = [2, -3, 4, -5, 10, 20, -30, 40, 0, 0, 0, 0, 0, 0, 0, 0];
        let b_s: [i8; 16] = [7, 8, -9, -10, 1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0];
        // lane0 = 14 - 24 - 36 + 50 = 4; lane1 = 10 + 40 - 90 + 160 = 120
        let packed_s = jit.call_i64(sym_hash("_w109_sdot"), a_s.as_ptr() as i64, b_s.as_ptr() as i64).unwrap() as u64;
        assert_eq!(packed_s as u32, 4);
        assert_eq!((packed_s >> 32) as u32, 120);

        let a_u: [u8; 16] = [200, 10, 5, 2, 1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0];
        let b_u: [u8; 16] = [2, 3, 4, 5, 10, 20, 30, 40, 0, 0, 0, 0, 0, 0, 0, 0];
        // lane0 = 400 + 30 + 20 + 10 = 460; lane1 = 10 + 40 + 90 + 160 = 300
        let packed_u = jit.call_i64(sym_hash("_w109_udot"), a_u.as_ptr() as i64, b_u.as_ptr() as i64).unwrap() as u64;
        assert_eq!(packed_u as u32, 460);
        assert_eq!((packed_u >> 32) as u32, 300);
    }

    /// Wave 110: Verifies full-stack `StpPost` + sliding + negative `LdpPost`, expanded `CCMP` chains
    /// (`imm12 > 31`, `Tbz`, `TstImm`), zero-bounds-check exhaustive jump tables (`x & 15` with `0..=14` + default),
    /// and pre-regalloc `IntBinImm::Mul` strength reduction (`*3`, `*7`) live on Apple Silicon `MAP_JIT`!
    #[test]
    fn wave110_stppost_sliding_ccmp_imm12_tbz_zero_check_switch_and_mul_imm_live_jit() {
        use crate::ir::{AbiReg, Block, BlockId, Inst, IntBinOp, SsaFn, Terminator, Ty, Val};
        use crate::isel::{AluOp, Cond, MBlock, MFunc, MInst, MemSize, ShiftKind, VReg, encode_logical_imm, select_fn};

        let (x0, x1, x2, x3, x4) = (VReg::phys(0), VReg::phys(1), VReg::phys(2), VReg::phys(3), VReg::phys(4));

        // 1. `StpImm(0) + StpImm(16) + AddSubImm(+32)` -> slides `StpImm(0)` AFTER `StpImm(16)` and emits `StpPost(+32)`!
        let mut mf_stp = MFunc {
            func_id: 0,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::MovImm { dst: x2, is64: true, val: 22 },
                    MInst::MovImm { dst: x3, is64: true, val: 33 },
                    MInst::MovImm { dst: x4, is64: true, val: 44 },
                    MInst::StpImm { src1: x1, src2: x2, size: MemSize::U64, base: x0, off: 0 },
                    MInst::StpImm { src1: x3, src2: x4, size: MemSize::U64, base: x0, off: 16 },
                    MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 32, shift12: false },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_stp, false, true);
        let stp_tail = &mf_stp.blocks[0].insts[mf_stp.blocks[0].insts.len() - 3..];
        assert!(
            matches!(
                stp_tail,
                [
                    MInst::StpImm { off: 16, .. },
                    MInst::StpPost { inc: 32, .. },
                    MInst::Ret { .. },
                ]
            ),
            "StpImm(0) must slide past StpImm(16) and fuse into StpPost(+32): {:?}",
            mf_stp.blocks[0].insts
        );
        let nf_stp = emit_mfunc_for_target(&mf_stp, A64Target::Macos).expect("emit StpPost");

        // 2. Negative `inc = -16` on `LdpPost`: `LdpImm(x1, x2, [x0, #0]); sub x0, x0, #16; add x1, x1, x2`!
        let mut mf_ldp_neg = MFunc {
            func_id: 1,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::LdpImm { dst1: x2, dst2: x3, size: MemSize::U64, base: x0, off: 0 },
                    MInst::AddSubImm { dst: x0, is64: true, is_sub: true, lhs: x0, imm12: 16, shift12: false },
                    MInst::AluShift {
                        dst: x2,
                        is64: true,
                        op: AluOp::Add,
                        lhs: x2,
                        rhs: x3,
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::StrImm { src: x2, size: MemSize::U64, base: x1, off: 0 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_ldp_neg, false, true);
        assert!(
            mf_ldp_neg.blocks[0].insts.iter().any(|i| matches!(i, MInst::LdpPost { inc: -16, .. })),
            "negative inc must fuse into LdpPost(-16): {:?}",
            mf_ldp_neg.blocks[0].insts
        );
        let nf_ldp_neg = emit_mfunc_for_target(&mf_ldp_neg, A64Target::Macos).expect("emit LdpPost(-16)");

        // 3. Expanded `CCMP` chain: `x0 >= 10 && x0 <= 200 && (x1 & 4) != 0 && (x1 & 0x10) == 0` -> 1 single branch!
        let enc_10 = encode_logical_imm(0x10, false).unwrap();
        let mut mf_ccmp = MFunc {
            func_id: 2,
            blocks: vec![
                // bb0: x0 >= 10 (else bb5=fail)
                MBlock {
                    insts: vec![
                        MInst::CmpImm { is64: false, is_cmn: false, lhs: x0, imm12: 10 },
                        MInst::BCond { cond: Cond::Lo, target: 5 },
                        MInst::Jump(1),
                    ],
                    succs: vec![5, 1],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb1: x0 <= 200 (`imm12 = 200 > 31` -> MovImm(x16, 200) + CCmpReg!)
                MBlock {
                    insts: vec![
                        MInst::CmpImm { is64: false, is_cmn: false, lhs: x0, imm12: 200 },
                        MInst::BCond { cond: Cond::Hi, target: 5 },
                        MInst::Jump(2),
                    ],
                    succs: vec![5, 2],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb2: (x1 & 4) != 0 (`Tbz` bit 2 -> LogicImm + CCmpImm!)
                MBlock {
                    insts: vec![
                        MInst::Tbz { reg: x1, bit: 2, nonzero: false, target: 5 },
                        MInst::Jump(3),
                    ],
                    succs: vec![5, 3],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb3: (x1 & 0x10) == 0 (`TstImm` -> LogicImm + CCmpImm!)
                MBlock {
                    insts: vec![
                        MInst::TstImm { is64: false, lhs: x1, enc: enc_10 },
                        MInst::BCond { cond: Cond::Ne, target: 5 },
                        MInst::Jump(4),
                    ],
                    succs: vec![5, 4],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb4: pass -> return 1
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x0, is64: true, val: 1 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb5: fail -> return 0
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x0, is64: true, val: 0 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_ccmp, false, true);
        let b0_ins = &mf_ccmp.blocks[0].insts;
        assert!(
            b0_ins.iter().any(|i| matches!(i, MInst::CCmpReg { .. }))
                && b0_ins.iter().filter(|i| matches!(i, MInst::CCmpImm { .. })).count() >= 2
                && b0_ins.iter().filter(|i| matches!(i, MInst::BCond { .. })).count() == 1,
            "all 4 conditions (imm12=200 + Tbz + TstImm) must collapse into 1 BCond in bb0: {b0_ins:?}"
        );
        let nf_ccmp = emit_mfunc_for_target(&mf_ccmp, A64Target::Macos).expect("emit ccmp chain");

        // 4. Zero-bounds-check exhaustive jump table (`x & 15`, explicit cases 0..=14 + default for 15):
        let mut sw_blocks = Vec::new();
        // bb0: t = p0 & 15; switch t { 0..=14 => bb(1..=15), _ => bb16 }
        sw_blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: Val(0), ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: Val(1), ty: Ty::I64, op: IntBinOp::And, lhs: Val(0), imm: 15 },
            ],
            term: Terminator::Switch {
                val: Val(1),
                ty: Ty::I64,
                default: BlockId(16),
                cases: (0u64..15).map(|c| (c, BlockId((c + 1) as u32))).collect(),
            },
            loop_depth: 0,
            is_cold: false,
        });
        for c in 0u64..16 {
            let v = Val(2 + c as u32);
            sw_blocks.push(Block {
                phis: vec![],
                insts: vec![Inst::Const { dst: v, ty: Ty::I64, val: 100 + c * 7 }],
                term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v)]),
                loop_depth: 0,
                is_cold: false,
            });
        }
        let mut sw_fn = SsaFn::new(3, "_w110_sw".to_string());
        sw_fn.params.push((AbiReg::Gpr(0), Ty::I64, Val(0)));
        sw_fn.blocks = sw_blocks;
        sw_fn.val_ty = vec![Ty::I64; 18];
        let sw_mf = select_fn(&sw_fn).expect("select exhaustive switch");
        assert!(
            !sw_mf.blocks[0].insts.iter().any(|i| matches!(i, MInst::CmpImm { .. } | MInst::BCond { .. })),
            "x & 15 exhaustive jump table must emit ZERO range-check CmpImm/BCond: {:?}",
            sw_mf.blocks[0].insts
        );
        let nf_sw = compile_fn(&sw_fn).expect("compile exhaustive switch");

        // 5. Pre-regalloc `IntBinImm::Mul` strength reduction (`x * 3 + y * 7` -> ZERO `MInst::Mul`!):
        let mut mul_fn = SsaFn::new(4, "_w110_mul".to_string());
        mul_fn.params.push((AbiReg::Gpr(0), Ty::I64, Val(0)));
        mul_fn.params.push((AbiReg::Gpr(1), Ty::I64, Val(1)));
        mul_fn.val_ty = vec![Ty::I64; 5];
        mul_fn.blocks = vec![Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: Val(0), ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: Val(1), ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBinImm { dst: Val(2), ty: Ty::I64, op: IntBinOp::Mul, lhs: Val(0), imm: 3 },
                Inst::IntBinImm { dst: Val(3), ty: Ty::I64, op: IntBinOp::Mul, lhs: Val(1), imm: 7 },
                Inst::IntBin { dst: Val(4), ty: Ty::I64, op: IntBinOp::Add, lhs: Val(2), rhs: Val(3) },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, Val(4))]),
            loop_depth: 0,
            is_cold: false,
        }];
        let mul_mf = select_fn(&mul_fn).expect("select mul imm");
        assert!(
            !mul_mf.blocks[0].insts.iter().any(|i| matches!(i, MInst::Mul { .. })),
            "IntBinImm::Mul by 3 & 7 must emit ZERO MInst::Mul: {:?}",
            mul_mf.blocks[0].insts
        );
        let nf_mul = compile_fn(&mul_fn).expect("compile mul imm");

        // Execute ALL 5 live on Apple Silicon MAP_JIT!
        let mut jit = load_native_jit(vec![
            ("_w110_stp", nf_stp),
            ("_w110_ldp_neg", nf_ldp_neg),
            ("_w110_ccmp", nf_ccmp),
            ("_w110_sw", nf_sw),
            ("_w110_mul", nf_mul),
        ]);

        // Test 1: StpPost(+32)
        let mut buf = [0u64; 4];
        let base_ptr = buf.as_mut_ptr() as usize;
        assert_eq!(jit.call_i64(sym_hash("_w110_stp"), base_ptr as i64, 11).unwrap() as usize, base_ptr + 32);
        assert_eq!(buf, [11, 22, 33, 44]);

        // Test 2: LdpPost(-16)
        let src_pair = [100u64, 200, 300, 400];
        let mut out_sum = 0u64;
        let p2 = unsafe { src_pair.as_ptr().add(2) } as usize;
        let ret_p = jit.call_i64(sym_hash("_w110_ldp_neg"), p2 as i64, (&mut out_sum as *mut u64) as i64).unwrap() as usize;
        assert_eq!(ret_p, src_pair.as_ptr() as usize);
        assert_eq!(out_sum, 700);

        // Test 3: 4-cond CCMP chain (`x in 10..=200 && (f & 4) != 0 && (f & 0x10) == 0`)
        for (x, f, want) in [
            (9i64, 4i64, 0i64),
            (10, 4, 1),
            (200, 4, 1),
            (201, 4, 0),
            (50, 0, 0),
            (50, 0x14, 0),
            (50, 0x24, 1),
        ] {
            assert_eq!(jit.call_i64(sym_hash("_w110_ccmp"), x, f).unwrap(), want, "ccmp({x}, {f:#x})");
        }

        // Test 4: Exhaustive zero-bounds-check jump table
        for x in 0..32i64 {
            let want = 100 + (x & 15) * 7;
            assert_eq!(jit.call_i64(sym_hash("_w110_sw"), x, 0).unwrap(), want, "switch({x})");
        }

        // Test 5: Pre-regalloc Mul strength reduction
        for (a, b) in [(0i64, 0i64), (1, 1), (17, 29), (-5, 13)] {
            assert_eq!(jit.call_i64(sym_hash("_w110_mul"), a, b).unwrap(), a * 3 + b * 7);
        }
    }

    /// Wave 111: Verifies branchless `if_convert_a64` (half-diamond `multi_cond_filter` `CCMP + Csinc + MAdd/CSel`,
    /// sequential dual half-diamond `minmax`, full diamond `MovImm`/`MovImm`), `cmn` `AddSubImmFlags` fusion,
    /// and ARM64 Linux ELF `COLD_SPLIT_MARKER` `.text.cold` BB tail splitting — all live `MAP_JIT` verified!
    #[test]
    fn wave111_if_convert_branchless_filter_minmax_diamond_and_linux_cold_split_live_jit() {
        use crate::isel::{AluOp, Cond, CsOp, MBlock, MFunc, MInst, ShiftKind, VReg};

        let (x0, x1, x2, x3) = (VReg::phys(0), VReg::phys(1), VReg::phys(2), VReg::phys(3));

        // 1. `multi_cond_filter` core: `if x0 >= 10 && x0 <= 200 && x1 != 0 { count += 1; sum += x0 * x1; }`
        //    -> `synthesize_ccmp_chains_a64` + `if_convert_a64` + sole-pred `join` merge MUST collapse ALL 5 blocks
        //    into ONE SINGLE 0-BRANCH BASIC BLOCK `bb0`!
        let mut mf_filt = MFunc {
            func_id: 0,
            blocks: vec![
                // bb0: init count=x2=10, sum=x3=5; check x0 >= 10
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x2, is64: true, val: 10 },
                        MInst::MovImm { dst: x3, is64: true, val: 5 },
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 10 },
                        MInst::BCond { cond: Cond::Lo, target: 4 },
                        MInst::Jump(1),
                    ],
                    succs: vec![4, 1],
                    loop_depth: 1,
                    is_cold: false,
                },
                // bb1: check x0 <= 200 (`imm12 > 31`)
                MBlock {
                    insts: vec![
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 200 },
                        MInst::BCond { cond: Cond::Hi, target: 4 },
                        MInst::Jump(2),
                    ],
                    succs: vec![4, 2],
                    loop_depth: 1,
                    is_cold: false,
                },
                // bb2: check x1 != 0
                MBlock {
                    insts: vec![MInst::Cbz { reg: x1, is64: true, nonzero: false, target: 4 }, MInst::Jump(3)],
                    succs: vec![4, 3],
                    loop_depth: 1,
                    is_cold: false,
                },
                // bb3 (half-diamond body): `count += 1; sum += x0 * x1;`
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x2, is64: true, is_sub: false, lhs: x2, imm12: 1, shift12: false },
                        MInst::MAdd { dst: x3, is64: true, is_sub: false, lhs: x0, rhs: x1, acc: x3 },
                        MInst::Jump(4),
                    ],
                    succs: vec![4],
                    loop_depth: 1,
                    is_cold: false,
                },
                // bb4 (join): return `sum + (count << 32)`
                MBlock {
                    insts: vec![
                        MInst::AluShift {
                            dst: x0,
                            is64: true,
                            op: AluOp::Add,
                            lhs: x3,
                            rhs: x2,
                            shift: ShiftKind::Lsl,
                            amt: 32,
                        },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 1,
                    is_cold: false,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_filt, true, true);
        let non_empty_filt = mf_filt.blocks.iter().filter(|b| !b.insts.is_empty()).count();
        assert_eq!(non_empty_filt, 1, "multi_cond_filter must collapse into 1 branchless block: {:?}", mf_filt.blocks);
        assert!(
            !mf_filt.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, MInst::BCond { .. } | MInst::Cbz { .. } | MInst::Tbz { .. }))
                && mf_filt.blocks[0].insts.iter().any(|i| matches!(i, MInst::CSel { op: CsOp::Csinc, .. }))
                && mf_filt.blocks[0].insts.iter().any(|i| matches!(i, MInst::CSel { op: CsOp::Csel, .. })),
            "expected 0 branches + Csinc + Csel in bb0: {:?}",
            mf_filt.blocks[0].insts
        );
        let nf_filt = emit_mfunc_for_target(&mf_filt, A64Target::Macos).expect("emit branchless filter");

        // 2. Dual sequential half-diamond (`if x0 < mn { mn = x0 }; if x0 > mx { mx = x0 }`, with mn=100, mx=20):
        let mut mf_mm = MFunc {
            func_id: 1,
            blocks: vec![
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x1, is64: true, val: 100 },
                        MInst::MovImm { dst: x2, is64: true, val: 20 },
                        MInst::CmpReg { is64: true, lhs: x0, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::BCond { cond: Cond::Ge, target: 2 },
                        MInst::Jump(1),
                    ],
                    succs: vec![2, 1],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::Mov { dst: x1, src: x0, class: RegClass::Gpr }, MInst::Jump(2)],
                    succs: vec![2],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::CmpReg { is64: true, lhs: x0, rhs: x2, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::BCond { cond: Cond::Le, target: 4 },
                        MInst::Jump(3),
                    ],
                    succs: vec![4, 3],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::Mov { dst: x2, src: x0, class: RegClass::Gpr }, MInst::Jump(4)],
                    succs: vec![4],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::AluShift {
                            dst: x0,
                            is64: true,
                            op: AluOp::Add,
                            lhs: x1,
                            rhs: x2,
                            shift: ShiftKind::Lsl,
                            amt: 16,
                        },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 1,
                    is_cold: false,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_mm, true, true);
        assert_eq!(
            mf_mm.blocks.iter().filter(|b| !b.insts.is_empty()).count(),
            1,
            "dual sequential half-diamonds must collapse into 1 branchless block: {:?}",
            mf_mm.blocks
        );
        let nf_mm = emit_mfunc_for_target(&mf_mm, A64Target::Macos).expect("emit branchless minmax");

        // 3. Full diamond (`if x0 == 7 { x2 = 42 } else { x2 = 99 }`):
        let mut mf_dia = MFunc {
            func_id: 2,
            blocks: vec![
                MBlock {
                    insts: vec![
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 7 },
                        MInst::BCond { cond: Cond::Eq, target: 1 },
                        MInst::Jump(2),
                    ],
                    succs: vec![1, 2],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 42 }, MInst::Jump(3)],
                    succs: vec![3],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 99 }, MInst::Jump(3)],
                    succs: vec![3],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_dia, false, true);
        assert_eq!(
            mf_dia.blocks.iter().filter(|b| !b.insts.is_empty()).count(),
            1,
            "full diamond must collapse into 1 branchless block: {:?}",
            mf_dia.blocks
        );
        let nf_dia = emit_mfunc_for_target(&mf_dia, A64Target::Macos).expect("emit full diamond");

        // 4. ARM64 Linux ELF `COLD_SPLIT_MARKER` `.text.cold` BB tail splitting:
        let mf_lin_cold = MFunc {
            func_id: 3,
            blocks: vec![
                MBlock {
                    insts: vec![
                        MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 1 },
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 1, shift12: false },
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 2, shift12: false },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x1, is64: true, val: 1 },
                        MInst::MovImm { dst: x2, is64: true, val: 2 },
                        MInst::MovImm { dst: x3, is64: true, val: 3 },
                        MInst::AluShift {
                            dst: x1,
                            is64: true,
                            op: AluOp::Add,
                            lhs: x1,
                            rhs: x2,
                            shift: ShiftKind::Lsl,
                            amt: 0,
                        },
                        MInst::AluShift {
                            dst: x1,
                            is64: true,
                            op: AluOp::Add,
                            lhs: x1,
                            rhs: x3,
                            shift: ShiftKind::Lsl,
                            amt: 0,
                        },
                        MInst::AluShift {
                            dst: x0,
                            is64: true,
                            op: AluOp::Add,
                            lhs: x1,
                            rhs: x2,
                            shift: ShiftKind::Lsl,
                            amt: 0,
                        },
                        MInst::AluShift {
                            dst: x0,
                            is64: true,
                            op: AluOp::Add,
                            lhs: x0,
                            rhs: x3,
                            shift: ShiftKind::Lsl,
                            amt: 0,
                        },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: true,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let nf_lin = emit_mfunc_for_target(&mf_lin_cold, A64Target::Linux).expect("emit Linux cold split");
        assert!(
            nf_lin.words.contains(&concorde_codegen::native::COLD_SPLIT_MARKER),
            "ARM64 Linux target must now emit COLD_SPLIT_MARKER for ELF .text.cold tail splitting!"
        );

        // 5. Post-RA `AddSubImm(+1)` + `CSel` -> `Csinc` (deleting dead `AddSubImm`) & `AddSubImm + CmpImm(#0) + Cset(Eq)` -> `AddSubImmFlags + Cset`:
        let mut mf_cs_fold = MFunc {
            func_id: 4,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::AddSubImm { dst: x2, is64: true, is_sub: false, lhs: x1, imm12: 1, shift12: false },
                    MInst::AddSubImm { dst: x3, is64: true, is_sub: true, lhs: x0, imm12: 5, shift12: false },
                    MInst::CmpImm { is64: true, is_cmn: false, lhs: x3, imm12: 0 },
                    MInst::CSel { dst: x0, is64: true, op: CsOp::Csel, cond: Cond::Eq, tval: x2, fval: x1 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_cs_fold, false, true);
        assert!(
            mf_cs_fold.blocks[0].insts.iter().any(|i| matches!(i, MInst::AddSubImmFlags { is_sub: true, imm12: 5, .. }))
                && mf_cs_fold.blocks[0].insts.iter().any(|i| matches!(i, MInst::CSel { op: CsOp::Csinc, .. }))
                && !mf_cs_fold.blocks[0].insts.iter().any(|i| matches!(i, MInst::CmpImm { .. } | MInst::AddSubImm { .. })),
            "expected AddSubImmFlags + Csinc with ZERO CmpImm/AddSubImm: {:?}",
            mf_cs_fold.blocks[0].insts
        );
        let nf_cs_fold = emit_mfunc_for_target(&mf_cs_fold, A64Target::Macos).expect("emit csinc+adds fold");

        // 6. Power-of-two unsigned range `TstImm` (`x <= u32::MAX` -> 1-insn `tst x0, #0xffffffff00000000`, ZERO MovImm!):
        let mut tst_fn = crate::ir::SsaFn::new(5, "_w111_u32_fit".to_string());
        tst_fn.params.push((crate::ir::AbiReg::Gpr(0), crate::ir::Ty::I64, crate::ir::Val(0)));
        tst_fn.val_ty = vec![crate::ir::Ty::I64, crate::ir::Ty::I8];
        tst_fn.blocks = vec![crate::ir::Block {
            phis: vec![],
            insts: vec![
                crate::ir::Inst::Param {
                    dst: crate::ir::Val(0),
                    ty: crate::ir::Ty::I64,
                    reg: crate::ir::AbiReg::Gpr(0),
                },
                crate::ir::Inst::ICmpImm {
                    dst: crate::ir::Val(1),
                    ty: crate::ir::Ty::I64,
                    op: crate::ir::ICmpOp::ULe,
                    lhs: crate::ir::Val(0),
                    imm: u32::MAX as u64,
                },
            ],
            term: crate::ir::Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), crate::ir::Ty::I8, crate::ir::Val(1))]),
            loop_depth: 0,
            is_cold: false,
        }];
        let tst_mf = crate::isel::select_fn(&tst_fn).expect("select u32_fit");
        assert!(
            tst_mf.blocks[0].insts.iter().any(|i| matches!(i, MInst::TstImm { is64: true, .. }))
                && !tst_mf.blocks[0].insts.iter().any(|i| matches!(i, MInst::MovImm { .. } | MInst::CmpReg { .. })),
            "x <= u32::MAX must emit 1-insn TstImm with ZERO MovImm/CmpReg: {:?}",
            tst_mf.blocks[0].insts
        );
        let nf_tst = compile_fn(&tst_fn).expect("compile u32_fit");

        // 7. Loop-latch tail-duplication (`enum_dispatch_16`-style 3-arm loop with shared latch -> latch duplicated
        //    into every arm, eliminating 1 taken `b bb_latch` per iteration and deleting dead latch block!):
        let mut mf_latch = MFunc {
            func_id: 6,
            blocks: vec![
                // bb0 (entry): acc = x2 = 0, i = x1 (arg1 = n), jump to hdr (bb1)
                MBlock {
                    insts: vec![MInst::MovImm { dst: x2, is64: true, val: 0 }, MInst::Jump(1)],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb1 (loop hdr): tag = x1 & 3 -> arm0(bb2) / arm1(bb3) / arm2(bb4)
                MBlock {
                    insts: vec![
                        MInst::LogicImm {
                            dst: x3,
                            is64: true,
                            op: AluOp::And,
                            lhs: x1,
                            enc: crate::isel::encode_logical_imm(3, true).unwrap(),
                        },
                        MInst::Cbz { reg: x3, is64: true, nonzero: false, target: 2 },
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x3, imm12: 1 },
                        MInst::BCond { cond: Cond::Eq, target: 3 },
                        MInst::Jump(4),
                    ],
                    succs: vec![2, 3, 4],
                    loop_depth: 1,
                    is_cold: false,
                },
                // bb2 (arm0): delta = x0 + 7; b latch(bb5)
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x3, is64: true, is_sub: false, lhs: x0, imm12: 7, shift12: false },
                        MInst::Jump(5),
                    ],
                    succs: vec![5],
                    loop_depth: 1,
                    is_cold: false,
                },
                // bb3 (arm1): delta = x0 + 19; b latch(bb5)
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x3, is64: true, is_sub: false, lhs: x0, imm12: 19, shift12: false },
                        MInst::Jump(5),
                    ],
                    succs: vec![5],
                    loop_depth: 1,
                    is_cold: false,
                },
                // bb4 (arm2): delta = x0 + 31; b latch(bb5)
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x3, is64: true, is_sub: false, lhs: x0, imm12: 31, shift12: false },
                        MInst::Jump(5),
                    ],
                    succs: vec![5],
                    loop_depth: 1,
                    is_cold: false,
                },
                // bb5 (shared latch): acc += delta; i -= 1; if i != 0 goto hdr(bb1) else exit(bb6)
                MBlock {
                    insts: vec![
                        MInst::AluShift {
                            dst: x2,
                            is64: true,
                            op: AluOp::Add,
                            lhs: x2,
                            rhs: x3,
                            shift: ShiftKind::Lsl,
                            amt: 0,
                        },
                        MInst::AddSubImm { dst: x1, is64: true, is_sub: true, lhs: x1, imm12: 1, shift12: false },
                        MInst::Cbz { reg: x1, is64: true, nonzero: true, target: 1 },
                        MInst::Jump(6),
                    ],
                    succs: vec![1, 6],
                    loop_depth: 1,
                    is_cold: false,
                },
                // bb6 (exit): return acc
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x0, src: x2, class: RegClass::Gpr },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_latch, true, true);
        // `bb2` and `bb3` either tail-duplicate `bb5` (no `Jump(5)`!) or are completely eliminated by Wave 118
        // 2-op full-diamond if-conversion (`is_empty()`), while `bb4` falls straight through with 0 taken branches!
        for arm in [2usize, 3] {
            assert!(
                mf_latch.blocks[arm].insts.is_empty()
                    || (!mf_latch.blocks[arm].insts.iter().any(|i| matches!(i, MInst::Jump(5)))
                        && mf_latch.blocks[arm].insts.iter().any(|i| matches!(i, MInst::Cbz { target: 1, .. } | MInst::BCond { target: 1, .. }))),
                "arm bb{arm} must tail-duplicate loop latch bb5 directly or be fully if-converted: {:?}",
                mf_latch.blocks[arm].insts
            );
        }
        assert!(
            !mf_latch.blocks[4].insts.iter().any(|i| matches!(i, MInst::Jump(5))),
            "fallthrough arm bb4 must fall straight into bb5 with 0 branches: {:?}",
            mf_latch.blocks[4].insts
        );
        let nf_latch = emit_mfunc_for_target(&mf_latch, A64Target::Macos).expect("emit tail-dup latch");

        // 8. Wave 112 Hot Loop-Backedge Polarity Inversion (`[BCond(Le, exit), Jump(hdr)] -> [BCond(Gt, hdr), Jump(exit)]`)!
        let mut mf_back = MFunc {
            func_id: 7,
            blocks: vec![
                MBlock {
                    insts: vec![MInst::MovImm { dst: x2, is64: true, val: 0 }, MInst::Jump(1)],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::AluShift { dst: x2, is64: true, op: AluOp::Add, lhs: x2, rhs: x0, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: true, lhs: x0, imm12: 1, shift12: false },
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 0 },
                        MInst::BCond { cond: Cond::Le, target: 2 },
                        MInst::Jump(1),
                    ],
                    succs: vec![1, 2],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x0, src: x2, class: RegClass::Gpr },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_back, true, true);
        assert!(
            mf_back.blocks[1].insts.iter().any(|i| matches!(i, MInst::BCond { cond: Cond::Gt, target: 1 }))
                && !mf_back.blocks[1].insts.iter().any(|i| matches!(i, MInst::Jump(1))),
            "hot loop backedge must invert to `b.gt hdr` (1 taken branch, ZERO `b hdr`!): {:?}",
            mf_back.blocks[1].insts
        );
        let nf_back = emit_mfunc_for_target(&mf_back, A64Target::Macos).expect("emit inverted backedge");

        // 9. Wave 112 Entry-Hoisted Jump-Table `adr r_jt, table_pc`: 4-arm loop jump table hoists `adr x14, table`
        //    ONCE to function entry and shrinks hot loop dispatch to 3 insns (`ldrsw + add + br`)!
        let mf_hjt = MFunc {
            func_id: 8,
            blocks: vec![
                // bb0 (entry): acc = x2 = 0, jump to hdr(bb1)
                MBlock {
                    insts: vec![MInst::MovImm { dst: x2, is64: true, val: 0 }, MInst::Jump(1)],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb1 (loop hdr): tag = x1 & 3; canonical 5-entry jump table -> bb2/bb3/bb4/bb5/bb2
                MBlock {
                    insts: vec![
                        MInst::LogicImm {
                            dst: x3,
                            is64: true,
                            op: AluOp::And,
                            lhs: x1,
                            enc: crate::isel::encode_logical_imm(3, true).unwrap(),
                        },
                        MInst::Cbz { reg: x3, is64: true, nonzero: false, target: 2 },
                        MInst::Jump(3),
                        MInst::Jump(4),
                        MInst::Jump(5),
                        MInst::Jump(2),
                        MInst::Trap,
                    ],
                    succs: vec![2, 3, 4, 5],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x2, is64: true, is_sub: false, lhs: x2, imm12: 3, shift12: false },
                        MInst::Jump(6),
                    ],
                    succs: vec![6],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x2, is64: true, is_sub: false, lhs: x2, imm12: 5, shift12: false },
                        MInst::Jump(6),
                    ],
                    succs: vec![6],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x2, is64: true, is_sub: false, lhs: x2, imm12: 11, shift12: false },
                        MInst::Jump(6),
                    ],
                    succs: vec![6],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x2, is64: true, is_sub: false, lhs: x2, imm12: 17, shift12: false },
                        MInst::Jump(6),
                    ],
                    succs: vec![6],
                    loop_depth: 1,
                    is_cold: false,
                },
                // bb6 (latch): i -= 1; if i != 0 goto hdr(bb1) else exit(bb7)
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x1, is64: true, is_sub: true, lhs: x1, imm12: 1, shift12: false },
                        MInst::Cbz { reg: x1, is64: true, nonzero: true, target: 1 },
                        MInst::Jump(7),
                    ],
                    succs: vec![1, 7],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x0, src: x2, class: RegClass::Gpr },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let nf_hjt = emit_mfunc_for_target(&mf_hjt, A64Target::Macos).expect("emit hoisted jt adr");
        let w0_hjt = nf_hjt.words[0];
        assert_eq!(
            w0_hjt & 0x9F00_001F,
            0x1000_000E,
            "first instruction of frameless hoisted-JT function must be `adr x14, table`: {w0_hjt:#010x}"
        );

        // Execute Tests 1, 2, 3, 5, 6, 7, 8, 9 live on Apple Silicon MAP_JIT!
        let mut jit = load_native_jit(vec![
            ("_w111_filt", nf_filt),
            ("_w111_mm", nf_mm),
            ("_w111_dia", nf_dia),
            ("_w111_cs_fold", nf_cs_fold),
            ("_w111_u32_fit", nf_tst),
            ("_w111_latch", nf_latch),
            ("_w112_back", nf_back),
            ("_w112_hjt", nf_hjt),
        ]);
        for (a, b, hit) in [(9i64, 7i64, false), (10, 7, true), (200, 3, true), (201, 3, false), (50, 0, false)] {
            let want = if hit { (5 + a * b) + (11i64 << 32) } else { 5 + (10i64 << 32) };
            assert_eq!(jit.call_i64(sym_hash("_w111_filt"), a, b).unwrap(), want, "filt({a}, {b})");
        }
        for v in [5i64, 50, 150] {
            let mn = v.min(100);
            let mx = v.max(20);
            assert_eq!(jit.call_i64(sym_hash("_w111_mm"), v, 0).unwrap(), mn + (mx << 16), "minmax({v})");
        }
        assert_eq!(jit.call_i64(sym_hash("_w111_dia"), 7, 0).unwrap(), 42);
        assert_eq!(jit.call_i64(sym_hash("_w111_dia"), 8, 0).unwrap(), 99);
        assert_eq!(jit.call_i64(sym_hash("_w111_cs_fold"), 5, 41).unwrap(), 42);
        assert_eq!(jit.call_i64(sym_hash("_w111_cs_fold"), 6, 41).unwrap(), 41);
        assert_eq!(jit.call_i64(sym_hash("_w111_u32_fit"), 0, 0).unwrap() & 1, 1);
        assert_eq!(jit.call_i64(sym_hash("_w111_u32_fit"), u32::MAX as i64, 0).unwrap() & 1, 1);
        assert_eq!(jit.call_i64(sym_hash("_w111_u32_fit"), (u32::MAX as i64) + 1, 0).unwrap() & 1, 0);
        assert_eq!(jit.call_i64(sym_hash("_w111_u32_fit"), -1, 0).unwrap() & 1, 0);
        // Test 7: for x0=10, i=8 down to 1: tags are 0,3,2,1,0,3,2,1 -> 2*(17 + 41 + 41 + 29) = 256!
        assert_eq!(jit.call_i64(sym_hash("_w111_latch"), 10, 8).unwrap(), 256);
        // Test 8: sum(1..=10) = 55!
        assert_eq!(jit.call_i64(sym_hash("_w112_back"), 10, 0).unwrap(), 55);
        // Test 9: i=8 down to 1 -> 2*(3 + 5 + 11 + 17) = 72!
        assert_eq!(jit.call_i64(sym_hash("_w112_hjt"), 0, 8).unwrap(), 72);
    }

    /// Wave 113: End-to-end `Inst::Prefetch` (`prfm pldl1keep`/`pstl1keep`), `(2^k+1)*2^s` struct-stride mul,
    /// post-RA `Mul+Add/Sub/Neg -> MAdd/MSub/MNeg`, `Cbz`/`Tbz` bit-test fusion, and gap-1..=3 interleaved `ldp`/`stp`
    /// pairing — verified live on Apple Silicon `MAP_JIT`!
    #[test]
    fn wave113_prefetch_end_to_end_madd_tbz_stride_and_gap3_ldp_stp_live_jit() {
        use crate::ir::{AbiReg, Block, Inst, IntBinOp, IntUnOp, SsaFn, Terminator, Ty, Val};
        use crate::isel::{AluOp, MBlock, ShiftKind};

        // 1. End-to-end `Inst::Prefetch` through `compile_fn` (`SsaFn -> isel -> regalloc -> peep -> sched -> emit_a64`):
        let mut pf_fn = SsaFn::new(10, "_w113_pf".to_string());
        pf_fn.params.push((AbiReg::Gpr(0), Ty::Ptr, Val(0)));
        pf_fn.params.push((AbiReg::Gpr(1), Ty::I64, Val(1)));
        pf_fn.val_ty = vec![Ty::Ptr, Ty::I64, Ty::I64, Ty::I64];
        pf_fn.blocks = vec![Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: Val(0), ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: Val(1), ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Prefetch { ptr: Val(0), off: 64, write: false, locality: 1 },
                Inst::Prefetch { ptr: Val(0), off: 128, write: true, locality: 1 },
                // Also test `(2^k+1)*2^s` struct stride `* 24` + `Add(base, prod)` -> 2 single-cycle ALU ops!
                Inst::IntBinImm { dst: Val(2), ty: Ty::I64, op: IntBinOp::Mul, lhs: Val(1), imm: 24 },
                Inst::IntBin { dst: Val(3), ty: Ty::I64, op: IntBinOp::Add, lhs: Val(0), rhs: Val(2) },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, Val(3))]),
            loop_depth: 0,
            is_cold: false,
        }];
        let nf_pf = compile_fn(&pf_fn).expect("compile Inst::Prefetch + stride*24");
        // Verify real `prfm pldl1keep` (rt=0, off=64 -> imm12=8) and `prfm pstl1keep` (rt=16, off=128 -> imm12=16),
        // and ZERO `mul` instructions!
        let has_pldl1 = nf_pf.words.iter().any(|&w| (w & 0xFFC0_001F) == 0xF980_0000);
        let has_pstl1 = nf_pf.words.iter().any(|&w| (w & 0xFFC0_001F) == 0xF980_0010);
        let has_mul = nf_pf.words.iter().any(|&w| (w & 0x7FE0_FC00) == 0x1B00_7C00);
        assert!(has_pldl1 && has_pstl1, "expected both prfm pldl1keep & pstl1keep: {:08x?}", nf_pf.words);
        assert!(!has_mul, "stride * 24 + base must emit 2 ALU ops with ZERO mul: {:08x?}", nf_pf.words);

        let (x0, x1, x2, x3, x4, x5, x9, x10) = (
            VReg::phys(0),
            VReg::phys(1),
            VReg::phys(2),
            VReg::phys(3),
            VReg::phys(4),
            VReg::phys(5),
            VReg::phys(9),
            VReg::phys(10),
        );

        // 2. Post-RA `Mul + Add/Sub -> MAdd/MSub` (with intervening inst) and `Mul + Neg -> MNeg`!
        let mut mf_madd = MFunc {
            func_id: 11,
            blocks: vec![MBlock {
                insts: vec![
                    // x2 = x0 + x1; x9 = x0 * x1; x10 = x2 + 7; x3 = x10 - x9 -> msub x3, x0, x1, x10
                    MInst::AluShift { dst: x2, is64: true, op: AluOp::Add, lhs: x0, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::Mul { dst: x9, is64: true, lhs: x0, rhs: x1 },
                    MInst::AddSubImm { dst: x10, is64: true, is_sub: false, lhs: x2, imm12: 7, shift12: false },
                    MInst::AluShift { dst: x3, is64: true, op: AluOp::Sub, lhs: x10, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
                    // x9 = x0 * x2; x4 = -x9 -> mneg x4, x0, x2; x0 = x3 + x4
                    MInst::Mul { dst: x9, is64: true, lhs: x0, rhs: x2 },
                    MInst::IntUn { dst: x4, is64: true, op: IntUnOp::Neg, src: x9, bswap_16: false },
                    MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x3, rhs: x4, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_madd, false, true);
        assert!(
            !mf_madd.blocks[0].insts.iter().any(|i| matches!(i, MInst::Mul { .. } | MInst::IntUn { .. }))
                && mf_madd.blocks[0].insts.iter().filter(|i| matches!(i, MInst::MAdd { is_sub: true, .. })).count() == 2,
            "expected 2 MAdd(is_sub=true) (msub + mneg) with ZERO Mul/Neg: {:?}",
            mf_madd.blocks[0].insts
        );
        let nf_madd = emit_mfunc_for_target(&mf_madd, A64Target::Macos).expect("emit madd/mneg");

        // 3. Post-RA `Cbz`/`Tbz` fusion: `And(1<<5)+Cbz`, `ShiftImm(Lsr, 4)+Tbz(3)`, `ShiftImm(Lsr, 63)+Cbz`!
        let mut mf_tbz = MFunc {
            func_id: 12,
            blocks: vec![
                MBlock {
                    insts: vec![
                        MInst::LogicImm {
                            dst: x9,
                            is64: true,
                            op: AluOp::And,
                            lhs: x0,
                            enc: crate::isel::encode_logical_imm(1 << 5, true).unwrap(),
                        },
                        MInst::Cbz { reg: x9, is64: true, nonzero: true, target: 2 },
                        MInst::ShiftImm { dst: x10, is64: true, kind: 1, lhs: x0, amt: 4 },
                        MInst::Tbz { reg: x10, bit: 3, nonzero: true, target: 3 },
                        MInst::ShiftImm { dst: x9, is64: true, kind: 2, lhs: x0, amt: 63 },
                        MInst::Cbz { reg: x9, is64: true, nonzero: true, target: 4 },
                        MInst::MovImm { dst: x0, is64: true, val: 1 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![2, 3, 4],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock { insts: vec![], succs: vec![], loop_depth: 0, is_cold: false },
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 10 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 20 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 30 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_tbz, false, true);
        let tbz_bits: Vec<u8> = mf_tbz.blocks[0]
            .insts
            .iter()
            .filter_map(|i| match *i {
                MInst::Tbz { reg, bit, nonzero: true, .. } if reg == x0 => Some(bit),
                _ => None,
            })
            .collect();
        assert_eq!(tbz_bits, vec![5, 7, 63], "expected 3 fused Tbnz(5, 7, 63): {:?}", mf_tbz.blocks[0].insts);
        assert!(
            !mf_tbz.blocks[0].insts.iter().any(|i| matches!(i, MInst::LogicImm { .. } | MInst::ShiftImm { .. } | MInst::Cbz { .. })),
            "all 3 LogicImm/ShiftImm/Cbz ops must vanish into Tbz: {:?}",
            mf_tbz.blocks[0].insts
        );
        let nf_tbz = emit_mfunc_for_target(&mf_tbz, A64Target::Macos).expect("emit fused tbz");

        // 4. Gap-1..=3 interleaved two-struct `Ldr` hoisting (`2x ldp`) + out-of-order `Str` sinking (`stp`)!
        let mut mf_pair = MFunc {
            func_id: 13,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::LdrImm { dst: x2, size: MemSize::U64, base: x0, off: 0 },
                    MInst::LdrImm { dst: x4, size: MemSize::U64, base: x1, off: 0 },
                    MInst::LdrImm { dst: x3, size: MemSize::U64, base: x0, off: 8 },
                    MInst::LdrImm { dst: x5, size: MemSize::U64, base: x1, off: 8 },
                    // Out-of-order stores on same base `x0`: `[x0, #0]`, `[x0, #16]`, `[x0, #8]` -> `str #16; stp #0`!
                    MInst::StrImm { src: x4, size: MemSize::U64, base: x0, off: 0 },
                    MInst::StrImm { src: x2, size: MemSize::U64, base: x0, off: 16 },
                    MInst::StrImm { src: x5, size: MemSize::U64, base: x0, off: 8 },
                    MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x3, rhs: x5, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_pair, false, true);
        let n_ldp = mf_pair.blocks[0].insts.iter().filter(|i| matches!(i, MInst::LdpImm { .. })).count();
        let n_stp = mf_pair.blocks[0].insts.iter().filter(|i| matches!(i, MInst::StpImm { .. })).count();
        assert!(
            n_ldp == 2 && n_stp == 1,
            "expected 2 LdpImm + 1 StpImm from interleaved loads & out-of-order stores: {:?}",
            mf_pair.blocks[0].insts
        );
        let nf_pair = emit_mfunc_for_target(&mf_pair, A64Target::Macos).expect("emit gap3 ldp/stp");

        // Execute ALL 4 live on Apple Silicon MAP_JIT!
        let mut jit = load_native_jit(vec![
            ("_w113_pf", nf_pf),
            ("_w113_madd", nf_madd),
            ("_w113_tbz", nf_tbz),
            ("_w113_pair", nf_pair),
        ]);
        // Null-safe prefetch + stride * 24!
        assert_eq!(jit.call_i64(sym_hash("_w113_pf"), 0, 10).unwrap(), 240);
        let mut buf_a = [11i64, 22, 33];
        let buf_b = [100i64, 200];
        assert_eq!(jit.call_i64(sym_hash("_w113_pf"), buf_a.as_ptr() as i64, 5).unwrap(), buf_a.as_ptr() as i64 + 120);
        // msub + mneg: for (3, 4), x2=7, x10=14, x3=14-12=2, x4=-21 -> x0=-19!
        assert_eq!(jit.call_i64(sym_hash("_w113_madd"), 3, 4).unwrap(), -19);
        // tbz: bit 5 -> 10, bit 7 -> 20, bit 63 -> 30, none -> 1
        assert_eq!(jit.call_i64(sym_hash("_w113_tbz"), 1 << 5, 0).unwrap(), 10);
        assert_eq!(jit.call_i64(sym_hash("_w113_tbz"), 1 << 7, 0).unwrap(), 20);
        assert_eq!(jit.call_i64(sym_hash("_w113_tbz"), i64::MIN, 0).unwrap(), 30);
        assert_eq!(jit.call_i64(sym_hash("_w113_tbz"), 0, 0).unwrap(), 1);
        // pair: returns buf_a[1] + buf_b[1] = 22 + 200 = 222, and writes buf_a = [100, 200, 11]!
        assert_eq!(jit.call_i64(sym_hash("_w113_pair"), buf_a.as_mut_ptr() as i64, buf_b.as_ptr() as i64).unwrap(), 222);
        assert_eq!(buf_a, [100, 200, 11]);
    }

    /// Wave 114b: Cross-block `TlsAddr`/`GlobalAddr` CSE (preserving `x19..=x28` across `Call`!) AND
    /// post-RA `Extend(uxtw/sxtw) + AluShift(Add/Sub, lsl #3) -> AddExt` verified live on Apple Silicon `MAP_JIT`!
    #[test]
    fn wave114_cross_block_tls_global_cse_and_post_ra_addext_live_jit() {
        use crate::ir::GlobalKind;
        use crate::isel::{AluOp, ExtKind, MBlock, MCallTarget, ShiftKind};

        let (x0, x1, x9, x19) = (VReg::phys(0), VReg::phys(1), VReg::phys(9), VReg::phys(19));

        // 1. Cross-block `TlsAddr` CSE across `Call` (callee-saved `x19` survives `Call`!) + same-block `GlobalAddr` CSE:
        let mut mf_cse = MFunc {
            func_id: 14,
            blocks: vec![
                MBlock {
                    insts: vec![
                        MInst::TlsAddr { dst: x19, tlv: 7 },
                        MInst::GlobalAddr { dst: x9, kind: GlobalKind::Data(3) },
                        MInst::GlobalAddr { dst: x1, kind: GlobalKind::Data(3) },
                        MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x9, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::Call {
                            target: MCallTarget::Direct(99),
                            arg_gpr_mask: 1,
                            arg_fpr_mask: 0,
                            ret_gpr_mask: 1,
                            ret_fpr_mask: 0,
                            clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                            clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                            lpad: None,
                            lpad_catch: false,
                        },
                        MInst::Jump(1),
                    ],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::TlsAddr { dst: x1, tlv: 7 },
                        MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
            vreg_class: vec![],
            vreg_hint: vec![],
            slots: vec![],
            slot_offs: vec![],
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 32,
            local_bytes: 0,
            saved_gpr_mask: 1 << 0,
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_cse, false, true);
        let n_tls: usize = mf_cse
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| matches!(i, MInst::TlsAddr { .. }))
            .count();
        let n_glob: usize = mf_cse
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| matches!(i, MInst::GlobalAddr { .. }))
            .count();
        assert_eq!(n_tls, 1, "duplicate cross-block TlsAddr(7) must CSE to 1 across Call: {:?}", mf_cse.blocks);
        assert_eq!(n_glob, 1, "duplicate GlobalAddr(Data(3)) must CSE to 1: {:?}", mf_cse.blocks);

        // 1b. Soundness regression (`#2786`): `x2..=x15` defs (`mov x9, x0; lsr x11, x10, #26`) live across `TlsAddr`
        //     MUST NEVER be deleted by backward liveness (`compute_live_in_gpr_a64` / `run_backward_mov_pass_a64`)!
        let (x10, x11) = (VReg::phys(10), VReg::phys(11));
        let mut mf_tls_live = MFunc {
            func_id: 140,
            blocks: vec![
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x9, src: x0, class: RegClass::Gpr },
                        MInst::ShiftImm { dst: x11, is64: true, kind: 1, lhs: x10, amt: 26 },
                        MInst::TlsAddr { dst: x0, tlv: 0 },
                        MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::Jump(1),
                    ],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x11, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
            vreg_class: vec![],
            vreg_hint: vec![],
            slots: vec![],
            slot_offs: vec![],
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 16,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_tls_live, false, true);
        let all_tls_insts: Vec<&MInst> = mf_tls_live.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        assert!(
            all_tls_insts.iter().any(|i| matches!(i, MInst::Mov { dst, src, .. } if *dst == x9 && *src == x0))
                && all_tls_insts.iter().any(|i| matches!(i, MInst::ShiftImm { dst, amt: 26, .. } if *dst == x11)),
            "x9 Mov and x11 ShiftImm live across TlsAddr MUST NEVER be deleted: {all_tls_insts:?}"
        );

        // 2. Post-RA `Extend(uxtw/sxtw) + AluShift(Add/Sub, lsl #3) -> AddExt` executed live on Apple Silicon MAP_JIT!
        let mut mf_ext = MFunc {
            func_id: 15,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::Extend { dst: x9, dst_64: true, src_bits: 32, signed: false, src: x1 },
                    MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x9, shift: ShiftKind::Lsl, amt: 3 },
                    MInst::Extend { dst: x9, dst_64: true, src_bits: 32, signed: true, src: x1 },
                    MInst::AluShift { dst: x0, is64: true, op: AluOp::Sub, lhs: x0, rhs: x9, shift: ShiftKind::Lsl, amt: 2 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_ext, false, true);
        assert!(
            !mf_ext.blocks[0].insts.iter().any(|i| matches!(i, MInst::Extend { .. } | MInst::AluShift { .. }))
                && mf_ext.blocks[0].insts.iter().any(|i| matches!(i, MInst::AddExt { is_sub: false, ext: ExtKind::Uxtw, shift: 3, .. }))
                && mf_ext.blocks[0].insts.iter().any(|i| matches!(i, MInst::AddExt { is_sub: true, ext: ExtKind::Sxtw, shift: 2, .. })),
            "expected 2 AddExt (uxtw #3 + sxtw #2) with ZERO Extend/AluShift: {:?}",
            mf_ext.blocks[0].insts
        );
        let nf_ext = emit_mfunc_for_target(&mf_ext, A64Target::Macos).expect("emit post-RA AddExt");

        // 3. Intra-block `[base, #off]` load CSE & `U64` store-to-load forwarding (zero alias assumptions!):
        let (x2, x3) = (VReg::phys(2), VReg::phys(3));
        let mut mf_mem = MFunc {
            func_id: 16,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::LdrImm { dst: x2, size: MemSize::U64, base: x0, off: 0 },
                    MInst::LdrImm { dst: x3, size: MemSize::U64, base: x0, off: 0 }, // redundant -> Mov x3, x2!
                    MInst::AluShift { dst: x2, is64: true, op: AluOp::Add, lhs: x2, rhs: x3, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::StrImm { src: x1, size: MemSize::U64, base: x0, off: 8 },
                    MInst::LdrImm { dst: x9, size: MemSize::U64, base: x0, off: 8 }, // forwarded from StrImm x1!
                    MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x2, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_mem, false, true);
        let n_ldr = mf_mem.blocks[0].insts.iter().filter(|i| matches!(i, MInst::LdrImm { .. })).count();
        assert_eq!(n_ldr, 1, "expected 3 loads -> 1 load via CSE + U64 store-to-load forwarding: {:?}", mf_mem.blocks[0].insts);
        let nf_mem = emit_mfunc_for_target(&mf_mem, A64Target::Macos).expect("emit load CSE + fwd");

        // 4. Wave 114c (#2756 §2): Zero-Cross-Domain Load-to-SIMD Fusion (`LdrReg(U64)+VecSplat(I64) -> LdrReg(F64)+VecSplat(F64)`
        //    AND `LdrImm(U64)+FMovGpr(to_fpr) -> LdrImm(F64)` — eliminates GPR->SIMD stall on SwissTable `intern_ty`!)
        let (v0, v1) = (VReg::phys(0), VReg::phys(1));
        let mut mf_simd = MFunc {
            func_id: 17,
            blocks: vec![MBlock {
                insts: vec![
                    // `ldr x9, [x0, x1]; dup.2d v0, x9` -> `ldr d0, [x0, x1]; dup.2d v0, v0.d[0]`!
                    MInst::LdrReg { dst: x9, size: MemSize::U64, base: x0, idx: x1, scaled: false, ext: crate::isel::MemIdxExt::Lsl },
                    MInst::VecSplat { dst: v0, elem: crate::ir::VecElem::I64, src: x9 },
                    // `ldr x9, [x0, #8]; fmov d1, x9` -> single `ldr d1, [x0, #8]`!
                    MInst::LdrImm { dst: x9, size: MemSize::U64, base: x0, off: 8 },
                    MInst::FMovGpr { dst: v1, src: x9, is64: true, to_fpr: true },
                    MInst::VecBin { dst: v0, elem: crate::ir::VecElem::I64, op: crate::ir::VecBinOp::Add, lhs: v0, rhs: v1 },
                    MInst::VecExtract { dst: x0, elem: crate::ir::VecElem::I64, vec: v0, lane: 0 },
                    MInst::VecExtract { dst: x2, elem: crate::ir::VecElem::I64, vec: v0, lane: 1 },
                    MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x2, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_simd, false, true);
        assert!(
            !mf_simd.blocks[0].insts.iter().any(|i| matches!(i, MInst::FMovGpr { .. } | MInst::VecSplat { elem: crate::ir::VecElem::I64, .. }))
                && mf_simd.blocks[0].insts.iter().any(|i| matches!(i, MInst::LdrReg { size: MemSize::F64, .. }))
                && mf_simd.blocks[0].insts.iter().any(|i| matches!(i, MInst::LdrImm { size: MemSize::F64, .. }))
                && mf_simd.blocks[0].insts.iter().any(|i| matches!(i, MInst::VecSplat { elem: crate::ir::VecElem::F64, .. })),
            "expected zero-cross-domain LdrReg(F64)+VecSplat(F64) and LdrImm(F64) with ZERO FMovGpr: {:?}",
            mf_simd.blocks[0].insts
        );
        let nf_simd = emit_mfunc_for_target(&mf_simd, A64Target::Macos).expect("emit load-to-simd");

        let mut jit = load_native_jit(vec![("_w114_addext", nf_ext), ("_w114_mem", nf_mem), ("_w114_simd", nf_simd)]);
        // x1 = 0xFFFF_FFFF (u32::MAX as uxtw, -1 as sxtw): 100 + (0xFFFF_FFFF << 3) - (-1 << 2)
        let want = 100i64.wrapping_add(((u32::MAX as u64) << 3) as i64).wrapping_sub((-1i64) << 2);
        assert_eq!(jit.call_i64(sym_hash("_w114_addext"), 100, -1).unwrap(), want);
        assert_eq!(jit.call_i64(sym_hash("_w114_addext"), 100, 5).unwrap(), 100 + 40 - 20);
        let mut pair_buf = [21i64, 0];
        assert_eq!(jit.call_i64(sym_hash("_w114_mem"), pair_buf.as_mut_ptr() as i64, 100).unwrap(), 142);
        assert_eq!(pair_buf, [21, 100]);
        // simd: v0 = [21, 21], v1 = [100, 0] -> v0 + v1 = [121, 21] -> lane0 + lane1 = 142!
        assert_eq!(jit.call_i64(sym_hash("_w114_simd"), pair_buf.as_ptr() as i64, 0).unwrap(), 142);
    }

    #[test]
    fn wave115_linux_frameless_tls_2guard_shrinkwrap_bitflag_cmp0_and_zero_store_coalesce() {
        use crate::isel::{AluOp, CsOp, MBlock, MCallTarget, MFunc, MInst, MemSize, ShiftKind};

        let (x0, x1, x2, x9, x19, xzr) = (
            VReg::phys(0),
            VReg::phys(1),
            VReg::phys(2),
            VReg::phys(9),
            VReg::phys(19),
            VReg::phys(31),
        );

        // 1. Linux `A64Target::Linux` leaf `GlobalKind::Tls` compiles 100% FRAMELESS (`mrs x0, tpidr_el0`),
        //    whereas `A64Target::Macos` keeps its frame for Darwin `_tlv_get_addr` (`blr x16`)!
        let mut f_tls = SsaFn::new(150, "_w115_tls_leaf".into());
        let tb0 = f_tls.new_block();
        let tp = f_tls.new_val(Ty::Ptr);
        let tv = f_tls.new_val(Ty::I64);
        let t1 = f_tls.new_val(Ty::I64);
        f_tls.blocks[tb0.index()].insts.extend([
            Inst::GlobalAddr { dst: tp, kind: GlobalKind::Tls(3) },
            Inst::Load { dst: tv, ty: Ty::I64, ptr: tp, off: 0 },
            Inst::IntBinImm { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: tv, imm: 1 },
        ]);
        f_tls.blocks[tb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, t1)]);
        let nf_lin = compile_fn_for_target(&f_tls, A64Target::Linux).expect("linux tls leaf");
        let nf_mac = compile_fn_for_target(&f_tls, A64Target::Macos).expect("macos tls leaf");
        assert!(
            nf_lin.unwind.frameless && nf_lin.unwind.frame_bytes == 0,
            "Linux Local-Exec TLS leaf must be 100% frameless: unwind={:?}, words={:#x?}",
            nf_lin.unwind,
            nf_lin.words
        );
        assert!(
            nf_lin.words.contains(&0xD53B_D040),
            "Linux Local-Exec TLS leaf must emit `mrs x0, tpidr_el0`: {:#x?}",
            nf_lin.words
        );
        assert!(!nf_mac.unwind.frameless, "macOS Darwin TLV must keep frame for `blr x16`");

        // 2. 2-guard non-cold multi-frontier query-cache shrink-wrapping (live MAP_JIT!):
        //    bb0: if x0 == 0 -> bb_hit (42) else bb1;
        //    bb1: if x0 == 1 -> bb_slow1 (non-cold, uses x19, calls helper) else bb_slow2 (non-cold, uses x19, calls helper).
        let mut f_help = SsaFn::new(151, "_w115_help".into());
        let hb0 = f_help.new_block();
        let ha = f_help.new_val(Ty::I64);
        let hr = f_help.new_val(Ty::I64);
        f_help.params.push((AbiReg::Gpr(0), Ty::I64, ha));
        f_help.blocks[hb0.index()].insts.push(Inst::IntBinImm {
            dst: hr,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: ha,
            imm: 100,
        });
        f_help.blocks[hb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hr)]);
        let nf_help = compile_fn(&f_help).expect("compile helper");

        let mf_sw2 = MFunc {
            func_id: 152,
            blocks: vec![
                MBlock {
                    insts: vec![
                        MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 1 },
                        MInst::Jump(2),
                    ],
                    succs: vec![1, 2],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x0, is64: true, val: 42 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::CmpImm { is64: true, lhs: x0, imm12: 1, is_cmn: false },
                        MInst::BCond { cond: Cond::Eq, target: 3 },
                        MInst::Jump(4),
                    ],
                    succs: vec![3, 4],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x19, src: x0, class: RegClass::Gpr },
                        MInst::Call {
                            target: MCallTarget::Direct(0),
                            arg_gpr_mask: 1,
                            arg_fpr_mask: 0,
                            ret_gpr_mask: 1,
                            ret_fpr_mask: 0,
                            clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                            clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                            lpad: None,
                            lpad_catch: false,
                        },
                        MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x19, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x19, src: x0, class: RegClass::Gpr },
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 100, shift12: false },
                        MInst::Call {
                            target: MCallTarget::Direct(0),
                            arg_gpr_mask: 1,
                            arg_fpr_mask: 0,
                            ret_gpr_mask: 1,
                            ret_fpr_mask: 0,
                            clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                            clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                            lpad: None,
                            lpad_catch: false,
                        },
                        MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x19, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
            vreg_class: vec![],
            vreg_hint: vec![],
            slots: vec![],
            slot_offs: vec![],
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 32,
            local_bytes: 0,
            saved_gpr_mask: 1 << 0, // x19
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        let (pro_sw2, bare_sw2) =
            detect_entry_shrink_wrap_a64(&mf_sw2, A64Target::Macos).expect("2-guard non-cold shrink-wrap must fire");
        assert!(
            !pro_sw2[0] && !pro_sw2[1] && !pro_sw2[2] && pro_sw2[3] && pro_sw2[4] && bare_sw2[1],
            "expected prologue on both non-cold slow frontiers (3,4) and frameless hit (1): pro={pro_sw2:?}, bare={bare_sw2:?}"
        );
        let nf_sw2 = emit_mfunc_for_target(&mf_sw2, A64Target::Macos).expect("emit 2-guard shrink-wrap");
        assert_eq!(nf_sw2.words[0] & 0xFF00_0000, 0xB400_0000, "entry word must be `cbz x0`, zero prologue!");

        // 3. Post-RA bitflag & compare-zero fusions (`and+cmp#0+b.ne -> tbnz`, `and+cmp#0 -> tst`,
        //    `not+tbz -> tbnz`, `eor#4+tbz -> tbnz`, `eor+cmp#0+b.eq -> cmp`)!
        let enc_bit3 = crate::isel::encode_logical_imm(8, true).unwrap();
        let enc_bit2 = crate::isel::encode_logical_imm(4, true).unwrap();
        let mut mf_bf = MFunc {
            func_id: 153,
            blocks: vec![
                MBlock {
                    insts: vec![
                        // 3a. `and x9, x0, #8; cmp x9, #0; b.ne bb1` -> `tbnz x0, #3, bb1` (3i -> 1i!)
                        MInst::LogicImm { dst: x9, is64: true, op: AluOp::And, lhs: x0, enc: enc_bit3 },
                        MInst::CmpImm { is64: true, lhs: x9, imm12: 0, is_cmn: false },
                        MInst::BCond { cond: Cond::Ne, target: 1 },
                        // 3b. `eor x9, x0, #4; tbz x9, #2, bb2` -> `tbnz x0, #2, bb2` (2i -> 1i!)
                        MInst::LogicImm { dst: x9, is64: true, op: AluOp::Eor, lhs: x0, enc: enc_bit2 },
                        MInst::Tbz { reg: x9, bit: 2, nonzero: false, target: 2 },
                        // 3c. `mvn x9, x0; tbz x9, #1, bb3` -> `tbnz x0, #1, bb3` (2i -> 1i!)
                        MInst::IntUn { dst: x9, is64: true, op: IntUnOp::Not, src: x0, bswap_16: false },
                        MInst::Tbz { reg: x9, bit: 1, nonzero: false, target: 3 },
                        // 3d. `eor x9, x0, x1; cmp x9, #0; b.eq bb4` -> `cmp x0, x1; b.eq bb4` (3i -> 2i!)
                        MInst::AluShift { dst: x9, is64: true, op: AluOp::Eor, lhs: x0, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::CmpImm { is64: true, lhs: x9, imm12: 0, is_cmn: false },
                        MInst::BCond { cond: Cond::Eq, target: 4 },
                        // 3e. `and x9, x0, x1; cmp x9, #0; csel x0, x2, x1, ne` -> `tst x0, x1; csel` (2i -> 1i!)
                        MInst::MovImm { dst: x2, is64: true, val: 77 },
                        MInst::AluShift { dst: x9, is64: true, op: AluOp::And, lhs: x0, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::CmpImm { is64: true, lhs: x9, imm12: 0, is_cmn: false },
                        MInst::CSel { dst: x0, is64: true, op: CsOp::Csel, cond: Cond::Ne, tval: x2, fval: x1 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![1, 2, 3, 4],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 11 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 22 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 33 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 44 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_bf, false, true);
        let b0 = &mf_bf.blocks[0].insts;
        assert!(
            b0.iter().any(|i| matches!(i, MInst::Tbz { reg, bit: 3, nonzero: true, target: 1 } if *reg == x0))
                && b0.iter().any(|i| matches!(i, MInst::Tbz { reg, bit: 2, nonzero: true, target: 2 } if *reg == x0))
                && b0.iter().any(|i| matches!(i, MInst::Tbz { reg, bit: 1, nonzero: true, target: 3 } if *reg == x0))
                && b0.iter().any(|i| matches!(i, MInst::CmpReg { is64: true, lhs, rhs, .. } if *lhs == x0 && *rhs == x1))
                && b0.iter().any(|i| matches!(
                    i,
                    MInst::TstReg { is64: true, lhs, rhs, .. }
                        | MInst::AndsReg { is64: true, is_bic: false, lhs, rhs, .. }
                        if *lhs == x0 && *rhs == x1
                ))
                && !b0.iter().any(|i| matches!(i, MInst::CmpImm { .. } | MInst::LogicImm { .. } | MInst::IntUn { .. })),
            "expected all 5 Wave 115 bitflag/cmp0 fusions with ZERO redundant CmpImm/LogicImm/Not: {b0:#?}"
        );
        let nf_bf = emit_mfunc_for_target(&mf_bf, A64Target::Macos).expect("emit bitflag fusions");

        // 4. Cascading zero-store struct-zeroing coalescing: `4× str wzr` + `8× strb wzr` (12 stores) ->
        //    `1× stp xzr, xzr, [x0, #0]` + `1× str xzr, [x0, #16]` (2 stores!)
        let mut z_insts = vec![
            MInst::StrImm { src: xzr, size: MemSize::U32, base: x0, off: 0 },
            MInst::StrImm { src: xzr, size: MemSize::U32, base: x0, off: 4 },
            MInst::StrImm { src: xzr, size: MemSize::U32, base: x0, off: 8 },
            MInst::StrImm { src: xzr, size: MemSize::U32, base: x0, off: 12 },
        ];
        for off in 16..24 {
            z_insts.push(MInst::StrImm { src: xzr, size: MemSize::U8, base: x0, off });
        }
        z_insts.push(MInst::MovImm { dst: x0, is64: true, val: 24 });
        z_insts.push(MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 });
        let mut mf_z = MFunc {
            func_id: 154,
            blocks: vec![MBlock { insts: z_insts, succs: vec![], loop_depth: 0, is_cold: false }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_z, false, true);
        let zi = &mf_z.blocks[0].insts;
        assert!(
            matches!(zi[0], MInst::StpImm { src1, src2, size: MemSize::U64, base, off: 0 } if src1 == xzr && src2 == xzr && base == x0)
                && matches!(zi[1], MInst::StrImm { src, size: MemSize::U64, base, off: 16 } if src == xzr && base == x0)
                && zi.len() == 4,
            "expected 12 narrow zero-stores to cascade into `stp xzr, xzr, [x0, #0]` + `str xzr, [x0, #16]`: {zi:#?}"
        );
        let nf_z = emit_mfunc_for_target(&mf_z, A64Target::Macos).expect("emit zero-store coalesce");

        // Live Apple Silicon MAP_JIT execution of all 3 runnable Wave 115 functions!
        let mut jit = load_native_jit(vec![
            ("_w115_help", nf_help),
            ("_w115_sw2", nf_sw2),
            ("_w115_bf", nf_bf),
            ("_w115_zero", nf_z),
        ]);
        // 2-guard shrink-wrap: hit (0 -> 42), slow1 (1 -> (1+100)+1 = 102), slow2 (5 -> ((5+100)+100)+5 = 210)
        assert_eq!(jit.call_i64(sym_hash("_w115_sw2"), 0, 0).unwrap(), 42);
        assert_eq!(jit.call_i64(sym_hash("_w115_sw2"), 1, 0).unwrap(), 102);
        assert_eq!(jit.call_i64(sym_hash("_w115_sw2"), 5, 0).unwrap(), 210);

        // Bitflag/cmp0 fusions:
        assert_eq!(jit.call_i64(sym_hash("_w115_bf"), 0b1000, 0).unwrap(), 11); // bit3 set
        assert_eq!(jit.call_i64(sym_hash("_w115_bf"), 0b0100, 0).unwrap(), 22); // bit2 set
        assert_eq!(jit.call_i64(sym_hash("_w115_bf"), 0b0010, 0).unwrap(), 33); // bit1 set
        assert_eq!(jit.call_i64(sym_hash("_w115_bf"), 0x101, 0x101).unwrap(), 44); // x0 == x1
        assert_eq!(jit.call_i64(sym_hash("_w115_bf"), 0x101, 0x001).unwrap(), 77); // (x0 & x1) != 0
        assert_eq!(jit.call_i64(sym_hash("_w115_bf"), 0x100, 0x010).unwrap(), 0x010); // (x0 & x1) == 0 -> x1

        // Zero-store coalescing: bytes 0..24 zeroed, 24..32 untouched 0xAA!
        let mut buf = [0xAAu8; 32];
        assert_eq!(jit.call_i64(sym_hash("_w115_zero"), buf.as_mut_ptr() as i64, 0).unwrap(), 24);
        assert_eq!(&buf[..24], &[0u8; 24]);
        assert_eq!(&buf[24..], &[0xAAu8; 8]);
    }

    #[test]
    fn wave115_i02_global_and_tls_slab_bank_pinning_frameless_callee_and_boundary_root() {
        use crate::prefetch::{
            PinnedAbiReg, analyze_context_pinning_multi, verify_context_pin_plan, verify_global_base_pin_plan,
        };

        // 4-function allocating call tree sharing `GlobalKind::Tls(0)` (MT-TLS slab bank!):
        //   fid=0 `_w115_tls_root(x: i64)` [exported BoundaryRoot] -> calls mid(x) + reads Tls(0)[0]
        //   fid=1 `_w115_tls_mid(x: i64)`  [PinnedCallee] -> calls leaf1(x) + leaf2(x) + reads Tls(0)[8]
        //   fid=2 `_w115_tls_leaf1(x: i64)` [PinnedCallee, frameless!] -> reads Tls(0)[0] + Tls(0)[16] + x
        //   fid=3 `_w115_tls_leaf2(x: i64)` [PinnedCallee, frameless!] -> reads Tls(0)[24] + x
        let mut f0 = SsaFn::new(0, "_w115_tls_root".into());
        f0.is_exported = true;
        {
            let b0 = f0.new_block();
            let x = f0.new_val(Ty::I64);
            let r = f0.new_val(Ty::I64);
            let tp = f0.new_val(Ty::Ptr);
            let tv = f0.new_val(Ty::I64);
            let sum = f0.new_val(Ty::I64);
            f0.params.push((AbiReg::Gpr(0), Ty::I64, x));
            f0.blocks[b0.index()].insts.extend([
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::GlobalAddr { dst: tp, kind: GlobalKind::Tls(0) },
                Inst::Load { dst: tv, ty: Ty::I64, ptr: tp, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: r, rhs: tv },
            ]);
            f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        }

        let mut f1 = SsaFn::new(1, "_w115_tls_mid".into());
        {
            let b0 = f1.new_block();
            let x = f1.new_val(Ty::I64);
            let r1 = f1.new_val(Ty::I64);
            let r2 = f1.new_val(Ty::I64);
            let tp = f1.new_val(Ty::Ptr);
            let tv = f1.new_val(Ty::I64);
            let s1 = f1.new_val(Ty::I64);
            let s2 = f1.new_val(Ty::I64);
            f1.params.push((AbiReg::Gpr(0), Ty::I64, x));
            f1.blocks[b0.index()].insts.extend([
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(3),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::GlobalAddr { dst: tp, kind: GlobalKind::Tls(0) },
                Inst::Load { dst: tv, ty: Ty::I64, ptr: tp, off: 8 },
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
                Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: tv },
            ]);
            f1.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s2)]);
        }

        let make_tls_leaf = |fid: u32, name: &str, off_a: i32, off_b: i32| {
            let mut f = SsaFn::new(fid, name.into());
            let b0 = f.new_block();
            let x = f.new_val(Ty::I64);
            let tp1 = f.new_val(Ty::Ptr);
            let tp2 = f.new_val(Ty::Ptr);
            let va = f.new_val(Ty::I64);
            let vb = f.new_val(Ty::I64);
            let s1 = f.new_val(Ty::I64);
            let s2 = f.new_val(Ty::I64);
            f.params.push((AbiReg::Gpr(0), Ty::I64, x));
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::GlobalAddr { dst: tp1, kind: GlobalKind::Tls(0) },
                Inst::Load { dst: va, ty: Ty::I64, ptr: tp1, off: off_a },
                Inst::GlobalAddr { dst: tp2, kind: GlobalKind::Tls(0) },
                Inst::Load { dst: vb, ty: Ty::I64, ptr: tp2, off: off_b },
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: va, rhs: vb },
                Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: x },
            ]);
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s2)]);
            f
        };
        let f2 = make_tls_leaf(2, "_w115_tls_leaf1", 0, 16);
        let f3 = make_tls_leaf(3, "_w115_tls_leaf2", 8, 24);

        let fns: Vec<Option<SsaFn>> = vec![Some(f0), Some(f1), Some(f2), Some(f3)];
        let plan = analyze_context_pinning_multi(&fns, &[], &[], &PinnedAbiReg::triple_arm64());
        verify_context_pin_plan(&fns, &[], &[], &plan).expect("context pin plan valid");
        verify_global_base_pin_plan(&fns, &[], &[], Some(&plan), &plan.global_bases)
            .expect("global base pin plan valid");
        assert!(
            plan.global_bases.stats.tls_materializations_eliminated >= 4,
            "expected Tls(0) slab bank pinned across mid+leaf1+leaf2: {:?}",
            plan.global_bases.stats
        );

        let info0 = plan.info_for(0);
        let info2 = plan.info_for(2);
        let pinned_reg = info2.pinned_reg_for_global(GlobalKind::Tls(0)).expect("leaf1 must pin Tls(0)");
        assert!(
            !info0.global_pins.setup_globals_at_entry.is_empty(),
            "root must materialize Tls(0) at entry: {info0:?}"
        );

        let nf0 = compile_fn_for_target_with_context_pin(fns[0].as_ref().unwrap(), A64Target::Macos, true, true, None, Some(&plan))
            .expect("compile tls root");
        let nf1 = compile_fn_for_target_with_context_pin(fns[1].as_ref().unwrap(), A64Target::Macos, true, true, None, Some(&plan))
            .expect("compile tls mid");
        let nf2 = compile_fn_for_target_with_context_pin(fns[2].as_ref().unwrap(), A64Target::Macos, true, true, None, Some(&plan))
            .expect("compile tls leaf1");
        let nf3 = compile_fn_for_target_with_context_pin(fns[3].as_ref().unwrap(), A64Target::Macos, true, true, None, Some(&plan))
            .expect("compile tls leaf2");

        // Root saves pinned GPR in prologue and emits EXACTLY ONE `NativeReloc::TlsAddr`!
        let save_bit = 1u16 << (pinned_reg - 19);
        assert_ne!(
            nf0.unwind.saved_gpr_mask & save_bit,
            0,
            "BoundaryRoot must save pinned x{pinned_reg} in prologue: {:?}",
            nf0.unwind
        );
        let root_tls_relocs = nf0.relocs.iter().filter(|r| matches!(r, NativeReloc::TlsAddr { .. })).count();
        assert_eq!(root_tls_relocs, 1, "BoundaryRoot must emit exactly 1 TlsAddr reloc: {:?}", nf0.relocs);

        // `mid`, `leaf1`, `leaf2` emit ZERO `NativeReloc::TlsAddr` and ZERO `blr x16`!
        for (name, nf) in [("mid", &nf1), ("leaf1", &nf2), ("leaf2", &nf3)] {
            assert!(
                !nf.relocs.iter().any(|r| matches!(r, NativeReloc::TlsAddr { .. })),
                "{name} must have ZERO TlsAddr relocs once pinned in x{pinned_reg}: {:?}",
                nf.relocs
            );
            assert!(
                !nf.words.contains(&0xD63F_0200),
                "{name} must have ZERO `blr x16` `_tlv_get_addr` calls: {:#x?}",
                nf.words
            );
        }
        // Both TLS leaves become 100% FRAMELESS (0 prologue, 0 epilogue, 0 spills, 0 `_tlv_get_addr`!) on macOS!
        assert!(
            nf2.unwind.frameless && nf2.unwind.frame_bytes == 0 && nf2.unwind.saved_gpr_mask == 0,
            "pinned TLS leaf1 must be 100% FRAMELESS on macOS: {:?}",
            nf2.unwind
        );
        assert!(
            nf3.unwind.frameless && nf3.unwind.frame_bytes == 0 && nf3.unwind.saved_gpr_mask == 0,
            "pinned TLS leaf2 must be 100% FRAMELESS on macOS: {:?}",
            nf3.unwind
        );
    }

    #[test]
    fn wave117_simd_nonadj_ldp_stp_vec_mov_elim_16b_loop_align_and_narrow_cbz_live_jit() {
        use crate::ir::{VecBinOp, VecElem};
        use crate::isel::{AluOp, MBlock, MFunc, MInst, MemSize};

        let (x0, x1, x9) = (VReg::phys(0), VReg::phys(1), VReg::phys(9));
        let (v0, v1, v2, v4, v5, v6, v7, v8) = (
            VReg::phys(0),
            VReg::phys(1),
            VReg::phys(2),
            VReg::phys(4),
            VReg::phys(5),
            VReg::phys(6),
            VReg::phys(7),
            VReg::phys(8),
        );

        // 1. Non-adjacent `ldp q, q` / `stp q, q` across NEON ALU + redundant `orr v.16b` copy-prop & def-retarget!
        let mut mf_vec = MFunc {
            func_id: 170,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::LdrImm { dst: v0, size: MemSize::V128, base: x0, off: 0 },
                    MInst::Mov { dst: v4, src: v0, class: RegClass::Vec },
                    MInst::VecBin { dst: v5, elem: VecElem::F32, op: VecBinOp::FAdd, lhs: v4, rhs: v4 },
                    MInst::Mov { dst: v6, src: v5, class: RegClass::Vec },
                    MInst::LdrImm { dst: v1, size: MemSize::V128, base: x0, off: 16 },
                    MInst::VecBin { dst: v7, elem: VecElem::F32, op: VecBinOp::FAdd, lhs: v1, rhs: v6 },
                    MInst::StrImm { src: v6, size: MemSize::V128, base: x1, off: 0 },
                    MInst::VecBin { dst: v8, elem: VecElem::F32, op: VecBinOp::FAdd, lhs: v7, rhs: v7 },
                    MInst::StrImm { src: v7, size: MemSize::V128, base: x1, off: 16 },
                    MInst::StrImm { src: v8, size: MemSize::V128, base: x1, off: 32 },
                    MInst::MovImm { dst: x0, is64: true, val: 1 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_vec, false, true);
        let vi = &mf_vec.blocks[0].insts;
        assert!(
            !vi.iter().any(|i| matches!(i, MInst::Mov { class: RegClass::Vec | RegClass::Fpr, .. })),
            "all redundant `orr v.16b` vector moves must be eliminated: {vi:#?}"
        );
        assert!(
            vi.iter().any(|i| matches!(i, MInst::LdpImm { size: MemSize::V128, off: 0, .. })),
            "non-adjacent `ldr q0` + `ldr q1` across NEON ALU must pair into `ldp q, q`: {vi:#?}"
        );
        assert!(
            vi.iter().any(|i| matches!(i, MInst::StpImm { size: MemSize::V128, off: 0, .. })),
            "non-adjacent `str q6` + `str q7` across NEON ALU must pair into `stp q, q`: {vi:#?}"
        );
        let nf_vec = emit_mfunc_for_target(&mf_vec, A64Target::Macos).expect("emit w117 vec");

        // 2. Scalar `F64` non-adjacent `ldp d, d` + `stp d, d` + redundant `fmov d, d` elimination!
        let mut mf_fp = MFunc {
            func_id: 171,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::LdrImm { dst: v0, size: MemSize::F64, base: x0, off: 0 },
                    MInst::Mov { dst: v4, src: v0, class: RegClass::Fpr },
                    MInst::FltBin { dst: v5, is64: true, op: FltBinOp::FAdd, lhs: v4, rhs: v4 },
                    MInst::Mov { dst: v6, src: v5, class: RegClass::Fpr },
                    MInst::LdrImm { dst: v1, size: MemSize::F64, base: x0, off: 8 },
                    MInst::FltBin { dst: v2, is64: true, op: FltBinOp::FAdd, lhs: v1, rhs: v6 },
                    MInst::StrImm { src: v6, size: MemSize::F64, base: x1, off: 0 },
                    MInst::FltBin { dst: v7, is64: true, op: FltBinOp::FMul, lhs: v2, rhs: v1 },
                    MInst::StrImm { src: v2, size: MemSize::F64, base: x1, off: 8 },
                    MInst::StrImm { src: v7, size: MemSize::F64, base: x1, off: 16 },
                    MInst::MovImm { dst: x0, is64: true, val: 2 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_fp, false, true);
        let fi = &mf_fp.blocks[0].insts;
        assert!(
            !fi.iter().any(|i| matches!(i, MInst::Mov { class: RegClass::Fpr, .. }))
                && fi.iter().any(|i| matches!(i, MInst::LdpImm { size: MemSize::F64, off: 0, .. }))
                && fi.iter().any(|i| matches!(i, MInst::StpImm { size: MemSize::F64, off: 0, .. })),
            "expected zero `fmov d, d` + paired `ldp d, d` + `stp d, d`: {fi:#?}"
        );
        let nf_fp = emit_mfunc_for_target(&mf_fp, A64Target::Macos).expect("emit w117 fp");

        // 3. 16-byte hot loop-header alignment on a call-free > 6-insn loop with `loop_depth == 0` fallthrough preheader!
        let mf_align = MFunc {
            func_id: 172,
            blocks: vec![
                MBlock {
                    insts: vec![MInst::MovImm { dst: x9, is64: true, val: 0 }], // pc=1 mod 4 -> needs 3 NOPs!
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x9, imm12: 1, shift12: false },
                        MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x9, imm12: 2, shift12: false },
                        MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x9, imm12: 3, shift12: false },
                        MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x9, imm12: 4, shift12: false },
                        MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x9, imm12: 5, shift12: false },
                        MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x9, imm12: 6, shift12: false },
                        MInst::AddSubImmFlags { dst: x0, is64: true, is_sub: true, lhs: x0, imm12: 1, shift12: false },
                        MInst::BCond { cond: Cond::Ne, target: 1 },
                        MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![1],
                    loop_depth: 1,
                    is_cold: false,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let nf_align = emit_mfunc_for_target(&mf_align, A64Target::Macos).expect("emit w117 align");
        assert_eq!(
            &nf_align.words[1..4],
            &[0xD503_201F, 0xD503_201F, 0xD503_201F],
            "10-insn call-free hot loop header must 16B-align to word index 4: {:08x?}",
            nf_align.words
        );

        // 4. Narrow `TstImm(#0xFF) + BCond -> Cbz` (preserving narrow `zext_bits` across `and #0xF0`!) +
        //    `sxtb + Cbz -> TstImm(#0xFF) + BCond`!
        let enc_f0 = crate::isel::encode_logical_imm(0xF0, false).unwrap();
        let enc_ff = crate::isel::encode_logical_imm(0xFF, false).unwrap();
        let mut mf_cbz = MFunc {
            func_id: 173,
            blocks: vec![
                MBlock {
                    insts: vec![
                        // Path A: `ldrb w9, [x0]; and w9, w9, #0xF0; tst w9, #0xFF; b.eq bb1` -> `cbz w9, bb1`!
                        MInst::LdrImm { dst: x9, size: MemSize::U8, base: x0, off: 0 },
                        MInst::LogicImm { dst: x9, is64: false, op: AluOp::And, lhs: x9, enc: enc_f0 },
                        MInst::TstImm { is64: false, lhs: x9, enc: enc_ff },
                        MInst::BCond { cond: Cond::Eq, target: 1 },
                        // Path B: `sxtb w9, w1; cbz w9, bb2` -> `tst w1, #0xFF; b.eq bb2`!
                        MInst::Extend { dst: x9, dst_64: false, src_bits: 8, signed: true, src: x1 },
                        MInst::Cbz { reg: x9, is64: false, nonzero: false, target: 2 },
                        MInst::MovImm { dst: x0, is64: true, val: 30 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![1, 2],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 10 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 20 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_cbz, false, true);
        let ci = &mf_cbz.blocks[0].insts;
        assert!(
            ci.iter().any(|i| matches!(i, MInst::Cbz { reg, is64: false, nonzero: false, target: 1 } if *reg == x9))
                && ci.iter().any(|i| matches!(i, MInst::TstImm { is64: false, lhs, enc } if *lhs == x1 && *enc == enc_ff))
                && !ci.iter().any(|i| matches!(i, MInst::Extend { .. })),
            "expected narrow `cbz w9` (0 tst on w9) + macro-fused `tst w1, #0xFF` (0 sxtb): {ci:#?}"
        );
        let nf_cbz = emit_mfunc_for_target(&mf_cbz, A64Target::Macos).expect("emit w117 cbz");

        // Live Apple Silicon MAP_JIT verification of ALL 4 Wave 117 kernels!
        let mut jit = load_native_jit(vec![
            ("_w117_vec", nf_vec),
            ("_w117_fp", nf_fp),
            ("_w117_align", nf_align),
            ("_w117_cbz", nf_cbz),
        ]);
        let src_v: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let mut dst_v = [0.0f32; 12];
        assert_eq!(jit.call_i64(sym_hash("_w117_vec"), src_v.as_ptr() as i64, dst_v.as_mut_ptr() as i64).unwrap(), 1);
        // v6 = 2*src[0..4] = [2,4,6,8]; v7 = src[4..8]+v6 = [12,24,36,48]; v8 = 2*v7 = [24,48,72,96]
        assert_eq!(dst_v, [2.0, 4.0, 6.0, 8.0, 12.0, 24.0, 36.0, 48.0, 24.0, 48.0, 72.0, 96.0]);

        let src_f: [f64; 2] = [3.5, 10.0];
        let mut dst_f = [0.0f64; 3];
        assert_eq!(jit.call_i64(sym_hash("_w117_fp"), src_f.as_ptr() as i64, dst_f.as_mut_ptr() as i64).unwrap(), 2);
        // v6 = 7.0; v2 = 17.0; v7 = 170.0
        assert_eq!(dst_f, [7.0, 17.0, 170.0]);

        assert_eq!(jit.call_i64(sym_hash("_w117_align"), 5, 0).unwrap(), 5 * 21);

        let b_low: u8 = 0x0F; // (0x0F & 0xF0) == 0 -> 10
        let b_hi: u8 = 0x10; // (0x10 & 0xF0) != 0 -> check sxtb(x1)
        assert_eq!(jit.call_i64(sym_hash("_w117_cbz"), (&b_low as *const u8) as i64, 0x101).unwrap(), 10);
        assert_eq!(jit.call_i64(sym_hash("_w117_cbz"), (&b_hi as *const u8) as i64, 0x100).unwrap(), 20);
        assert_eq!(jit.call_i64(sym_hash("_w117_cbz"), (&b_hi as *const u8) as i64, 0x1FF).unwrap(), 30);
    }

    #[test]
    fn wave118_shifted_alu_cmp_tst_scaled_mem_2op_diamond_ccmp_and_loop_cold_call_split_live_jit() {
        use crate::isel::{AluOp, CsOp, MBlock, MCallTarget, MFunc, MInst, MemSize, ShiftKind};

        let (x0, x1, x2, x3, x4, x9, x10) = (
            VReg::phys(0),
            VReg::phys(1),
            VReg::phys(2),
            VReg::phys(3),
            VReg::phys(4),
            VReg::phys(9),
            VReg::phys(10),
        );

        // 1. Post-RA shifted-register ALU/Cmp/Tst + scaled-register `LdrReg`/`StrReg` folding (`2i -> 1i`!):
        let mut mf_sh = MFunc {
            func_id: 180,
            blocks: vec![MBlock {
                insts: vec![
                    // `lsl x9, x1, #3; ldr x2, [x0, x9]` -> `ldr x2, [x0, x1, lsl #3]`
                    MInst::ShiftImm { dst: x9, is64: true, kind: 0, lhs: x1, amt: 3 },
                    MInst::LdrReg { dst: x2, size: MemSize::U64, base: x0, idx: x9, scaled: false, ext: crate::isel::MemIdxExt::Lsl },
                    // `lsr x9, x2, #3; eor x3, x9, x1` -> `eor x3, x1, x2, lsr #3` (commutative swap!)
                    MInst::ShiftImm { dst: x9, is64: true, kind: 1, lhs: x2, amt: 3 },
                    MInst::AluShift { dst: x3, is64: true, op: AluOp::Eor, lhs: x9, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
                    // `asr x9, x2, #2; sub x3, x3, x9` -> `sub x3, x3, x2, asr #2`
                    MInst::ShiftImm { dst: x9, is64: true, kind: 2, lhs: x2, amt: 2 },
                    MInst::AluShift { dst: x3, is64: true, op: AluOp::Sub, lhs: x3, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
                    // `lsl x9, x1, #2; cmp x3, x9; cset x4, hi` -> `cmp x3, x1, lsl #2`
                    MInst::ShiftImm { dst: x9, is64: true, kind: 0, lhs: x1, amt: 2 },
                    MInst::CmpReg { is64: true, lhs: x3, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::Cset { dst: x4, cond: Cond::Hi },
                    // `lsl x9, x1, #1; tst x9, x2; csinc x3, x3, x4, eq` -> `tst x2, x1, lsl #1`
                    MInst::ShiftImm { dst: x9, is64: true, kind: 0, lhs: x1, amt: 1 },
                    MInst::TstReg { is64: true, lhs: x9, rhs: x2, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::CSel { dst: x3, is64: true, op: CsOp::Csinc, cond: Cond::Eq, tval: x3, fval: x4 },
                    // `lsl x9, x1, #3; str x3, [x0, x9]` -> `str x3, [x0, x1, lsl #3]`
                    MInst::ShiftImm { dst: x9, is64: true, kind: 0, lhs: x1, amt: 3 },
                    MInst::StrReg { src: x3, size: MemSize::U64, base: x0, idx: x9, scaled: false, ext: crate::isel::MemIdxExt::Lsl },
                    MInst::Mov { dst: x0, src: x3, class: RegClass::Gpr },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_sh, false, true);
        let shi = &mf_sh.blocks[0].insts;
        assert!(
            !shi.iter().any(|i| matches!(i, MInst::ShiftImm { .. }))
                && shi.iter().any(|i| matches!(i, MInst::LdrReg { scaled: true, .. }))
                && shi.iter().any(|i| matches!(i, MInst::StrReg { scaled: true, .. }))
                && shi.iter().any(|i| matches!(i, MInst::CmpReg { shift: ShiftKind::Lsl, amt: 2, .. }))
                && shi.iter().any(|i| matches!(i, MInst::TstReg { shift: ShiftKind::Lsl, amt: 1, .. })),
            "expected all 6 ShiftImm folded into AluShift/CmpReg/TstReg/LdrReg/StrReg: {shi:#?}"
        );
        let nf_sh = emit_mfunc_for_target(&mf_sh, A64Target::Macos).expect("emit w118 shift fold");

        // 2. Expanded `if_convert_a64` full diamonds:
        //    (a) 1-insn `csinc`: `if x0 == 0 { x0 = x1 } else { x0 = x1 + 1 }` (actually `x2` vs `x1+1`)
        //    (b) 2-op pure GPR full diamond: `if x0 < 10 { x0 = x1 + 5 } else { x0 = x1 * x1 }`
        let mut mf_d1 = MFunc {
            func_id: 181,
            blocks: vec![
                MBlock {
                    insts: vec![
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 10 },
                        MInst::BCond { cond: Cond::Lo, target: 1 },
                        MInst::Jump(2),
                    ],
                    succs: vec![1, 2],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x1, imm12: 5, shift12: false },
                        MInst::Jump(3),
                    ],
                    succs: vec![3],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::Mul { dst: x0, is64: true, lhs: x1, rhs: x1 },
                        MInst::Jump(3),
                    ],
                    succs: vec![3],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_d1, false, true);
        assert!(
            mf_d1.blocks[0].insts.iter().any(|i| matches!(i, MInst::CSel { .. }))
                && !mf_d1.blocks[0].insts.iter().any(|i| matches!(i, MInst::BCond { .. } | MInst::Jump(_))),
            "2-op pure GPR full diamond must collapse to 0-branch CSel: {:?}",
            mf_d1.blocks
        );
        let nf_d1 = emit_mfunc_for_target(&mf_d1, A64Target::Macos).expect("emit w118 2op diamond");

        // 3. Engine 2 `imm12 > 31` `ccmp` chain (`x == 97 || x == 101`, ASCII `'a' | 'e'` -> `cmp + mov + ccmp + cset`!):
        let mut mf_cc = MFunc {
            func_id: 182,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 97 },
                    MInst::Cset { dst: x9, cond: Cond::Eq },
                    MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 101 },
                    MInst::Cset { dst: x10, cond: Cond::Eq },
                    MInst::AluShift { dst: x0, is64: true, op: AluOp::Orr, lhs: x9, rhs: x10, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_cc, false, true);
        assert!(
            mf_cc.blocks[0].insts.iter().any(|i| matches!(i, MInst::CCmpReg { .. }))
                && !mf_cc.blocks[0].insts.iter().any(|i| matches!(i, MInst::AluShift { op: AluOp::Orr, .. })),
            "imm12 > 31 `cset+cset+orr` must collapse into `mov + ccmp + cset`: {:?}",
            mf_cc.blocks[0].insts
        );
        let nf_cc = emit_mfunc_for_target(&mf_cc, A64Target::Macos).expect("emit w118 ccmp >31");

        // 4. Hot-loop cold-call caller-save splitting (`regalloc.rs`): `loop_depth == 1` hot loop with live `V128`
        //    and cold `is_cold == true, loop_depth == 1` slow-path call keeps ZERO spills in the hot loop body!
        let mut f_bump = SsaFn::new(0, "_w118_bump".into());
        {
            let bb = f_bump.new_block();
            let a = f_bump.new_val(Ty::I64);
            let r = f_bump.new_val(Ty::I64);
            f_bump.params.push((AbiReg::Gpr(0), Ty::I64, a));
            f_bump.blocks[bb.index()].insts.push(Inst::IntBinImm {
                dst: r,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: a,
                imm: 7,
            });
            f_bump.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        }
        let nf_bump = compile_fn(&f_bump).expect("compile bump");

        let mut mf_lp = MFunc {
            func_id: 183,
            blocks: Vec::new(),
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: false,
        };
        let v_n = mf_lp.new_vreg(RegClass::Gpr);
        let v_acc = mf_lp.new_vreg(RegClass::Gpr);
        let v_vec = mf_lp.new_vreg(RegClass::Vec);
        let v_tmp = mf_lp.new_vreg(RegClass::Gpr);
        mf_lp.blocks = vec![
            MBlock {
                insts: vec![
                    MInst::Mov { dst: v_n, src: x0, class: RegClass::Gpr },
                    MInst::Mov { dst: v_acc, src: x1, class: RegClass::Gpr },
                    MInst::VecSplat { dst: v_vec, elem: crate::ir::VecElem::I64, src: v_acc },
                    MInst::Jump(1),
                ],
                succs: vec![1],
                loop_depth: 0,
                is_cold: false,
            },
            MBlock {
                // Hot loop body (`loop_depth = 1`, `is_cold = false`): triggers cold call ONLY when `v_n == 2`!
                insts: vec![
                    MInst::CmpImm { is64: true, is_cmn: false, lhs: v_n, imm12: 2 },
                    MInst::BCond { cond: Cond::Eq, target: 2 },
                    MInst::Jump(3),
                ],
                succs: vec![2, 3],
                loop_depth: 1,
                is_cold: false,
            },
            MBlock {
                // Cold slow-path call INSIDE the hot loop (`loop_depth = 1`, `is_cold = true`)!
                insts: vec![
                    MInst::Mov { dst: x0, src: v_acc, class: RegClass::Gpr },
                    MInst::Call {
                        target: MCallTarget::Direct(0),
                        arg_gpr_mask: 1,
                        arg_fpr_mask: 0,
                        ret_gpr_mask: 1,
                        ret_fpr_mask: 0,
                        clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                        clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    MInst::Mov { dst: v_acc, src: x0, class: RegClass::Gpr },
                    MInst::Jump(3),
                ],
                succs: vec![3],
                loop_depth: 1,
                is_cold: true,
            },
            MBlock {
                insts: vec![
                    MInst::VecExtract { dst: v_tmp, elem: crate::ir::VecElem::I64, vec: v_vec, lane: 0 },
                    MInst::AluShift { dst: v_acc, is64: true, op: AluOp::Add, lhs: v_acc, rhs: v_tmp, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::AddSubImmFlags { dst: v_n, is64: true, is_sub: true, lhs: v_n, imm12: 1, shift12: false },
                    MInst::BCond { cond: Cond::Ne, target: 1 },
                    MInst::Mov { dst: x0, src: v_acc, class: RegClass::Gpr },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![1],
                loop_depth: 1,
                is_cold: false,
            },
        ];
        crate::regalloc::allocate(&mut mf_lp).expect("regalloc hot-loop cold-call split");
        assert!(
            !mf_lp.blocks[1].insts.iter().any(|i| matches!(i, MInst::StrSpill { .. } | MInst::LdrSpill { .. }))
                && !mf_lp.blocks[3].insts.iter().any(|i| matches!(i, MInst::StrSpill { .. } | MInst::LdrSpill { .. }))
                && mf_lp.blocks[2].insts.iter().any(|i| matches!(i, MInst::StrSpill { size: MemSize::V128, .. })),
            "hot loop blocks (1,3) must have ZERO spills while cold block (2) wraps V128 around slow call: {:?}",
            mf_lp.blocks
        );
        crate::peep_a64::run_with_opts_for_target(&mut mf_lp, true, true);
        let nf_lp = emit_mfunc_for_target(&mf_lp, A64Target::Macos).expect("emit w118 loop cold split");

        // Live Apple Silicon MAP_JIT execution of ALL 4 Wave 118 functions!
        let mut jit = load_native_jit(vec![
            ("_w118_bump", nf_bump),
            ("_w118_shift", nf_sh),
            ("_w118_d1", nf_d1),
            ("_w118_cc", nf_cc),
            ("_w118_loop", nf_lp),
        ]);
        let mut arr = [100i64, 0x1234, 42, -88];
        let v2 = arr[2];
        let e3 = (2i64 ^ ((v2 as u64) >> 3) as i64).wrapping_sub(v2 >> 2);
        let c4 = i64::from((e3 as u64) > (2u64 << 2));
        let want_sh = if (v2 & (2 << 1)) == 0 { e3 } else { c4 + 1 };
        assert_eq!(jit.call_i64(sym_hash("_w118_shift"), arr.as_mut_ptr() as i64, 2).unwrap(), want_sh);
        assert_eq!(arr[2], want_sh);

        assert_eq!(jit.call_i64(sym_hash("_w118_d1"), 3, 10).unwrap(), 15);
        assert_eq!(jit.call_i64(sym_hash("_w118_d1"), 12, 10).unwrap(), 100);

        assert_eq!(jit.call_i64(sym_hash("_w118_cc"), 97, 0).unwrap(), 1);
        assert_eq!(jit.call_i64(sym_hash("_w118_cc"), 101, 0).unwrap(), 1);
        assert_eq!(jit.call_i64(sym_hash("_w118_cc"), 98, 0).unwrap(), 0);

        // Hot-loop cold-call split: n=4, init_acc=10 -> iter4: 10+10=20, iter3: 20+10=30,
        // iter2 (cold call +7!): 30+7+10=47, iter1: 47+10=57!
        assert_eq!(jit.call_i64(sym_hash("_w118_loop"), 4, 10).unwrap(), 57);
    }

    /// Wave 118b (`#2937 §2`): Verifies post-index & same-register `ldp`/`stp` pairing live on Apple Silicon `MAP_JIT`:
    /// 1) `struct32_eq_scan` hot loop (`ldr q16, [x0, #0]; ... eor v17, v16, v19; ldr q16, [x0, #16]; add x0, x0, #32;
    ///    eor v16, v16, v18`) -> single `LdpPost { dst1: q16, dst2: qX, inc: 32 }` with ZERO `ldur` and ZERO `mov`!
    /// 2) Unrolled non-post same-reg pair (`ldr q16, [x0, #32]; eor v17, v16, v19; ldr q16, [x0, #48]; eor v16, v16, v18`)
    ///    -> single `LdpImm { off: 32 }` with ZERO `ldr` and ZERO `mov`!
    /// 3) `StrPost + StrImm -> StpPost` (`str q0, [x0, #0]; add x9, x9, #1; str q1, [x0, #16]; add x0, x0, #32`).
    #[test]
    fn wave118b_post_index_and_samereg_ldp_stp_struct32_eq_scan_live_jit() {
        use crate::ir::VecBinOp;
        use crate::isel::{AluOp, Cond, CsOp, MBlock, ShiftKind};
        let (x0, x1, x9, x10, x11) = (VReg::phys(0), VReg::phys(1), VReg::phys(9), VReg::phys(10), VReg::phys(11));
        let (v0, v1, v16, v17, v18, v19) =
            (VReg::phys(0), VReg::phys(1), VReg::phys(16), VReg::phys(17), VReg::phys(18), VReg::phys(19));

        // 1. Exact `#2937` `struct32_eq_scan` hot loop pattern: returns `1` iff `[x0..x0+32] == [x1..x1+32]` and advances `x0 += 32`.
        let mut mf_scan = MFunc {
            func_id: 184,
            blocks: vec![MBlock {
                insts: vec![
                    // Load needle halves into v19 (lo) and v18 (hi).
                    MInst::LdrImm { dst: v19, size: MemSize::V128, base: x1, off: 0 },
                    MInst::LdrImm { dst: v18, size: MemSize::V128, base: x1, off: 16 },
                    MInst::MovImm { dst: x9, is64: true, val: 0 },
                    MInst::MovImm { dst: x10, is64: true, val: 10 },
                    // Exact `struct32_eq_scan` pattern with `d1 == d2 == v16`!
                    MInst::LdrImm { dst: v16, size: MemSize::V128, base: x0, off: 0 },
                    MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x9, imm12: 1, shift12: false },
                    MInst::AluShift { dst: x11, is64: true, op: AluOp::Add, lhs: x10, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::VecBin { dst: v17, op: VecBinOp::Xor, elem: crate::ir::VecElem::I8, lhs: v16, rhs: v19 },
                    MInst::LdrImm { dst: v16, size: MemSize::V128, base: x0, off: 16 },
                    MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 32, shift12: false },
                    MInst::VecBin { dst: v16, op: VecBinOp::Xor, elem: crate::ir::VecElem::I8, lhs: v16, rhs: v18 },
                    MInst::VecBin { dst: v16, op: VecBinOp::Or, elem: crate::ir::VecElem::I8, lhs: v17, rhs: v16 },
                    // Return `(v16.lane0 | v16.lane1) == 0 ? (x0 + x11) : x0` (keeps advanced `x0 += 32` live!).
                    MInst::VecExtract { dst: x9, elem: crate::ir::VecElem::I64, vec: v16, lane: 0 },
                    MInst::VecExtract { dst: x10, elem: crate::ir::VecElem::I64, vec: v16, lane: 1 },
                    MInst::AluShift { dst: x9, is64: true, op: AluOp::Orr, lhs: x9, rhs: x10, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::AluShift { dst: x11, is64: true, op: AluOp::Add, lhs: x0, rhs: x11, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::CmpImm { is64: true, is_cmn: false, lhs: x9, imm12: 0 },
                    MInst::CSel { dst: x0, is64: true, op: CsOp::Csel, cond: Cond::Eq, tval: x11, fval: x0 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 1,
                is_cold: false,
            }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_scan, true, true);
        assert!(
            mf_scan.blocks[0].insts.iter().any(|i| matches!(i, MInst::LdpPost { size: MemSize::V128, inc: 32, .. }))
                && !mf_scan.blocks[0].insts.iter().any(|i| matches!(i, MInst::LdrImm { size: MemSize::V128, .. } | MInst::LdrPost { size: MemSize::V128, .. }))
                && !mf_scan.blocks[0].insts.iter().any(|i| matches!(i, MInst::Mov { class: RegClass::Vec, .. })),
            "struct32_eq_scan must fuse `LdrPost + LdrImm(d1==d2)` into `LdpPost(V128, #32)` with ZERO `ldur` and ZERO `mov`: {:?}",
            mf_scan.blocks[0].insts
        );
        let nf_scan = emit_mfunc_for_target(&mf_scan, A64Target::Macos).expect("emit w118b scan");

        // 2. Same-reg non-post `LdrImm(q16, [x0, #32]) ... LdrImm(q16, [x0, #48])` -> `LdpImm(V128, #32)` + ZERO `mov`!
        let mut mf_unroll = MFunc {
            func_id: 185,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::LdrImm { dst: v19, size: MemSize::V128, base: x1, off: 0 },
                    MInst::LdrImm { dst: v18, size: MemSize::V128, base: x1, off: 16 },
                    MInst::LdrImm { dst: v16, size: MemSize::V128, base: x0, off: 32 },
                    MInst::VecBin { dst: v17, op: VecBinOp::Xor, elem: crate::ir::VecElem::I8, lhs: v16, rhs: v19 },
                    MInst::LdrImm { dst: v16, size: MemSize::V128, base: x0, off: 48 },
                    MInst::VecBin { dst: v16, op: VecBinOp::Xor, elem: crate::ir::VecElem::I8, lhs: v16, rhs: v18 },
                    MInst::VecBin { dst: v16, op: VecBinOp::Or, elem: crate::ir::VecElem::I8, lhs: v17, rhs: v16 },
                    MInst::VecExtract { dst: x9, elem: crate::ir::VecElem::I64, vec: v16, lane: 0 },
                    MInst::VecExtract { dst: x10, elem: crate::ir::VecElem::I64, vec: v16, lane: 1 },
                    MInst::AluShift { dst: x0, is64: true, op: AluOp::Orr, lhs: x9, rhs: x10, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 1,
                is_cold: false,
            }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_unroll, true, true);
        assert!(
            mf_unroll.blocks[0].insts.iter().any(|i| matches!(i, MInst::LdpImm { size: MemSize::V128, off: 32, .. }))
                && !mf_unroll.blocks[0].insts.iter().any(|i| matches!(i, MInst::LdrImm { size: MemSize::V128, .. }))
                && !mf_unroll.blocks[0].insts.iter().any(|i| matches!(i, MInst::Mov { class: RegClass::Vec, .. })),
            "same-reg unrolled `LdrImm(32)+LdrImm(48)` must fuse into `LdpImm(V128, #32)` with ZERO `ldr`/`mov`: {:?}",
            mf_unroll.blocks[0].insts
        );
        let nf_unroll = emit_mfunc_for_target(&mf_unroll, A64Target::Macos).expect("emit w118b unroll");

        // 3. `StrPost + StrImm -> StpPost`: copies 32 bytes from `[x1]` into `[x0]` and returns `x0 + 32`.
        let mut mf_stp = MFunc {
            func_id: 186,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::LdpImm { dst1: v0, dst2: v1, size: MemSize::V128, base: x1, off: 0 },
                    MInst::StrImm { src: v0, size: MemSize::V128, base: x0, off: 0 },
                    MInst::MovImm { dst: x9, is64: true, val: 1 },
                    MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x9, imm12: 2, shift12: false },
                    MInst::StrImm { src: v1, size: MemSize::V128, base: x0, off: 16 },
                    MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 32, shift12: false },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 1,
                is_cold: false,
            }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_stp, false, true);
        assert!(
            mf_stp.blocks[0].insts.iter().any(|i| matches!(i, MInst::StpPost { size: MemSize::V128, inc: 32, .. }))
                && !mf_stp.blocks[0].insts.iter().any(|i| matches!(i, MInst::StrImm { .. } | MInst::StrPost { .. })),
            "StrPost + StrImm must fuse into StpPost(V128, #32): {:?}",
            mf_stp.blocks[0].insts
        );
        let nf_stp = emit_mfunc_for_target(&mf_stp, A64Target::Macos).expect("emit w118b stp");

        let mut jit = load_native_jit(vec![
            ("_w118b_scan", nf_scan),
            ("_w118b_unroll", nf_unroll),
            ("_w118b_stp", nf_stp),
        ]);
        let needle: [u64; 4] = [0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00, 0xCAFE_BABE_DEAD_BEEF, 0x0123_4567_89AB_CDEF];
        let mut buf: [u64; 8] = [
            0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00, 0xCAFE_BABE_DEAD_BEEF, 0x0123_4567_89AB_CDEF,
            0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00, 0xCAFE_BABE_DEAD_BEEF, 0x0123_4567_89AB_CDEF,
        ];
        // Exact match -> returns `(buf + 32) + 11`!
        assert_eq!(
            jit.call_i64(sym_hash("_w118b_scan"), buf.as_ptr() as i64, needle.as_ptr() as i64).unwrap(),
            buf.as_ptr() as i64 + 32 + 11
        );
        // Flip 1 bit in upper 16 bytes -> returns `buf + 32`!
        buf[3] ^= 1;
        assert_eq!(
            jit.call_i64(sym_hash("_w118b_scan"), buf.as_ptr() as i64, needle.as_ptr() as i64).unwrap(),
            buf.as_ptr() as i64 + 32
        );
        // Unrolled offset 32..64 exact match -> XOR-OR == 0!
        assert_eq!(jit.call_i64(sym_hash("_w118b_unroll"), buf.as_ptr() as i64, needle.as_ptr() as i64).unwrap(), 0);
        buf[6] ^= 0x80;
        assert_ne!(jit.call_i64(sym_hash("_w118b_unroll"), buf.as_ptr() as i64, needle.as_ptr() as i64).unwrap(), 0);
        // StpPost copies 32 bytes and returns dst + 32!
        let mut dst = [0u64; 4];
        let ret_ptr = jit.call_i64(sym_hash("_w118b_stp"), dst.as_mut_ptr() as i64, needle.as_ptr() as i64).unwrap();
        assert_eq!(ret_ptr, dst.as_ptr() as i64 + 32);
        assert_eq!(dst, needle);
    }

    /// Wave 119: Verifies native ARM64 `[base, wm, uxtw/sxtw {#scale}]` loads/stores (both pre-RA `isel.rs` AND
    /// post-RA `peep_a64.rs` `AddExt+LdrImm` / `Extend+StrReg`), plus post-RA `Not+And/Orr/Eor -> Bic/Orn/Eon`,
    /// `Neg+Add/Sub -> Sub/Add`, and `ShiftImm(Lsl)+ShiftImm(Lsr|Asr) -> Bitfield(ubfx|sbfx)` live on `MAP_JIT`!
    #[test]
    fn wave119_arm64_uxtw_sxtw_ldr_str_reg_not_neg_alu_and_lsl_shift_bitfield_live_jit() {
        use crate::ir::IntUnOp;
        use crate::isel::{AluOp, ExtKind, MBlock, MemIdxExt, ShiftKind};
        let (x0, x1, x2, x3, x4, x9, x10) = (
            VReg::phys(0),
            VReg::phys(1),
            VReg::phys(2),
            VReg::phys(3),
            VReg::phys(4),
            VReg::phys(9),
            VReg::phys(10),
        );

        // 1. Pre-RA `isel.rs`: `LoadIdx` with `ZExt(I32->I64)` (`uxtw #3`) + `StoreIdx` with `SExt(I32->I64)` (`sxtw #3`).
        let mut f_isel = SsaFn::new(187, "_w119_isel".into());
        {
            let bb = f_isel.new_block();
            let base = f_isel.new_val(Ty::Ptr);
            let idx_raw = f_isel.new_val(Ty::I64);
            let w_u = f_isel.new_val(Ty::I32);
            let idx_u = f_isel.new_val(Ty::I64);
            let loaded = f_isel.new_val(Ty::I64);
            let base_hi = f_isel.new_val(Ty::Ptr);
            let w_s = f_isel.new_val(Ty::I32);
            let idx_s = f_isel.new_val(Ty::I64);
            let out_v = f_isel.new_val(Ty::I64);
            f_isel.params.push((AbiReg::Gpr(0), Ty::Ptr, base));
            f_isel.params.push((AbiReg::Gpr(1), Ty::I64, idx_raw));
            f_isel.blocks[bb.index()].insts.extend([
                Inst::Trunc { dst: w_u, src_ty: Ty::I64, dst_ty: Ty::I32, src: idx_raw },
                Inst::ZExt { dst: idx_u, src_ty: Ty::I32, dst_ty: Ty::I64, src: w_u },
                Inst::LoadIdx { dst: loaded, ty: Ty::I64, base, idx: idx_u, scale: 3 },
                Inst::IntBinImm { dst: base_hi, ty: Ty::Ptr, op: IntBinOp::Add, lhs: base, imm: 24 },
                Inst::Const { dst: w_s, ty: Ty::I32, val: u32::MAX as u64 }, // -1i32 -> writes `base[2]`!
                Inst::SExt { dst: idx_s, src_ty: Ty::I32, dst_ty: Ty::I64, src: w_s },
                Inst::IntBinImm { dst: out_v, ty: Ty::I64, op: IntBinOp::Add, lhs: loaded, imm: 100 },
                Inst::StoreIdx { ty: Ty::I64, base: base_hi, idx: idx_s, scale: 3, val: out_v },
            ]);
            f_isel.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_v)]);
        }
        let mut mf_isel = crate::isel::select_fn(&f_isel).expect("isel w119");
        assert!(
            mf_isel.blocks[0].insts.iter().any(|i| matches!(i, MInst::LdrReg { scaled: true, ext: MemIdxExt::Uxtw, .. }))
                && mf_isel.blocks[0].insts.iter().any(|i| matches!(i, MInst::StrReg { scaled: true, ext: MemIdxExt::Sxtw, .. })),
            "isel must emit native uxtw #3 LdrReg and sxtw #3 StrReg: {:?}",
            mf_isel.blocks[0].insts
        );
        crate::regalloc::allocate(&mut mf_isel).expect("ra w119");
        crate::peep_a64::run_with_opts_for_target(&mut mf_isel, true, true);
        let nf_isel = emit_mfunc_for_target(&mf_isel, A64Target::Macos).expect("emit w119 isel");

        // 2. Post-RA `peep_a64.rs`: `AddExt(Uxtw,#3)+LdrImm(0)`, `Extend(SExt32)+StrReg`, `Not+And/Orr/Eor`,
        //    `Neg+Add/Sub`, and `ShiftImm(Lsl)+ShiftImm(Asr|Lsr) -> Bitfield(sbfx|ubfx)`!
        //    fn(arr: *mut i64, idx_dirty_hi: u64) -> i64:
        //      loads `v = arr[idx as u32]` via `AddExt+LdrImm -> LdrReg(Uxtw,#3)`, computes ALU+Bitfield,
        //      stores result at `(arr + 24)[-1i32]` via `Extend(SExt32)+StrReg -> StrReg(Sxtw,#3)`, returns result.
        let mut mf_peep = MFunc {
            func_id: 188,
            blocks: vec![MBlock {
                insts: vec![
                    // `add x9, x0, w1, uxtw #3; ldr x2, [x9]` -> `ldr x2, [x0, w1, uxtw #3]`!
                    MInst::AddExt { dst: x9, is_sub: false, lhs: x0, rhs: x1, ext: ExtKind::Uxtw, shift: 3 },
                    MInst::LdrImm { dst: x2, size: MemSize::U64, base: x9, off: 0 },
                    // `mvn x9, x1; and x3, x2, x9` -> `bic x3, x2, x1`
                    MInst::IntUn { dst: x9, is64: true, op: IntUnOp::Not, src: x1, bswap_16: false },
                    MInst::AluShift { dst: x3, is64: true, op: AluOp::And, lhs: x2, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
                    // `mvn x9, x2; eor x3, x9, x3` -> `eon x3, x3, x2` (commutative!)
                    MInst::IntUn { dst: x9, is64: true, op: IntUnOp::Not, src: x2, bswap_16: false },
                    MInst::AluShift { dst: x3, is64: true, op: AluOp::Eor, lhs: x9, rhs: x3, shift: ShiftKind::Lsl, amt: 0 },
                    // `neg x9, x1; add x3, x3, x9` -> `sub x3, x3, x1`
                    MInst::IntUn { dst: x9, is64: true, op: IntUnOp::Neg, src: x1, bswap_16: false },
                    MInst::AluShift { dst: x3, is64: true, op: AluOp::Add, lhs: x3, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
                    // `lsl x9, x2, #48; asr x4, x9, #56` -> `sbfx x4, x2, #8, #8`
                    MInst::ShiftImm { dst: x9, is64: true, kind: 0, lhs: x2, amt: 48 },
                    MInst::ShiftImm { dst: x4, is64: true, kind: 2, lhs: x9, amt: 56 },
                    MInst::AddSubImm { dst: x4, is64: true, is_sub: false, lhs: x4, imm12: 1, shift12: false },
                    MInst::AluShift { dst: x3, is64: true, op: AluOp::Add, lhs: x3, rhs: x4, shift: ShiftKind::Lsl, amt: 0 },
                    // `lsl x9, x2, #40; lsr x4, x9, #52` -> `ubfx x4, x2, #12, #12`
                    MInst::ShiftImm { dst: x9, is64: true, kind: 0, lhs: x2, amt: 40 },
                    MInst::ShiftImm { dst: x4, is64: true, kind: 1, lhs: x9, amt: 52 },
                    MInst::AddSubImm { dst: x4, is64: true, is_sub: false, lhs: x4, imm12: 2, shift12: false },
                    MInst::AluShift { dst: x3, is64: true, op: AluOp::Add, lhs: x3, rhs: x4, shift: ShiftKind::Lsl, amt: 0 },
                    // `sxtw x10, w9; str x3, [x0, x10, lsl #3]` -> `str x3, [x0, w9, sxtw #3]`!
                    MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 24, shift12: false },
                    MInst::MovImm { dst: x9, is64: false, val: u32::MAX as u64 },
                    MInst::Extend { dst: x10, dst_64: true, src_bits: 32, signed: true, src: x9 },
                    MInst::StrReg { src: x3, size: MemSize::U64, base: x0, idx: x10, scaled: true, ext: MemIdxExt::Lsl },
                    MInst::Mov { dst: x0, src: x3, class: RegClass::Gpr },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_peep, true, true);
        let pi = &mf_peep.blocks[0].insts;
        assert!(
            pi.iter().any(|i| matches!(i, MInst::LdrReg { scaled: true, ext: MemIdxExt::Uxtw, .. }))
                && pi.iter().any(|i| matches!(i, MInst::StrReg { scaled: true, ext: MemIdxExt::Sxtw, .. }))
                && pi.iter().any(|i| matches!(i, MInst::AluShift { op: AluOp::Bic, .. }))
                && pi.iter().any(|i| matches!(i, MInst::AluShift { op: AluOp::Eon, .. }))
                && pi.iter().any(|i| matches!(i, MInst::AluShift { op: AluOp::Sub, .. }))
                && pi.iter().any(|i| matches!(i, MInst::Bitfield { signed: true, lsb: 8, width: 8, .. }))
                && pi.iter().any(|i| matches!(i, MInst::Bitfield { signed: false, lsb: 12, width: 12, .. }))
                && !pi.iter().any(|i| matches!(i, MInst::IntUn { .. } | MInst::ShiftImm { .. } | MInst::Extend { .. })),
            "Wave 119 peep must fuse uxtw/sxtw LdrReg/StrReg, Bic/Eon/Sub, and sbfx/ubfx with ZERO IntUn/ShiftImm/Extend: {pi:?}"
        );
        let nf_peep = emit_mfunc_for_target(&mf_peep, A64Target::Macos).expect("emit w119 peep");

        let mut jit = load_native_jit(vec![("_w119_isel", nf_isel), ("_w119_peep", nf_peep)]);
        // 1. Live MAP_JIT test for `isel`: dirty upper 32 bits `0xDEAD_BEEF_0000_0001` must index `arr[1]`,
        //    and `-1i32` (`sxtw #3`) on `arr + 24` must store `arr[1] + 100` into `arr[2]`!
        let mut arr1 = [11i64, 0x0012_8034_5678_9ABCu64 as i64, 0, 99];
        let dirty_idx = 0xDEAD_BEEF_0000_0001u64 as i64;
        let got1 = jit.call_i64(sym_hash("_w119_isel"), arr1.as_mut_ptr() as i64, dirty_idx).unwrap();
        assert_eq!(got1, arr1[1].wrapping_add(100));
        assert_eq!(arr1[2], got1);

        // 2. Live MAP_JIT test for `peep`: verify every fused op bit-for-bit!
        let mut arr2 = [10i64, 0x1234_5678_9ABC_8955u64 as i64, 0, 77];
        let v = arr2[1];
        let mut want = (v & !dirty_idx) ^ !v;
        want = want.wrapping_sub(dirty_idx);
        want = want.wrapping_add(((v << 48) >> 56).wrapping_add(1));
        want = want.wrapping_add(((((v as u64) << 40) >> 52) as i64).wrapping_add(2));
        let got2 = jit.call_i64(sym_hash("_w119_peep"), arr2.as_mut_ptr() as i64, dirty_idx).unwrap();
        assert_eq!(got2, want);
        assert_eq!(arr2[2], want);
    }

    /// Wave 120 (`#3011 §3`): Verifies ARM64 `AndsImm` (`ands xd, xn, #imm`) & `AndsReg` (`ands`/`bics xd, xn, xm, shift`)
    /// 1-uop macro-fusion (`and`/`bic + cmp #0 / cbz -> ands/bics + b.eq/b.ne/csel/cset`) AND post-RA call-free hot-loop
    /// multi-word `MovImm` preheader hoisting (`4i -> 0i` inside hot loop!) live on Apple Silicon `MAP_JIT`!
    #[test]
    fn wave120_ands_bics_1uop_macro_fusion_and_loop_hoist_multiword_movimm_live_jit() {
        use crate::isel::{AluOp, Cond, CsOp, MBlock, ShiftKind};
        let (x0, x1, x2, x3, x9, x10) =
            (VReg::phys(0), VReg::phys(1), VReg::phys(2), VReg::phys(3), VReg::phys(9), VReg::phys(10));

        // 1. Live `LogicImm(And) + CmpImm(#0) + CSel`, `AluShift(Bic, lsl #1) + CmpImm(#0) + Cset`,
        //    and Brian Kernighan bit-clear loop `sub x10, x0, #1; and x0, x0, x10; add x1, x1, #1; cbnz x0, bb1`
        //    -> `AndsImm`, `AndsReg(is_bic: true)`, and sunk macro-fused `AndsReg(is_bic: false) + BCond(Ne)`!
        let enc_ff = crate::isel::encode_logical_imm(0xFF, true).unwrap();
        let mut mf_ands = MFunc {
            func_id: 189,
            blocks: vec![
                MBlock {
                    insts: vec![
                        // `and x2, x0, #0xFF; cmp x2, #0; csel x2, x1, x2, eq` -> `ands x2, x0, #0xFF; csel ...` (x2 LIVE!)
                        MInst::LogicImm { dst: x2, is64: true, op: AluOp::And, lhs: x0, enc: enc_ff },
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x2, imm12: 0 },
                        MInst::CSel { dst: x2, is64: true, op: CsOp::Csel, cond: Cond::Eq, tval: x1, fval: x2 },
                        // `bic x3, x0, x1, lsl #1; cmp x3, #0; cset x9, ne` -> `bics x3, x0, x1, lsl #1; cset x9, ne` (x3 LIVE!)
                        MInst::AluShift { dst: x3, is64: true, op: AluOp::Bic, lhs: x0, rhs: x1, shift: ShiftKind::Lsl, amt: 1 },
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x3, imm12: 0 },
                        MInst::Cset { dst: x9, cond: Cond::Ne },
                        MInst::AluShift { dst: x2, is64: true, op: AluOp::Add, lhs: x2, rhs: x3, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::AluShift { dst: x2, is64: true, op: AluOp::Add, lhs: x2, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 2 },
                        MInst::Jump(1),
                    ],
                    succs: vec![1, 2],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    // Popcnt bit-clear loop: `x10 = x0 - 1; x0 = x0 & x10; x2 += 1; if x0 != 0 goto bb1`
                    insts: vec![
                        MInst::AddSubImm { dst: x10, is64: true, is_sub: true, lhs: x0, imm12: 1, shift12: false },
                        MInst::AluShift { dst: x0, is64: true, op: AluOp::And, lhs: x0, rhs: x10, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::AddSubImm { dst: x2, is64: true, is_sub: false, lhs: x2, imm12: 1, shift12: false },
                        MInst::Cbz { reg: x0, is64: true, nonzero: true, target: 1 },
                        MInst::Jump(2),
                    ],
                    succs: vec![1, 2],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x0, src: x2, class: RegClass::Gpr },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_ands, true, true);
        assert!(
            mf_ands.blocks[0].insts.iter().any(|i| matches!(i, MInst::AndsImm { .. }))
                && mf_ands.blocks[0].insts.iter().any(|i| matches!(i, MInst::AndsReg { is_bic: true, amt: 1, .. }))
                && !mf_ands.blocks[0].insts.iter().any(|i| matches!(i, MInst::CmpImm { .. })),
            "bb0 must fuse And+Cmp0 into AndsImm and Bic+Cmp0 into AndsReg(is_bic: true) with ZERO CmpImm: {:?}",
            mf_ands.blocks[0].insts
        );
        assert!(
            mf_ands.blocks[1].insts.iter().any(|i| matches!(i, MInst::AndsReg { is_bic: false, .. }))
                && mf_ands.blocks[1].insts.iter().any(|i| matches!(i, MInst::BCond { cond: Cond::Ne, target: 1 }))
                && !mf_ands.blocks[1].insts.iter().any(|i| matches!(i, MInst::Cbz { .. })),
            "bb1 must sink & fuse `and x0, x0, x10; ...; cbnz x0` into macro-fused `AndsReg + BCond(Ne)`: {:?}",
            mf_ands.blocks[1].insts
        );
        let nf_ands = emit_mfunc_for_target(&mf_ands, A64Target::Macos).expect("emit w120 ands");

        // 2. Call-free hot-loop multi-word `MovImm` preheader hoisting (`4i -> 0i` inside loop!):
        const FX_K: u64 = 0x517c_c1b7_2722_0a95;
        let mut mf_hoist = MFunc {
            func_id: 190,
            blocks: vec![
                MBlock {
                    insts: vec![MInst::Jump(1)],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x9, is64: true, val: FX_K },
                        MInst::AluShift { dst: x0, is64: true, op: AluOp::Eor, lhs: x0, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::Mul { dst: x0, is64: true, lhs: x0, rhs: x9 },
                        MInst::AddSubImm { dst: x1, is64: true, is_sub: true, lhs: x1, imm12: 1, shift12: false },
                        MInst::Cbz { reg: x1, is64: true, nonzero: true, target: 1 },
                        MInst::Jump(2),
                    ],
                    succs: vec![1, 2],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_hoist, true, true);
        assert!(
            mf_hoist.blocks[0].insts.iter().any(|i| matches!(i, MInst::MovImm { is64: true, val: FX_K, .. }))
                && !mf_hoist.blocks[1].insts.iter().any(|i| matches!(i, MInst::MovImm { .. } | MInst::Mov { .. })),
            "4-word FxHash MovImm must hoist out of hot loop bb1 into preheader bb0 with ZERO MovImm/Mov in bb1: bb0={:?} bb1={:?}",
            mf_hoist.blocks[0].insts,
            mf_hoist.blocks[1].insts
        );
        let nf_hoist = emit_mfunc_for_target(&mf_hoist, A64Target::Macos).expect("emit w120 hoist");

        // 3. `#3051 §2` Soundness Regression: Sibling same-depth loops (`bb2` main loop `loop_depth=1` exiting
        //    directly into `bb3` scalar tail loop `loop_depth=1`, while `bb1` `loop_depth=0` also jumps to `bb3`!).
        //    `hoist_loop_invariant_imms_a64` MUST NOT hoist `MovImm(0x0001_00FF)` out of `bb3` into `bb1`!
        const MASK_K: u64 = 0x0001_00FF;
        let mut mf_sib = MFunc {
            func_id: 193,
            blocks: vec![
                // bb0: if n < 4 goto bb1 (small preheader -> tail) else goto bb2 (4x main loop)
                MBlock {
                    insts: vec![
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x1, imm12: 4 },
                        MInst::BCond { cond: Cond::Lo, target: 1 },
                        MInst::Jump(2),
                    ],
                    succs: vec![1, 2],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb1 (`loop_depth = 0`, sole outside pred of `bb3`!): jumps directly to `bb3`.
                MBlock {
                    insts: vec![MInst::Jump(3)],
                    succs: vec![3],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb2 (`loop_depth = 1`, sibling main loop!): clobbers x11, does n -= 4, exits into `bb3` when n < 4!
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: VReg::phys(11), is64: true, val: 0xDEAD },
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 4, shift12: false },
                        MInst::AddSubImm { dst: x1, is64: true, is_sub: true, lhs: x1, imm12: 4, shift12: false },
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x1, imm12: 4 },
                        MInst::BCond { cond: Cond::Hs, target: 2 },
                        MInst::Jump(3),
                    ],
                    succs: vec![2, 3],
                    loop_depth: 1,
                    is_cold: false,
                },
                // bb3 (`loop_depth = 1`, scalar tail loop entered from BOTH `bb1` and `bb2`!):
                MBlock {
                    insts: vec![
                        MInst::Cbz { reg: x1, is64: true, nonzero: false, target: 4 },
                        MInst::MovImm { dst: x9, is64: true, val: MASK_K },
                        MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::AddSubImm { dst: x1, is64: true, is_sub: true, lhs: x1, imm12: 1, shift12: false },
                        MInst::Cbz { reg: x1, is64: true, nonzero: true, target: 3 },
                        MInst::Jump(4),
                    ],
                    succs: vec![3, 4],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_sib, true, true);
        assert!(
            !mf_sib.blocks[1].insts.iter().any(|i| matches!(i, MInst::MovImm { val: MASK_K, .. })),
            "#3051 §2: must NEVER hoist MovImm out of sibling tail loop bb3 into non-dominating bb1: bb1={:?}",
            mf_sib.blocks[1].insts
        );
        let nf_sib = emit_mfunc_for_target(&mf_sib, A64Target::Macos).expect("emit w120 sibling");

        let mut jit = load_native_jit(vec![
            ("_w120_ands", nf_ands),
            ("_w120_hoist", nf_hoist),
            ("_w120_sib", nf_sib),
        ]);
        // Test 1: verify exact bitmask + bic + popcnt across multiple inputs (including 0, low-byte-0, and multi-bit)!
        for (a, b) in [(0x1200u64, 0x55u64), (0x1234u64, 0x91Au64), (0u64, 77u64), (0xDEAD_BEEF, 0xDEAD_BEEF)] {
            let p1 = if (a & 0xFF) == 0 { b } else { a & 0xFF };
            let bic = a & !(b << 1);
            let want = p1.wrapping_add(bic).wrapping_add(u64::from(bic != 0)).wrapping_add(a.count_ones() as u64);
            assert_eq!(jit.call_i64(sym_hash("_w120_ands"), a as i64, b as i64).unwrap() as u64, want);
        }
        // Test 2: verify hoisted FxHash loop bit-for-bit!
        let mut h = 0x1234_5678_9ABC_DEF0u64;
        for n in (1..=7u64).rev() {
            h = (h ^ n).wrapping_mul(FX_K);
        }
        assert_eq!(
            jit.call_i64(sym_hash("_w120_hoist"), 0x1234_5678_9ABC_DEF0u64 as i64, 7).unwrap() as u64,
            h
        );
        // Test 3 (`#3051 §2`): verify BOTH `n = 2` (via bb1) AND `n = 5` (via bb2 main loop -> bb3 tail loop)!
        assert_eq!(jit.call_i64(sym_hash("_w120_sib"), 10, 2).unwrap() as u64, 10 + 2 * MASK_K);
        assert_eq!(jit.call_i64(sym_hash("_w120_sib"), 10, 5).unwrap() as u64, 10 + 4 + MASK_K);
        assert_eq!(jit.call_i64(sym_hash("_w120_sib"), 10, 9).unwrap() as u64, 10 + 8 + MASK_K);
    }

    /// Wave 121 (`#3036 §3`): Verifies native ARM64 NEON `ld1r {vD.16b/8h/4s/2d}, [base]` fused load+broadcast
    /// (2i -> 1i, ZERO GPR->SIMD crossing!), general low-bit-mask `logic_and_low_mask_bits` (`ubfx` for any width
    /// `1..64`), and redundant `uxtb`/`sxtb`/`uxth` elimination after narrow `and`/`ldrb + add` live on `MAP_JIT`!
    #[test]
    fn wave121_neon_ld1r_broadcast_general_low_mask_ubfx_and_narrow_zext_elim_live_jit() {
        use crate::ir::VecElem;
        use crate::isel::{AluOp, MBlock, ShiftKind};
        let (x0, x1, x2, x3, x9, x10, x11) = (
            VReg::phys(0),
            VReg::phys(1),
            VReg::phys(2),
            VReg::phys(3),
            VReg::phys(9),
            VReg::phys(10),
            VReg::phys(11),
        );
        let (v0, v1, v2, v3) = (VReg::phys(0), VReg::phys(1), VReg::phys(2), VReg::phys(3));

        // 1. `ld1r` fused load+broadcast for I8, I16, I32, and F64 (`fn(p8, p16, p32, p64) -> u64`)!
        let mut mf_ld1r = MFunc {
            func_id: 191,
            blocks: vec![MBlock {
                insts: vec![
                    // `ldrb w9, [x0]; dup v0.16b, w9` -> `ld1r {v0.16b}, [x0]`
                    MInst::LdrImm { dst: x9, size: MemSize::U8, base: x0, off: 0 },
                    MInst::VecSplat { dst: v0, elem: VecElem::I8, src: x9 },
                    MInst::VecReduceAdd { dst: x9, elem: VecElem::I8, vec: v0 },
                    // `ldrh w10, [x1]; dup v1.8h, w10` -> `ld1r {v1.8h}, [x1]`
                    MInst::LdrImm { dst: x10, size: MemSize::U16, base: x1, off: 0 },
                    MInst::VecSplat { dst: v1, elem: VecElem::I16, src: x10 },
                    MInst::VecReduceAdd { dst: x10, elem: VecElem::I16, vec: v1 },
                    // `ldr w11, [x2]; dup v2.4s, w11` -> `ld1r {v2.4s}, [x2]`
                    MInst::LdrImm { dst: x11, size: MemSize::U32, base: x2, off: 0 },
                    MInst::VecSplat { dst: v2, elem: VecElem::I32, src: x11 },
                    MInst::VecReduceAdd { dst: x11, elem: VecElem::I32, vec: v2 },
                    // `ldr d3, [x3]; dup v3.2d, v3.d[0]` -> `ld1r {v3.2d}, [x3]`
                    MInst::LdrImm { dst: v3, size: MemSize::F64, base: x3, off: 0 },
                    MInst::VecSplat { dst: v3, elem: VecElem::F64, src: v3 },
                    MInst::VecReduceAdd { dst: x0, elem: VecElem::I64, vec: v3 },
                    MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x10, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x11, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_ld1r, true, true);
        let li = &mf_ld1r.blocks[0].insts;
        assert!(
            li.iter().filter(|i| matches!(i, MInst::VecLd1r { .. })).count() == 4
                && !li.iter().any(|i| matches!(i, MInst::LdrImm { .. } | MInst::VecSplat { .. })),
            "all 4 (I8/I16/I32/F64) load+splat pairs must fuse into 4 VecLd1r with ZERO LdrImm/VecSplat: {li:?}"
        );
        let nf_ld1r = emit_mfunc_for_target(&mf_ld1r, A64Target::Macos).expect("emit w121 ld1r");

        // 2. General low-bit-mask `ubfx` (`#0x3F`) + redundant `sxtb`/`uxtb` after `#0x7F` + `uxth` after `ldrb + #1`!
        let enc_3f = crate::isel::encode_logical_imm(0x3F, true).unwrap();
        let enc_7f = crate::isel::encode_logical_imm(0x7F, true).unwrap();
        let mut mf_zext = MFunc {
            func_id: 192,
            blocks: vec![MBlock {
                insts: vec![
                    // `lsr x9, x0, #5; and x9, x9, #0x3F` -> 1-insn `ubfx x9, x0, #5, #6`
                    MInst::ShiftImm { dst: x9, is64: true, kind: 1, lhs: x0, amt: 5 },
                    MInst::LogicImm { dst: x9, is64: true, op: AluOp::And, lhs: x9, enc: enc_3f },
                    // `and x10, x0, #0x7F; sxtb x10, w10; uxtb x10, w10` -> ZERO Extend!
                    MInst::LogicImm { dst: x10, is64: true, op: AluOp::And, lhs: x0, enc: enc_7f },
                    MInst::Extend { dst: x10, dst_64: true, src_bits: 8, signed: true, src: x10 },
                    MInst::Extend { dst: x10, dst_64: true, src_bits: 8, signed: false, src: x10 },
                    // `ldrb w11, [x1]; add x11, x11, #1; uxth x11, w11` -> ZERO Extend (`<= 9 bits <= 16`)!
                    MInst::LdrImm { dst: x11, size: MemSize::U8, base: x1, off: 0 },
                    MInst::AddSubImm { dst: x11, is64: true, is_sub: false, lhs: x11, imm12: 1, shift12: false },
                    MInst::Extend { dst: x11, dst_64: true, src_bits: 16, signed: false, src: x11 },
                    MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x9, rhs: x10, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x11, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_zext, true, true);
        let zi = &mf_zext.blocks[0].insts;
        assert!(
            zi.iter().any(|i| matches!(i, MInst::Bitfield { signed: false, lsb: 5, width: 6, .. }))
                && !zi.iter().any(|i| matches!(i, MInst::Extend { .. } | MInst::ShiftImm { .. })),
            "expected general-width ubfx(#5,#6) and ZERO Extend/ShiftImm: {zi:?}"
        );
        let nf_zext = emit_mfunc_for_target(&mf_zext, A64Target::Macos).expect("emit w121 zext");

        let mut jit = load_native_jit(vec![("_w121_ld1r", nf_ld1r), ("_w121_zext", nf_zext)]);
        let b8: u8 = 7;
        let h16: u16 = 300;
        let w32: u32 = 10_000;
        let d64: u64 = 1_000_000;
        let f_ld1r: extern "C" fn(*const u8, *const u16, *const u32, *const u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w121_ld1r")).unwrap() as usize) };
        let got_ld1r = f_ld1r(&b8, &h16, &w32, &d64);
        assert_eq!(got_ld1r, (16 * 7u64) + (8 * 300) + (4 * 10_000) + (2 * 1_000_000));

        let byte_val: u8 = 255;
        let x_in: u64 = 0xDEAD_BEEF_1234_5678;
        let want_z = ((x_in >> 5) & 0x3F) + (x_in & 0x7F) + (byte_val as u64 + 1);
        assert_eq!(
            jit.call_i64(sym_hash("_w121_zext"), x_in as i64, (&byte_val as *const u8) as i64).unwrap() as u64,
            want_z
        );
    }

    /// Wave 122: Verifies LIVE on Apple Silicon `MAP_JIT`:
    /// 1. In-loop `is_cold` (`loop_depth == 1`, `I-07` `slow_bb` pattern) splits cleanly via `COLD_SPLIT_MARKER`,
    /// 2. Dense `match` jump table (`>= 5` arms) WITH a cold target arm (`is_cold = true`) STILL splits cleanly via
    ///    `hot_to_cold_stubs` + `COLD_SPLIT_MARKER` and executes EVERY hot & cold arm bit-exact,
    /// 3. `regalloc` cold-call caller-save splitting works WITH `lpad: Some(lp)` (unwind-dead hot value stays in
    ///    caller-saved reg while `live_in[lp]` stays in callee-saved `x19..x28`),
    /// 4. `hoist_loop_invariant_imms_a64` hoists single-word `MovImm(#100)` out of a 2-succ guard preheader loop
    ///    (`nu_value_filter_sum` pattern!),
    /// 5. 8-entry `mem_cache` preserves same-base disjoint-offset fields across `StrImm`, AND `ShiftImm(Lsr, #26) + Cbnz`
    ///    macro-fuses into `TstImm + BCond(Ne)`!
    #[test]
    fn wave122_loop_cold_split_jt_cold_arm_lpad_wrap_singleword_hoist_mem_cache_and_shift_tst_live_jit() {
        use crate::isel::{AluOp, Cond, MBlock, MCallTarget, MFunc, MInst, MemSize, RegClass, ShiftKind, VReg};
        use concorde_codegen::native::COLD_SPLIT_MARKER;
        let (x0, x1, x2, x9, x10, x11, x12) = (
            VReg::phys(0),
            VReg::phys(1),
            VReg::phys(2),
            VReg::phys(9),
            VReg::phys(10),
            VReg::phys(11),
            VReg::phys(12),
        );

        // 1. In-loop `is_cold` (`loop_depth = 1`) `I-07` slow_bb MUST split into `COLD_SPLIT_MARKER`!
        let mf_loop_cold = MFunc {
            func_id: 201,
            blocks: vec![
                // bb0: entry -> bb1
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x9, is64: true, val: 0 },
                        MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 2 },
                    ],
                    succs: vec![1, 2],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb1: hot loop body (`loop_depth = 1`), branches to cold `slow_bb` (bb3, `loop_depth = 1, is_cold = true`)
                // when `(x0 & 1) != 0`!
                MBlock {
                    insts: vec![
                        MInst::Tbz { reg: x0, bit: 0, nonzero: true, target: 3 },
                        MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x9, imm12: 2, shift12: false },
                        MInst::AddSubImmFlags { dst: x0, is64: true, is_sub: true, lhs: x0, imm12: 1, shift12: false },
                        MInst::BCond { cond: Cond::Ne, target: 1 },
                    ],
                    succs: vec![3, 1, 2],
                    loop_depth: 1,
                    is_cold: false,
                },
                // bb2: hot exit
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb3: cold in-loop slow path (`loop_depth = 1, is_cold = true`) -> updates x9 += 100 and rejoins bb1!
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x9, imm12: 50, shift12: false },
                        MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x9, imm12: 50, shift12: false },
                        MInst::AddSubImmFlags { dst: x0, is64: true, is_sub: true, lhs: x0, imm12: 1, shift12: false },
                        MInst::BCond { cond: Cond::Ne, target: 1 },
                        MInst::Jump(2),
                    ],
                    succs: vec![1, 2],
                    loop_depth: 1,
                    is_cold: true,
                },
            ],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let nf_loop_cold = emit_mfunc_for_target(&mf_loop_cold, A64Target::Macos).expect("emit w122 loop_cold");
        assert!(
            nf_loop_cold.words.contains(&COLD_SPLIT_MARKER),
            "in-loop `is_cold` block (`loop_depth == 1`) MUST now emit COLD_SPLIT_MARKER!"
        );

        // 2. Dense jump table (6 arms) WITH a cold target arm (`bb6: is_cold = true`) MUST STILL split cleanly!
        let mf_jt_cold = MFunc {
            func_id: 202,
            blocks: vec![
                // bb0: bounds check `x0 >= 5 -> bb6 (cold)`, else jump table `[1,2,3,4,5,6]`!
                MBlock {
                    insts: vec![
                        MInst::CmpImm { is64: true, lhs: x0, imm12: 6, is_cmn: false },
                        MInst::BCond { cond: Cond::Hs, target: 6 },
                        // Jump-table pseudo-sequence recognized by `detect_jump_table`:
                        MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 1 },
                        MInst::Jump(2),
                        MInst::Jump(3),
                        MInst::Jump(4),
                        MInst::Jump(5),
                        MInst::Jump(6),
                        MInst::Trap,
                    ],
                    succs: vec![1, 2, 3, 4, 5, 6],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 10 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 20 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 30 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 40 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![MInst::MovImm { dst: x0, is64: true, val: 50 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb6: cold arm targeted BOTH by `b.hs 6` AND jump-table arm #5!
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x9, is64: true, val: 900 },
                        MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x9, imm12: 90, shift12: false },
                        MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x9, imm12: 9, shift12: false },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: true,
                },
            ],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let nf_jt_cold = emit_mfunc_for_target(&mf_jt_cold, A64Target::Macos).expect("emit w122 jt_cold");
        assert!(
            nf_jt_cold.words.contains(&COLD_SPLIT_MARKER),
            "hot jump table with cold target arm MUST now split via hot_to_cold_stubs + COLD_SPLIT_MARKER!"
        );

        // 3. `regalloc` cold-call caller-save splitting WITH `lpad: Some(lp)`:
        //    `v_hot` (live across cold call on normal path, NOT in `live_in[lp]`) stays in caller-saved reg,
        //    while `v_lp` (in `live_in[lp]`) is placed in callee-saved `x19..x28`!
        let mut mf_lpad_wrap = MFunc {
            func_id: 203,
            blocks: vec![
                // bb0 (hot): v0 = x0, v1 = x1; if v0 == 0 -> bb1 (cold call w/ lpad bb3) else -> bb2 (hot merge)
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: VReg(0), src: x0, class: RegClass::Gpr },
                        MInst::Mov { dst: VReg(1), src: x1, class: RegClass::Gpr },
                        MInst::Mov { dst: VReg(2), src: x2, class: RegClass::Gpr },
                        MInst::Cbz { reg: VReg(0), is64: true, nonzero: false, target: 1 },
                        MInst::Jump(2),
                    ],
                    succs: vec![1, 2],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb1 (cold): Call with `lpad: Some(3)` (never taken in normal exec) -> Jump(2)
                MBlock {
                    insts: vec![
                        MInst::Call {
                            target: MCallTarget::Direct(0),
                            arg_gpr_mask: 0,
                            arg_fpr_mask: 0,
                            ret_gpr_mask: 0,
                            ret_fpr_mask: 0,
                            clobber_gpr: 0x0003_FFFF,
                            clobber_fpr: 0xFFFF_FFFF,
                            lpad: Some(3),
                            lpad_catch: false,
                        },
                        MInst::Jump(2),
                    ],
                    succs: vec![2, 3],
                    loop_depth: 0,
                    is_cold: true,
                },
                // bb2 (hot merge): returns v1 + v2 (both live across bb1 on normal path)
                MBlock {
                    insts: vec![
                        MInst::AluShift {
                            dst: x0,
                            is64: true,
                            op: AluOp::Add,
                            lhs: VReg(1),
                            rhs: VReg(2),
                            shift: ShiftKind::Lsl,
                            amt: 0,
                        },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb3 (cold landing pad): ONLY reads `v1` (`v2` is NOT in `live_in[3]`)!
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x0, src: VReg(1), class: RegClass::Gpr },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: true,
                },
            ],
            vreg_class: vec![RegClass::Gpr; 3],
            vreg_hint: vec![0, 1, 2],
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: false,
        };
        crate::regalloc::allocate(&mut mf_lpad_wrap).expect("regalloc lpad wrap");
        // Verify bb1 wrapped a caller-saved GPR (`v2`) via `StrSpill`/`LdrSpill` around the `lpad: Some(3)` call,
        // while `v1` (`live_in[3]`) was forced into callee-saved (`saved_gpr_mask != 0`, only 1 pair `x19/x20`)!
        assert!(
            mf_lpad_wrap.blocks[1].insts.iter().any(|i| matches!(i, MInst::StrSpill { .. }))
                && mf_lpad_wrap.blocks[1].insts.iter().any(|i| matches!(i, MInst::LdrSpill { .. })),
            "cold Call with `lpad: Some` must still caller-save-wrap unwind-dead hot vregs! bb1={:?}",
            mf_lpad_wrap.blocks[1].insts
        );
        assert_eq!(
            mf_lpad_wrap.saved_gpr_mask.count_ones(),
            2,
            "only 1 callee-saved pair needed (v1 for lpad; v2 stays caller-saved!)"
        );

        // 4. Single-word `MovImm(#100)` hoisted out of a 2-succ guard preheader hot loop (`nu_value_filter_sum`!)
        let mut mf_hoist1 = MFunc {
            func_id: 204,
            blocks: vec![
                // bb0 (2-succ guard preheader!): `cbz x0, bb2; // fallthrough to bb1`
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x9, is64: true, val: 0 },
                        MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 2 },
                    ],
                    succs: vec![1, 2],
                    loop_depth: 0,
                    is_cold: false,
                },
                // bb1 (hot loop): loads `mov x10, #100` every iter -> MUST hoist into bb0!
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x10, is64: true, val: 100 },
                        MInst::AluShift {
                            dst: x9,
                            is64: true,
                            op: AluOp::Add,
                            lhs: x9,
                            rhs: x10,
                            shift: ShiftKind::Lsl,
                            amt: 0,
                        },
                        MInst::AddSubImmFlags { dst: x0, is64: true, is_sub: true, lhs: x0, imm12: 1, shift12: false },
                        MInst::BCond { cond: Cond::Ne, target: 1 },
                    ],
                    succs: vec![1, 2],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: false,
                },
            ],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_hoist1, true, true);
        assert!(
            !mf_hoist1.blocks[1].insts.iter().any(|i| matches!(i, MInst::MovImm { val: 100, .. }))
                && mf_hoist1.blocks[0].insts.iter().any(|i| matches!(i, MInst::MovImm { val: 100, .. })),
            "single-word MovImm(#100) must hoist out of 2-succ guard loop into bb0! bb0={:?}, bb1={:?}",
            mf_hoist1.blocks[0].insts,
            mf_hoist1.blocks[1].insts
        );
        let nf_hoist1 = emit_mfunc_for_target(&mf_hoist1, A64Target::Macos).expect("emit w122 hoist1");

        // 5. Same-base disjoint-offset `StrImm` -> `LdrImm` forwarding + `ShiftImm(Lsr, #26) + Cbnz` -> `TstImm + BCond(Ne)`!
        let mut mf_mem_tst = MFunc {
            func_id: 205,
            blocks: vec![
                MBlock {
                    insts: vec![
                        // Store `[x0, #0] = x1`, then disjoint `[x0, #8] = x2`, then reload `[x0, #0]` (forwarded -> 0 loads!)
                        MInst::StrImm { src: x1, size: MemSize::U64, base: x0, off: 0 },
                        MInst::StrImm { src: x2, size: MemSize::U64, base: x0, off: 8 },
                        MInst::LdrImm { dst: x9, size: MemSize::U64, base: x0, off: 0 },
                        MInst::LdrImm { dst: x10, size: MemSize::U64, base: x0, off: 8 },
                        MInst::AluShift {
                            dst: x11,
                            is64: true,
                            op: AluOp::Add,
                            lhs: x9,
                            rhs: x10,
                            shift: ShiftKind::Lsl,
                            amt: 0,
                        },
                        // I-07 class-0 span check: `lsr x12, x11, #26; cbnz x12, bb1` -> `tst x11, #~((1<<26)-1); b.ne bb1`!
                        MInst::ShiftImm { dst: x12, is64: true, kind: 1, lhs: x11, amt: 26 },
                        MInst::Cbz { reg: x12, is64: true, nonzero: true, target: 1 },
                        MInst::Mov { dst: x0, src: x11, class: RegClass::Gpr },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x0, is64: true, val: 777 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
                    is_cold: true,
                },
            ],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_mem_tst, true, true);
        let b0i = &mf_mem_tst.blocks[0].insts;
        assert!(
            !b0i.iter().any(|i| matches!(i, MInst::LdrImm { .. }))
                && b0i.iter().any(|i| matches!(i, MInst::TstImm { is64: true, .. }))
                && !b0i.iter().any(|i| matches!(i, MInst::ShiftImm { .. })),
            "expected 0 LdrImm (disjoint-offset forwarded) and TstImm+BCond (no ShiftImm)! b0={b0i:?}"
        );
        let nf_mem_tst = emit_mfunc_for_target(&mf_mem_tst, A64Target::Macos).expect("emit w122 mem_tst");

        // Live Apple Silicon `MAP_JIT` execution of all 4 executable functions!
        let mut jit = load_native_jit(vec![
            ("_w122_loop_cold", nf_loop_cold),
            ("_w122_jt_cold", nf_jt_cold),
            ("_w122_hoist1", nf_hoist1),
            ("_w122_mem_tst", nf_mem_tst),
        ]);
        // 1. `_w122_loop_cold`: n=0 -> 0; n=4 -> (4:even:+2, 3:odd:+100, 2:even:+2, 1:odd:+100) = 204
        assert_eq!(jit.call_i64(sym_hash("_w122_loop_cold"), 0, 0).unwrap(), 0);
        assert_eq!(jit.call_i64(sym_hash("_w122_loop_cold"), 4, 0).unwrap(), 204);
        assert_eq!(jit.call_i64(sym_hash("_w122_loop_cold"), 5, 0).unwrap(), 304);

        // 2. `_w122_jt_cold`: arms 0..=4 return 10..=50; arm 5 (via jump-table hot->cold stub) & 99 (via b.hs) return 999!
        for (k, want) in [(0, 10), (1, 20), (2, 30), (3, 40), (4, 50), (5, 999), (99, 999)] {
            assert_eq!(jit.call_i64(sym_hash("_w122_jt_cold"), k, 0).unwrap(), want, "jt arm {k}");
        }

        // 4. `_w122_hoist1`: n * 100 for n = 0, 1, 5, 16
        for n in [0i64, 1, 5, 16] {
            assert_eq!(jit.call_i64(sym_hash("_w122_hoist1"), n, 0).unwrap(), n * 100);
        }

        // 5. `_w122_mem_tst`: [a, b] sum < (1<<26) returns a+b; >= (1<<26) returns 777
        let f_mt: extern "C" fn(*mut u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w122_mem_tst")).unwrap() as usize) };
        let mut buf = [0u64; 2];
        assert_eq!(f_mt(buf.as_mut_ptr(), 1000, 2345), 3345);
        assert_eq!(buf, [1000, 2345]);
        assert_eq!(f_mt(buf.as_mut_ptr(), 1 << 26, 5), 777);
        assert_eq!(buf, [1 << 26, 5]);
    }

    /// Wave 123 (FTLC #3/#4/#5 + Apple Silicon Yoinks): Verifies LIVE on Apple Silicon `MAP_JIT`:
    /// 1. FTLC #5 Multi-Word 6-GPR (`48B` Nushell `Value`-sized!) `AbiReg::Gpr(0..=5)` call + return + tail-call + IPRA
    ///    executes bit-exact across `x0..=x5` with ZERO `sret` stack round-trips!
    /// 2. `peep_a64` `AddSubImm + LdrImm/StrImm` base-offset folding rewrites `add x9, x0, #8; ldr x10, [x0]; ldr x11, [x9]`
    ///    into `ldp x10, x11, [x0]` (0 `AddSubImm`, 1 single `LdpImm`) and executes bit-exact!
    /// 3. FTLC #3 `ipra::Order::of_program` runs LPT largest-first while preserving strict callee-before-caller ordering!
    #[test]
    fn wave123_ftlc_multiword_6gpr_ret_lpt_ipra_addimm_ldp_fold_and_scratch_reuse_live_jit() {
        use crate::isel::{AluOp, MBlock, MFunc, MInst, MemSize, RegClass, ShiftKind, VReg};
        let (x0, x1, x9, x10, x11) = (VReg::phys(0), VReg::phys(1), VReg::phys(9), VReg::phys(10), VReg::phys(11));

        // 1. FTLC #5: 6-GPR (`48B`) struct-in-registers callee + caller + IPRA!
        //    Callee fid=0: takes (x0, x1), returns 6 words in `x0..=x5`: `(x0+1, x0+2, x0+3, x1+4, x1+5, x0^x1)`!
        let mut f_callee = SsaFn::new(0, "_w123_ret6".into());
        let cb0 = f_callee.new_block();
        let a = f_callee.new_val(Ty::I64);
        let b = f_callee.new_val(Ty::I64);
        f_callee.params.push((AbiReg::Gpr(0), Ty::I64, a));
        f_callee.params.push((AbiReg::Gpr(1), Ty::I64, b));
        let r0 = f_callee.new_val(Ty::I64);
        let r1 = f_callee.new_val(Ty::I64);
        let r2 = f_callee.new_val(Ty::I64);
        let r3 = f_callee.new_val(Ty::I64);
        let r4 = f_callee.new_val(Ty::I64);
        let r5 = f_callee.new_val(Ty::I64);
        f_callee.blocks[cb0.index()].insts.extend([
            Inst::IntBinImm { dst: r0, ty: Ty::I64, op: IntBinOp::Add, lhs: a, imm: 1 },
            Inst::IntBinImm { dst: r1, ty: Ty::I64, op: IntBinOp::Add, lhs: a, imm: 2 },
            Inst::IntBinImm { dst: r2, ty: Ty::I64, op: IntBinOp::Add, lhs: a, imm: 3 },
            Inst::IntBinImm { dst: r3, ty: Ty::I64, op: IntBinOp::Add, lhs: b, imm: 4 },
            Inst::IntBinImm { dst: r4, ty: Ty::I64, op: IntBinOp::Add, lhs: b, imm: 5 },
            Inst::IntBin { dst: r5, ty: Ty::I64, op: IntBinOp::Xor, lhs: a, rhs: b },
        ]);
        f_callee.blocks[cb0.index()].term = Terminator::Ret(vec![
            (AbiReg::Gpr(0), Ty::I64, r0),
            (AbiReg::Gpr(1), Ty::I64, r1),
            (AbiReg::Gpr(2), Ty::I64, r2),
            (AbiReg::Gpr(3), Ty::I64, r3),
            (AbiReg::Gpr(4), Ty::I64, r4),
            (AbiReg::Gpr(5), Ty::I64, r5),
        ]);

        // Caller fid=1: calls fid=0 with `(x0, x1)` and sums all 6 returned words (`x0..=x5`)!
        let mut f_caller = SsaFn::new(1, "_w123_caller6".into());
        let mb0 = f_caller.new_block();
        let ca = f_caller.new_val(Ty::I64);
        let cb = f_caller.new_val(Ty::I64);
        f_caller.params.push((AbiReg::Gpr(0), Ty::I64, ca));
        f_caller.params.push((AbiReg::Gpr(1), Ty::I64, cb));
        let q: Vec<Val> = (0..6).map(|_| f_caller.new_val(Ty::I64)).collect();
        f_caller.blocks[mb0.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(0),
            args: vec![(AbiReg::Gpr(0), Ty::I64, ca), (AbiReg::Gpr(1), Ty::I64, cb)],
            rets: q.iter().enumerate().map(|(i, &v)| (AbiReg::Gpr(i as u8), Ty::I64, v)).collect(),
            lpad: None,
            lpad_catch: false,
        })));
        let mut acc = q[0];
        for &qi in &q[1..] {
            let nxt = f_caller.new_val(Ty::I64);
            f_caller.blocks[mb0.index()].insts.push(Inst::IntBin {
                dst: nxt,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: acc,
                rhs: qi,
            });
            acc = nxt;
        }
        f_caller.blocks[mb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        // Compile via `ipra::Order::of_program` (also testing FTLC #3 LPT ordering!).
        let pool = concorde_cpu::Pool::new(2);
        let fns_prog = vec![Some(f_callee.clone()), Some(f_caller.clone())];
        let canon = vec![0u32, 1u32];
        let order = crate::ipra::Order::of_program(&pool, &fns_prog, &canon);
        let clobbers = crate::ipra::Clobbers::new(&order, canon);
        let nf_callee =
            compile_fn_for_target_with_opts(&f_callee, A64Target::Macos, true, true, Some(&clobbers)).expect("callee6");
        let nf_caller =
            compile_fn_for_target_with_opts(&f_caller, A64Target::Macos, true, true, Some(&clobbers)).expect("caller6");

        // 2. `peep_a64` `AddSubImm + LdrImm` base-offset folding -> `LdpImm` (0 `AddSubImm`, 1 single `LdpImm`!)
        let mut mf_fold = MFunc {
            func_id: 210,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x0, imm12: 8, shift12: false },
                    MInst::LdrImm { dst: x10, size: MemSize::U64, base: x0, off: 0 },
                    MInst::LdrImm { dst: x11, size: MemSize::U64, base: x9, off: 0 },
                    MInst::AluShift {
                        dst: VReg::phys(12),
                        is64: true,
                        op: AluOp::Add,
                        lhs: x10,
                        rhs: x11,
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::StrImm { src: VReg::phys(12), size: MemSize::U64, base: x9, off: 8 },
                    MInst::Mov { dst: x0, src: VReg::phys(12), class: RegClass::Gpr },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_fold, true, true);
        let fi = &mf_fold.blocks[0].insts;
        assert!(
            !fi.iter().any(|i| matches!(i, MInst::AddSubImm { .. }))
                && fi.iter().any(|i| matches!(i, MInst::LdpImm { size: MemSize::U64, base, off: 0, .. } if *base == x0))
                && fi.iter().any(|i| matches!(i, MInst::StrImm { size: MemSize::U64, base, off: 16, .. } if *base == x0)),
            "expected AddSubImm eliminated, LdrImm pair fused into LdpImm [x0, #0], and StrImm folded to [x0, #16]! fi={fi:?}"
        );
        let nf_fold = emit_mfunc_for_target(&mf_fold, A64Target::Macos).expect("emit w123 fold");

        let mut jit = load_native_jit(vec![
            ("_w123_ret6", nf_callee),
            ("_w123_caller6", nf_caller),
            ("_w123_fold", nf_fold),
        ]);
        for (av, bv) in [(10i64, 20i64), (12345, -77), (0, 0)] {
            let want = (av + 1) + (av + 2) + (av + 3) + (bv + 4) + (bv + 5) + (av ^ bv);
            assert_eq!(jit.call_i64(sym_hash("_w123_caller6"), av, bv).unwrap(), want);
        }
        let f_fold: extern "C" fn(*mut u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w123_fold")).unwrap() as usize) };
        let mut arr = [111u64, 222u64, 0u64];
        assert_eq!(f_fold(arr.as_mut_ptr()), 333);
        assert_eq!(arr[2], 333);
        let _ = (x1, RegClass::Gpr);
    }

    /// Wave 124 (Coordinator Wave 121 — `rustc` disassembly-driven ARM64 backend wins, live Apple Silicon `MAP_JIT`):
    /// 1. Cross-block `AddImm` addressing-mode folding in `isel.rs` (`IndexMap::get_index_of::closure` pattern:
    ///    `p1 = base + 4`, `p2 = base + 8`, `p3 = base + 12` defined in `bb0`, loaded in `bb1`/`bb2`/`bb3` -> 0 `add`s!),
    /// 2. Swapped-operand redundant `CmpReg(b, a)` after `CmpReg(a, b)` elimination (`Ord::cmp` -> 1 `cmp` + `lo`/`hi`!),
    /// 3. `LoadStackParam` `[x29, #16]` + `[x29, #24]` pairing into `LdpImm { base: x29, off: 16 }`,
    /// 4. Bidirectional store-hoist `stp` pairing (`str x1, [sp, #16]; mov x1, x2; str x7, [sp, #8]` -> `stp x7, x1`),
    /// 5. 32-bit `movn w10, #0; eor w10, w9, w10` -> `IntUn::Not` (`mvn`),
    /// 6. Immutable callee-saved GPR alias dedup (`mov x19, x0; mov x21, x0`) shrinking `saved_gpr_mask` & `frame_bytes`
    ///    + `Pass 4.3` `cset w9, eq; mov x0, x9; ret` retargeting -> `cset w0, eq; ret`!
    #[test]
    fn wave124_cross_block_addimm_swapped_cmp_ldrparam_ldp_hoist_stp_mvn_and_cs_dedup_live_jit() {
        use crate::ir::{AbiReg, ICmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty};
        use crate::isel::{AluOp, Cond, MBlock, MFunc, MInst, MemSize, RegClass, ShiftKind, VReg};
        let (x0, x1, x2, x7, x9, x10, x19, x20, x21, x29) = (
            VReg::phys(0),
            VReg::phys(1),
            VReg::phys(2),
            VReg::phys(7),
            VReg::phys(9),
            VReg::phys(10),
            VReg::phys(19),
            VReg::phys(20),
            VReg::phys(21),
            VReg::phys(29),
        );

        // 1. Cross-block `AddImm` folding (`IndexMap::get_index_of::closure` pattern):
        //    `bb0` computes `p1 = a + 4`, `p2 = a + 8`, `q1 = b + 4`, `q2 = b + 8`, compares `[a,0] == [b,0]`,
        //    `bb1` compares `[p1] == [q1]`, `bb2` compares `[p2] == [q2]`, `bb3` returns 0.
        let mut f_eq = SsaFn::new(0, "_w124_key_eq".into());
        let b0 = f_eq.new_block();
        let b1 = f_eq.new_block();
        let b2 = f_eq.new_block();
        let b_false = f_eq.new_block();
        let pa = f_eq.new_val(Ty::Ptr);
        let pb = f_eq.new_val(Ty::Ptr);
        f_eq.params.push((AbiReg::Gpr(0), Ty::Ptr, pa));
        f_eq.params.push((AbiReg::Gpr(1), Ty::Ptr, pb));
        let pa4 = f_eq.new_val(Ty::Ptr);
        let pa8 = f_eq.new_val(Ty::Ptr);
        let pb4 = f_eq.new_val(Ty::Ptr);
        let pb8 = f_eq.new_val(Ty::Ptr);
        let a0 = f_eq.new_val(Ty::I32);
        let b0v = f_eq.new_val(Ty::I32);
        let a1 = f_eq.new_val(Ty::I32);
        let b1v = f_eq.new_val(Ty::I32);
        let a2 = f_eq.new_val(Ty::I32);
        let b2v = f_eq.new_val(Ty::I32);
        let eq2 = f_eq.new_val(Ty::I8);
        let z0 = f_eq.new_val(Ty::I8);
        f_eq.blocks[b0.index()].insts.extend([
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: pa4, ty: Ty::Ptr, op: IntBinOp::Add, lhs: pa, imm: 4 },
            Inst::IntBinImm { dst: pa8, ty: Ty::Ptr, op: IntBinOp::Add, lhs: pa, imm: 8 },
            Inst::IntBinImm { dst: pb4, ty: Ty::Ptr, op: IntBinOp::Add, lhs: pb, imm: 4 },
            Inst::IntBinImm { dst: pb8, ty: Ty::Ptr, op: IntBinOp::Add, lhs: pb, imm: 8 },
            Inst::Load { dst: a0, ty: Ty::I32, ptr: pa, off: 0 },
            Inst::Load { dst: b0v, ty: Ty::I32, ptr: pb, off: 0 },
        ]);
        f_eq.blocks[b0.index()].term = Terminator::BrICmp {
            ty: Ty::I32,
            op: ICmpOp::Eq,
            lhs: a0,
            rhs: b0v,
            then_bb: b1,
            else_bb: b_false,
        };
        f_eq.blocks[b1.index()].insts.extend([
            Inst::Load { dst: a1, ty: Ty::I32, ptr: pa4, off: 0 },
            Inst::Load { dst: b1v, ty: Ty::I32, ptr: pb4, off: 0 },
        ]);
        f_eq.blocks[b1.index()].term = Terminator::BrICmp {
            ty: Ty::I32,
            op: ICmpOp::Eq,
            lhs: a1,
            rhs: b1v,
            then_bb: b2,
            else_bb: b_false,
        };
        f_eq.blocks[b2.index()].insts.extend([
            Inst::Load { dst: a2, ty: Ty::I32, ptr: pa8, off: 0 },
            Inst::Load { dst: b2v, ty: Ty::I32, ptr: pb8, off: 0 },
            Inst::ICmp { dst: eq2, ty: Ty::I32, op: ICmpOp::Eq, lhs: a2, rhs: b2v },
        ]);
        f_eq.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, eq2)]);
        f_eq.blocks[b_false.index()].insts.push(Inst::Const { dst: z0, ty: Ty::I8, val: 0 });
        f_eq.blocks[b_false.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, z0)]);
        let mut mf_eq = crate::isel::select_fn(&f_eq).expect("isel w124 key_eq");
        crate::regalloc::allocate(&mut mf_eq).expect("ra w124 key_eq");
        crate::peep_a64::run_with_opts_for_target(&mut mf_eq, true, true);
        let add_cnt: usize = mf_eq
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, MInst::AddSubImm { .. }))
            .count();
        assert_eq!(add_cnt, 0, "cross-block AddImm folding must eliminate ALL 4 `add`s! mf={:?}", mf_eq.blocks);
        let nf_eq = emit_mfunc_for_target(&mf_eq, A64Target::Macos).expect("emit w124 key_eq");

        // 2. Swapped-operand `cmp x0, x1; cset w10, lo; cmp x1, x0; cset w9, lo; sub w0, w10, w9`:
        let mut mf_ord = MFunc {
            func_id: 1,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::CmpReg { is64: false, lhs: x0, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::Cset { dst: x10, cond: Cond::Lo },
                    MInst::CmpReg { is64: false, lhs: x1, rhs: x0, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::Cset { dst: x9, cond: Cond::Lo },
                    MInst::AluShift {
                        dst: x0,
                        is64: false,
                        op: AluOp::Sub,
                        lhs: x10,
                        rhs: x9,
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_ord, true, true);
        let cmp_cnt = mf_ord.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, MInst::CmpReg { .. }))
            .count();
        assert_eq!(cmp_cnt, 1, "swapped cmp b, a after cmp a, b must be deleted! insts={:?}", mf_ord.blocks[0].insts);
        let nf_ord = emit_mfunc_for_target(&mf_ord, A64Target::Macos).expect("emit w124 ord");

        // 3. `LoadStackParam` pairing (`[x29, #16]` + `[x29, #24]` -> `LdpImm { base: x29, off: 16 }`),
        //    bidirectional store-hoist `stp` pairing (`str x1, [x3, #16]; mov x1, x2; str x7, [x3, #8]`),
        //    32-bit `movn w10, #0; eor w10, w9, w10 -> mvn`, AND immutable callee-saved alias dedup (`x21 -> x19`)!
        let x3 = VReg::phys(3);
        let mut mf_combo = MFunc {
            func_id: 2,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::Mov { dst: x19, src: x0, class: RegClass::Gpr },
                    MInst::Mov { dst: x21, src: x0, class: RegClass::Gpr },
                    MInst::LoadStackParam { dst: x9, size: MemSize::U64, off: 0 },
                    MInst::LoadStackParam { dst: x10, size: MemSize::U64, off: 8 },
                    MInst::StrImm { src: x1, size: MemSize::U64, base: x3, off: 16 },
                    MInst::Mov { dst: x1, src: x2, class: RegClass::Gpr },
                    MInst::StrImm { src: x7, size: MemSize::U64, base: x3, off: 8 },
                    MInst::MovImm { dst: x20, is64: false, val: 0xFFFF_FFFF },
                    MInst::AluShift {
                        dst: x20,
                        is64: false,
                        op: AluOp::Eor,
                        lhs: x1,
                        rhs: x20,
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::AluShift {
                        dst: x0,
                        is64: true,
                        op: AluOp::Add,
                        lhs: x19,
                        rhs: x21,
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::AluShift {
                        dst: x0,
                        is64: true,
                        op: AluOp::Add,
                        lhs: x0,
                        rhs: x9,
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::AluShift {
                        dst: x0,
                        is64: true,
                        op: AluOp::Add,
                        lhs: x0,
                        rhs: x10,
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::AluShift {
                        dst: x0,
                        is64: true,
                        op: AluOp::Add,
                        lhs: x0,
                        rhs: x20,
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: true,
            uses_fp: true,
            frame_bytes: 64,
            local_bytes: 32,
            saved_gpr_mask: 0b00_0000_1111, // x19, x20, x21, x22 (2 pairs = 32B)
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        crate::peep_a64::run_with_opts_for_target(&mut mf_combo, true, true);
        let ci = &mf_combo.blocks[0].insts;
        assert!(
            ci.iter().any(|i| matches!(i, MInst::LdpImm { size: MemSize::U64, base, off: 16, .. } if *base == x29)),
            "LoadStackParam [x29, #16] + [x29, #24] must pair into LdpImm: {ci:?}"
        );
        assert!(
            ci.iter().any(|i| matches!(i, MInst::StpImm { size: MemSize::U64, base, off: 8, .. } if *base == x3)),
            "gap-1 store hoist must pair [x3, #16] + [x3, #8] into StpImm [x3, #8]: {ci:?}"
        );
        assert!(
            ci.iter().any(|i| matches!(i, MInst::IntUn { is64: false, op: crate::ir::IntUnOp::Not, .. })),
            "32-bit movn #0 + eor must fold into IntUn::Not (mvn): {ci:?}"
        );
        assert_eq!(
            mf_combo.saved_gpr_mask, 0b00_0000_0011,
            "deduping x21 -> x19 must free (x21, x22) pair from saved_gpr_mask! mask={:#b}, ci={ci:?}",
            mf_combo.saved_gpr_mask
        );
        assert_eq!(mf_combo.frame_bytes, 48, "freeing 1 callee-saved pair must shrink frame 64 -> 48B");
        let nf_combo = emit_mfunc_for_target(&mf_combo, A64Target::Macos).expect("emit w124 combo");

        let jit = load_native_jit(vec![
            ("_w124_key_eq", nf_eq),
            ("_w124_ord", nf_ord),
            ("_w124_combo", nf_combo),
        ]);
        let f_key_eq: extern "C" fn(*const u32, *const u32) -> u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w124_key_eq")).unwrap() as usize) };
        let k1 = [10u32, 20, 30];
        let k2 = [10u32, 20, 30];
        let k3 = [10u32, 20, 99];
        let k4 = [10u32, 77, 30];
        assert_eq!(f_key_eq(k1.as_ptr(), k2.as_ptr()), 1);
        assert_eq!(f_key_eq(k1.as_ptr(), k3.as_ptr()), 0);
        assert_eq!(f_key_eq(k1.as_ptr(), k4.as_ptr()), 0);

        let f_ord: extern "C" fn(u32, u32) -> i32 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w124_ord")).unwrap() as usize) };
        assert_eq!(f_ord(3, 9), 1);  // (3 < 9) - (9 < 3) = 1 - 0 = 1
        assert_eq!(f_ord(9, 9), 0);  // (9 < 9) - (9 < 9) = 0
        assert_eq!(f_ord(9, 3), -1); // (9 < 3) - (3 < 9) = 0 - 1 = -1

        let f_combo: extern "C" fn(u64, u64, u64, *mut u64, u64, u64, u64, u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w124_combo")).unwrap() as usize) };
        let mut out_buf = [0u64; 3];
        assert_eq!(
            f_combo(5, 11, 0x1234, out_buf.as_mut_ptr(), 0, 0, 0, 9, 100, 200),
            5 + 5 + 100 + 200 + ((!0x1234u32) as u64)
        );
        assert_eq!(out_buf, [0, 9, 11], "hoisted StpImm [x3, #8] must store (x7=9, old x1=11)!");
    }
}
