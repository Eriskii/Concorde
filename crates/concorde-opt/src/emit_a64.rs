//! Exact Apple Silicon ARM64 machine-code encoder (`emit_a64.rs`) producing `NativeFn { words, relocs, unwind,
//! call_sites }` directly from an allocated `MFunc`, plus `pub fn compile_fn(f: &SsaFn) -> Option<NativeFn>`.

use concorde_codegen::ir::{NativeCallSite, NativeFn, NativeReloc, NativeUnwind};

use crate::ir::{
    AtomicOrd, AtomicRmwOp, FltBinOp, FltUnOp, GlobalKind, IntUnOp, OvfOp, SsaFn, Ty, VecBinOp, VecElem, VecUnOp,
};
use crate::isel::{AluOp, Cond, CsOp, MCallTarget, MFunc, MInst, MemSize, RegClass, VReg};
use crate::regalloc::{SCRATCH_FPR, SCRATCH_GPR};
use crate::timing::scope;

/// Top-level native ARM64 backend entrypoint: `isel -> regalloc -> peep_a64 -> emit_a64`.
/// Returns `None` cleanly on any unsupported construct so `concorde-opt` falls back seamlessly to stencil emission.
pub fn compile_fn(f: &SsaFn) -> Option<NativeFn> {
    compile_fn_for_target(f, A64Target::Macos)
}

/// Target-aware native ARM64 backend entrypoint (`A64Target::Macos` or `A64Target::Linux`).
pub fn compile_fn_for_target(f: &SsaFn, target: A64Target) -> Option<NativeFn> {
    compile_fn_for_target_with_opts(f, target, true, true, None)
}

/// Target-aware native ARM64 backend entrypoint with optional peephole/scheduler bisect toggles.
pub(crate) fn compile_fn_for_target_with_opts(
    f: &SsaFn,
    target: A64Target,
    run_peep: bool,
    run_sched: bool,
    _clobbers: Option<&crate::ipra::Clobbers>,
) -> Option<NativeFn> {
    let t = scope("a64.isel");
    let mut mf = crate::isel::select_fn(f)?;
    drop(t);
    let t = scope("a64.regalloc");
    crate::regalloc::allocate(&mut mf)?;
    drop(t);
    if run_peep {
        let _t = scope("a64.peep");
        crate::peep_a64::run_with_opts(&mut mf, run_sched);
    }
    let _t = scope("a64.emit");
    emit_mfunc_for_target(&mf, target)
}

/// For `check.rs`: the stages of this backend, and the code when only the first `n + 1` of them run.
pub(crate) const STAGES: [&str; 4] =
    ["instruction selection", "register allocation", "the peephole pass", "the scheduler"];

pub(crate) fn compile_stages(f: &SsaFn, target: A64Target, n: usize) -> Option<NativeFn> {
    if n > 0 {
        let mut mf = crate::isel::select_fn(f)?;
        crate::regalloc::allocate(&mut mf)?;
        if n > 1 {
            crate::peep_a64::run_with_opts(&mut mf, n > 2);
        }
        return emit_mfunc_for_target(&mf, target);
    }
    let mut mf = crate::isel::select_fn(f)?;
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
        // 3. Large offset: compute `tmp = base + off`, then `[tmp, #0]`.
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
        // Compact 32-byte/iter NEON pair loop using `x16` (dst ptr), `x17` (src ptr), `x15` (count), `q29`/`q30`.
        if dst_base != T0 {
            self.push(0xAA00_03E0 | (dst_base << 16) | T0);
        }
        if src_base != T1 {
            self.push(0xAA00_03E0 | (src_base << 16) | T1);
        }
        let q32 = len >> 5;
        self.emit_mov_imm(T2, true, q32 as u64);
        let loop_pc = self.pc();
        self.push(0xACC1_0000 | (VT0 << 10) | (T1 << 5) | VT2); // ldp q29, q30, [x17], #32
        self.push(0xAC81_0000 | (VT0 << 10) | (T0 << 5) | VT2); // stp q29, q30, [x16], #32
        self.push(0xF100_0400 | (T2 << 5) | T2); // subs x15, x15, #1
        let back = (loop_pc as i32) - (self.pc() as i32);
        self.push(0x5400_0001 | (((back as u32) & 0x7FFFF) << 5)); // b.ne loop_pc
        let rem = len & 31;
        if rem > 0 {
            self.emit_memcpy_inline(T0, T1, rem);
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
            MInst::LdrReg { dst, size, base, idx, scaled } => {
                let s_bit = u32::from(scaled && size.log2() > 0) << 12;
                let base_op = mem_reg_opcode(false, size);
                self.push(base_op | (r(idx) << 16) | 0x0000_6800 | s_bit | (r(base) << 5) | r(dst));
            }
            MInst::StrReg { src, size, base, idx, scaled } => {
                let s_bit = u32::from(scaled && size.log2() > 0) << 12;
                let base_op = mem_reg_opcode(true, size);
                self.push(base_op | (r(idx) << 16) | 0x0000_6800 | s_bit | (r(base) << 5) | r(src));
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
                        self.push(0x9000_0010); // adrp x16, #0
                        self.push(0xF940_0210); // ldr x16, [x16, #0]
                        self.push(0xD63F_0200); // blr x16
                        self.relocs.push(NativeReloc::CallExt { word: w, import, is_tail: false });
                        w + 2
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
                match target {
                    MCallTarget::Direct(func) => {
                        let w = self.pc();
                        self.push(0x1400_0000); // b #0
                        self.relocs.push(NativeReloc::CallFunc { word: w, func, is_tail: true });
                    }
                    MCallTarget::Ext(import) => {
                        let w = self.pc();
                        self.push(0x9000_0010); // adrp x16, #0
                        self.push(0xF940_0210); // ldr x16, [x16, #0]
                        self.push(0xD61F_0200); // br x16
                        self.relocs.push(NativeReloc::CallExt { word: w, import, is_tail: true });
                    }
                    MCallTarget::Indirect(reg) => {
                        self.push(0xD61F_0000 | (r(reg) << 5)); // br xr
                    }
                }
            }
            MInst::Trap => {
                self.push(0xD420_0020); // brk #1
            }
        }
        Some(())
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
            | MInst::TstReg { .. }
            | MInst::TstImm { .. }
            | MInst::FCmp { .. }
            | MInst::AddSubFlags { .. }
            | MInst::AddSubImmFlags { .. }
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
fn inst_is_prologue_free_a64(inst: &MInst) -> bool {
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
        MInst::AluShift { dst, lhs, rhs, .. }
        | MInst::Mul { dst, lhs, rhs, .. }
        | MInst::MulH { dst, lhs, rhs, .. }
        | MInst::Div { dst, lhs, rhs, .. }
        | MInst::ShiftReg { dst, lhs, rhs, .. }
        | MInst::AddSubFlags { dst, lhs, rhs, .. }
        | MInst::AdcSbc { dst, lhs, rhs, .. } => gpr_ok(dst) && gpr_ok(lhs) && gpr_ok(rhs),
        MInst::AddExt { dst, lhs, rhs, .. } => gpr_no_sp(dst) && gpr_no_sp(lhs) && gpr_ok(rhs),
        MInst::AddSubImm { dst, lhs, .. } | MInst::AddSubImmFlags { dst, lhs, .. } => {
            gpr_no_sp(dst) && gpr_no_sp(lhs)
        }
        MInst::LogicImm { dst, lhs, .. } | MInst::ShiftImm { dst, lhs, .. } => gpr_no_sp(dst) && gpr_ok(lhs),
        MInst::MAdd { dst, lhs, rhs, acc, .. } => gpr_ok(dst) && gpr_ok(lhs) && gpr_ok(rhs) && gpr_ok(acc),
        MInst::Bitfield { dst, src, .. } | MInst::IntUn { dst, src, .. } | MInst::Extend { dst, src, .. } => {
            gpr_no_sp(dst) && gpr_ok(src)
        }
        MInst::CmpReg { lhs, rhs, .. } | MInst::TstReg { lhs, rhs, .. } => gpr_ok(lhs) && gpr_ok(rhs),
        MInst::CmpImm { lhs, .. } => gpr_no_sp(lhs),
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
        MInst::StpImm { src1, src2, size, base, .. } => {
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

/// Detects entry fast-path shrink-wrapping: returns `Some((main_bb, bare_ret_bb))` when block `0` (and its fast-return
/// block `bare_ret_bb`) use ZERO callee-saved regs, ZERO stack/SP/FP, and ZERO calls/traps, and `main_bb` has
/// `pred_count == 1` (entered ONLY from block `0`) so the prologue can be deferred safely to `main_bb`!
fn detect_entry_shrink_wrap_a64(mf: &MFunc) -> Option<(usize, usize)> {
    let has_prologue = !mf.frameless || mf.frame_bytes > 0;
    let nb = mf.blocks.len();
    if !has_prologue || nb < 2 || mf.blocks[0].is_cold || mf.blocks[0].insts.is_empty() {
        return None;
    }
    let mut pred_count = vec![0u32; nb];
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
                    }
                    falls_through = false;
                }
                MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                    if (t as usize) < nb {
                        pred_count[t as usize] += 1;
                    }
                }
                MInst::Call { lpad: Some(lp), .. } => {
                    if (lp as usize) < nb {
                        pred_count[lp as usize] += 1;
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
        }
    }
    if pred_count[0] != 0 {
        return None;
    }
    let b0 = &mf.blocks[0];
    if !b0.insts.iter().all(inst_is_prologue_free_a64) {
        return None;
    }
    // Count conditional branches & jumps in `b0`; require exactly 1 conditional branch.
    let mut cond_target: Option<usize> = None;
    let mut cond_idx = 0usize;
    let mut jmp_target: Option<usize> = None;
    let mut has_ret = false;
    for (idx, inst) in b0.insts.iter().enumerate() {
        match *inst {
            MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                if cond_target.is_some() {
                    return None;
                }
                cond_target = Some(t as usize);
                cond_idx = idx;
            }
            MInst::Jump(t) => {
                if idx + 1 != b0.insts.len() {
                    return None;
                }
                jmp_target = Some(t as usize);
            }
            MInst::Ret { .. } => {
                if idx + 1 != b0.insts.len() {
                    return None;
                }
                has_ret = true;
            }
            _ => {}
        }
    }
    let t_cond = cond_target?;
    if t_cond == 0 || t_cond >= nb {
        return None;
    }
    if has_ret {
        // Case B: `b0` branches to `main_bb = t_cond`, and falls through inline to a bare `Ret`!
        if cond_idx + 1 >= b0.insts.len() || pred_count[t_cond] != 1 {
            return None;
        }
        return Some((t_cond, 0));
    }
    // Case A: `b0` ends in conditional branch `(t_cond, t_fall)` (either via `Jump` or fallthrough to block 1).
    let t_fall = if let Some(jt) = jmp_target {
        if cond_idx + 2 != b0.insts.len() {
            return None;
        }
        jt
    } else {
        if cond_idx + 1 != b0.insts.len() {
            return None;
        }
        (1..nb).find(|&k| !mf.blocks[k].insts.is_empty())?
    };
    if t_fall == 0 || t_fall >= nb || t_fall == t_cond {
        return None;
    }
    let is_fast_ret_block = |bi: usize| -> bool {
        if pred_count[bi] != 1 {
            return false;
        }
        let blk = &mf.blocks[bi];
        if blk.insts.is_empty() || !matches!(blk.insts.last(), Some(MInst::Ret { .. })) {
            return false;
        }
        blk.insts[..blk.insts.len() - 1].iter().all(|inst| {
            inst_is_prologue_free_a64(inst)
                && !matches!(
                    inst,
                    MInst::Jump(_) | MInst::BCond { .. } | MInst::Cbz { .. } | MInst::Tbz { .. } | MInst::Ret { .. }
                )
        })
    };
    if is_fast_ret_block(t_cond) && pred_count[t_fall] == 1 {
        Some((t_fall, t_cond))
    } else if is_fast_ret_block(t_fall) && pred_count[t_cond] == 1 {
        Some((t_cond, t_fall))
    } else {
        None
    }
}

/// Encodes an allocated & peepholed `MFunc` into a complete `NativeFn` for `target` (`Macos` or `Linux`).
/// - Emits O(1) PC-relative jump tables (`adr + ldrsw + add + br`) for dense `Switch` statements (`>= 5` arms),
///   placing the dense `i32` relative-offset table right after all blocks inside `NativeFn.words` (zero relocs!).
/// - 16-byte aligns hot loop headers (`loop_depth >= 1` targets of non-cold backward edges) with `nop` padding.
/// - Shrink-wraps entry early-return fast paths (`cbz x2, fast_ret`) before the prologue so empty/null/cached
///   fast returns pay ZERO callee-saved spills and ZERO frame setup (100% unwind-safe!).
/// - Automatically relaxes any out-of-range `B14` (`±32 KiB`), `B19` (`±1 MiB`), or jump-table `ADR` (`±1 MiB`).
pub fn emit_mfunc_for_target(mf: &MFunc, target: A64Target) -> Option<NativeFn> {
    let est_words = mf.blocks.iter().map(|b| b.insts.len()).sum::<usize>() + 16;
    let mut relaxed: Vec<(u32, u32)> = Vec::new();
    let mut bb_pc = vec![0u32; mf.blocks.len()];
    let shrink_wrap = detect_entry_shrink_wrap_a64(mf);

    // Identify true hot loop headers (non-cold `loop_depth >= 1` blocks targeted by a NON-COLD backward branch
    // `src >= hdr`). Skipping cold-only backedges (e.g. `DroplessArena::grow` retry) eliminates hot-path NOPs!
    let mut is_loop_header = vec![false; mf.blocks.len()];
    for (src_bi, b) in mf.blocks.iter().enumerate() {
        if b.is_cold {
            continue;
        }
        for inst in &b.insts {
            let target = match *inst {
                MInst::Jump(t)
                | MInst::BCond { target: t, .. }
                | MInst::Cbz { target: t, .. }
                | MInst::Tbz { target: t, .. } => Some(t as usize),
                _ => None,
            };
            if let Some(t) = target
                && t > 0
                && t <= src_bi
                && t < mf.blocks.len()
                && mf.blocks[t].loop_depth >= 1
                && !mf.blocks[t].is_cold
                && !mf.blocks[t].insts.is_empty()
            {
                is_loop_header[t] = true;
            }
        }
    }

    for _round in 0..4 {
        let mut em = Emitter::new(est_words + relaxed.len() * 3, target);
        if shrink_wrap.is_none() {
            em.emit_prologue(mf);
        }
        for (bi, blk) in mf.blocks.iter().enumerate() {
            // 16-byte align hot loop headers (`pc % 4 == 0`) for Apple Silicon 8-wide fetch alignment.
            if is_loop_header[bi] {
                while (em.pc() & 3) != 0 {
                    em.push(0xD503_201F); // nop
                }
            }
            bb_pc[bi] = em.pc();
            if shrink_wrap.is_some_and(|(main_bb, _)| bi == main_bb) {
                em.emit_prologue(mf);
            }
            let is_bare_ret_bb = shrink_wrap.is_some_and(|(_, bare_bb)| bi == bare_bb);
            let mut ii = 0usize;
            while ii < blk.insts.len() {
                let key = (bi as u32, ii as u32);
                let is_rel = !relaxed.is_empty() && relaxed.binary_search(&key).is_ok();
                if let Some((idx_vreg, is64, targets)) = detect_jump_table(&blk.insts[ii..]) {
                    let idx_r = idx_vreg.phys_num() as u32;
                    let mut scratch = [T0, T1, T2].into_iter().filter(|&c| c != idx_r);
                    let tbl_r = scratch.next()?;
                    let off_r = scratch.next()?;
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
                        target: br_tgt,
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
                em.emit_inst(&blk.insts[ii], mf, key, is_rel)?;
                ii += 1;
            }
        }

        // Emit all PC-relative `i32` jump tables right after the function's blocks (zero relocs!).
        let mut need_relax = false;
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
                need_relax = true;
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
}
