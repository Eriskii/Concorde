//! Baseline x86_64 + SSE2 + SSE4.1 machine-code emitter (`emit::emit_fn`) for `concorde-opt`.
//!
//! Translates a register-allocated, peepholed [`X64Func`] directly into an [`X64CompiledFn`]:
//! - Exact System V AMD64 prologue/epilogue (`push rbp; mov rbp, rsp`, callee-saved `rbx, r12..r15`,
//!   16-byte stack alignment, and 0-byte frameless leaves).
//! - 16-byte alignment of hot loop headers with Intel/AMD multi-byte NOPs.
//! - Zero-reloc inline PIE PC-relative 32-bit jump tables (`JmpTable`).
//! - Complete baseline x86_64 + SSE2 + SSE4.1 encodings (no BMI/LZCNT/AVX2 CPUID assumptions).
//! - Exact `X64Reloc`, `X64CallSite` (`call_end - 1` for variable-length x86_64 calls), and `X64Unwind`.
//!
//! **Registers the emitter borrows.** An instruction may change only: the registers it names as results,
//! `implicit_writes`, `clobber_gpr_mask` and `clobber_xmm_mask`, and the scratch registers `SCRATCH_GPR` and
//! `SCRATCH_XMM`. Code that needs any other register must save it first and restore it on every way out. The
//! allocator depends on this inside the function, and so do the function's callers: `ipra::overwritten` tells them which
//! registers a call leaves alone, and it knows only what is listed here. A register changed in silence costs a caller
//! one of its values, in another function than the one with the mistake.

use std::cell::{Cell, RefCell};

use crate::ir::{AtomicOrd, AtomicRmwOp, FCmpOp, FltBinOp, FltUnOp, GlobalKind, OvfOp, Ty, VecBinOp, VecElem, VecUnOp};

use super::mir::{
    CALLEE_SAVED_GPRS, RAX, RBP, RCX, RDX, RSP, SCRATCH_GPR, SCRATCH_XMM, X64AluOp, X64CallSite, X64CallTarget,
    X64Cc, X64CompiledFn, X64Func, X64Inst, X64Mem, X64MemSize, X64Reg, X64RegClass, X64Reloc, X64ShiftOp,
    X64UnaryOp, X64Unwind,
};

/// 8-byte valid Intel multi-byte NOP (`nop dword ptr [rax + rax*1 + 0x444C4F43]`, ASCII `"COLD"`)
/// separating hot basic blocks from a splittable cold/landing-pad tail on Linux ELF64.
pub const X64_COLD_SPLIT_NOP: [u8; 8] = [0x0F, 0x1F, 0x84, 0x00, 0x43, 0x4F, 0x4C, 0x44];
/// 4-byte secondary magic immediately following [`X64_COLD_SPLIT_NOP`].
pub const X64_COLD_SPLIT_MAGIC2: [u8; 4] = *b"SPLT";

#[inline]
fn r(reg: X64Reg) -> Option<u8> {
    if reg.is_phys() { Some(reg.phys_num()) } else { None }
}

struct Fixup {
    /// Byte offset of the 1-byte `rel8` or 4-byte `rel32` displacement to patch.
    disp_off: usize,
    target_bb: u32,
    is_short: bool,
    br_idx: usize,
    crosses_split: bool,
}

struct PendingJumpTable {
    /// Byte offset of the 4-byte `disp32` in `lea r11, [rip + disp32]`.
    lea_disp_off: usize,
    targets: Vec<u32>,
}

/// A float-to-integer conversion's path for values that do not fit, placed after the last block.
struct Saturate {
    /// Offset of the `rel32` of the jump to it; it returns to right behind that.
    jump: usize,
    dst: u8,
    src: u8,
    dst_64: bool,
    src_64: bool,
    signed: bool,
}

struct PendingCallSite {
    call_end_m1: u32,
    lpad_bb: u32,
    is_catch: bool,
}

struct Emitter {
    bytes: Vec<u8>,
    relocs: Vec<X64Reloc>,
    fixups: Vec<Fixup>,
    jump_tables: Vec<PendingJumpTable>,
    pending_cs: Vec<PendingCallSite>,
    saturate: Vec<Saturate>,
    /// The scratch registers (general, vector) the current instruction's expansion has written.
    scratch: Cell<(bool, bool)>,
    short_br: Vec<bool>,
    next_br: usize,
    cur_bb: usize,
    split_bb: usize,
    shared_epi_bb: u32,
    shared_epi_is_cold: bool,
}

impl Default for Emitter {
    fn default() -> Self {
        Self {
            bytes: Vec::with_capacity(256),
            relocs: Vec::new(),
            fixups: Vec::new(),
            jump_tables: Vec::new(),
            pending_cs: Vec::new(),
            saturate: Vec::new(),
            scratch: Cell::new((false, false)),
            short_br: Vec::new(),
            next_br: 0,
            cur_bb: 0,
            split_bb: usize::MAX,
            shared_epi_bb: u32::MAX,
            shared_epi_is_cold: false,
        }
    }
}

#[derive(Default)]
struct EmitScratch {
    em: Emitter,
    is_loop_header: Vec<bool>,
    bb_pc: Vec<usize>,
    bad_idxs: Vec<usize>,
}

thread_local! {
    static EMIT_SCRATCH: RefCell<EmitScratch> = RefCell::new(EmitScratch::default());
}

struct EmitScratchGuard(EmitScratch);

impl EmitScratchGuard {
    fn take() -> Self {
        Self(EMIT_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut())))
    }
}

impl Drop for EmitScratchGuard {
    fn drop(&mut self) {
        const MAX_BYTES: usize = 65_536;
        const MAX_ITEMS: usize = 4096;
        let s = &mut self.0;
        if s.em.bytes.capacity() > MAX_BYTES {
            s.em.bytes = Vec::new();
        } else {
            s.em.bytes.clear();
        }
        if s.em.relocs.capacity() > MAX_ITEMS {
            s.em.relocs = Vec::new();
        } else {
            s.em.relocs.clear();
        }
        if s.em.fixups.capacity() > MAX_ITEMS {
            s.em.fixups = Vec::new();
        } else {
            s.em.fixups.clear();
        }
        if s.em.jump_tables.capacity() > 512 {
            s.em.jump_tables = Vec::new();
        } else {
            s.em.jump_tables.clear();
        }
        if s.em.pending_cs.capacity() > MAX_ITEMS {
            s.em.pending_cs = Vec::new();
        } else {
            s.em.pending_cs.clear();
        }
        if s.em.saturate.capacity() > 512 {
            s.em.saturate = Vec::new();
        } else {
            s.em.saturate.clear();
        }
        if s.em.short_br.capacity() > MAX_ITEMS {
            s.em.short_br = Vec::new();
        } else {
            s.em.short_br.clear();
        }
        if s.is_loop_header.capacity() > MAX_ITEMS {
            s.is_loop_header = Vec::new();
        } else {
            s.is_loop_header.clear();
        }
        if s.bb_pc.capacity() > MAX_ITEMS {
            s.bb_pc = Vec::new();
        } else {
            s.bb_pc.clear();
        }
        if s.bad_idxs.capacity() > MAX_ITEMS {
            s.bad_idxs = Vec::new();
        } else {
            s.bad_idxs.clear();
        }
        let taken = std::mem::take(s);
        let _ = EMIT_SCRATCH.try_with(|slot| {
            *slot.borrow_mut() = taken;
        });
    }
}

impl Emitter {
    fn reset_round(&mut self, est_bytes: usize) {
        self.bytes.clear();
        if self.bytes.capacity() < est_bytes {
            self.bytes.reserve(est_bytes);
        }
        self.relocs.clear();
        self.fixups.clear();
        self.jump_tables.clear();
        self.pending_cs.clear();
        self.saturate.clear();
        self.scratch.set((false, false));
        self.next_br = 0;
    }

    /// The scratch general register. Taking it is noted, for the check in [`Self::emit_inst`].
    fn sg(&self) -> u8 {
        self.scratch.set((true, self.scratch.get().1));
        SCRATCH_GPR
    }

    /// The scratch vector register, noted in the same way.
    fn sx(&self) -> u8 {
        self.scratch.set((self.scratch.get().0, true));
        SCRATCH_XMM
    }

    #[inline]
    fn pc(&self) -> usize {
        self.bytes.len()
    }

    #[inline]
    fn b(&mut self, v: u8) {
        self.bytes.push(v);
    }

    #[inline]
    fn slice(&mut self, s: &[u8]) {
        self.bytes.extend_from_slice(s);
    }

    #[inline]
    fn i32(&mut self, v: i32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u64(&mut self, v: u64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    /// Emit REX prefix when needed (`w`, `r`, `x`, `b`, or `force` for low byte regs `spl/bpl/sil/dil`).
    #[inline]
    fn rex(&mut self, w: bool, reg: u8, idx: u8, rm: u8, force: bool) {
        let v = 0x40
            | (u8::from(w) << 3)
            | (((reg >> 3) & 1) << 2)
            | (((idx >> 3) & 1) << 1)
            | ((rm >> 3) & 1);
        if v != 0x40 || force {
            self.b(v);
        }
    }

    /// Emit 3-byte VEX prefix (`C4 RXB.mmmmm W.vvvv.L.pp`) for strictly `+bmi1`/`+bmi2`/`+avx`/`+fma`-gated ops.
    #[inline]
    fn emit_vex3(&mut self, mmmmm: u8, w: bool, vvvv: u8, l: u8, pp: u8, reg: u8, rm: u8) {
        self.emit_vex3_sib(mmmmm, w, vvvv, l, pp, reg, 0, rm);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn emit_vex3_sib(&mut self, mmmmm: u8, w: bool, vvvv: u8, l: u8, pp: u8, reg: u8, idx: u8, rm: u8) {
        let r_bar = if (reg & 8) != 0 { 0u8 } else { 0x80 };
        let x_bar = if (idx & 8) != 0 { 0u8 } else { 0x40 };
        let b_bar = if (rm & 8) != 0 { 0u8 } else { 0x20 };
        self.b(0xC4);
        self.b(r_bar | x_bar | b_bar | (mmmmm & 0x1F));
        self.b((u8::from(w) << 7) | (((!vvvv) & 0x0F) << 3) | ((l & 1) << 2) | (pp & 3));
    }

    /// Emit compact 2-byte (`C5`) or 3-byte (`C4`) VEX 128-bit/scalar register-register instruction (`+avx`).
    #[inline]
    fn emit_vex_rr(&mut self, pfx: Option<u8>, opc2: Option<u8>, opc: u8, dst: u8, vvvv: u8, rm: u8) {
        let pp = match pfx {
            None => 0u8,
            Some(0x66) => 1,
            Some(0xF3) => 2,
            Some(0xF2) => 3,
            _ => unreachable!(),
        };
        let mmmmm = match opc2 {
            None => 1u8,
            Some(0x38) => 2,
            Some(0x3A) => 3,
            _ => unreachable!(),
        };
        if mmmmm == 1 && (rm & 8) == 0 {
            let r_bar = if (dst & 8) != 0 { 0u8 } else { 0x80 };
            self.b(0xC5);
            self.b(r_bar | (((!vvvv) & 0x0F) << 3) | pp);
        } else {
            self.emit_vex3(mmmmm, false, vvvv, 0, pp, dst, rm);
        }
        self.b(opc);
        self.modrm_rr(dst, rm);
    }

    /// Emit compact 2-byte (`C5`) or 3-byte (`C4`) VEX 128-bit/scalar register-memory instruction (`+avx`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn emit_vex_mem(
        &mut self,
        pfx: Option<u8>,
        opc2: Option<u8>,
        opc: u8,
        dst: u8,
        vvvv: u8,
        base: u8,
        idx: Option<(u8, u8)>,
        disp: i32,
        tls_tlv: Option<u32>,
    ) {
        let pp = match pfx {
            None => 0u8,
            Some(0x66) => 1,
            Some(0xF3) => 2,
            Some(0xF2) => 3,
            _ => unreachable!(),
        };
        let mmmmm = match opc2 {
            None => 1u8,
            Some(0x38) => 2,
            Some(0x3A) => 3,
            _ => unreachable!(),
        };
        let x = idx.map_or(0, |(xi, _)| xi);
        self.emit_tls_prefix(tls_tlv);
        if mmmmm == 1 && (base & 8) == 0 && (x & 8) == 0 {
            let r_bar = if (dst & 8) != 0 { 0u8 } else { 0x80 };
            self.b(0xC5);
            self.b(r_bar | (((!vvvv) & 0x0F) << 3) | pp);
        } else {
            self.emit_vex3_sib(mmmmm, false, vvvv, 0, pp, dst, x, base);
        }
        self.b(opc);
        self.emit_modrm_mem_or_tls(dst, base, idx, disp, tls_tlv);
    }

    #[inline]
    fn modrm_rr(&mut self, reg: u8, rm: u8) {
        self.b(0xC0 | ((reg & 7) << 3) | (rm & 7));
    }

    /// Emit Intel/AMD recommended multi-byte NOP padding up to `n` bytes.
    fn emit_nops(&mut self, mut n: usize) {
        const NOPS: [&[u8]; 9] = [
            &[0x90],
            &[0x66, 0x90],
            &[0x0F, 0x1F, 0x00],
            &[0x0F, 0x1F, 0x40, 0x00],
            &[0x0F, 0x1F, 0x44, 0x00, 0x00],
            &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
            &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
            &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
            &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        ];
        while n > 0 {
            let k = n.min(9);
            self.slice(NOPS[k - 1]);
            n -= k;
        }
    }

    /// Resolves `X64Mem` into `(base_hw, optional (idx_hw, scale_bits), disp32)`.
    fn resolve_mem(mem: X64Mem, mf: &X64Func) -> Option<(u8, Option<(u8, u8)>, i32)> {
        match mem {
            X64Mem::BaseDisp { base, disp } => Some((r(base)?, None, disp)),
            X64Mem::Sib { base, idx, scale, disp } => {
                let mut b = r(base)?;
                let mut x = r(idx)?;
                let ss = match scale {
                    1 => 0,
                    2 => 1,
                    4 => 2,
                    8 => 3,
                    _ => return None,
                };
                if x == RSP {
                    if ss == 0 && b != RSP {
                        std::mem::swap(&mut b, &mut x);
                    } else {
                        return None;
                    }
                }
                Some((b, Some((x, ss)), disp))
            }
            X64Mem::Slot { slot, disp } => {
                let off = *mf.slot_offs.get(slot.index())?;
                let total = i32::try_from(off).ok()?.checked_add(disp)?;
                Some((RSP, None, total))
            }
            X64Mem::Spill { off } => Some((RSP, None, off)),
            X64Mem::StackArg { off } => Some((RSP, None, i32::try_from(off).ok()?)),
            X64Mem::StackParam { off } => {
                let off_i = i32::try_from(off).ok()?;
                if mf.has_fp {
                    let total = 16i32.checked_add(off_i)?;
                    Some((RBP, None, total))
                } else {
                    let pushed = mf.saved_gpr_mask.count_ones() * 8;
                    let base_off = i32::try_from(mf.frame_bytes.checked_add(pushed)?.checked_add(8)?).ok()?;
                    Some((RSP, None, base_off.checked_add(off_i)?))
                }
            }
            // `Lea` and 16B-aligned `VecBinMem` must never address `%fs:[-tpoff]`.
            X64Mem::TlsLocalExec { .. } => None,
        }
    }

    /// Resolves any memory operand including Linux x86_64 Local-Exec `%fs:[-tpoff]` (`tls_tlv = Some(tlv)`).
    fn resolve_mem_or_tls(mem: X64Mem, mf: &X64Func) -> Option<(u8, Option<(u8, u8)>, i32, Option<u32>)> {
        match mem {
            X64Mem::TlsLocalExec { tlv } => Some((0, None, 0, Some(tlv))),
            other => Self::resolve_mem(other, mf).map(|(b, x, d)| (b, x, d, None)),
        }
    }

    #[inline]
    fn emit_tls_prefix(&mut self, tls_tlv: Option<u32>) {
        if tls_tlv.is_some() {
            self.b(0x64); // FS segment override prefix
        }
    }

    fn emit_modrm_mem_or_tls(
        &mut self,
        reg_field: u8,
        base: u8,
        idx: Option<(u8, u8)>,
        disp: i32,
        tls_tlv: Option<u32>,
    ) {
        if let Some(tlv) = tls_tlv {
            self.slice(&[((reg_field & 7) << 3) | 4, 0x25]);
            let off = self.pc() as u32;
            self.i32(0);
            self.relocs.push(X64Reloc::TlsLocalExec { off, tlv });
        } else {
            self.emit_modrm_mem(reg_field, base, idx, disp);
        }
    }

    /// Emit ModRM (+ optional SIB + optional disp8/disp32) for resolved memory operand.
    fn emit_modrm_mem(&mut self, reg_field: u8, base: u8, idx: Option<(u8, u8)>, disp: i32) {
        let r3 = (reg_field & 7) << 3;
        let b3 = base & 7;
        let (mod_bits, disp_len): (u8, u8) = if disp == 0 && b3 != 5 {
            (0x00, 0)
        } else if (-128..=127).contains(&disp) {
            (0x40, 1)
        } else {
            (0x80, 4)
        };
        if let Some((x, ss)) = idx {
            self.b(mod_bits | r3 | 4); // rm = 4 (SIB)
            self.b((ss << 6) | ((x & 7) << 3) | b3);
        } else if b3 == 4 {
            self.b(mod_bits | r3 | 4); // RSP / R12 requires SIB
            self.b(0x24); // scale=0, index=4 (none), base=4
        } else {
            self.b(mod_bits | r3 | b3);
        }
        match disp_len {
            1 => self.b(disp as i8 as u8),
            4 => self.i32(disp),
            _ => {}
        }
    }

    // ---- Low-level instruction helpers ----

    fn emit_push(&mut self, reg: u8) {
        self.rex(false, 0, 0, reg, false);
        self.b(0x50 | (reg & 7));
    }

    fn emit_pop(&mut self, reg: u8) {
        self.rex(false, 0, 0, reg, false);
        self.b(0x58 | (reg & 7));
    }

    fn emit_mov_rr(&mut self, is64: bool, dst: u8, src: u8) {
        self.rex(is64, src, 0, dst, false);
        self.b(0x89);
        self.modrm_rr(src, dst);
    }

    fn emit_movaps_rr(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, 0, src, false);
        self.slice(&[0x0F, 0x28]);
        self.modrm_rr(dst, src);
    }

    fn emit_mov_imm(&mut self, is64: bool, dst: u8, val: u64) {
        let v = if is64 { val } else { val & 0xFFFF_FFFF };
        if v == 0 {
            // 0-cycle zero idiom `xor r32, r32` (zero-extends to 64 bits).
            self.rex(false, dst, 0, dst, false);
            self.b(0x31);
            self.modrm_rr(dst, dst);
        } else if v <= u32::MAX as u64 {
            // 5–6 byte `mov r32, imm32` (zero-extends to 64 bits).
            self.rex(false, 0, 0, dst, false);
            self.b(0xB8 | (dst & 7));
            self.u32(v as u32);
        } else if (v as i64) >= i32::MIN as i64 && (v as i64) <= i32::MAX as i64 {
            // 7 byte sign-extended `mov r64, imm32`.
            self.rex(true, 0, 0, dst, false);
            self.b(0xC7);
            self.modrm_rr(0, dst);
            self.i32(v as i32);
        } else {
            // 10 byte `movabs r64, imm64`.
            self.rex(true, 0, 0, dst, false);
            self.b(0xB8 | (dst & 7));
            self.u64(v);
        }
    }

    fn emit_alu_rr(&mut self, is64: bool, op: X64AluOp, dst: u8, rhs: u8) {
        let opc = match op {
            X64AluOp::Add => 0x01,
            X64AluOp::Sub => 0x29,
            X64AluOp::And => 0x21,
            X64AluOp::Or => 0x09,
            X64AluOp::Xor => 0x31,
        };
        self.rex(is64, rhs, 0, dst, false);
        self.b(opc);
        self.modrm_rr(rhs, dst);
    }

    fn emit_alu_imm(&mut self, is64: bool, op: X64AluOp, dst: u8, imm: i32) {
        let ext = match op {
            X64AluOp::Add => 0,
            X64AluOp::Or => 1,
            X64AluOp::And => 4,
            X64AluOp::Sub => 5,
            X64AluOp::Xor => 6,
        };
        // `and r32, imm` (when `imm >= 0`) implicitly zero-extends bits 63..32 and sets identical flags (`ZF/SF=0/CF=0/OF=0/PF`)!
        let eff_64 = if op == X64AluOp::And && imm >= 0 { false } else { is64 };
        self.rex(eff_64, 0, 0, dst, false);
        if (-128..=127).contains(&imm) {
            self.b(0x83);
            self.modrm_rr(ext, dst);
            self.b(imm as i8 as u8);
        } else if dst == RAX {
            let acc_opc = match op {
                X64AluOp::Add => 0x05,
                X64AluOp::Or => 0x0D,
                X64AluOp::And => 0x25,
                X64AluOp::Sub => 0x2D,
                X64AluOp::Xor => 0x35,
            };
            self.b(acc_opc);
            self.i32(imm);
        } else {
            self.b(0x81);
            self.modrm_rr(ext, dst);
            self.i32(imm);
        }
    }

    fn emit_shift_imm(&mut self, is64: bool, op: X64ShiftOp, dst: u8, amt: u8) {
        let mask = if is64 { 63 } else { 31 };
        let a = amt & mask;
        let ext = match op {
            X64ShiftOp::Rol => 0,
            X64ShiftOp::Ror => 1,
            X64ShiftOp::Shl => 4,
            X64ShiftOp::Shr => 5,
            X64ShiftOp::Sar => 7,
        };
        self.rex(is64, 0, 0, dst, false);
        if a == 1 {
            self.b(0xD1);
            self.modrm_rr(ext, dst);
        } else {
            self.b(0xC1);
            self.modrm_rr(ext, dst);
            self.b(a);
        }
    }

    fn emit_setcc_zext(&mut self, dst: u8, cc: X64Cc) {
        let force8 = (4..=7).contains(&dst);
        self.rex(false, 0, 0, dst, force8);
        self.slice(&[0x0F, 0x90 | (cc as u8)]);
        self.modrm_rr(0, dst);
        self.rex(false, dst, 0, dst, force8);
        self.slice(&[0x0F, 0xB6]);
        self.modrm_rr(dst, dst);
    }

    fn emit_setcc_raw(&mut self, dst: u8, cc: X64Cc) {
        let force8 = (4..=7).contains(&dst);
        self.rex(false, 0, 0, dst, force8);
        self.slice(&[0x0F, 0x90 | (cc as u8)]);
        self.modrm_rr(0, dst);
    }

    fn emit_movzx8(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, 0, src, (4..=7).contains(&src));
        self.slice(&[0x0F, 0xB6]);
        self.modrm_rr(dst, src);
    }

    fn emit_movsx8(&mut self, dst_64: bool, dst: u8, src: u8) {
        self.rex(dst_64, dst, 0, src, (4..=7).contains(&src));
        self.slice(&[0x0F, 0xBE]);
        self.modrm_rr(dst, src);
    }

    fn emit_movzx16(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, 0, src, false);
        self.slice(&[0x0F, 0xB7]);
        self.modrm_rr(dst, src);
    }

    fn emit_movsx16(&mut self, dst_64: bool, dst: u8, src: u8) {
        self.rex(dst_64, dst, 0, src, false);
        self.slice(&[0x0F, 0xBF]);
        self.modrm_rr(dst, src);
    }

    fn emit_mov_gpr_xmm(&mut self, is64: bool, xmm: u8, gpr: u8, to_xmm: bool) {
        self.b(0x66);
        self.rex(is64, xmm, 0, gpr, false);
        self.slice(&[0x0F, if to_xmm { 0x6E } else { 0x7E }]);
        self.modrm_rr(xmm, gpr);
    }

    fn emit_test_rr(&mut self, is64: bool, lhs: u8, rhs: u8) {
        self.rex(is64, rhs, 0, lhs, false);
        self.b(0x85);
        self.modrm_rr(rhs, lhs);
    }

    fn emit_cmp_rr(&mut self, is64: bool, lhs: u8, rhs: u8) {
        self.rex(is64, rhs, 0, lhs, false);
        self.b(0x39);
        self.modrm_rr(rhs, lhs);
    }

    fn emit_cmov(&mut self, is64: bool, cc: X64Cc, dst: u8, src: u8) {
        self.rex(is64, dst, 0, src, false);
        self.slice(&[0x0F, 0x40 | (cc as u8)]);
        self.modrm_rr(dst, src);
    }

    fn emit_load_raw(&mut self, dst: u8, size: X64MemSize, base: u8, idx: Option<(u8, u8)>, disp: i32) {
        self.emit_load_mem(dst, size, base, idx, disp, None);
    }

    fn emit_load_mem(
        &mut self,
        dst: u8,
        size: X64MemSize,
        base: u8,
        idx: Option<(u8, u8)>,
        disp: i32,
        tls_tlv: Option<u32>,
    ) {
        self.emit_tls_prefix(tls_tlv);
        let x = idx.map_or(0, |(xi, _)| xi);
        match size {
            X64MemSize::U8 => {
                self.rex(false, dst, x, base, false);
                self.slice(&[0x0F, 0xB6]);
            }
            X64MemSize::S8 => {
                self.rex(true, dst, x, base, false);
                self.slice(&[0x0F, 0xBE]);
            }
            X64MemSize::U16 => {
                self.rex(false, dst, x, base, false);
                self.slice(&[0x0F, 0xB7]);
            }
            X64MemSize::S16 => {
                self.rex(true, dst, x, base, false);
                self.slice(&[0x0F, 0xBF]);
            }
            X64MemSize::U32 => {
                self.rex(false, dst, x, base, false);
                self.b(0x8B);
            }
            X64MemSize::S32 => {
                self.rex(true, dst, x, base, false);
                self.b(0x63);
            }
            X64MemSize::U64 => {
                self.rex(true, dst, x, base, false);
                self.b(0x8B);
            }
            X64MemSize::F32 => {
                self.b(0xF3);
                self.rex(false, dst, x, base, false);
                self.slice(&[0x0F, 0x10]);
            }
            X64MemSize::F64 => {
                self.b(0xF2);
                self.rex(false, dst, x, base, false);
                self.slice(&[0x0F, 0x10]);
            }
            X64MemSize::V128 => {
                self.b(0xF3);
                self.rex(false, dst, x, base, false);
                self.slice(&[0x0F, 0x6F]);
            }
        }
        self.emit_modrm_mem_or_tls(dst, base, idx, disp, tls_tlv);
    }

    fn emit_store_raw(&mut self, src: u8, size: X64MemSize, base: u8, idx: Option<(u8, u8)>, disp: i32) {
        self.emit_store_mem(src, size, base, idx, disp, None);
    }

    fn emit_store_mem(
        &mut self,
        src: u8,
        size: X64MemSize,
        base: u8,
        idx: Option<(u8, u8)>,
        disp: i32,
        tls_tlv: Option<u32>,
    ) {
        self.emit_tls_prefix(tls_tlv);
        let x = idx.map_or(0, |(xi, _)| xi);
        match size {
            X64MemSize::U8 | X64MemSize::S8 => {
                self.rex(false, src, x, base, (4..=7).contains(&src));
                self.b(0x88);
            }
            X64MemSize::U16 | X64MemSize::S16 => {
                self.b(0x66);
                self.rex(false, src, x, base, false);
                self.b(0x89);
            }
            X64MemSize::U32 | X64MemSize::S32 => {
                self.rex(false, src, x, base, false);
                self.b(0x89);
            }
            X64MemSize::U64 => {
                self.rex(true, src, x, base, false);
                self.b(0x89);
            }
            X64MemSize::F32 => {
                self.b(0xF3);
                self.rex(false, src, x, base, false);
                self.slice(&[0x0F, 0x11]);
            }
            X64MemSize::F64 => {
                self.b(0xF2);
                self.rex(false, src, x, base, false);
                self.slice(&[0x0F, 0x11]);
            }
            X64MemSize::V128 => {
                self.b(0xF3);
                self.rex(false, src, x, base, false);
                self.slice(&[0x0F, 0x7F]);
            }
        }
        self.emit_modrm_mem_or_tls(src, base, idx, disp, tls_tlv);
    }

    #[inline]
    fn crosses_cold_split(&self, target: u32) -> bool {
        if self.split_bb == usize::MAX {
            return false;
        }
        let src_cold = self.cur_bb >= self.split_bb;
        let dst_cold = if target == self.shared_epi_bb {
            self.shared_epi_is_cold
        } else {
            (target as usize) >= self.split_bb
        };
        src_cold != dst_cold
    }

    fn emit_jcc_rel32(&mut self, cc: X64Cc, target: u32) {
        let br_idx = self.next_br;
        self.next_br += 1;
        let crosses_split = self.crosses_cold_split(target);
        let is_short = !crosses_split && self.short_br.get(br_idx).copied().unwrap_or(false);
        if is_short {
            self.b(0x70 | (cc as u8));
            let disp_off = self.pc();
            self.b(0);
            self.fixups.push(Fixup { disp_off, target_bb: target, is_short: true, br_idx, crosses_split: false });
        } else {
            self.slice(&[0x0F, 0x80 | (cc as u8)]);
            let disp_off = self.pc();
            self.i32(0);
            self.fixups.push(Fixup { disp_off, target_bb: target, is_short: false, br_idx, crosses_split });
        }
    }

    fn emit_jmp_rel32(&mut self, target: u32) {
        let br_idx = self.next_br;
        self.next_br += 1;
        let crosses_split = self.crosses_cold_split(target);
        let is_short = !crosses_split && self.short_br.get(br_idx).copied().unwrap_or(false);
        if is_short {
            self.b(0xEB);
            let disp_off = self.pc();
            self.b(0);
            self.fixups.push(Fixup { disp_off, target_bb: target, is_short: true, br_idx, crosses_split: false });
        } else {
            self.b(0xE9);
            let disp_off = self.pc();
            self.i32(0);
            self.fixups.push(Fixup { disp_off, target_bb: target, is_short: false, br_idx, crosses_split });
        }
    }

    fn emit_jcc_short_placeholder(&mut self, cc: X64Cc) -> usize {
        self.b(0x70 | (cc as u8));
        let pos = self.pc();
        self.b(0);
        pos
    }

    fn emit_jmp_short_placeholder(&mut self) -> usize {
        self.b(0xEB);
        let pos = self.pc();
        self.b(0);
        pos
    }

    fn patch_short(&mut self, pos: usize) -> Option<()> {
        let rel = (self.pc() as isize) - (pos as isize + 1);
        let r8 = i8::try_from(rel).ok()?;
        self.bytes[pos] = r8 as u8;
        Some(())
    }

    /// Emit SSE2/SSSE3/SSE4.1 2-address vector op (`[pfx, rex, 0x0F, (opc2), opc, modrm(dst, rhs)]`).
    fn emit_sse_rr(&mut self, pfx: Option<u8>, opc2: Option<u8>, opc: u8, dst: u8, rhs: u8) {
        if let Some(p) = pfx {
            self.b(p);
        }
        self.rex(false, dst, 0, rhs, false);
        self.b(0x0F);
        if let Some(o2) = opc2 {
            self.b(o2);
        }
        self.b(opc);
        self.modrm_rr(dst, rhs);
    }

    /// Clears `d` before an instruction that writes only its low part, so that it does not wait for the old value.
    fn emit_break_dep(&mut self, d: u8) {
        self.emit_sse_rr(None, None, 0x57, d, d); // xorps d, d
    }

    /// The saturated result of a conversion `cvtt` could not do: 0 for NaN, else the nearest integer.
    fn emit_saturate(&mut self, c: &Saturate) -> Option<()> {
        let (d, s) = (c.dst, c.src);
        let rel = i32::try_from(self.pc() - (c.jump + 4)).ok()?;
        self.bytes[c.jump..c.jump + 4].copy_from_slice(&rel.to_le_bytes());
        let back = |em: &mut Self, opc: &[u8]| {
            em.slice(opc);
            em.i32((c.jump + 4) as i32 - (em.pc() as i32 + 4));
        };
        const JMP: &[u8] = &[0xE9];
        let ucomis = if c.src_64 { Some(0x66) } else { None };
        let ps = if c.src_64 { 0xF2 } else { 0xF3 };
        self.emit_break_dep(self.sx());
        self.emit_sse_rr(ucomis, None, 0x2E, s, self.sx()); // compare s with 0.0
        if c.signed {
            let nan = self.emit_jcc_short_placeholder(X64Cc::P);
            back(self, &[0x0F, 0x80 | X64Cc::B as u8]); // negative: d is the smallest integer already
            self.emit_alu_imm(c.dst_64, X64AluOp::Sub, d, 1); // the largest one
            back(self, JMP);
            self.patch_short(nan)?;
            self.emit_mov_imm(false, d, 0);
            back(self, JMP);
            return Some(());
        }
        self.rex(false, 0, 0, d, false);
        self.b(0xB8 | (d & 7)); // mov d, 0 (which leaves the flags alone)
        self.i32(0);
        back(self, &[0x0F, 0x80 | X64Cc::Be as u8]); // negative or NaN
        if c.dst_64 {
            // 2^63 and above: convert s - 2^63 and set the top bit, if that fits.
            let (sign, bits) = if c.src_64 { (true, 0xC3E0_0000_0000_0000) } else { (false, 0xDF00_0000) };
            self.emit_mov_imm(sign, self.sg(), bits); // -2^63
            self.emit_mov_gpr_xmm(sign, self.sx(), self.sg(), true);
            self.emit_sse_rr(Some(ps), None, 0x58, self.sx(), s); // adds
            self.b(ps);
            self.rex(true, d, 0, self.sx(), false);
            self.slice(&[0x0F, 0x2C]); // cvtts*2si
            self.modrm_rr(d, self.sx());
            self.emit_mov_imm(true, self.sg(), 1 << 63);
            self.emit_test_rr(true, d, d);
            let too_large = self.emit_jcc_short_placeholder(X64Cc::S);
            self.emit_alu_rr(true, X64AluOp::Or, d, self.sg());
            back(self, JMP);
            self.patch_short(too_large)?;
        }
        self.emit_mov_imm(c.dst_64, d, if c.dst_64 { u64::MAX } else { u32::MAX as u64 });
        back(self, JMP);
        Some(())
    }

    /// Emit `X64Func` prologue matching `X64Unwind` / System V AMD64 `.eh_frame`.
    fn emit_prologue(&mut self, mf: &X64Func) -> Option<()> {
        if mf.frame_bytes > (16 << 20) {
            return None;
        }
        if mf.has_fp {
            self.emit_push(RBP);
            self.emit_mov_rr(true, RBP, RSP);
        }
        for (bit, &reg) in CALLEE_SAVED_GPRS.iter().enumerate() {
            if (mf.saved_gpr_mask & (1 << bit)) != 0 {
                self.emit_push(reg);
            }
        }
        self.emit_stack_alloc(mf.frame_bytes);
        Some(())
    }

    /// `sub rsp, bytes`, writing to each 4 KiB page on the way down (as rustc's inline probes) so that a frame can
    /// never step over the guard page below the stack.
    fn emit_stack_alloc(&mut self, bytes: u32) {
        const PAGE: u32 = 4096;
        let pages = bytes / PAGE;
        if pages > 4 {
            // lea r11, [rsp - pages * 4096]
            self.slice(&[0x4C, 0x8D, 0x9C, 0x24]);
            self.i32(-((pages * PAGE) as i32));
        }
        let top = self.pc();
        for _ in 0..if pages > 4 { 1 } else { pages } {
            self.emit_alu_imm(true, X64AluOp::Sub, RSP, PAGE as i32);
            self.slice(&[0x48, 0xC7, 0x04, 0x24, 0, 0, 0, 0]); // mov qword ptr [rsp], 0
        }
        if pages > 4 {
            self.slice(&[0x4C, 0x39, 0xDC]); // cmp rsp, r11
            let back = top as i32 - (self.pc() as i32 + 2);
            self.slice(&[0x75, back as i8 as u8]); // jne top
        }
        if !bytes.is_multiple_of(PAGE) {
            self.emit_alu_imm(true, X64AluOp::Sub, RSP, (bytes % PAGE) as i32);
        }
    }

    /// Emit `X64Func` epilogue restoring stack & callee-saved registers.
    fn emit_epilogue(&mut self, mf: &X64Func) {
        if mf.frame_bytes > 0 {
            self.emit_alu_imm(true, X64AluOp::Add, RSP, mf.frame_bytes as i32);
        }
        for (bit, &reg) in CALLEE_SAVED_GPRS.iter().enumerate().rev() {
            if (mf.saved_gpr_mask & (1 << bit)) != 0 {
                self.emit_pop(reg);
            }
        }
        if mf.has_fp {
            self.emit_pop(RBP);
        }
    }

    /// Unrolled bulk memory copy using only `SCRATCH_XMM (xmm15)` and `SCRATCH_GPR (r11)` (and `rep movsb` for >256 B).
    fn emit_bulk_copy(&mut self, dst_base: u8, dst_disp: i32, src_base: u8, src_disp: i32, len: u32) -> Option<()> {
        if len == 0 {
            return Some(());
        }
        if len > 256 {
            // Preserve `rdi, rsi, rcx` and use ERMS `rep movsb` (fast on every modern Intel/AMD x86_64 CPU).
            // Note: pushing 3 regs shifts RSP by +24, so adjust `RSP`-relative displacements!
            let adj = |base: u8, disp: i32| -> Option<i32> {
                if base == RSP { disp.checked_add(24) } else { Some(disp) }
            };
            let dd = adj(dst_base, dst_disp)?;
            let sd = adj(src_base, src_disp)?;
            self.emit_push(super::mir::RDI);
            self.emit_push(super::mir::RSI);
            self.emit_push(RCX);
            // Compute src into `r11` first so `dst_base == RSI` or `src_base == RDI` never clobbers!
            self.rex(true, self.sg(), 0, src_base, false);
            self.b(0x8D);
            self.emit_modrm_mem(self.sg(), src_base, None, sd);
            self.rex(true, super::mir::RDI, 0, dst_base, false);
            self.b(0x8D);
            self.emit_modrm_mem(super::mir::RDI, dst_base, None, dd);
            self.emit_mov_rr(true, super::mir::RSI, self.sg());
            self.emit_mov_imm(false, RCX, len as u64);
            self.slice(&[0xF3, 0xA4]); // rep movsb
            self.emit_pop(RCX);
            self.emit_pop(super::mir::RSI);
            self.emit_pop(super::mir::RDI);
            return Some(());
        }
        let mut off = 0i32;
        let mut rem = len;
        while rem >= 16 {
            self.emit_load_raw(self.sx(), X64MemSize::V128, src_base, None, src_disp.checked_add(off)?);
            self.emit_store_raw(self.sx(), X64MemSize::V128, dst_base, None, dst_disp.checked_add(off)?);
            off += 16;
            rem -= 16;
        }
        while rem >= 8 {
            self.emit_load_raw(self.sg(), X64MemSize::U64, src_base, None, src_disp.checked_add(off)?);
            self.emit_store_raw(self.sg(), X64MemSize::U64, dst_base, None, dst_disp.checked_add(off)?);
            off += 8;
            rem -= 8;
        }
        if rem >= 4 {
            self.emit_load_raw(self.sg(), X64MemSize::U32, src_base, None, src_disp.checked_add(off)?);
            self.emit_store_raw(self.sg(), X64MemSize::U32, dst_base, None, dst_disp.checked_add(off)?);
            off += 4;
            rem -= 4;
        }
        if rem >= 2 {
            self.emit_load_raw(self.sg(), X64MemSize::U16, src_base, None, src_disp.checked_add(off)?);
            self.emit_store_raw(self.sg(), X64MemSize::U16, dst_base, None, dst_disp.checked_add(off)?);
            off += 2;
            rem -= 2;
        }
        if rem == 1 {
            self.emit_load_raw(self.sg(), X64MemSize::U8, src_base, None, src_disp.checked_add(off)?);
            self.emit_store_raw(self.sg(), X64MemSize::U8, dst_base, None, dst_disp.checked_add(off)?);
        }
        Some(())
    }

    /// Emit 2-address GPR binary op safely even if `dst != lhs` (handling `dst == rhs` via commutativity or `SCRATCH_GPR`).
    fn prepare_2addr_gpr(&mut self, is64: bool, dst: u8, lhs: u8, rhs: u8, comm: bool) -> u8 {
        if dst == lhs {
            rhs
        } else if comm && dst == rhs {
            lhs
        } else if dst == rhs {
            self.emit_mov_rr(is64, self.sg(), rhs);
            self.emit_mov_rr(is64, dst, lhs);
            self.sg()
        } else {
            self.emit_mov_rr(is64, dst, lhs);
            rhs
        }
    }

    /// Emit 2-address XMM binary op safely even if `dst != lhs`.
    fn prepare_2addr_xmm(&mut self, dst: u8, lhs: u8, rhs: u8, comm: bool) -> u8 {
        if dst == lhs {
            rhs
        } else if comm && dst == rhs {
            lhs
        } else if dst == rhs {
            self.emit_movaps_rr(self.sx(), rhs);
            self.emit_movaps_rr(dst, lhs);
            self.sx()
        } else {
            self.emit_movaps_rr(dst, lhs);
            rhs
        }
    }

    fn emit_tls_addr(&mut self, dst: u8, tlv: u32) {
        // Linux x86_64 ELF Variant-II Local-Exec: `mov dst, qword ptr fs:[0]; lea dst, [dst + (-tpoff)]`.
        // Always encodes 4-byte `disp32` (`mod = 0x80`) so `X64TlsLocalExec` patches signed negative `-tpoff` cleanly!
        self.b(0x64); // FS segment override
        self.rex(true, dst, 0, 0, false);
        self.slice(&[0x8B, ((dst & 7) << 3) | 4, 0x25, 0, 0, 0, 0]);
        self.rex(true, dst, 0, dst, false);
        self.b(0x8D);
        let r3 = (dst & 7) << 3;
        let b3 = dst & 7;
        if b3 == 4 {
            self.slice(&[0x80 | r3 | 4, 0x24]); // RSP/R12 requires SIB
        } else {
            self.b(0x80 | r3 | b3);
        }
        let off = self.pc() as u32;
        self.i32(0);
        self.relocs.push(X64Reloc::TlsLocalExec { off, tlv });
    }

    /// Encodes one instruction. An expansion may overwrite a scratch register only if [`X64Inst::scratch_use`] says so
    /// (the allocator and the peephole pass go by that) and no operand is in it.
    fn emit_inst(&mut self, inst: &X64Inst, mf: &X64Func) -> Option<()> {
        self.scratch.set((false, false));
        self.expand(inst, mf)?;
        let (used, declared) = (self.scratch.get(), inst.scratch_use());
        let mut sound = used.0 <= declared.0 && used.1 <= declared.1;
        if used != (false, false) && !matches!(inst, X64Inst::TailCall { .. }) {
            let (mut gpr, xmm) = super::check::operands(inst);
            if let X64Inst::JmpTable { idx, tmp, .. } = inst
                && *idx == X64Reg::phys(SCRATCH_GPR)
                && *tmp != X64Reg::phys(SCRATCH_GPR)
            {
                gpr &= !(1 << SCRATCH_GPR);
            }
            sound &= !(used.0 && gpr & (1 << SCRATCH_GPR) != 0) && !(used.1 && xmm & (1 << SCRATCH_XMM) != 0);
        }
        debug_assert!(sound, "scratch register overwritten unannounced by {inst:?}");
        sound.then_some(())
    }

    fn expand(&mut self, inst: &X64Inst, mf: &X64Func) -> Option<()> {
        match *inst {
            X64Inst::Nop => {}
            X64Inst::MovImm { dst, is64, val } => {
                self.emit_mov_imm(is64, r(dst)?, val);
            }
            X64Inst::Mov { dst, src, class } => {
                let (d, s) = (r(dst)?, r(src)?);
                if d != s {
                    match class {
                        X64RegClass::Gpr => self.emit_mov_rr(true, d, s),
                        X64RegClass::Xmm => self.emit_movaps_rr(d, s),
                    }
                }
            }
            X64Inst::ParCopy(ref moves) => {
                if !moves.is_empty() {
                    return None;
                }
            }
            X64Inst::Lea { dst, mem } => {
                let d = r(dst)?;
                let (base, idx, disp) = Self::resolve_mem(mem, mf)?;
                let x = idx.map_or(0, |(xi, _)| xi);
                self.rex(true, d, x, base, false);
                self.b(0x8D);
                self.emit_modrm_mem(d, base, idx, disp);
            }
            X64Inst::GlobalAddr { dst, kind } => {
                let d = r(dst)?;
                match kind {
                    GlobalKind::Tls(tlv) => self.emit_tls_addr(d, tlv),
                    GlobalKind::ExtDataGot(import) => {
                        // `mov dst, qword ptr [rip + disp32]`
                        self.rex(true, d, 0, 0, false);
                        self.slice(&[0x8B, ((d & 7) << 3) | 5]);
                        let off = self.pc() as u32;
                        self.i32(0);
                        self.relocs.push(X64Reloc::GotRel32Ext { off, import, is_tail: false });
                    }
                    GlobalKind::Data(data_off) => {
                        self.rex(true, d, 0, 0, false);
                        self.slice(&[0x8D, ((d & 7) << 3) | 5]);
                        let off = self.pc() as u32;
                        self.i32(0);
                        self.relocs.push(X64Reloc::Rel32Data { off, data_off });
                    }
                    GlobalKind::Rodata(ro_off) => {
                        self.rex(true, d, 0, 0, false);
                        self.slice(&[0x8D, ((d & 7) << 3) | 5]);
                        let off = self.pc() as u32;
                        self.i32(0);
                        self.relocs.push(X64Reloc::Rel32Rodata { off, ro_off });
                    }
                    GlobalKind::Func(func) => {
                        self.rex(true, d, 0, 0, false);
                        self.slice(&[0x8D, ((d & 7) << 3) | 5]);
                        let off = self.pc() as u32;
                        self.i32(0);
                        self.relocs.push(X64Reloc::Rel32Func { off, func, is_tail: false });
                    }
                }
            }
            X64Inst::TlsAddr { dst, tlv } => {
                self.emit_tls_addr(r(dst)?, tlv);
            }

            // ---- Integer ALU ----
            X64Inst::Alu { dst, is64, op, lhs, rhs } => {
                let (d, l, rh) = (r(dst)?, r(lhs)?, r(rhs)?);
                let comm = !matches!(op, X64AluOp::Sub);
                let eff_rhs = self.prepare_2addr_gpr(is64, d, l, rh, comm);
                self.emit_alu_rr(is64, op, d, eff_rhs);
            }
            X64Inst::AluImm { dst, is64, op, lhs, imm } => {
                let (d, l) = (r(dst)?, r(lhs)?);
                if d != l {
                    self.emit_mov_rr(is64, d, l);
                }
                self.emit_alu_imm(is64, op, d, imm);
            }
            X64Inst::AluMem { dst, is64, op, lhs, mem } => {
                let (d, l) = (r(dst)?, r(lhs)?);
                let (base, idx, disp, tls_tlv) = Self::resolve_mem_or_tls(mem, mf)?;
                if d != l {
                    if tls_tlv.is_none() && (d == base || idx.is_some_and(|(x, _)| d == x)) {
                        return None;
                    }
                    self.emit_mov_rr(is64, d, l);
                }
                let opc = match op {
                    X64AluOp::Add => 0x03,
                    X64AluOp::Sub => 0x2B,
                    X64AluOp::And => 0x23,
                    X64AluOp::Or => 0x0B,
                    X64AluOp::Xor => 0x33,
                };
                self.emit_tls_prefix(tls_tlv);
                let x = idx.map_or(0, |(xi, _)| xi);
                self.rex(is64, d, x, base, false);
                self.b(opc);
                self.emit_modrm_mem_or_tls(d, base, idx, disp, tls_tlv);
            }
            X64Inst::AluToMem { size, op, mem, src } => {
                let (base, idx, disp, tls_tlv) = Self::resolve_mem_or_tls(mem, mf)?;
                let s = r(src)?;
                let x = idx.map_or(0, |(xi, _)| xi);
                let opc_w = match op {
                    X64AluOp::Add => 0x01,
                    X64AluOp::Sub => 0x29,
                    X64AluOp::And => 0x21,
                    X64AluOp::Or => 0x09,
                    X64AluOp::Xor => 0x31,
                };
                self.emit_tls_prefix(tls_tlv);
                if size.bytes() == 2 {
                    self.b(0x66);
                }
                self.rex(size.bytes() == 8, s, x, base, size.bytes() == 1 && (4..=7).contains(&s));
                self.b(if size.bytes() == 1 { opc_w - 1 } else { opc_w });
                self.emit_modrm_mem_or_tls(s, base, idx, disp, tls_tlv);
            }
            X64Inst::AluToMemImm { size, op, mem, imm } => {
                let (base, idx, disp, tls_tlv) = Self::resolve_mem_or_tls(mem, mf)?;
                let x = idx.map_or(0, |(xi, _)| xi);
                let ext = match op {
                    X64AluOp::Add => 0,
                    X64AluOp::Or => 1,
                    X64AluOp::And => 4,
                    X64AluOp::Sub => 5,
                    X64AluOp::Xor => 6,
                };
                let short = (-128..=127).contains(&imm);
                self.emit_tls_prefix(tls_tlv);
                if size.bytes() == 2 {
                    self.b(0x66);
                }
                self.rex(size.bytes() == 8, 0, x, base, false);
                self.b(if size.bytes() == 1 { 0x80 } else if short { 0x83 } else { 0x81 });
                self.emit_modrm_mem_or_tls(ext, base, idx, disp, tls_tlv);
                match size.bytes() {
                    n if n == 1 || short => self.b(imm as u8),
                    2 => self.slice(&(imm as i16).to_le_bytes()),
                    _ => self.i32(imm),
                }
            }
            X64Inst::Imul { dst, is64, lhs, rhs } => {
                let (d, l, rh) = (r(dst)?, r(lhs)?, r(rhs)?);
                let eff_rhs = self.prepare_2addr_gpr(is64, d, l, rh, true);
                self.rex(is64, d, 0, eff_rhs, false);
                self.slice(&[0x0F, 0xAF]);
                self.modrm_rr(d, eff_rhs);
            }
            X64Inst::ImulMem { dst, is64, lhs, mem } => {
                let (d, l) = (r(dst)?, r(lhs)?);
                let (base, idx, disp, tls_tlv) = Self::resolve_mem_or_tls(mem, mf)?;
                if d != l {
                    if tls_tlv.is_none() && (d == base || idx.is_some_and(|(x, _)| d == x)) {
                        return None;
                    }
                    self.emit_mov_rr(is64, d, l);
                }
                self.emit_tls_prefix(tls_tlv);
                let x = idx.map_or(0, |(xi, _)| xi);
                self.rex(is64, d, x, base, false);
                self.slice(&[0x0F, 0xAF]);
                self.emit_modrm_mem_or_tls(d, base, idx, disp, tls_tlv);
            }
            X64Inst::ImulImm { dst, is64, src, imm } => {
                let (d, s) = (r(dst)?, r(src)?);
                self.rex(is64, d, 0, s, false);
                if (-128..=127).contains(&imm) {
                    self.b(0x6B);
                    self.modrm_rr(d, s);
                    self.b(imm as i8 as u8);
                } else {
                    self.b(0x69);
                    self.modrm_rr(d, s);
                    self.i32(imm);
                }
            }
            X64Inst::ImulMemImm { dst, is64, mem, imm } => {
                let d = r(dst)?;
                let (base, idx, disp, tls_tlv) = Self::resolve_mem_or_tls(mem, mf)?;
                let x = idx.map_or(0, |(xi, _)| xi);
                self.emit_tls_prefix(tls_tlv);
                self.rex(is64, d, x, base, false);
                if (-128..=127).contains(&imm) {
                    self.b(0x6B);
                    self.emit_modrm_mem_or_tls(d, base, idx, disp, tls_tlv);
                    self.b(imm as i8 as u8);
                } else {
                    self.b(0x69);
                    self.emit_modrm_mem_or_tls(d, base, idx, disp, tls_tlv);
                    self.i32(imm);
                }
            }
            X64Inst::MulHi { is64, signed, rhs } => {
                let rh = r(rhs)?;
                self.rex(is64, 0, 0, rh, false);
                self.b(0xF7);
                self.modrm_rr(if signed { 5 } else { 4 }, rh);
            }
            X64Inst::Mulx { dst_hi, dst_lo, is64, rhs } => {
                if !mf.features.has(super::X64Features::BMI2) {
                    return None;
                }
                let (d_hi, rh) = (r(dst_hi)?, r(rhs)?);
                let d_lo = match dst_lo {
                    Some(lo) => {
                        let dl = r(lo)?;
                        if dl == d_hi {
                            return None;
                        }
                        dl
                    }
                    None => d_hi,
                };
                // BMI2 `mulx d_hi, d_lo, rh`: `VEX.LZ.F2.0F38.W{0,1} F6 /r` (reads implicit RDX, zero RFLAGS/RAX clobber!).
                self.emit_vex3(2, is64, d_lo, 0, 3, d_hi, rh);
                self.b(0xF6);
                self.modrm_rr(d_hi, rh);
            }
            X64Inst::Bzhi { dst, is64, src, idx } => {
                if !mf.features.has(super::X64Features::BMI2) {
                    return None;
                }
                let (d, s, ix) = (r(dst)?, r(src)?, r(idx)?);
                // BMI2 `bzhi d, s, ix`: `VEX.LZ.0F38.W{0,1} F5 /r` (zero RCX clobber!).
                self.emit_vex3(2, is64, ix, 0, 0, d, s);
                self.b(0xF5);
                self.modrm_rr(d, s);
            }
            X64Inst::DivMod { is64, signed, rhs } => {
                let mut rh = r(rhs)?;
                if rh == RDX {
                    // `cdq`/`cqo`/`xor edx, edx` clobbers `RDX` before `div`/`idiv`; move divisor to `SCRATCH_GPR`!
                    self.emit_mov_rr(is64, self.sg(), RDX);
                    rh = self.sg();
                }
                if signed {
                    if is64 {
                        self.b(0x48); // cqo
                    }
                    self.b(0x99); // cdq / cqo
                } else {
                    self.slice(&[0x31, 0xD2]); // xor edx, edx
                }
                self.rex(is64, 0, 0, rh, false);
                self.b(0xF7);
                self.modrm_rr(if signed { 7 } else { 6 }, rh);
            }
            X64Inst::ShiftImm { dst, is64, op, lhs, amt } => {
                let (d, l) = (r(dst)?, r(lhs)?);
                if d != l {
                    self.emit_mov_rr(is64, d, l);
                }
                self.emit_shift_imm(is64, op, d, amt);
            }
            X64Inst::ShiftCl { dst, is64, op, lhs } => {
                let (d, l) = (r(dst)?, r(lhs)?);
                if d != l {
                    self.emit_mov_rr(is64, d, l);
                }
                let ext = match op {
                    X64ShiftOp::Rol => 0,
                    X64ShiftOp::Ror => 1,
                    X64ShiftOp::Shl => 4,
                    X64ShiftOp::Shr => 5,
                    X64ShiftOp::Sar => 7,
                };
                self.rex(is64, 0, 0, d, false);
                self.b(0xD3);
                self.modrm_rr(ext, d);
            }
            X64Inst::Andn { dst, is64, not_lhs, rhs } => {
                // BMI1 `andn rd, rs1, rs2` (`!rs1 & rs2`): VEX.LZ.0F38.W{0,1} F2 /r
                let (d, n, rh) = (r(dst)?, r(not_lhs)?, r(rhs)?);
                self.emit_vex3(0x02, is64, n, 0, 0x00, d, rh);
                self.b(0xF2);
                self.modrm_rr(d, rh);
            }
            X64Inst::BmiShift { dst, is64, op, lhs, rhs } => {
                // BMI2 `shlx/sarx/shrx rd, rm, vvvv`: VEX.LZ.{66|F3|F2}.0F38.W{0,1} F7 /r
                let (d, l, rh) = (r(dst)?, r(lhs)?, r(rhs)?);
                let pp = match op {
                    X64ShiftOp::Shl => 0x01,
                    X64ShiftOp::Sar => 0x02,
                    X64ShiftOp::Shr => 0x03,
                    _ => return None,
                };
                self.emit_vex3(0x02, is64, rh, 0, pp, d, l);
                self.b(0xF7);
                self.modrm_rr(d, l);
            }
            X64Inst::Rorx { dst, is64, src, amt } => {
                // BMI2 `rorx rd, rm, imm8`: VEX.LZ.F2.0F3A.W{0,1} F0 /r ib
                let (d, s) = (r(dst)?, r(src)?);
                self.emit_vex3(0x03, is64, 0, 0, 0x03, d, s);
                self.b(0xF0);
                self.modrm_rr(d, s);
                self.b(amt & if is64 { 63 } else { 31 });
            }
            X64Inst::ShldShrdImm { dst, is64, is_right, lhs, src, amt } => {
                // Baseline x86_64 `shld`/`shrd r/m, r, imm8` (`[REX] 0F {A4|AC} /r ib`).
                let (d, l, s) = (r(dst)?, r(lhs)?, r(src)?);
                let eff_s = self.prepare_2addr_gpr(is64, d, l, s, false);
                self.rex(is64, eff_s, 0, d, false);
                self.slice(&[0x0F, if is_right { 0xAC } else { 0xA4 }]);
                self.modrm_rr(eff_s, d);
                self.b(amt & if is64 { 63 } else { 31 });
            }
            X64Inst::Unary { dst, is64, op, src } => {
                let (d, s) = (r(dst)?, r(src)?);
                match op {
                    X64UnaryOp::Neg => {
                        if d != s {
                            self.emit_mov_rr(is64, d, s);
                        }
                        self.rex(is64, 0, 0, d, false);
                        self.b(0xF7);
                        self.modrm_rr(3, d);
                    }
                    X64UnaryOp::Not => {
                        if d != s {
                            self.emit_mov_rr(is64, d, s);
                        }
                        self.rex(is64, 0, 0, d, false);
                        self.b(0xF7);
                        self.modrm_rr(2, d);
                    }
                    X64UnaryOp::Bswap => {
                        if d != s {
                            self.emit_mov_rr(is64, d, s);
                        }
                        self.rex(is64, 0, 0, d, false);
                        self.slice(&[0x0F, 0xC8 | (d & 7)]);
                    }
                    X64UnaryOp::Bswap16 => {
                        if d != s {
                            self.emit_mov_rr(false, d, s);
                        }
                        // `rol d16, 8; movzx d32, d16`
                        self.b(0x66);
                        self.rex(false, 0, 0, d, false);
                        self.b(0xC1);
                        self.modrm_rr(0, d);
                        self.b(8);
                        self.emit_movzx16(d, d);
                    }
                    X64UnaryOp::Lzcnt => {
                        if mf.features.has(super::X64Features::LZCNT) {
                            // Hardware `lzcnt d, s` (`F3 [REX] 0F BD /r`).
                            self.b(0xF3);
                            self.rex(is64, d, 0, s, false);
                            self.slice(&[0x0F, 0xBD]);
                            self.modrm_rr(d, s);
                        } else {
                            return self.emit_lzcnt_clean(is64, d, s);
                        }
                    }
                    X64UnaryOp::Tzcnt => {
                        if mf.features.has(super::X64Features::BMI1) {
                            // Hardware `tzcnt d, s` (`F3 [REX] 0F BC /r`).
                            self.b(0xF3);
                            self.rex(is64, d, 0, s, false);
                            self.slice(&[0x0F, 0xBC]);
                            self.modrm_rr(d, s);
                        } else {
                            // Branchless baseline x86_64 `bsf` (`bsf r11, s` sets ZF iff `s == 0`; `mov` preserves ZF!).
                            let bits = if is64 { 64u64 } else { 32u64 };
                            self.rex(is64, self.sg(), 0, s, false);
                            self.slice(&[0x0F, 0xBC]); // bsf r11, s (sets ZF iff s == 0)
                            self.modrm_rr(self.sg(), s);
                            self.emit_mov_imm(false, d, bits); // mov d32, bits (does NOT affect ZF!)
                            self.emit_cmov(false, X64Cc::Ne, d, self.sg());
                        }
                    }
                    X64UnaryOp::Popcnt => {
                        // Hardware `popcnt d, s` (`F3 [REX] 0F B8 /r`).
                        self.b(0xF3);
                        self.rex(is64, d, 0, s, false);
                        self.slice(&[0x0F, 0xB8]);
                        self.modrm_rr(d, s);
                    }
                    X64UnaryOp::Blsr | X64UnaryOp::Blsi | X64UnaryOp::Blsmsk => {
                        if !mf.features.has(super::X64Features::BMI1) {
                            return None;
                        }
                        // BMI1 `blsr/blsmsk/blsi d, s`: `VEX.LZ.0F38.W{0,1} F3 /{1,2,3}` (`vvvv = d`, `rm = s`).
                        let ext = match op {
                            X64UnaryOp::Blsr => 1,
                            X64UnaryOp::Blsmsk => 2,
                            X64UnaryOp::Blsi => 3,
                            _ => unreachable!(),
                        };
                        self.emit_vex3(2, is64, d, 0, 0, 0, s);
                        self.b(0xF3);
                        self.modrm_rr(ext, s);
                    }
                    X64UnaryOp::BitRev => {
                        self.emit_bitrev(is64, d, s);
                    }
                }
            }
            X64Inst::Extend { dst, dst_64, src_bits, signed, src } => {
                let (d, s) = (r(dst)?, r(src)?);
                match (src_bits, signed) {
                    (8, false) => self.emit_movzx8(d, s),
                    (8, true) => self.emit_movsx8(dst_64, d, s),
                    (16, false) => self.emit_movzx16(d, s),
                    (16, true) => self.emit_movsx16(dst_64, d, s),
                    (32, false) => {
                        // Always emit `mov d32, s32` (even when `d == s`) to clear upper 32 bits!
                        self.emit_mov_rr(false, d, s);
                    }
                    (32, true) => {
                        if dst_64 {
                            self.rex(true, d, 0, s, false);
                            self.b(0x63); // movsxd d64, s32
                            self.modrm_rr(d, s);
                        } else {
                            self.emit_mov_rr(false, d, s);
                        }
                    }
                    _ => return None,
                }
            }
            X64Inst::AdcSbb { dst, is64, is_sub, lhs, rhs } => {
                let (d, l, rh) = (r(dst)?, r(lhs)?, r(rhs)?);
                let eff_rhs = self.prepare_2addr_gpr(is64, d, l, rh, !is_sub);
                self.rex(is64, eff_rhs, 0, d, false);
                self.b(if is_sub { 0x19 } else { 0x11 });
                self.modrm_rr(eff_rhs, d);
            }
            X64Inst::AdcSbbImm { dst, is64, is_sub, lhs, imm } => {
                let (d, l) = (r(dst)?, r(lhs)?);
                if d != l {
                    self.emit_mov_rr(is64, d, l);
                }
                let ext = if is_sub { 3 } else { 2 };
                self.rex(is64, 0, 0, d, false);
                if (-128..=127).contains(&imm) {
                    self.b(0x83);
                    self.modrm_rr(ext, d);
                    self.b(imm as i8 as u8);
                } else {
                    self.b(0x81);
                    self.modrm_rr(ext, d);
                    self.i32(imm);
                }
            }
            X64Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
                let (dv, dovf, l, rh) = (r(dst_val)?, r(dst_ovf)?, r(lhs)?, r(rhs)?);
                self.emit_int_ovf(dv, dovf, ty, op, l, rh)?;
            }

            // ---- Compare & Conditional ----
            X64Inst::Cmp { is64, lhs, rhs } => {
                self.emit_cmp_rr(is64, r(lhs)?, r(rhs)?);
            }
            X64Inst::CmpImm { is64, lhs, imm } => {
                let l = r(lhs)?;
                self.rex(is64, 0, 0, l, false);
                if (-128..=127).contains(&imm) {
                    self.b(0x83);
                    self.modrm_rr(7, l);
                    self.b(imm as i8 as u8);
                } else if l == RAX {
                    self.b(0x3D);
                    self.i32(imm);
                } else {
                    self.b(0x81);
                    self.modrm_rr(7, l);
                    self.i32(imm);
                }
            }
            X64Inst::CmpImm8 { lhs, imm } => {
                let l = r(lhs)?;
                if l == RAX {
                    self.b(0x3C);
                    self.b(imm);
                } else {
                    self.rex(false, 0, 0, l, (4..=7).contains(&l));
                    self.b(0x80);
                    self.modrm_rr(7, l);
                    self.b(imm);
                }
            }
            X64Inst::CmpMem { is64, lhs, mem } => {
                let l = r(lhs)?;
                let (base, idx, disp, tls_tlv) = Self::resolve_mem_or_tls(mem, mf)?;
                let x = idx.map_or(0, |(xi, _)| xi);
                self.emit_tls_prefix(tls_tlv);
                self.rex(is64, l, x, base, false);
                self.b(0x3B);
                self.emit_modrm_mem_or_tls(l, base, idx, disp, tls_tlv);
            }
            X64Inst::CmpMemImm { size, mem, imm } => {
                let (base, idx, disp, tls_tlv) = Self::resolve_mem_or_tls(mem, mf)?;
                let short = (-128..=127).contains(&imm);
                self.emit_tls_prefix(tls_tlv);
                if size.bytes() == 2 {
                    self.b(0x66);
                }
                self.rex(size.bytes() == 8, 0, idx.map_or(0, |(xi, _)| xi), base, false);
                self.b(if size.bytes() == 1 { 0x80 } else if short { 0x83 } else { 0x81 });
                self.emit_modrm_mem_or_tls(7, base, idx, disp, tls_tlv);
                match size.bytes() {
                    n if n == 1 || short => self.b(imm as u8),
                    2 => self.slice(&(imm as i16).to_le_bytes()),
                    _ => self.i32(imm),
                }
            }
            X64Inst::Test { is64, lhs, rhs } => {
                self.emit_test_rr(is64, r(lhs)?, r(rhs)?);
            }
            X64Inst::TestImm { is64, lhs, imm } => {
                let l = r(lhs)?;
                if (0..=255).contains(&imm) {
                    // Compact `test r8, imm8` (2B `A8 ib` for AL, 3–4B `F6 /0 ib` vs 6–7B `F7 /0 id`!):
                    // sets identical ZF (and SF=0 for `0..=127`; `128..=255` is verified `E|Ne`-only in `check.rs`)!
                    if l == RAX {
                        self.slice(&[0xA8, imm as u8]);
                    } else {
                        self.rex(false, 0, 0, l, (4..=7).contains(&l));
                        self.b(0xF6);
                        self.modrm_rr(0, l);
                        self.b(imm as u8);
                    }
                } else {
                    // Non-negative `imm32` can drop REX.W (`test r32, imm32`) with identical ZF/SF=0/PF/CF=0/OF=0!
                    let eff_64 = if imm >= 0 { false } else { is64 };
                    self.rex(eff_64, 0, 0, l, false);
                    self.b(0xF7);
                    self.modrm_rr(0, l);
                    self.i32(imm);
                }
            }
            X64Inst::TestMemImm { size, mem, imm } => {
                let (base, idx, disp, tls_tlv) = Self::resolve_mem_or_tls(mem, mf)?;
                let x = idx.map_or(0, |(xi, _)| xi);
                self.emit_tls_prefix(tls_tlv);
                if size.bytes() == 1 || (0..=255).contains(&imm) {
                    // Little-endian x86_64: `test byte ptr [mem], imm8` (`F6 /0 ib`) is 3B shorter and sets
                    // identical ZF for any `0..=255` mask (`128..=255` verified `E|Ne`-only in `check.rs`)!
                    self.rex(false, 0, x, base, false);
                    self.b(0xF6);
                    self.emit_modrm_mem_or_tls(0, base, idx, disp, tls_tlv);
                    self.b(imm as u8);
                } else if size.bytes() == 2 {
                    self.b(0x66);
                    self.rex(false, 0, x, base, false);
                    self.b(0xF7);
                    self.emit_modrm_mem_or_tls(0, base, idx, disp, tls_tlv);
                    self.slice(&(imm as u16).to_le_bytes());
                } else {
                    let eff_64 = size.bytes() == 8 && imm < 0;
                    self.rex(eff_64, 0, x, base, false);
                    self.b(0xF7);
                    self.emit_modrm_mem_or_tls(0, base, idx, disp, tls_tlv);
                    self.i32(imm);
                }
            }
            X64Inst::Bt { is64, lhs, bit } => {
                let (l, b) = (r(lhs)?, r(bit)?);
                self.rex(is64, b, 0, l, false);
                self.slice(&[0x0F, 0xA3]);
                self.modrm_rr(b, l);
            }
            X64Inst::BtImm { is64, lhs, bit } => {
                let l = r(lhs)?;
                self.rex(is64, 0, 0, l, false);
                self.slice(&[0x0F, 0xBA]);
                self.modrm_rr(4, l);
                self.b(bit & if is64 { 63 } else { 31 });
            }
            X64Inst::PTest { vec } => {
                let v = r(vec)?;
                self.emit_sse_rr(Some(0x66), Some(0x38), 0x17, v, v); // ptest v, v (SSE4.1)
            }
            X64Inst::SetCc { dst, cc } => {
                self.emit_setcc_zext(r(dst)?, cc);
            }
            X64Inst::CMov { dst, is64, cc, fval, tval } => {
                let (d, fv, tv) = (r(dst)?, r(fval)?, r(tval)?);
                if d == fv {
                    self.emit_cmov(is64, cc, d, tv);
                } else if d == tv {
                    self.emit_cmov(is64, cc.invert(), d, fv);
                } else {
                    self.emit_mov_rr(is64, d, fv);
                    self.emit_cmov(is64, cc, d, tv);
                }
            }
            X64Inst::CMovMem { dst, is64, cc, fval, mem } => {
                let (d, fv) = (r(dst)?, r(fval)?);
                let (base, idx, disp, tls_tlv) = Self::resolve_mem_or_tls(mem, mf)?;
                if d != fv {
                    if tls_tlv.is_none() && (d == base || idx.is_some_and(|(x, _)| d == x)) {
                        return None;
                    }
                    self.emit_mov_rr(is64, d, fv);
                }
                self.emit_tls_prefix(tls_tlv);
                let x = idx.map_or(0, |(xi, _)| xi);
                self.rex(is64, d, x, base, false);
                self.slice(&[0x0F, 0x40 | (cc as u8)]);
                self.emit_modrm_mem_or_tls(d, base, idx, disp, tls_tlv);
            }

            // ---- Floating-Point (SSE2 / AVX / FMA) ----
            X64Inst::FltBin { dst, is64, op, lhs, rhs } => {
                let (d, l, rh) = (r(dst)?, r(lhs)?, r(rhs)?);
                let pfx = if is64 { 0xF2 } else { 0xF3 };
                let opc = match op {
                    FltBinOp::FAdd => 0x58,
                    FltBinOp::FSub => 0x5C,
                    FltBinOp::FMul => 0x59,
                    FltBinOp::FDiv => 0x5E,
                };
                if mf.features.has(super::X64Features::AVX) {
                    self.emit_vex_rr(Some(pfx), None, opc, d, l, rh);
                } else {
                    let comm = matches!(op, FltBinOp::FAdd | FltBinOp::FMul);
                    let eff_rhs = self.prepare_2addr_xmm(d, l, rh, comm);
                    self.emit_sse_rr(Some(pfx), None, opc, d, eff_rhs);
                }
            }
            X64Inst::FltBinMem { dst, is64, op, lhs, mem } => {
                let (d, l) = (r(dst)?, r(lhs)?);
                let (base, idx, disp, tls_tlv) = Self::resolve_mem_or_tls(mem, mf)?;
                let pfx = if is64 { 0xF2 } else { 0xF3 };
                let opc = match op {
                    FltBinOp::FAdd => 0x58,
                    FltBinOp::FSub => 0x5C,
                    FltBinOp::FMul => 0x59,
                    FltBinOp::FDiv => 0x5E,
                };
                if mf.features.has(super::X64Features::AVX) {
                    self.emit_vex_mem(Some(pfx), None, opc, d, l, base, idx, disp, tls_tlv);
                } else {
                    if d != l {
                        self.emit_movaps_rr(d, l);
                    }
                    self.emit_tls_prefix(tls_tlv);
                    let x = idx.map_or(0, |(xi, _)| xi);
                    self.b(pfx);
                    self.rex(false, d, x, base, false);
                    self.slice(&[0x0F, opc]);
                    self.emit_modrm_mem_or_tls(d, base, idx, disp, tls_tlv);
                }
            }
            X64Inst::Fma { dst, is64, packed, acc, a, b } => {
                if !mf.features.has(super::X64Features::FMA) {
                    return None;
                }
                let (d, ac, mut av, mut bv) = (r(dst)?, r(acc)?, r(a)?, r(b)?);
                if d != ac {
                    if d == av && d == bv {
                        self.emit_movaps_rr(self.sx(), av);
                        av = self.sx();
                        bv = self.sx();
                    } else if d == av {
                        self.emit_movaps_rr(self.sx(), av);
                        av = self.sx();
                    } else if d == bv {
                        self.emit_movaps_rr(self.sx(), bv);
                        bv = self.sx();
                    }
                    self.emit_movaps_rr(d, ac);
                }
                // FMA3 `vfmadd231{ss/sd/ps/pd} d, av, bv` (`d = av * bv + d`): `VEX.{LIG|128}.66.0F38.W{0,1} {B9|B8} /r`.
                self.emit_vex3(2, is64, av, 0, 1, d, bv);
                self.b(if packed { 0xB8 } else { 0xB9 });
                self.modrm_rr(d, bv);
            }
            X64Inst::FltMinMax { dst, is64, is_max, lhs, rhs } => {
                let (d, l, rh) = (r(dst)?, r(lhs)?, r(rhs)?);
                let pfx = if is64 { 0xF2 } else { 0xF3 };
                let opc = if is_max { 0x5F } else { 0x5D };
                if mf.features.has(super::X64Features::AVX) {
                    self.emit_vex_rr(Some(pfx), None, opc, d, l, rh);
                } else {
                    let eff_rhs = self.prepare_2addr_xmm(d, l, rh, false);
                    self.emit_sse_rr(Some(pfx), None, opc, d, eff_rhs);
                }
            }
            X64Inst::FltMinMaxMem { dst, is64, is_max, lhs, mem } => {
                let (d, l) = (r(dst)?, r(lhs)?);
                let (base, idx, disp, tls_tlv) = Self::resolve_mem_or_tls(mem, mf)?;
                let pfx = if is64 { 0xF2 } else { 0xF3 };
                let opc = if is_max { 0x5F } else { 0x5D };
                if mf.features.has(super::X64Features::AVX) {
                    self.emit_vex_mem(Some(pfx), None, opc, d, l, base, idx, disp, tls_tlv);
                } else {
                    if d != l {
                        self.emit_movaps_rr(d, l);
                    }
                    self.emit_tls_prefix(tls_tlv);
                    let x = idx.map_or(0, |(xi, _)| xi);
                    self.b(pfx);
                    self.rex(false, d, x, base, false);
                    self.slice(&[0x0F, opc]);
                    self.emit_modrm_mem_or_tls(d, base, idx, disp, tls_tlv);
                }
            }
            X64Inst::FltUn { dst, is64, op, src } => {
                let (d, s) = (r(dst)?, r(src)?);
                match op {
                    FltUnOp::FSqrt => {
                        let pfx = if is64 { 0xF2 } else { 0xF3 };
                        if mf.features.has(super::X64Features::AVX) {
                            // 3-op AVX `vsqrtss/sd d, s, s` (zero dep-breaker needed!).
                            self.emit_vex_rr(Some(pfx), None, 0x51, d, s, s);
                        } else {
                            if d != s {
                                self.emit_break_dep(d);
                            }
                            self.emit_sse_rr(Some(pfx), None, 0x51, d, s);
                        }
                    }
                    FltUnOp::FNeg => {
                        if is64 {
                            self.emit_mov_imm(true, self.sg(), 0x8000_0000_0000_0000);
                            self.emit_mov_gpr_xmm(true, self.sx(), self.sg(), true);
                            if d != s {
                                self.emit_movaps_rr(d, s);
                            }
                            self.emit_sse_rr(Some(0x66), None, 0x57, d, self.sx()); // xorpd
                        } else {
                            self.emit_mov_imm(false, self.sg(), 0x8000_0000);
                            self.emit_mov_gpr_xmm(false, self.sx(), self.sg(), true);
                            if d != s {
                                self.emit_movaps_rr(d, s);
                            }
                            self.emit_sse_rr(None, None, 0x57, d, self.sx()); // xorps
                        }
                    }
                }
            }
            X64Inst::UComi { is64, lhs, rhs } => {
                self.emit_sse_rr(if is64 { Some(0x66) } else { None }, None, 0x2E, r(lhs)?, r(rhs)?);
            }
            X64Inst::UComiMem { is64, lhs, mem } => {
                let l = r(lhs)?;
                let (base, idx, disp, tls_tlv) = Self::resolve_mem_or_tls(mem, mf)?;
                let x = idx.map_or(0, |(xi, _)| xi);
                self.emit_tls_prefix(tls_tlv);
                if is64 {
                    self.b(0x66);
                }
                self.rex(false, l, x, base, false);
                self.slice(&[0x0F, 0x2E]);
                self.emit_modrm_mem_or_tls(l, base, idx, disp, tls_tlv);
            }
            X64Inst::SetFcc { dst, op } => {
                let d = r(dst)?;
                match op {
                    FCmpOp::Gt => self.emit_setcc_zext(d, X64Cc::A),
                    FCmpOp::Ge => self.emit_setcc_zext(d, X64Cc::Ae),
                    FCmpOp::Eq => {
                        self.emit_setcc_raw(d, X64Cc::E);
                        self.emit_setcc_raw(self.sg(), X64Cc::Np);
                        self.rex(false, self.sg(), 0, d, (4..=7).contains(&d));
                        self.b(0x20); // and d8, r11b
                        self.modrm_rr(self.sg(), d);
                        self.emit_movzx8(d, d);
                    }
                    FCmpOp::Ne => {
                        self.emit_setcc_raw(d, X64Cc::Ne);
                        self.emit_setcc_raw(self.sg(), X64Cc::P);
                        self.rex(false, self.sg(), 0, d, (4..=7).contains(&d));
                        self.b(0x08); // or d8, r11b
                        self.modrm_rr(self.sg(), d);
                        self.emit_movzx8(d, d);
                    }
                    FCmpOp::Lt => {
                        self.emit_setcc_raw(d, X64Cc::B);
                        self.emit_setcc_raw(self.sg(), X64Cc::Np);
                        self.rex(false, self.sg(), 0, d, (4..=7).contains(&d));
                        self.b(0x20); // and d8, r11b
                        self.modrm_rr(self.sg(), d);
                        self.emit_movzx8(d, d);
                    }
                    FCmpOp::Le => {
                        self.emit_setcc_raw(d, X64Cc::Be);
                        self.emit_setcc_raw(self.sg(), X64Cc::Np);
                        self.rex(false, self.sg(), 0, d, (4..=7).contains(&d));
                        self.b(0x20); // and d8, r11b
                        self.modrm_rr(self.sg(), d);
                        self.emit_movzx8(d, d);
                    }
                }
            }
            X64Inst::IntToFlt { dst, dst_64, src_64, signed, src } => {
                let (d, s) = (r(dst)?, r(src)?);
                let pfx = if dst_64 { 0xF2 } else { 0xF3 };
                self.emit_break_dep(d);
                if signed {
                    self.b(pfx);
                    self.rex(src_64, d, 0, s, false);
                    self.slice(&[0x0F, 0x2A]); // cvtsi2sd/ss
                    self.modrm_rr(d, s);
                } else if !src_64 {
                    self.emit_mov_rr(false, self.sg(), s); // zero-extend u32 -> u64
                    self.b(pfx);
                    self.rex(true, d, 0, self.sg(), false);
                    self.slice(&[0x0F, 0x2A]);
                    self.modrm_rr(d, self.sg());
                } else {
                    // Exact IEEE-754 u64 -> f64/f32 using only `SCRATCH_GPR`:
                    // if s >= 0: cvtsi2s{d/s} d, s
                    // else: r11 = (s >> 1) | (s & 1); cvtsi2s{d/s} d, r11; adds{d/s} d, d
                    self.emit_test_rr(true, s, s);
                    let j_neg = self.emit_jcc_short_placeholder(X64Cc::S);
                    self.b(pfx);
                    self.rex(true, d, 0, s, false);
                    self.slice(&[0x0F, 0x2A]);
                    self.modrm_rr(d, s);
                    let j_done = self.emit_jmp_short_placeholder();
                    self.patch_short(j_neg)?;
                    self.emit_mov_rr(true, self.sg(), s);
                    self.emit_shift_imm(true, X64ShiftOp::Shr, self.sg(), 1);
                    // test s, 1; jz +skip; or r11, 1
                    self.rex(false, 0, 0, s, (4..=7).contains(&s));
                    self.b(0xF6); // test s8, 1
                    self.modrm_rr(0, s);
                    self.b(1);
                    let j_even = self.emit_jcc_short_placeholder(X64Cc::E);
                    self.emit_alu_imm(true, X64AluOp::Or, self.sg(), 1);
                    self.patch_short(j_even)?;
                    self.b(pfx);
                    self.rex(true, d, 0, self.sg(), false);
                    self.slice(&[0x0F, 0x2A]);
                    self.modrm_rr(d, self.sg());
                    self.emit_sse_rr(Some(pfx), None, 0x58, d, d); // addsd/ss d, d
                    self.patch_short(j_done)?;
                }
            }
            X64Inst::FltToInt { dst, dst_64, src_64, signed, src } => {
                let (d, s) = (r(dst)?, r(src)?);
                // `cvtt` gives the smallest integer for NaN and for what does not fit. One compare finds those; Rust's
                // values for them (0, or the nearest integer) come from a path after the function's last block.
                self.b(if src_64 { 0xF2 } else { 0xF3 });
                self.rex(dst_64 || !signed, d, 0, s, false);
                self.slice(&[0x0F, 0x2C]); // cvttsd2si / cvttss2si
                self.modrm_rr(d, s);
                let rare = if signed {
                    self.rex(dst_64, 0, 0, d, false);
                    self.b(0x83);
                    self.modrm_rr(7, d);
                    self.b(1); // cmp d, 1 overflows for the smallest integer only
                    X64Cc::O
                } else if dst_64 {
                    self.emit_test_rr(true, d, d);
                    X64Cc::S
                } else {
                    self.emit_mov_rr(false, self.sg(), d);
                    self.emit_cmp_rr(true, self.sg(), d);
                    X64Cc::Ne
                };
                self.slice(&[0x0F, 0x80 | (rare as u8)]);
                let jump = self.pc();
                self.i32(0);
                self.saturate.push(Saturate { jump, dst: d, src: s, dst_64, src_64, signed });
            }
            X64Inst::FpCvt { dst, to_64, src } => {
                let (d, s) = (r(dst)?, r(src)?);
                if d != s {
                    self.emit_break_dep(d);
                }
                self.emit_sse_rr(Some(if to_64 { 0xF3 } else { 0xF2 }), None, 0x5A, d, s);
            }
            X64Inst::MovGprXmm { dst, src, is64, to_xmm } => {
                let (d, s) = (r(dst)?, r(src)?);
                if to_xmm {
                    self.emit_mov_gpr_xmm(is64, d, s, true);
                } else {
                    self.emit_mov_gpr_xmm(is64, s, d, false);
                }
            }

            // ---- Memory ----
            X64Inst::Load { dst, size, mem } => {
                let d = r(dst)?;
                let (base, idx, disp, tls_tlv) = Self::resolve_mem_or_tls(mem, mf)?;
                self.emit_load_mem(d, size, base, idx, disp, tls_tlv);
            }
            X64Inst::Store { src, size, mem } => {
                let s = r(src)?;
                let (base, idx, disp, tls_tlv) = Self::resolve_mem_or_tls(mem, mf)?;
                self.emit_store_mem(s, size, base, idx, disp, tls_tlv);
            }
            X64Inst::StoreImm { size, mem, imm } => {
                let (base, idx, disp, tls_tlv) = Self::resolve_mem_or_tls(mem, mf)?;
                let x = idx.map_or(0, |(xi, _)| xi);
                self.emit_tls_prefix(tls_tlv);
                match size.bytes() {
                    1 => {
                        self.rex(false, 0, x, base, false);
                        self.b(0xC6);
                        self.emit_modrm_mem_or_tls(0, base, idx, disp, tls_tlv);
                        self.b(imm as u8);
                    }
                    2 => {
                        self.b(0x66);
                        self.rex(false, 0, x, base, false);
                        self.b(0xC7);
                        self.emit_modrm_mem_or_tls(0, base, idx, disp, tls_tlv);
                        self.slice(&(imm as i16).to_le_bytes());
                    }
                    4 => {
                        self.rex(false, 0, x, base, false);
                        self.b(0xC7);
                        self.emit_modrm_mem_or_tls(0, base, idx, disp, tls_tlv);
                        self.i32(imm);
                    }
                    8 => {
                        self.rex(true, 0, x, base, false);
                        self.b(0xC7);
                        self.emit_modrm_mem_or_tls(0, base, idx, disp, tls_tlv);
                        self.i32(imm);
                    }
                    _ => return None,
                }
            }
            X64Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                let d_base = i32::try_from(*mf.slot_offs.get(dst_slot.index())?).ok()?.checked_add(dst_off as i32)?;
                let s_base = i32::try_from(*mf.slot_offs.get(src_slot.index())?).ok()?.checked_add(src_off as i32)?;
                self.emit_bulk_copy(RSP, d_base, RSP, s_base, len)?;
            }
            X64Inst::MemCpy { dst, src, len } => {
                let (d, s) = (r(dst)?, r(src)?);
                self.emit_bulk_copy(d, 0, s, 0, len)?;
            }
            X64Inst::Prefetch { mem, access, locality } => {
                let (base, idx, disp, tls_tlv) = Self::resolve_mem_or_tls(mem, mf)?;
                let x = idx.map_or(0, |(xi, _)| xi);
                self.emit_tls_prefix(tls_tlv);
                self.rex(false, 0, x, base, false);
                let (opc2, reg_ext) = match access {
                    crate::prefetch::PrefetchAccess::Read => (0x18u8, locality.x64_modrm_reg()),
                    crate::prefetch::PrefetchAccess::Write => (0x0Du8, 1u8),
                };
                self.slice(&[0x0F, opc2]);
                self.emit_modrm_mem_or_tls(reg_ext, base, idx, disp, tls_tlv);
            }

            // ---- Atomics (x86_64 TSO) ----
            X64Inst::AtomicLoad { dst, ty, ptr, .. } => {
                let size = X64MemSize::from_ty(ty);
                self.emit_load_raw(r(dst)?, size, r(ptr)?, None, 0);
            }
            X64Inst::AtomicStore { ty, ord, ptr, val } => {
                let (p, v) = (r(ptr)?, r(val)?);
                let size = X64MemSize::from_ty(ty);
                if ord == AtomicOrd::AcqRel {
                    // Full SeqCst/AcqRel barrier store via `mov r11, val; xchg [ptr], r11` (implicit lock!).
                    self.emit_mov_rr(true, self.sg(), v);
                    self.emit_xchg_mem(ty, p, self.sg())?;
                } else {
                    self.emit_store_raw(v, size, p, None, 0);
                }
            }
            X64Inst::AtomicRmw { dst, ty, op, ptr, val, .. } => {
                self.emit_atomic_rmw(r(dst)?, ty, op, r(ptr)?, r(val)?)?;
            }
            X64Inst::AtomicCas { dst_ok, ty, ptr, desired, .. } => {
                let (dok, p, des) = (r(dst_ok)?, r(ptr)?, r(desired)?);
                self.b(0xF0); // lock
                match ty {
                    Ty::I8 => {
                        self.rex(false, des, 0, p, (4..=7).contains(&des));
                        self.slice(&[0x0F, 0xB0]);
                    }
                    Ty::I16 => {
                        self.b(0x66);
                        self.rex(false, des, 0, p, false);
                        self.slice(&[0x0F, 0xB1]);
                    }
                    Ty::I32 => {
                        self.rex(false, des, 0, p, false);
                        self.slice(&[0x0F, 0xB1]);
                    }
                    Ty::I64 | Ty::Ptr => {
                        self.rex(true, des, 0, p, false);
                        self.slice(&[0x0F, 0xB1]);
                    }
                    _ => return None,
                }
                self.emit_modrm_mem(des, p, None, 0);
                self.emit_setcc_zext(dok, X64Cc::E);
            }
            X64Inst::Fence { ord } => {
                if ord == AtomicOrd::AcqRel {
                    self.slice(&[0x0F, 0xAE, 0xF0]); // mfence
                }
            }

            // ---- 128-bit SSE2 / SSE4.1 SIMD (`V128`) ----
            X64Inst::VecConst { dst, all_ones } => {
                let d = r(dst)?;
                let opc = if all_ones { 0x76 } else { 0xEF }; // pcmpeqd (all-1s) / pxor (zero)
                self.emit_sse_rr(Some(0x66), None, opc, d, d);
            }
            X64Inst::VecSplat { dst, elem, src } => {
                let (d, s) = (r(dst)?, r(src)?);
                let has_avx2 = mf.features.has(super::X64Features::AVX2);
                match elem {
                    VecElem::I8 if has_avx2 => {
                        self.emit_vex_rr(Some(0x66), None, 0x6E, d, 0, s); // vmovd d, s
                        self.emit_vex_rr(Some(0x66), Some(0x38), 0x78, d, 0, d); // vpbroadcastb d, d
                    }
                    VecElem::I16 if has_avx2 => {
                        self.emit_vex_rr(Some(0x66), None, 0x6E, d, 0, s); // vmovd d, s
                        self.emit_vex_rr(Some(0x66), Some(0x38), 0x79, d, 0, d); // vpbroadcastw d, d
                    }
                    VecElem::I32 if has_avx2 => {
                        self.emit_vex_rr(Some(0x66), None, 0x6E, d, 0, s); // vmovd d, s
                        self.emit_vex_rr(Some(0x66), Some(0x38), 0x58, d, 0, d); // vpbroadcastd d, d
                    }
                    VecElem::I64 if has_avx2 => {
                        self.emit_vex3(1, true, 0, 0, 1, d, s); // vmovq d, s
                        self.b(0x6E);
                        self.modrm_rr(d, s);
                        self.emit_vex_rr(Some(0x66), Some(0x38), 0x59, d, 0, d); // vpbroadcastq d, d
                    }
                    VecElem::F32 if has_avx2 => {
                        self.emit_vex_rr(Some(0x66), Some(0x38), 0x18, d, 0, s); // vbroadcastss d, s
                    }
                    VecElem::F64 if has_avx2 => {
                        self.emit_vex_rr(Some(0xF2), None, 0x12, d, 0, s); // vmovddup d, s
                    }
                    VecElem::I8 => {
                        self.emit_mov_gpr_xmm(false, d, s, true);
                        self.emit_sse_rr(Some(0x66), None, 0x60, d, d); // punpcklbw d, d
                        self.emit_sse_rr(Some(0x66), None, 0x61, d, d); // punpcklwd d, d
                        self.emit_sse_rr(Some(0x66), None, 0x70, d, d); // pshufd d, d, 0
                        self.b(0);
                    }
                    VecElem::I16 => {
                        self.emit_mov_gpr_xmm(false, d, s, true);
                        self.emit_sse_rr(Some(0x66), None, 0x61, d, d); // punpcklwd d, d
                        self.emit_sse_rr(Some(0x66), None, 0x70, d, d); // pshufd d, d, 0
                        self.b(0);
                    }
                    VecElem::I32 => {
                        self.emit_mov_gpr_xmm(false, d, s, true);
                        self.emit_sse_rr(Some(0x66), None, 0x70, d, d); // pshufd d, d, 0
                        self.b(0);
                    }
                    VecElem::I64 => {
                        self.emit_mov_gpr_xmm(true, d, s, true);
                        self.emit_sse_rr(Some(0x66), None, 0x6C, d, d); // punpcklqdq d, d
                    }
                    VecElem::F32 => {
                        self.emit_sse_rr(Some(0x66), None, 0x70, d, s); // pshufd d, s, 0
                        self.b(0);
                    }
                    VecElem::F64 => {
                        if mf.features.has(super::X64Features::SSE3) {
                            // 1-insn non-destructive SSE3 `movddup d, s` (`F2 0F 12 /r`; zero `movaps`!).
                            self.emit_sse_rr(Some(0xF2), None, 0x12, d, s);
                        } else {
                            if d != s {
                                self.emit_movaps_rr(d, s);
                            }
                            self.emit_sse_rr(Some(0x66), None, 0x6C, d, d); // punpcklqdq d, d
                        }
                    }
                }
            }
            X64Inst::VecBin { dst, elem, op, lhs, rhs } => {
                self.emit_vec_bin(mf.features, r(dst)?, elem, op, r(lhs)?, r(rhs)?)?;
            }
            X64Inst::VecBinMem { dst, elem, op, lhs, mem } => {
                if !super::regalloc::can_fold_vec_bin_mem(mf.features, elem, op) {
                    return None;
                }
                let (d, l) = (r(dst)?, r(lhs)?);
                let (base, idx, disp) = Self::resolve_mem(mem, mf)?;
                let (pfx, opc2, opc): (Option<u8>, Option<u8>, u8) = match (op, elem) {
                    (VecBinOp::Add, VecElem::I8) => (Some(0x66), None, 0xFC),
                    (VecBinOp::Add, VecElem::I16) => (Some(0x66), None, 0xFD),
                    (VecBinOp::Add, VecElem::I32) => (Some(0x66), None, 0xFE),
                    (VecBinOp::Add, VecElem::I64) => (Some(0x66), None, 0xD4),
                    (VecBinOp::Sub, VecElem::I8) => (Some(0x66), None, 0xF8),
                    (VecBinOp::Sub, VecElem::I16) => (Some(0x66), None, 0xF9),
                    (VecBinOp::Sub, VecElem::I32) => (Some(0x66), None, 0xFA),
                    (VecBinOp::Sub, VecElem::I64) => (Some(0x66), None, 0xFB),
                    (VecBinOp::And, _) => (Some(0x66), None, 0xDB),
                    (VecBinOp::Or, _) => (Some(0x66), None, 0xEB),
                    (VecBinOp::Xor, _) => (Some(0x66), None, 0xEF),
                    (VecBinOp::Mul, VecElem::I16) => (Some(0x66), None, 0xD5),
                    (VecBinOp::Mul, VecElem::I32) => (Some(0x66), Some(0x38), 0x40),
                    (VecBinOp::CmEq, VecElem::I8) => (Some(0x66), None, 0x74),
                    (VecBinOp::CmEq, VecElem::I16) => (Some(0x66), None, 0x75),
                    (VecBinOp::CmEq, VecElem::I32) => (Some(0x66), None, 0x76),
                    (VecBinOp::CmEq, VecElem::I64) => (Some(0x66), Some(0x38), 0x29),
                    (VecBinOp::CmGtS, VecElem::I8) => (Some(0x66), None, 0x64),
                    (VecBinOp::CmGtS, VecElem::I16) => (Some(0x66), None, 0x65),
                    (VecBinOp::CmGtS, VecElem::I32) => (Some(0x66), None, 0x66),
                    (VecBinOp::CmGtS, VecElem::I64) => (Some(0x66), Some(0x38), 0x37),
                    (VecBinOp::MinS, VecElem::I8) => (Some(0x66), Some(0x38), 0x38),
                    (VecBinOp::MinS, VecElem::I16) => (Some(0x66), None, 0xEA),
                    (VecBinOp::MinS, VecElem::I32) => (Some(0x66), Some(0x38), 0x39),
                    (VecBinOp::MaxS, VecElem::I8) => (Some(0x66), Some(0x38), 0x3C),
                    (VecBinOp::MaxS, VecElem::I16) => (Some(0x66), None, 0xEE),
                    (VecBinOp::MaxS, VecElem::I32) => (Some(0x66), Some(0x38), 0x3D),
                    (VecBinOp::MinU, VecElem::I8) => (Some(0x66), None, 0xDA),
                    (VecBinOp::MinU, VecElem::I16) => (Some(0x66), Some(0x38), 0x3A),
                    (VecBinOp::MinU, VecElem::I32) => (Some(0x66), Some(0x38), 0x3B),
                    (VecBinOp::MaxU, VecElem::I8) => (Some(0x66), None, 0xDE),
                    (VecBinOp::MaxU, VecElem::I16) => (Some(0x66), Some(0x38), 0x3E),
                    (VecBinOp::MaxU, VecElem::I32) => (Some(0x66), Some(0x38), 0x3F),
                    (VecBinOp::FAdd, VecElem::F32) => (None, None, 0x58),
                    (VecBinOp::FAdd, VecElem::F64) => (Some(0x66), None, 0x58),
                    (VecBinOp::FSub, VecElem::F32) => (None, None, 0x5C),
                    (VecBinOp::FSub, VecElem::F64) => (Some(0x66), None, 0x5C),
                    (VecBinOp::FMul, VecElem::F32) => (None, None, 0x59),
                    (VecBinOp::FMul, VecElem::F64) => (Some(0x66), None, 0x59),
                    (VecBinOp::FDiv, VecElem::F32) => (None, None, 0x5E),
                    (VecBinOp::FDiv, VecElem::F64) => (Some(0x66), None, 0x5E),
                    (VecBinOp::MinS | VecBinOp::FMin, VecElem::F32) => (None, None, 0x5D),
                    (VecBinOp::MinS | VecBinOp::FMin, VecElem::F64) => (Some(0x66), None, 0x5D),
                    (VecBinOp::MaxS | VecBinOp::FMax, VecElem::F32) => (None, None, 0x5F),
                    (VecBinOp::MaxS | VecBinOp::FMax, VecElem::F64) => (Some(0x66), None, 0x5F),
                    _ => return None,
                };
                if mf.features.has(super::X64Features::AVX) {
                    self.emit_vex_mem(pfx, opc2, opc, d, l, base, idx, disp, None);
                } else {
                    if d != l {
                        self.emit_movaps_rr(d, l);
                    }
                    let x = idx.map_or(0, |(xi, _)| xi);
                    if let Some(p) = pfx {
                        self.b(p);
                    }
                    self.rex(false, d, x, base, false);
                    self.b(0x0F);
                    if let Some(o2) = opc2 {
                        self.b(o2);
                    }
                    self.b(opc);
                    self.emit_modrm_mem(d, base, idx, disp);
                }
            }
            X64Inst::VecUn { dst, elem, op, src } => {
                self.emit_vec_un(r(dst)?, elem, op, r(src)?)?;
            }
            X64Inst::VecBsl { dst, mask, tval, fval } => {
                // Per-bit select `((tval ^ fval) & mask) ^ fval` (3–4 insns vs 5–6 for `pand`/`pandn`/`por`!).
                let (d, m, tv, fv) = (r(dst)?, r(mask)?, r(tval)?, r(fval)?);
                if d == tv && d != fv && d != m {
                    self.emit_sse_rr(Some(0x66), None, 0xEF, d, fv); // pxor d, fv
                    self.emit_sse_rr(Some(0x66), None, 0xDB, d, m); // pand d, m
                    self.emit_sse_rr(Some(0x66), None, 0xEF, d, fv); // pxor d, fv
                } else if d == fv && d != m && d != tv {
                    self.emit_movaps_rr(self.sx(), tv);
                    self.emit_sse_rr(Some(0x66), None, 0xEF, self.sx(), d); // pxor xmm15, fv
                    self.emit_sse_rr(Some(0x66), None, 0xDB, self.sx(), m); // pand xmm15, m
                    self.emit_sse_rr(Some(0x66), None, 0xEF, d, self.sx()); // pxor d, xmm15
                } else if d != m && d != tv && d != fv {
                    self.emit_movaps_rr(d, tv);
                    self.emit_sse_rr(Some(0x66), None, 0xEF, d, fv); // pxor d, fv
                    self.emit_sse_rr(Some(0x66), None, 0xDB, d, m); // pand d, m
                    self.emit_sse_rr(Some(0x66), None, 0xEF, d, fv); // pxor d, fv
                } else {
                    self.emit_movaps_rr(self.sx(), m);
                    self.emit_sse_rr(Some(0x66), None, 0xDF, self.sx(), fv); // pandn xmm15, fv
                    if d == m {
                        self.emit_sse_rr(Some(0x66), None, 0xDB, d, tv);
                    } else if d == tv {
                        self.emit_sse_rr(Some(0x66), None, 0xDB, d, m);
                    } else {
                        self.emit_movaps_rr(d, m);
                        self.emit_sse_rr(Some(0x66), None, 0xDB, d, tv);
                    }
                    self.emit_sse_rr(Some(0x66), None, 0xEB, d, self.sx());
                }
            }
            X64Inst::VecBlendv { dst, fval, tval } => {
                let (d, fv, tv) = (r(dst)?, r(fval)?, r(tval)?);
                if mf.features.has(super::X64Features::AVX) {
                    // 1-instruction AVX 3-operand `vpblendvb d, fv, tv, xmm0` (`VEX.128.66.0F3A.W0 4C /r 00`).
                    self.emit_vex_rr(Some(0x66), Some(0x3A), 0x4C, d, fv, tv);
                    self.b(0x00);
                } else if d == fv {
                    // 1-instruction SSE4.1 `pblendvb dst, tval, <xmm0>` (`66 [REX] 0F 38 10 /r`).
                    self.emit_sse_rr(Some(0x66), Some(0x38), 0x10, d, tv);
                } else if d == tv {
                    self.emit_movaps_rr(self.sx(), tv);
                    self.emit_movaps_rr(d, fv);
                    self.emit_sse_rr(Some(0x66), Some(0x38), 0x10, d, self.sx());
                } else {
                    self.emit_movaps_rr(d, fv);
                    self.emit_sse_rr(Some(0x66), Some(0x38), 0x10, d, tv);
                }
            }
            X64Inst::VecExtract { dst, elem, vec, lane } => {
                let (d, v) = (r(dst)?, r(vec)?);
                match elem {
                    VecElem::I8 => {
                        // SSE4.1 `pextrb d32, v, lane` (`66 0F 3A 14 /r ib`).
                        self.b(0x66);
                        self.rex(false, v, 0, d, false);
                        self.slice(&[0x0F, 0x3A, 0x14]);
                        self.modrm_rr(v, d);
                        self.b(lane & 15);
                    }
                    VecElem::I16 => {
                        // SSE2 `pextrw d32, v, lane` (`66 0F C5 /r ib`).
                        self.b(0x66);
                        self.rex(false, d, 0, v, false);
                        self.slice(&[0x0F, 0xC5]);
                        self.modrm_rr(d, v);
                        self.b(lane & 7);
                    }
                    VecElem::I32 => {
                        if (lane & 3) == 0 {
                            self.emit_mov_gpr_xmm(false, v, d, false);
                        } else {
                            // SSE4.1 `pextrd d32, v, lane` (`66 0F 3A 16 /r ib`).
                            self.b(0x66);
                            self.rex(false, v, 0, d, false);
                            self.slice(&[0x0F, 0x3A, 0x16]);
                            self.modrm_rr(v, d);
                            self.b(lane & 3);
                        }
                    }
                    VecElem::I64 => {
                        if (lane & 1) == 0 {
                            self.emit_mov_gpr_xmm(true, v, d, false);
                        } else {
                            // Pure SSE2: `pshufd xmm15, v, 0xEE; movq d, xmm15`.
                            self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), v);
                            self.b(0xEE);
                            self.emit_mov_gpr_xmm(true, self.sx(), d, false);
                        }
                    }
                    VecElem::F32 => {
                        let l = lane & 3;
                        if l == 0 {
                            if d != v {
                                self.emit_movaps_rr(d, v);
                            }
                        } else {
                            self.emit_sse_rr(Some(0x66), None, 0x70, d, v); // pshufd d, v, l
                            self.b(l);
                        }
                    }
                    VecElem::F64 => {
                        if (lane & 1) == 0 {
                            if d != v {
                                self.emit_movaps_rr(d, v);
                            }
                        } else {
                            self.emit_sse_rr(Some(0x66), None, 0x70, d, v); // pshufd d, v, 0xEE
                            self.b(0xEE);
                        }
                    }
                }
            }
            X64Inst::VecInsert { dst, elem, vec, lane, val } => {
                let (d, v, s) = (r(dst)?, r(vec)?, r(val)?);
                let has_sse41 = mf.features.has(super::X64Features::SSE41);
                if d != v {
                    if matches!(elem, VecElem::F32 | VecElem::F64) && d == s {
                        self.emit_movaps_rr(self.sx(), s);
                        self.emit_movaps_rr(d, v);
                        return self.emit_vec_insert_in_place(has_sse41, d, elem, lane, self.sx());
                    }
                    self.emit_movaps_rr(d, v);
                }
                self.emit_vec_insert_in_place(has_sse41, d, elem, lane, s)?;
            }
            X64Inst::VecReduceAdd { dst, elem, vec } => {
                self.emit_vec_reduce_add(r(dst)?, elem, r(vec)?)?;
            }
            X64Inst::VecAnyTrue { dst, vec, is_mask } => {
                let (d, v) = (r(dst)?, r(vec)?);
                if is_mask {
                    // Byte-uniform mask (`0x00`/`0xFF`): 1-instruction `pmovmskb d32, vec`!
                    self.emit_sse_rr(Some(0x66), None, 0xD7, d, v);
                } else if mf.features.has(super::X64Features::SSE41) {
                    // SSE4.1 exact any-bit-nonzero: `ptest v, v; setne d8; movzx d32, d8` (zero SCRATCH_XMM!).
                    self.emit_sse_rr(Some(0x66), Some(0x38), 0x17, v, v);
                    self.emit_setcc_zext(d, X64Cc::Ne);
                } else {
                    // Pure baseline SSE2 exact any-bit-nonzero: `pxor sx, sx; pcmpeqb sx, v; pmovmskb d32, sx; xor d32, 0xFFFF`.
                    self.emit_sse_rr(Some(0x66), None, 0xEF, self.sx(), self.sx());
                    self.emit_sse_rr(Some(0x66), None, 0x74, self.sx(), v);
                    self.emit_sse_rr(Some(0x66), None, 0xD7, d, self.sx());
                    self.emit_alu_imm(false, X64AluOp::Xor, d, 0xFFFF);
                }
            }
            X64Inst::VecFirstTrue { dst, elem, mask } => {
                let (d, m) = (r(dst)?, r(mask)?);
                // Pure baseline SSE2 branchless first-true-lane: `pmovmskb r11d, mask; or r11d, 0x10000; bsf d32, r11d`!
                self.emit_sse_rr(Some(0x66), None, 0xD7, self.sg(), m);
                self.emit_alu_imm(false, X64AluOp::Or, self.sg(), 0x1_0000);
                if mf.features.has(super::X64Features::BMI1) {
                    self.b(0xF3); // tzcnt d32, r11d
                }
                self.rex(false, d, 0, self.sg(), false);
                self.slice(&[0x0F, 0xBC]); // bsf / tzcnt d32, r11d
                self.modrm_rr(d, self.sg());
                let shift = match elem {
                    VecElem::I8 => 0u8,
                    VecElem::I16 => 1,
                    VecElem::I32 | VecElem::F32 => 2,
                    VecElem::I64 | VecElem::F64 => 3,
                };
                if shift > 0 {
                    self.emit_shift_imm(false, X64ShiftOp::Shr, d, shift);
                }
            }
            X64Inst::VecTbl { dst, table, idx, idx_lt16 } => {
                let (d, t, iv) = (r(dst)?, r(table)?, r(idx)?);
                if idx_lt16 {
                    if mf.features.has(super::X64Features::AVX) {
                        // 1-instruction AVX 3-operand `vpshufb d, t, iv` (`VEX.128.66.0F38.W0 00 /r`).
                        self.emit_vex_rr(Some(0x66), Some(0x38), 0x00, d, t, iv);
                    } else {
                        // Indices provably `< 16`: 1-instruction SSSE3 `pshufb d, idx` (`66 0F 38 00 /r`)!
                        let eff_i = if d != t {
                            if d == iv {
                                self.emit_movaps_rr(self.sx(), iv);
                                self.emit_movaps_rr(d, t);
                                self.sx()
                            } else {
                                self.emit_movaps_rr(d, t);
                                iv
                            }
                        } else {
                            iv
                        };
                        self.emit_sse_rr(Some(0x66), Some(0x38), 0x00, d, eff_i);
                    }
                } else {
                    // Exact 256-value ARM64 `tbl` semantics on SSSE3: `paddusb xmm15, idx` with `0x70` maps
                    // `0..=15 -> 0x70..=0x7F` (low nibble preserved, bit7=0) and `16..=255 -> 0x80..=0xFF` (bit7=1 -> 0)!
                    self.emit_mov_imm(false, self.sg(), 0x7070_7070);
                    self.emit_mov_gpr_xmm(false, self.sx(), self.sg(), true);
                    self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), self.sx()); // pshufd xmm15, xmm15, 0
                    self.b(0);
                    self.emit_sse_rr(Some(0x66), None, 0xDC, self.sx(), iv); // paddusb xmm15, idx
                    if d != t {
                        self.emit_movaps_rr(d, t);
                    }
                    self.emit_sse_rr(Some(0x66), Some(0x38), 0x00, d, self.sx()); // pshufb d, xmm15
                }
            }
            X64Inst::VecUnpackLo64 { dst, lo, hi } => {
                let (d, l, h) = (r(dst)?, r(lo)?, r(hi)?);
                if mf.features.has(super::X64Features::AVX) {
                    self.emit_vex_rr(Some(0x66), None, 0x6C, d, l, h);
                } else {
                    let eff_h = if d != l {
                        if d == h {
                            self.emit_movaps_rr(self.sx(), h);
                            self.emit_movaps_rr(d, l);
                            self.sx()
                        } else {
                            self.emit_movaps_rr(d, l);
                            h
                        }
                    } else {
                        h
                    };
                    self.emit_sse_rr(Some(0x66), None, 0x6C, d, eff_h);
                }
            }

            // ---- Calls & Control Flow ----
            X64Inst::Call { target, lpad, lpad_catch, .. } => {
                match target {
                    X64CallTarget::Direct(func) => {
                        self.b(0xE8);
                        let off = self.pc() as u32;
                        self.i32(0);
                        self.relocs.push(X64Reloc::Rel32Func { off, func, is_tail: false });
                    }
                    X64CallTarget::Ext(import) => {
                        self.slice(&[0xFF, 0x15]); // call qword ptr [rip + disp32]
                        let off = self.pc() as u32;
                        self.i32(0);
                        self.relocs.push(X64Reloc::GotRel32Ext { off, import, is_tail: false });
                    }
                    X64CallTarget::Indirect(reg) => {
                        let c = r(reg)?;
                        self.rex(false, 0, 0, c, false);
                        self.b(0xFF);
                        self.modrm_rr(2, c);
                    }
                    X64CallTarget::Tlv(tlv) => {
                        self.slice(&[0x48, 0x8D, 0x3D]); // lea rdi, [rip + disp32]
                        let off = self.pc() as u32;
                        self.i32(0);
                        self.relocs.push(X64Reloc::TlvDesc { off, tlv });
                        self.slice(&[0xFF, 0x17]); // call qword ptr [rdi]
                    }
                    X64CallTarget::TlsDesc(tlv) => {
                        self.slice(&[0x48, 0x8D, 0x05]); // lea rax, [rip + disp32]
                        let off = self.pc() as u32;
                        self.i32(0);
                        self.relocs.push(X64Reloc::TlsDescGot { off, tlv });
                        self.slice(&[0xFF, 0x10]); // call qword ptr [rax]
                        self.slice(&[0x64, 0x48, 0x03, 0x04, 0x25, 0, 0, 0, 0]); // add rax, qword ptr fs:[0]
                    }
                }
                if let Some(lp_bb) = lpad {
                    self.pending_cs.push(PendingCallSite {
                        call_end_m1: (self.pc() - 1) as u32,
                        lpad_bb: lp_bb,
                        is_catch: lpad_catch,
                    });
                }
            }
            X64Inst::Jmp(target) => {
                self.emit_jmp_rel32(target);
            }
            X64Inst::Jcc { cc, target } => {
                self.emit_jcc_rel32(cc, target);
            }
            X64Inst::JmpFcc { op, target } => match op {
                FCmpOp::Gt => self.emit_jcc_rel32(X64Cc::A, target),
                FCmpOp::Ge => self.emit_jcc_rel32(X64Cc::Ae, target),
                FCmpOp::Ne => {
                    self.emit_jcc_rel32(X64Cc::P, target);
                    self.emit_jcc_rel32(X64Cc::Ne, target);
                }
                FCmpOp::Eq => {
                    let j_nan = self.emit_jcc_short_placeholder(X64Cc::P);
                    self.emit_jcc_rel32(X64Cc::E, target);
                    self.patch_short(j_nan)?;
                }
                FCmpOp::Lt => {
                    let j_nan = self.emit_jcc_short_placeholder(X64Cc::P);
                    self.emit_jcc_rel32(X64Cc::B, target);
                    self.patch_short(j_nan)?;
                }
                FCmpOp::Le => {
                    let j_nan = self.emit_jcc_short_placeholder(X64Cc::P);
                    self.emit_jcc_rel32(X64Cc::Be, target);
                    self.patch_short(j_nan)?;
                }
            },
            X64Inst::JmpTable { idx, tmp, ref targets } => {
                let ix = r(idx)?;
                if ix == RSP || targets.is_empty() {
                    return None;
                }
                if tmp.is_phys() {
                    // Zero-`push`/zero-`pop` 4-insn PIE jump table (`lea + movsxd + add + jmp`, 17B total)!
                    let t = r(tmp)?;
                    if t == SCRATCH_GPR {
                        return None;
                    }
                    // If `idx` was reloaded into `SCRATCH_GPR` (`r11`), copy it into `t` BEFORE `lea r11, [rip + table]`!
                    let idx_reg = if ix == SCRATCH_GPR {
                        self.emit_mov_rr(false, t, ix);
                        t
                    } else {
                        ix
                    };
                    // `lea r11, [rip + table_disp32]`
                    self.rex(true, self.sg(), 0, 0, false);
                    self.slice(&[0x8D, ((self.sg() & 7) << 3) | 5]);
                    let lea_disp_off = self.pc();
                    self.i32(0);
                    // `movsxd t, dword ptr [r11 + idx_reg*4]` (`idx_reg` is provably in `0..targets.len()`, 64-bit zext!)
                    self.rex(true, t, idx_reg, self.sg(), false);
                    self.b(0x63);
                    self.emit_modrm_mem(t, self.sg(), Some((idx_reg, 2)), 0);
                    // `add r11, t; jmp r11`
                    self.emit_alu_rr(true, X64AluOp::Add, self.sg(), t);
                    self.rex(false, 0, 0, self.sg(), false);
                    self.b(0xFF);
                    self.modrm_rr(4, self.sg());
                    self.jump_tables.push(PendingJumpTable { lea_disp_off, targets: targets.clone() });
                } else {
                    let t = if ix == RAX { RCX } else { RAX };
                    self.emit_push(t);
                    // Zero-extend `ix` into `t` so 32-bit switch indices never carry dirty upper bits.
                    self.emit_mov_rr(false, t, ix);
                    // `lea r11, [rip + table_disp32]`
                    self.rex(true, self.sg(), 0, 0, false);
                    self.slice(&[0x8D, ((self.sg() & 7) << 3) | 5]);
                    let lea_disp_off = self.pc();
                    self.i32(0);
                    // `movsxd t, dword ptr [r11 + t*4]`
                    self.rex(true, t, t, self.sg(), false);
                    self.b(0x63);
                    self.emit_modrm_mem(t, self.sg(), Some((t, 2)), 0);
                    // `add r11, t; pop t; jmp r11`
                    self.emit_alu_rr(true, X64AluOp::Add, self.sg(), t);
                    self.emit_pop(t);
                    self.rex(false, 0, 0, self.sg(), false);
                    self.b(0xFF);
                    self.modrm_rr(4, self.sg());
                    self.jump_tables.push(PendingJumpTable { lea_disp_off, targets: targets.clone() });
                }
            }
            X64Inst::Ret { .. } => {
                self.emit_epilogue(mf);
                self.b(0xC3); // ret
            }
            X64Inst::TailCall { target, .. } => {
                // Save indirect target into `SCRATCH_GPR` if it lives in a callee-saved register popped by epilogue!
                let eff_target = match target {
                    X64CallTarget::Indirect(reg) => {
                        let c = r(reg)?;
                        if c != SCRATCH_GPR {
                            self.emit_mov_rr(true, self.sg(), c);
                        }
                        X64CallTarget::Indirect(X64Reg::phys(self.sg()))
                    }
                    other => other,
                };
                self.emit_epilogue(mf);
                match eff_target {
                    X64CallTarget::Direct(func) => {
                        self.b(0xE9);
                        let off = self.pc() as u32;
                        self.i32(0);
                        self.relocs.push(X64Reloc::Rel32Func { off, func, is_tail: true });
                    }
                    X64CallTarget::Ext(import) => {
                        self.slice(&[0xFF, 0x25]); // jmp qword ptr [rip + disp32]
                        let off = self.pc() as u32;
                        self.i32(0);
                        self.relocs.push(X64Reloc::GotRel32Ext { off, import, is_tail: true });
                    }
                    X64CallTarget::Indirect(reg) => {
                        let c = r(reg)?;
                        self.rex(false, 0, 0, c, false);
                        self.b(0xFF);
                        self.modrm_rr(4, c);
                    }
                    // Never in tail position: the address is used here.
                    X64CallTarget::Tlv(_) | X64CallTarget::TlsDesc(_) => return None,
                }
            }
            X64Inst::Trap => {
                self.slice(&[0x0F, 0x0B]); // ud2
            }
        }
        Some(())
    }

    fn emit_lzcnt_clean(&mut self, is64: bool, d: u8, s: u8) -> Option<()> {
        // Baseline x86_64 `clz` without LZCNT CPUID assumption (`0 -> bits`, else `(bits-1) ^ bsr(s)`).
        let bits = if is64 { 64u64 } else { 32u64 };
        self.emit_test_rr(is64, s, s);
        let j_zero = self.emit_jcc_short_placeholder(X64Cc::E);
        self.rex(is64, d, 0, s, false);
        self.slice(&[0x0F, 0xBD]); // bsr d, s
        self.modrm_rr(d, s);
        self.emit_alu_imm(false, X64AluOp::Xor, d, (bits - 1) as i32);
        let j_done = self.emit_jmp_short_placeholder();
        self.patch_short(j_zero)?;
        self.emit_mov_imm(false, d, bits);
        self.patch_short(j_done)
    }

    fn emit_bitrev(&mut self, is64: bool, d: u8, s: u8) {
        if d != s {
            self.emit_mov_rr(is64, d, s);
        }
        // `bswap` reverses byte order, then 3 SWAR steps reverse bits within each byte!
        self.rex(is64, 0, 0, d, false);
        self.slice(&[0x0F, 0xC8 | (d & 7)]); // bswap d32/d64
        if !is64 {
            for &(mask, sh) in &[(0x0F0F_0F0Fi32, 4u8), (0x3333_3333i32, 2u8), (0x5555_5555i32, 1u8)] {
                self.emit_mov_rr(false, self.sg(), d);
                self.emit_shift_imm(false, X64ShiftOp::Shr, self.sg(), sh);
                self.emit_alu_imm(false, X64AluOp::And, d, mask);
                self.emit_alu_imm(false, X64AluOp::And, self.sg(), mask);
                self.emit_shift_imm(false, X64ShiftOp::Shl, d, sh);
                self.emit_alu_rr(false, X64AluOp::Or, d, self.sg());
            }
        } else {
            let t = if d == RAX { RCX } else { RAX };
            self.emit_push(t);
            for &(mask, sh) in &[
                (0x0F0F_0F0F_0F0F_0F0Fu64, 4u8),
                (0x3333_3333_3333_3333u64, 2u8),
                (0x5555_5555_5555_5555u64, 1u8),
            ] {
                self.emit_mov_imm(true, t, mask);
                self.emit_mov_rr(true, self.sg(), d);
                self.emit_shift_imm(true, X64ShiftOp::Shr, self.sg(), sh);
                self.emit_alu_rr(true, X64AluOp::And, d, t);
                self.emit_alu_rr(true, X64AluOp::And, self.sg(), t);
                self.emit_shift_imm(true, X64ShiftOp::Shl, d, sh);
                self.emit_alu_rr(true, X64AluOp::Or, d, self.sg());
            }
            self.emit_pop(t);
        }
    }

    fn emit_int_ovf(&mut self, dv: u8, dovf: u8, ty: Ty, op: OvfOp, l: u8, rh: u8) -> Option<()> {
        if dv == dovf {
            return None;
        }
        let comm = matches!(op, OvfOp::AddU | OvfOp::AddS | OvfOp::MulU | OvfOp::MulS);
        let eff_rh = self.prepare_2addr_gpr(ty.is_64(), dv, l, rh, comm);
        match op {
            OvfOp::AddU | OvfOp::AddS | OvfOp::SubU | OvfOp::SubS => {
                let is_sub = matches!(op, OvfOp::SubU | OvfOp::SubS);
                let cc = if matches!(op, OvfOp::AddU | OvfOp::SubU) { X64Cc::B } else { X64Cc::O };
                match ty {
                    Ty::I8 => {
                        self.rex(false, eff_rh, 0, dv, (4..=7).contains(&dv) || (4..=7).contains(&eff_rh));
                        self.b(if is_sub { 0x28 } else { 0x00 });
                        self.modrm_rr(eff_rh, dv);
                        self.emit_setcc_zext(dovf, cc);
                        self.emit_movzx8(dv, dv);
                    }
                    Ty::I16 => {
                        self.b(0x66);
                        self.rex(false, eff_rh, 0, dv, false);
                        self.b(if is_sub { 0x29 } else { 0x01 });
                        self.modrm_rr(eff_rh, dv);
                        self.emit_setcc_zext(dovf, cc);
                        self.emit_movzx16(dv, dv);
                    }
                    Ty::I32 | Ty::I64 | Ty::Ptr => {
                        self.emit_alu_rr(ty.is_64(), if is_sub { X64AluOp::Sub } else { X64AluOp::Add }, dv, eff_rh);
                        self.emit_setcc_zext(dovf, cc);
                    }
                    _ => return None,
                }
            }
            OvfOp::MulS => match ty {
                Ty::I8 => {
                    self.emit_movsx8(false, self.sg(), dv);
                    self.emit_movsx8(false, dovf, eff_rh);
                    self.rex(false, self.sg(), 0, dovf, false);
                    self.slice(&[0x0F, 0xAF]);
                    self.modrm_rr(self.sg(), dovf);
                    self.emit_movzx8(dv, self.sg());
                    self.emit_movsx8(false, dovf, self.sg());
                    self.emit_cmp_rr(false, self.sg(), dovf);
                    self.emit_setcc_zext(dovf, X64Cc::Ne);
                }
                Ty::I16 => {
                    self.b(0x66);
                    self.rex(false, dv, 0, eff_rh, false);
                    self.slice(&[0x0F, 0xAF]);
                    self.modrm_rr(dv, eff_rh);
                    self.emit_setcc_zext(dovf, X64Cc::O);
                    self.emit_movzx16(dv, dv);
                }
                Ty::I32 | Ty::I64 | Ty::Ptr => {
                    self.rex(ty.is_64(), dv, 0, eff_rh, false);
                    self.slice(&[0x0F, 0xAF]);
                    self.modrm_rr(dv, eff_rh);
                    self.emit_setcc_zext(dovf, X64Cc::O);
                }
                _ => return None,
            },
            OvfOp::MulU => match ty {
                Ty::I8 => {
                    self.emit_movzx8(self.sg(), dv);
                    self.emit_movzx8(dovf, eff_rh);
                    self.rex(false, self.sg(), 0, dovf, false);
                    self.slice(&[0x0F, 0xAF]);
                    self.modrm_rr(self.sg(), dovf);
                    self.emit_movzx8(dv, self.sg());
                    self.emit_shift_imm(false, X64ShiftOp::Shr, self.sg(), 8);
                    self.emit_test_rr(false, self.sg(), self.sg());
                    self.emit_setcc_zext(dovf, X64Cc::Ne);
                }
                Ty::I16 => {
                    self.emit_movzx16(self.sg(), dv);
                    self.emit_movzx16(dovf, eff_rh);
                    self.rex(false, self.sg(), 0, dovf, false);
                    self.slice(&[0x0F, 0xAF]);
                    self.modrm_rr(self.sg(), dovf);
                    self.emit_movzx16(dv, self.sg());
                    self.emit_shift_imm(false, X64ShiftOp::Shr, self.sg(), 16);
                    self.emit_test_rr(false, self.sg(), self.sg());
                    self.emit_setcc_zext(dovf, X64Cc::Ne);
                }
                Ty::I32 => {
                    self.emit_mov_rr(false, dv, dv); // zero-extend lhs32 -> 64
                    self.emit_mov_rr(false, self.sg(), eff_rh); // zero-extend rhs32 -> 64
                    self.rex(true, dv, 0, self.sg(), false);
                    self.slice(&[0x0F, 0xAF]); // imul dv64, r11
                    self.modrm_rr(dv, self.sg());
                    self.emit_mov_rr(true, self.sg(), dv);
                    self.emit_shift_imm(true, X64ShiftOp::Shr, self.sg(), 32);
                    self.emit_test_rr(true, self.sg(), self.sg());
                    self.emit_setcc_zext(dovf, X64Cc::Ne);
                    self.emit_mov_rr(false, dv, dv); // zero-extend low 32
                }
                Ty::I64 | Ty::Ptr => {
                    // Exact 64x64->128 unsigned multiply via `mul r64` (preserving RAX/RDX if not overwritten).
                    let save_rax = dv != RAX && dovf != RAX;
                    let save_rdx = dv != RDX && dovf != RDX;
                    if save_rax {
                        self.emit_push(RAX);
                    }
                    if save_rdx {
                        self.emit_push(RDX);
                    }
                    // Copy rhs into `SCRATCH_GPR` (if not already) before placing lhs in `RAX`.
                    if eff_rh != SCRATCH_GPR {
                        self.emit_mov_rr(true, self.sg(), eff_rh);
                    }
                    if dv != RAX {
                        self.emit_mov_rr(true, RAX, dv);
                    }
                    self.rex(true, 0, 0, self.sg(), false);
                    self.b(0xF7);
                    self.modrm_rr(4, self.sg()); // mul r11 -> RDX:RAX, OF=CF=(RDX!=0)
                    // Capture result in `dv` (and `ovf` in `SCRATCH_GPR` so `pop rdx`/`pop rax` never clobbers it!).
                    self.emit_setcc_zext(self.sg(), X64Cc::O);
                    if dv != RAX {
                        self.emit_mov_rr(true, dv, RAX);
                    }
                    if save_rdx {
                        self.emit_pop(RDX);
                    }
                    if save_rax {
                        self.emit_pop(RAX);
                    }
                    self.emit_mov_rr(false, dovf, self.sg());
                }
                _ => return None,
            },
        }
        Some(())
    }

    fn emit_xchg_mem(&mut self, ty: Ty, ptr: u8, reg: u8) -> Option<()> {
        match ty {
            Ty::I8 => {
                self.rex(false, reg, 0, ptr, (4..=7).contains(&reg));
                self.b(0x86);
            }
            Ty::I16 => {
                self.b(0x66);
                self.rex(false, reg, 0, ptr, false);
                self.b(0x87);
            }
            Ty::I32 => {
                self.rex(false, reg, 0, ptr, false);
                self.b(0x87);
            }
            Ty::I64 | Ty::Ptr => {
                self.rex(true, reg, 0, ptr, false);
                self.b(0x87);
            }
            _ => return None,
        }
        self.emit_modrm_mem(reg, ptr, None, 0);
        Some(())
    }

    fn emit_atomic_rmw(&mut self, d: u8, ty: Ty, op: AtomicRmwOp, p: u8, v: u8) -> Option<()> {
        let is64 = ty.is_64();
        let mem_sz = X64MemSize::from_ty(ty);
        // Handle `Xchg` / `Add` / `Sub` with direct hardware instructions (`xchg` / `lock xadd`).
        if matches!(op, AtomicRmwOp::Xchg | AtomicRmwOp::Add | AtomicRmwOp::Sub) {
            let eff_p = if d == p {
                self.emit_mov_rr(true, self.sg(), p);
                self.sg()
            } else {
                p
            };
            if d != v {
                self.emit_mov_rr(true, d, v);
            }
            if op == AtomicRmwOp::Sub {
                self.rex(is64, 0, 0, d, false);
                self.b(0xF7);
                self.modrm_rr(3, d); // neg d
            }
            if op == AtomicRmwOp::Xchg {
                self.emit_xchg_mem(ty, eff_p, d)?;
            } else {
                self.b(0xF0); // lock
                match ty {
                    Ty::I8 => {
                        self.rex(false, d, 0, eff_p, (4..=7).contains(&d));
                        self.slice(&[0x0F, 0xC0]);
                    }
                    Ty::I16 => {
                        self.b(0x66);
                        self.rex(false, d, 0, eff_p, false);
                        self.slice(&[0x0F, 0xC1]);
                    }
                    Ty::I32 => {
                        self.rex(false, d, 0, eff_p, false);
                        self.slice(&[0x0F, 0xC1]);
                    }
                    Ty::I64 | Ty::Ptr => {
                        self.rex(true, d, 0, eff_p, false);
                        self.slice(&[0x0F, 0xC1]);
                    }
                    _ => return None,
                }
                self.emit_modrm_mem(d, eff_p, None, 0);
            }
            match ty {
                Ty::I8 => self.emit_movzx8(d, d),
                Ty::I16 => self.emit_movzx16(d, d),
                _ => {}
            }
            return Some(());
        }

        // General `lock cmpxchg` CAS loop for `And`/`Or`/`Xor`/`Nand`/`SMin`/`SMax`/`UMin`/`UMax`.
        // `mir.rs::clobber_gpr_mask` reserves `RAX`; `p` and `v` must not be `RAX` or `SCRATCH_GPR`.
        if p == RAX || v == RAX {
            return None;
        }
        self.emit_load_raw(RAX, mem_sz, p, None, 0);
        let loop_top = self.pc();
        self.emit_mov_rr(true, self.sg(), RAX);
        match op {
            AtomicRmwOp::And => self.emit_alu_rr(is64, X64AluOp::And, self.sg(), v),
            AtomicRmwOp::Or => self.emit_alu_rr(is64, X64AluOp::Or, self.sg(), v),
            AtomicRmwOp::Xor => self.emit_alu_rr(is64, X64AluOp::Xor, self.sg(), v),
            AtomicRmwOp::Nand => {
                self.emit_alu_rr(is64, X64AluOp::And, self.sg(), v);
                self.rex(is64, 0, 0, self.sg(), false);
                self.b(0xF7);
                self.modrm_rr(2, self.sg()); // not r11
            }
            AtomicRmwOp::SMax | AtomicRmwOp::SMin | AtomicRmwOp::UMax | AtomicRmwOp::UMin => {
                let signed = matches!(op, AtomicRmwOp::SMax | AtomicRmwOp::SMin);
                let cc = match op {
                    AtomicRmwOp::SMax => X64Cc::G,
                    AtomicRmwOp::SMin => X64Cc::L,
                    AtomicRmwOp::UMax => X64Cc::A,
                    AtomicRmwOp::UMin => X64Cc::B,
                    _ => unreachable!(),
                };
                if matches!(ty, Ty::I8 | Ty::I16) {
                    let t = if p != RCX && v != RCX { RCX } else { RDX };
                    self.emit_push(t);
                    match (ty, signed) {
                        (Ty::I8, true) => {
                            self.emit_movsx8(false, self.sg(), RAX);
                            self.emit_movsx8(false, t, v);
                        }
                        (Ty::I8, false) => {
                            self.emit_movzx8(self.sg(), RAX);
                            self.emit_movzx8(t, v);
                        }
                        (Ty::I16, true) => {
                            self.emit_movsx16(false, self.sg(), RAX);
                            self.emit_movsx16(false, t, v);
                        }
                        (Ty::I16, false) => {
                            self.emit_movzx16(self.sg(), RAX);
                            self.emit_movzx16(t, v);
                        }
                        _ => unreachable!(),
                    }
                    self.emit_cmp_rr(false, t, self.sg());
                    self.emit_cmov(false, cc, self.sg(), t);
                    self.emit_pop(t);
                } else {
                    self.emit_cmp_rr(is64, v, self.sg());
                    self.emit_cmov(is64, cc, self.sg(), v);
                }
            }
            _ => unreachable!(),
        }
        self.b(0xF0); // lock cmpxchg [p], r11
        match ty {
            Ty::I8 => {
                self.rex(false, self.sg(), 0, p, false);
                self.slice(&[0x0F, 0xB0]);
            }
            Ty::I16 => {
                self.b(0x66);
                self.rex(false, self.sg(), 0, p, false);
                self.slice(&[0x0F, 0xB1]);
            }
            Ty::I32 => {
                self.rex(false, self.sg(), 0, p, false);
                self.slice(&[0x0F, 0xB1]);
            }
            Ty::I64 | Ty::Ptr => {
                self.rex(true, self.sg(), 0, p, false);
                self.slice(&[0x0F, 0xB1]);
            }
            _ => return None,
        }
        self.emit_modrm_mem(self.sg(), p, None, 0);
        let back = (loop_top as isize) - (self.pc() as isize + 2);
        let back8 = i8::try_from(back).ok()?;
        self.slice(&[0x75, back8 as u8]); // jne loop_top
        if d != RAX {
            self.emit_mov_rr(true, d, RAX);
        }
        match ty {
            Ty::I8 => self.emit_movzx8(d, d),
            Ty::I16 => self.emit_movzx16(d, d),
            _ => {}
        }
        Some(())
    }

    /// Emits 64-bit lane-wise `d = (a > b)` (signed when `!unsigned`, unsigned when `unsigned`).
    /// Uses 1-instruction SSE4.2 `pcmpgtq` when `has_sse42 && !unsigned`, otherwise 8-instruction pure baseline SSE2
    /// (`movaps/psubq/pxor/pandn|por/pxor/psrad/pshufd`, zero constants, zero extra scratch beyond `xmm15`,
    /// handling all 3 aliasing cases `a == b`, `d == b`, and `d != b` cleanly!).
    fn emit_pcmpgtq(&mut self, has_sse42: bool, d: u8, a: u8, b: u8, unsigned: bool) {
        if a == b {
            self.emit_sse_rr(Some(0x66), None, 0xEF, d, d); // pxor d, d (always false)
            return;
        }
        if has_sse42 && !unsigned {
            let eff_b = self.prepare_2addr_xmm(d, a, b, false);
            self.emit_sse_rr(Some(0x66), Some(0x38), 0x37, d, eff_b); // pcmpgtq d, eff_b
            return;
        }
        if d == b {
            // `d` holds `b`, `a` is untouched:
            // Signed:   `A ^ ((A ^ B) | (D ^ B))`  (`por`)
            // Unsigned: `A ^ (~(A ^ B) & (D ^ B))` (`pandn`)
            self.emit_movaps_rr(self.sx(), d); // sx = b
            self.emit_sse_rr(Some(0x66), None, 0xFB, self.sx(), a); // psubq sx, a -> D = b - a
            self.emit_sse_rr(Some(0x66), None, 0xEF, self.sx(), d); // pxor sx, b -> D ^ B
            self.emit_sse_rr(Some(0x66), None, 0xEF, d, a); // pxor d, a -> A ^ B
            if unsigned {
                self.emit_sse_rr(Some(0x66), None, 0xDF, d, self.sx()); // pandn d, sx -> ~(A ^ B) & (D ^ B)
            } else {
                self.emit_sse_rr(Some(0x66), None, 0xEB, d, self.sx()); // por d, sx -> (A ^ B) | (D ^ B)
            }
            self.emit_sse_rr(Some(0x66), None, 0xEF, d, a); // pxor d, a
        } else {
            // `d != b`, so `b` is untouched:
            // Signed:   `B ^ (~(A ^ B) & (D ^ B))` (`pandn`)
            // Unsigned: `B ^ ((A ^ B) | (D ^ B))`  (`por`)
            if d != a {
                self.emit_movaps_rr(d, a);
            }
            self.emit_movaps_rr(self.sx(), b); // sx = b
            self.emit_sse_rr(Some(0x66), None, 0xFB, self.sx(), d); // psubq sx, a -> D = b - a
            self.emit_sse_rr(Some(0x66), None, 0xEF, self.sx(), b); // pxor sx, b -> D ^ B
            self.emit_sse_rr(Some(0x66), None, 0xEF, d, b); // pxor d, b -> A ^ B
            if unsigned {
                self.emit_sse_rr(Some(0x66), None, 0xEB, d, self.sx()); // por d, sx -> (A ^ B) | (D ^ B)
            } else {
                self.emit_sse_rr(Some(0x66), None, 0xDF, d, self.sx()); // pandn d, sx -> ~(A ^ B) & (D ^ B)
            }
            self.emit_sse_rr(Some(0x66), None, 0xEF, d, b); // pxor d, b
        }
        // Broadcast sign bit (bit 63 = bit 31 of high dword) to all 64 bits of each lane!
        self.b(0x66);
        self.rex(false, 0, 0, d, false);
        self.slice(&[0x0F, 0x72]); // psrad d, 31
        self.modrm_rr(4, d);
        self.b(31);
        self.emit_sse_rr(Some(0x66), None, 0x70, d, d); // pshufd d, d, 0xF5
        self.b(0xF5);
    }

    fn emit_vec_bin(&mut self, features: super::X64Features, d: u8, elem: VecElem, op: VecBinOp, l: u8, rh: u8) -> Option<()> {
        let has_sse42 = features.has(super::X64Features::SSE42);
        // Untied zero-copy widening multiplies (`MulWideLoU`/`MulWideHiU`/`MulWideLoS`/`MulWideHiS`) for `I32` & `I16`:
        // - `I32` unsigned (`MulWideLoU`/`MulWideHiU`): 3-insn baseline SSE2 (`pshufd sx, rh` + `pshufd d, l` + `pmuludq d, sx`)!
        // - `I32` signed (`MulWideLoS`/`MulWideHiS`): 3-insn SSE4.1 (`pshufd sx, rh` + `pshufd d, l` + `pmuldq d, sx`)!
        // - `I16` signed/unsigned: 4-insn baseline SSE2 (`pmul[h|hu]w` + `pmullw` + `punpck[l|h]wd`)!
        if matches!(
            op,
            VecBinOp::MulWideLoU | VecBinOp::MulWideHiU | VecBinOp::MulWideLoS | VecBinOp::MulWideHiS
        ) {
            let is_signed = matches!(op, VecBinOp::MulWideLoS | VecBinOp::MulWideHiS);
            let is_lo = matches!(op, VecBinOp::MulWideLoU | VecBinOp::MulWideLoS);
            match elem {
                VecElem::I32 => {
                    if is_signed && !features.has(super::X64Features::SSE41) {
                        return None;
                    }
                    let imm = if is_lo { 0x50 } else { 0xFA };
                    self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), rh); // pshufd xmm15, rh, imm
                    self.b(imm);
                    self.emit_sse_rr(Some(0x66), None, 0x70, d, l); // pshufd d, l, imm
                    self.b(imm);
                    if is_signed {
                        self.emit_sse_rr(Some(0x66), Some(0x38), 0x28, d, self.sx()); // pmuldq (SSE4.1)
                    } else {
                        self.emit_sse_rr(Some(0x66), None, 0xF4, d, self.sx()); // pmuludq (baseline SSE2!)
                    }
                    return Some(());
                }
                VecElem::I16 => {
                    self.emit_movaps_rr(self.sx(), l);
                    self.emit_sse_rr(Some(0x66), None, if is_signed { 0xE5 } else { 0xE4 }, self.sx(), rh);
                    if d == l {
                        self.emit_sse_rr(Some(0x66), None, 0xD5, d, rh); // pmullw
                    } else if d == rh {
                        self.emit_sse_rr(Some(0x66), None, 0xD5, d, l); // pmullw (commutative)
                    } else {
                        self.emit_movaps_rr(d, l);
                        self.emit_sse_rr(Some(0x66), None, 0xD5, d, rh);
                    }
                    self.emit_sse_rr(Some(0x66), None, if is_lo { 0x61 } else { 0x69 }, d, self.sx());
                    return Some(());
                }
                _ => return None,
            }
        }
        // AVX 3-operand non-destructive 128-bit VEX fast path (`+avx`, zero `movaps`, zero operand tying!).
        if features.has(super::X64Features::AVX) {
            let avx_direct: Option<(Option<u8>, Option<u8>, u8, u8, u8, Option<u8>)> = match (op, elem) {
                (VecBinOp::Add, VecElem::I8) => Some((Some(0x66), None, 0xFC, l, rh, None)),
                (VecBinOp::Add, VecElem::I16) => Some((Some(0x66), None, 0xFD, l, rh, None)),
                (VecBinOp::Add, VecElem::I32) => Some((Some(0x66), None, 0xFE, l, rh, None)),
                (VecBinOp::Add, VecElem::I64) => Some((Some(0x66), None, 0xD4, l, rh, None)),
                (VecBinOp::Sub, VecElem::I8) => Some((Some(0x66), None, 0xF8, l, rh, None)),
                (VecBinOp::Sub, VecElem::I16) => Some((Some(0x66), None, 0xF9, l, rh, None)),
                (VecBinOp::Sub, VecElem::I32) => Some((Some(0x66), None, 0xFA, l, rh, None)),
                (VecBinOp::Sub, VecElem::I64) => Some((Some(0x66), None, 0xFB, l, rh, None)),
                (VecBinOp::Mul, VecElem::I16) => Some((Some(0x66), None, 0xD5, l, rh, None)),
                (VecBinOp::Mul, VecElem::I32) => Some((Some(0x66), Some(0x38), 0x40, l, rh, None)),
                (VecBinOp::And, _) => Some((Some(0x66), None, 0xDB, l, rh, None)),
                (VecBinOp::Or, _) => Some((Some(0x66), None, 0xEB, l, rh, None)),
                (VecBinOp::Xor, _) => Some((Some(0x66), None, 0xEF, l, rh, None)),
                (VecBinOp::MinS, VecElem::I8) => Some((Some(0x66), Some(0x38), 0x38, l, rh, None)),
                (VecBinOp::MinS, VecElem::I16) => Some((Some(0x66), None, 0xEA, l, rh, None)),
                (VecBinOp::MinS, VecElem::I32) => Some((Some(0x66), Some(0x38), 0x39, l, rh, None)),
                (VecBinOp::MaxS, VecElem::I8) => Some((Some(0x66), Some(0x38), 0x3C, l, rh, None)),
                (VecBinOp::MaxS, VecElem::I16) => Some((Some(0x66), None, 0xEE, l, rh, None)),
                (VecBinOp::MaxS, VecElem::I32) => Some((Some(0x66), Some(0x38), 0x3D, l, rh, None)),
                (VecBinOp::MinU, VecElem::I8) => Some((Some(0x66), None, 0xDA, l, rh, None)),
                (VecBinOp::MinU, VecElem::I16) => Some((Some(0x66), Some(0x38), 0x3A, l, rh, None)),
                (VecBinOp::MinU, VecElem::I32) => Some((Some(0x66), Some(0x38), 0x3B, l, rh, None)),
                (VecBinOp::MaxU, VecElem::I8) => Some((Some(0x66), None, 0xDE, l, rh, None)),
                (VecBinOp::MaxU, VecElem::I16) => Some((Some(0x66), Some(0x38), 0x3E, l, rh, None)),
                (VecBinOp::MaxU, VecElem::I32) => Some((Some(0x66), Some(0x38), 0x3F, l, rh, None)),
                (VecBinOp::CmEq, VecElem::I8) => Some((Some(0x66), None, 0x74, l, rh, None)),
                (VecBinOp::CmEq, VecElem::I16) => Some((Some(0x66), None, 0x75, l, rh, None)),
                (VecBinOp::CmEq, VecElem::I32) => Some((Some(0x66), None, 0x76, l, rh, None)),
                (VecBinOp::CmEq, VecElem::I64) => Some((Some(0x66), Some(0x38), 0x29, l, rh, None)),
                (VecBinOp::CmEq, VecElem::F32) => Some((None, None, 0xC2, l, rh, Some(0))),
                (VecBinOp::CmEq, VecElem::F64) => Some((Some(0x66), None, 0xC2, l, rh, Some(0))),
                (VecBinOp::CmGtS, VecElem::I8) => Some((Some(0x66), None, 0x64, l, rh, None)),
                (VecBinOp::CmGtS, VecElem::I16) => Some((Some(0x66), None, 0x65, l, rh, None)),
                (VecBinOp::CmGtS, VecElem::I32) => Some((Some(0x66), None, 0x66, l, rh, None)),
                (VecBinOp::CmGtS, VecElem::I64) => Some((Some(0x66), Some(0x38), 0x37, l, rh, None)),
                (VecBinOp::CmGtS, VecElem::F32) => Some((None, None, 0xC2, rh, l, Some(1))),
                (VecBinOp::CmGtS, VecElem::F64) => Some((Some(0x66), None, 0xC2, rh, l, Some(1))),
                (VecBinOp::CmLtS, VecElem::I8) => Some((Some(0x66), None, 0x64, rh, l, None)),
                (VecBinOp::CmLtS, VecElem::I16) => Some((Some(0x66), None, 0x65, rh, l, None)),
                (VecBinOp::CmLtS, VecElem::I32) => Some((Some(0x66), None, 0x66, rh, l, None)),
                (VecBinOp::CmLtS, VecElem::I64) => Some((Some(0x66), Some(0x38), 0x37, rh, l, None)),
                (VecBinOp::CmLtS, VecElem::F32) => Some((None, None, 0xC2, l, rh, Some(1))),
                (VecBinOp::CmLtS, VecElem::F64) => Some((Some(0x66), None, 0xC2, l, rh, Some(1))),
                (VecBinOp::FAdd, VecElem::F32) => Some((None, None, 0x58, l, rh, None)),
                (VecBinOp::FAdd, VecElem::F64) => Some((Some(0x66), None, 0x58, l, rh, None)),
                (VecBinOp::FSub, VecElem::F32) => Some((None, None, 0x5C, l, rh, None)),
                (VecBinOp::FSub, VecElem::F64) => Some((Some(0x66), None, 0x5C, l, rh, None)),
                (VecBinOp::FMul, VecElem::F32) => Some((None, None, 0x59, l, rh, None)),
                (VecBinOp::FMul, VecElem::F64) => Some((Some(0x66), None, 0x59, l, rh, None)),
                (VecBinOp::FDiv, VecElem::F32) => Some((None, None, 0x5E, l, rh, None)),
                (VecBinOp::FDiv, VecElem::F64) => Some((Some(0x66), None, 0x5E, l, rh, None)),
                (VecBinOp::FMin, VecElem::F32) => Some((None, None, 0x5D, l, rh, None)),
                (VecBinOp::FMin, VecElem::F64) => Some((Some(0x66), None, 0x5D, l, rh, None)),
                (VecBinOp::FMax, VecElem::F32) => Some((None, None, 0x5F, l, rh, None)),
                (VecBinOp::FMax, VecElem::F64) => Some((Some(0x66), None, 0x5F, l, rh, None)),
                _ => None,
            };
            if let Some((pfx, opc2, opc, vvvv, rm, imm)) = avx_direct {
                self.emit_vex_rr(pfx, opc2, opc, d, vvvv, rm);
                if let Some(ib) = imm {
                    self.b(ib);
                }
                return Some(());
            }
        }
        // Pure-SSE2 / SSE4.2 64-bit integer lane compares (`CmGtS`, `CmLtS`, `CmGtU`) before 2-address prep
        // so `emit_pcmpgtq` handles `d == rh` aliasing with ZERO extra copies!
        if elem == VecElem::I64 {
            match op {
                VecBinOp::CmGtS => {
                    self.emit_pcmpgtq(has_sse42, d, l, rh, false);
                    return Some(());
                }
                VecBinOp::CmLtS => {
                    self.emit_pcmpgtq(has_sse42, d, rh, l, false);
                    return Some(());
                }
                VecBinOp::CmGtU => {
                    self.emit_pcmpgtq(has_sse42, d, l, rh, true);
                    return Some(());
                }
                _ => {}
            }
        }
        // Swapped 2-address compares (`a < b` == `b > a` via `pcmpgt`, float `a > b` == `b < a` via `cmpltps/pd`):
        // tied `dst == rhs` so `emit_vec_bin` emits 1 SINGLE instruction (down from 4)!
        if op == VecBinOp::CmLtS && matches!(elem, VecElem::I8 | VecElem::I16 | VecElem::I32) {
            let eff_l = self.prepare_2addr_xmm(d, rh, l, false);
            match elem {
                VecElem::I8 => self.emit_sse_rr(Some(0x66), None, 0x64, d, eff_l),
                VecElem::I16 => self.emit_sse_rr(Some(0x66), None, 0x65, d, eff_l),
                VecElem::I32 => self.emit_sse_rr(Some(0x66), None, 0x66, d, eff_l),
                _ => unreachable!(),
            }
            return Some(());
        }
        if op == VecBinOp::CmGtS && matches!(elem, VecElem::F32 | VecElem::F64) {
            let eff_l = self.prepare_2addr_xmm(d, rh, l, false);
            self.emit_sse_rr(if elem == VecElem::F64 { Some(0x66) } else { None }, None, 0xC2, d, eff_l);
            self.b(1); // cmpltps/pd
            return Some(());
        }

        let comm = matches!(
            op,
            VecBinOp::Add
                | VecBinOp::Mul
                | VecBinOp::And
                | VecBinOp::Or
                | VecBinOp::Xor
                | VecBinOp::MinS
                | VecBinOp::MaxS
                | VecBinOp::MinU
                | VecBinOp::MaxU
                | VecBinOp::CmEq
                | VecBinOp::FAdd
                | VecBinOp::FMul
        );
        let eff_r = self.prepare_2addr_xmm(d, l, rh, comm);
        match op {
            VecBinOp::Add => {
                let opc = match elem {
                    VecElem::I8 => 0xFC,
                    VecElem::I16 => 0xFD,
                    VecElem::I32 => 0xFE,
                    VecElem::I64 => 0xD4,
                    _ => return None,
                };
                self.emit_sse_rr(Some(0x66), None, opc, d, eff_r);
            }
            VecBinOp::Sub => {
                let opc = match elem {
                    VecElem::I8 => 0xF8,
                    VecElem::I16 => 0xF9,
                    VecElem::I32 => 0xFA,
                    VecElem::I64 => 0xFB,
                    _ => return None,
                };
                self.emit_sse_rr(Some(0x66), None, opc, d, eff_r);
            }
            VecBinOp::Mul => match elem {
                VecElem::I16 => self.emit_sse_rr(Some(0x66), None, 0xD5, d, eff_r), // pmullw
                VecElem::I32 => {
                    if !features.has(super::X64Features::SSE41) {
                        return None;
                    }
                    self.emit_sse_rr(Some(0x66), Some(0x38), 0x40, d, eff_r); // pmulld (SSE4.1)
                }
                _ => return None,
            },
            VecBinOp::And => self.emit_sse_rr(Some(0x66), None, 0xDB, d, eff_r),
            VecBinOp::Or => self.emit_sse_rr(Some(0x66), None, 0xEB, d, eff_r),
            VecBinOp::Xor => self.emit_sse_rr(Some(0x66), None, 0xEF, d, eff_r),
            VecBinOp::MinS => match elem {
                VecElem::I8 => self.emit_sse_rr(Some(0x66), Some(0x38), 0x38, d, eff_r),
                VecElem::I16 => self.emit_sse_rr(Some(0x66), None, 0xEA, d, eff_r),
                VecElem::I32 => self.emit_sse_rr(Some(0x66), Some(0x38), 0x39, d, eff_r),
                _ => return None,
            },
            VecBinOp::MaxS => match elem {
                VecElem::I8 => self.emit_sse_rr(Some(0x66), Some(0x38), 0x3C, d, eff_r),
                VecElem::I16 => self.emit_sse_rr(Some(0x66), None, 0xEE, d, eff_r),
                VecElem::I32 => self.emit_sse_rr(Some(0x66), Some(0x38), 0x3D, d, eff_r),
                _ => return None,
            },
            VecBinOp::MinU => match elem {
                VecElem::I8 => self.emit_sse_rr(Some(0x66), None, 0xDA, d, eff_r),
                VecElem::I16 => self.emit_sse_rr(Some(0x66), Some(0x38), 0x3A, d, eff_r),
                VecElem::I32 => self.emit_sse_rr(Some(0x66), Some(0x38), 0x3B, d, eff_r),
                _ => return None,
            },
            VecBinOp::MaxU => match elem {
                VecElem::I8 => self.emit_sse_rr(Some(0x66), None, 0xDE, d, eff_r),
                VecElem::I16 => self.emit_sse_rr(Some(0x66), Some(0x38), 0x3E, d, eff_r),
                VecElem::I32 => self.emit_sse_rr(Some(0x66), Some(0x38), 0x3F, d, eff_r),
                _ => return None,
            },
            VecBinOp::CmEq => match elem {
                VecElem::I8 => self.emit_sse_rr(Some(0x66), None, 0x74, d, eff_r),
                VecElem::I16 => self.emit_sse_rr(Some(0x66), None, 0x75, d, eff_r),
                VecElem::I32 => self.emit_sse_rr(Some(0x66), None, 0x76, d, eff_r),
                VecElem::I64 => {
                    if features.has(super::X64Features::SSE41) {
                        self.emit_sse_rr(Some(0x66), Some(0x38), 0x29, d, eff_r); // pcmpeqq (SSE4.1)
                    } else {
                        // Baseline SSE2 exact 2×i64 equality: `pcmpeqd d, eff_r; pshufd sx, d, 0xB1; pand d, sx`!
                        self.emit_sse_rr(Some(0x66), None, 0x76, d, eff_r);
                        self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), d);
                        self.b(0xB1);
                        self.emit_sse_rr(Some(0x66), None, 0xDB, d, self.sx());
                    }
                }
                VecElem::F32 => {
                    self.emit_sse_rr(None, None, 0xC2, d, eff_r);
                    self.b(0); // cmpeqps
                }
                VecElem::F64 => {
                    self.emit_sse_rr(Some(0x66), None, 0xC2, d, eff_r);
                    self.b(0); // cmpeqpd
                }
            },
            VecBinOp::CmGtS => match elem {
                VecElem::I8 => self.emit_sse_rr(Some(0x66), None, 0x64, d, eff_r),
                VecElem::I16 => self.emit_sse_rr(Some(0x66), None, 0x65, d, eff_r),
                VecElem::I32 => self.emit_sse_rr(Some(0x66), None, 0x66, d, eff_r),
                VecElem::I64 => self.emit_sse_rr(Some(0x66), Some(0x38), 0x37, d, eff_r), // pcmpgtq (SSE4.2)
                VecElem::F32 => {
                    // `a > b` == `b < a` (cmpltps)
                    self.emit_movaps_rr(self.sx(), eff_r);
                    self.emit_sse_rr(None, None, 0xC2, self.sx(), d);
                    self.b(1);
                    self.emit_movaps_rr(d, self.sx());
                }
                VecElem::F64 => {
                    self.emit_movaps_rr(self.sx(), eff_r);
                    self.emit_sse_rr(Some(0x66), None, 0xC2, self.sx(), d);
                    self.b(1);
                    self.emit_movaps_rr(d, self.sx());
                }
            },
            VecBinOp::CmLtS => match elem {
                VecElem::F32 => {
                    self.emit_sse_rr(None, None, 0xC2, d, eff_r);
                    self.b(1); // cmpltps
                }
                VecElem::F64 => {
                    self.emit_sse_rr(Some(0x66), None, 0xC2, d, eff_r);
                    self.b(1); // cmpltpd
                }
                VecElem::I8 | VecElem::I16 | VecElem::I32 | VecElem::I64 => {
                    self.emit_movaps_rr(self.sx(), eff_r);
                    match elem {
                        VecElem::I8 => self.emit_sse_rr(Some(0x66), None, 0x64, self.sx(), d),
                        VecElem::I16 => self.emit_sse_rr(Some(0x66), None, 0x65, self.sx(), d),
                        VecElem::I32 => self.emit_sse_rr(Some(0x66), None, 0x66, self.sx(), d),
                        VecElem::I64 => self.emit_sse_rr(Some(0x66), Some(0x38), 0x37, self.sx(), d),
                        _ => unreachable!(),
                    }
                    self.emit_movaps_rr(d, self.sx());
                }
            },
            VecBinOp::CmGtU => match elem {
                VecElem::I8 | VecElem::I16 | VecElem::I32 => {
                    // `a >u b` iff `pmaxu(a, b) != b` (zero constant pools; safe even when `eff_r == SCRATCH_XMM`).
                    match elem {
                        VecElem::I8 => {
                            self.emit_sse_rr(Some(0x66), None, 0xDE, d, eff_r); // pmaxub
                            self.emit_sse_rr(Some(0x66), None, 0x74, d, eff_r); // pcmpeqb
                        }
                        VecElem::I16 => {
                            self.emit_sse_rr(Some(0x66), Some(0x38), 0x3E, d, eff_r); // pmaxuw
                            self.emit_sse_rr(Some(0x66), None, 0x75, d, eff_r); // pcmpeqw
                        }
                        VecElem::I32 => {
                            self.emit_sse_rr(Some(0x66), Some(0x38), 0x3F, d, eff_r); // pmaxud
                            self.emit_sse_rr(Some(0x66), None, 0x76, d, eff_r); // pcmpeqd
                        }
                        _ => unreachable!(),
                    }
                    self.emit_sse_rr(Some(0x66), None, 0x76, self.sx(), self.sx()); // all-1s
                    self.emit_sse_rr(Some(0x66), None, 0xEF, d, self.sx()); // invert
                }
                _ => return None,
            },
            VecBinOp::FAdd | VecBinOp::FSub | VecBinOp::FMul | VecBinOp::FDiv | VecBinOp::FMin | VecBinOp::FMax => {
                let pfx = match elem {
                    VecElem::F32 => None,
                    VecElem::F64 => Some(0x66),
                    _ => return None,
                };
                let opc = match op {
                    VecBinOp::FAdd => 0x58,
                    VecBinOp::FSub => 0x5C,
                    VecBinOp::FMul => 0x59,
                    VecBinOp::FDiv => 0x5E,
                    VecBinOp::FMin => 0x5D,
                    VecBinOp::FMax => 0x5F,
                    _ => unreachable!(),
                };
                self.emit_sse_rr(pfx, None, opc, d, eff_r);
            }
            // Never created for x86-64: `vectorize::target::supports` does not offer them.
            _ => return None,
        }
        Some(())
    }

    fn emit_vec_un(&mut self, d: u8, elem: VecElem, op: VecUnOp, s: u8) -> Option<()> {
        // Read `s` directly into `pshufd` before `movaps d, s` on I64 `Abs`/`SShrImm` to avoid RAW stall!
        if elem == VecElem::I64 && op == VecUnOp::Abs {
            self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), s);
            self.b(0xF5);
            if d != s {
                self.emit_movaps_rr(d, s);
            }
            self.b(0x66);
            self.rex(false, 0, 0, self.sx(), false);
            self.slice(&[0x0F, 0x72]); // psrad xmm15, 31
            self.modrm_rr(4, self.sx());
            self.b(31);
            self.emit_sse_rr(Some(0x66), None, 0xEF, d, self.sx()); // pxor d, xmm15
            self.emit_sse_rr(Some(0x66), None, 0xFB, d, self.sx()); // psubq d, xmm15
            return Some(());
        }
        if elem == VecElem::I64
            && let VecUnOp::SShrImm(amt) = op
        {
            let a = amt & 63;
            if a > 0 {
                self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), s); // pshufd xmm15, s, 0xF5
                self.b(0xF5);
            }
            if d != s {
                self.emit_movaps_rr(d, s);
            }
            if a > 0 {
                self.b(0x66);
                self.rex(false, 0, 0, self.sx(), false);
                self.slice(&[0x0F, 0x72]); // psrad xmm15, 31
                self.modrm_rr(4, self.sx());
                self.b(31);
                self.b(0x66);
                self.rex(false, 0, 0, self.sx(), false);
                self.slice(&[0x0F, 0x73]); // psllq xmm15, 64 - a
                self.modrm_rr(6, self.sx());
                self.b(64 - a);
                self.b(0x66);
                self.rex(false, 0, 0, d, false);
                self.slice(&[0x0F, 0x73]); // psrlq d, a
                self.modrm_rr(2, d);
                self.b(a);
                self.emit_sse_rr(Some(0x66), None, 0xEB, d, self.sx()); // por d, xmm15
            }
            return Some(());
        }
        if d != s {
            self.emit_movaps_rr(d, s);
        }
        match op {
            VecUnOp::Not => {
                self.emit_sse_rr(Some(0x66), None, 0x76, self.sx(), self.sx()); // pcmpeqd xmm15, xmm15 (all-1s)
                self.emit_sse_rr(Some(0x66), None, 0xEF, d, self.sx()); // pxor d, xmm15
            }
            VecUnOp::Neg => match elem {
                VecElem::I8 | VecElem::I16 | VecElem::I32 | VecElem::I64 => {
                    self.emit_sse_rr(Some(0x66), None, 0xEF, self.sx(), self.sx()); // pxor xmm15, xmm15
                    let opc = match elem {
                        VecElem::I8 => 0xF8,
                        VecElem::I16 => 0xF9,
                        VecElem::I32 => 0xFA,
                        VecElem::I64 => 0xFB,
                        _ => unreachable!(),
                    };
                    self.emit_sse_rr(Some(0x66), None, opc, self.sx(), d);
                    self.emit_movaps_rr(d, self.sx());
                }
                VecElem::F32 => {
                    self.emit_mov_imm(false, self.sg(), 0x8000_0000);
                    self.emit_mov_gpr_xmm(false, self.sx(), self.sg(), true);
                    self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), self.sx());
                    self.b(0);
                    self.emit_sse_rr(None, None, 0x57, d, self.sx()); // xorps
                }
                VecElem::F64 => {
                    self.emit_mov_imm(true, self.sg(), 0x8000_0000_0000_0000);
                    self.emit_mov_gpr_xmm(true, self.sx(), self.sg(), true);
                    self.emit_sse_rr(Some(0x66), None, 0x6C, self.sx(), self.sx());
                    self.emit_sse_rr(Some(0x66), None, 0x57, d, self.sx()); // xorpd
                }
            },
            VecUnOp::Abs => match elem {
                VecElem::I8 => self.emit_sse_rr(Some(0x66), Some(0x38), 0x1C, d, d), // pabsb
                VecElem::I16 => self.emit_sse_rr(Some(0x66), Some(0x38), 0x1D, d, d), // pabsw
                VecElem::I32 => self.emit_sse_rr(Some(0x66), Some(0x38), 0x1E, d, d), // pabsd
                VecElem::I64 => {
                    // Pure SSE2 64-bit `abs`: sign-mask = `psrad(pshufd(d, 0xF5), 31)`; `abs = (d ^ m) - m`.
                    self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), d);
                    self.b(0xF5);
                    self.b(0x66);
                    self.rex(false, 0, 0, self.sx(), false);
                    self.slice(&[0x0F, 0x72]); // psrad xmm15, 31
                    self.modrm_rr(4, self.sx());
                    self.b(31);
                    self.emit_sse_rr(Some(0x66), None, 0xEF, d, self.sx()); // pxor d, xmm15
                    self.emit_sse_rr(Some(0x66), None, 0xFB, d, self.sx()); // psubq d, xmm15
                }
                VecElem::F32 => {
                    self.emit_mov_imm(false, self.sg(), 0x7FFF_FFFF);
                    self.emit_mov_gpr_xmm(false, self.sx(), self.sg(), true);
                    self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), self.sx());
                    self.b(0);
                    self.emit_sse_rr(None, None, 0x54, d, self.sx()); // andps
                }
                VecElem::F64 => {
                    self.emit_mov_imm(true, self.sg(), 0x7FFF_FFFF_FFFF_FFFF);
                    self.emit_mov_gpr_xmm(true, self.sx(), self.sg(), true);
                    self.emit_sse_rr(Some(0x66), None, 0x6C, self.sx(), self.sx());
                    self.emit_sse_rr(Some(0x66), None, 0x54, d, self.sx()); // andpd
                }
            },
            VecUnOp::ShlImm(amt) => match elem {
                VecElem::I8 => {
                    if amt >= 8 {
                        self.emit_sse_rr(Some(0x66), None, 0xEF, d, d); // pxor d, d
                    } else if amt > 0 {
                        // Pure baseline SSE2 byte shift left: `psllw d, amt` + clear low `amt` bleed bits per byte.
                        self.b(0x66);
                        self.rex(false, 0, 0, d, false);
                        self.slice(&[0x0F, 0x71]); // psllw d, amt
                        self.modrm_rr(6, d);
                        self.b(amt);
                        let mask32 = ((0xFFu8 << amt) as u32) * 0x0101_0101;
                        self.emit_mov_imm(false, self.sg(), mask32 as u64);
                        self.emit_mov_gpr_xmm(false, self.sx(), self.sg(), true);
                        self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), self.sx()); // pshufd xmm15, xmm15, 0
                        self.b(0);
                        self.emit_sse_rr(Some(0x66), None, 0xDB, d, self.sx()); // pand d, xmm15
                    }
                }
                VecElem::I16 | VecElem::I32 | VecElem::I64 => {
                    let opc = match elem {
                        VecElem::I16 => 0x71,
                        VecElem::I32 => 0x72,
                        VecElem::I64 => 0x73,
                        _ => unreachable!(),
                    };
                    self.b(0x66);
                    self.rex(false, 0, 0, d, false);
                    self.slice(&[0x0F, opc]);
                    self.modrm_rr(6, d);
                    self.b(amt);
                }
                _ => return None,
            },
            VecUnOp::UShrImm(amt) => match elem {
                VecElem::I8 => {
                    if amt >= 8 {
                        self.emit_sse_rr(Some(0x66), None, 0xEF, d, d); // pxor d, d
                    } else if amt > 0 {
                        // Pure baseline SSE2 logical byte shift right: `psrlw d, amt` + clear high `amt` bleed bits per byte.
                        self.b(0x66);
                        self.rex(false, 0, 0, d, false);
                        self.slice(&[0x0F, 0x71]); // psrlw d, amt
                        self.modrm_rr(2, d);
                        self.b(amt);
                        let mask32 = ((0xFFu8 >> amt) as u32) * 0x0101_0101;
                        self.emit_mov_imm(false, self.sg(), mask32 as u64);
                        self.emit_mov_gpr_xmm(false, self.sx(), self.sg(), true);
                        self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), self.sx()); // pshufd xmm15, xmm15, 0
                        self.b(0);
                        self.emit_sse_rr(Some(0x66), None, 0xDB, d, self.sx()); // pand d, xmm15
                    }
                }
                VecElem::I16 | VecElem::I32 | VecElem::I64 => {
                    let opc = match elem {
                        VecElem::I16 => 0x71,
                        VecElem::I32 => 0x72,
                        VecElem::I64 => 0x73,
                        _ => unreachable!(),
                    };
                    self.b(0x66);
                    self.rex(false, 0, 0, d, false);
                    self.slice(&[0x0F, opc]);
                    self.modrm_rr(2, d);
                    self.b(amt);
                }
                _ => return None,
            },
            VecUnOp::SShrImm(amt) => match elem {
                VecElem::I8 => {
                    if amt > 0 {
                        // Pure baseline SSE2 arithmetic byte shift right: unsigned byte shift by `a = amt.min(7)`,
                        // then sign-extend from bit `7 - a` via `(u ^ sb) - sb` where `sb = 0x80 >> a`.
                        let a = amt.min(7);
                        self.b(0x66);
                        self.rex(false, 0, 0, d, false);
                        self.slice(&[0x0F, 0x71]); // psrlw d, a
                        self.modrm_rr(2, d);
                        self.b(a);
                        let mask32 = ((0xFFu8 >> a) as u32) * 0x0101_0101;
                        self.emit_mov_imm(false, self.sg(), mask32 as u64);
                        self.emit_mov_gpr_xmm(false, self.sx(), self.sg(), true);
                        self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), self.sx()); // pshufd xmm15, xmm15, 0
                        self.b(0);
                        self.emit_sse_rr(Some(0x66), None, 0xDB, d, self.sx()); // pand d, xmm15
                        let sign32 = ((0x80u8 >> a) as u32) * 0x0101_0101;
                        self.emit_mov_imm(false, self.sg(), sign32 as u64);
                        self.emit_mov_gpr_xmm(false, self.sx(), self.sg(), true);
                        self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), self.sx()); // pshufd xmm15, xmm15, 0
                        self.b(0);
                        self.emit_sse_rr(Some(0x66), None, 0xEF, d, self.sx()); // pxor d, xmm15
                        self.emit_sse_rr(Some(0x66), None, 0xF8, d, self.sx()); // psubb d, xmm15
                    }
                }
                VecElem::I16 | VecElem::I32 => {
                    let opc = if elem == VecElem::I16 { 0x71 } else { 0x72 };
                    self.b(0x66);
                    self.rex(false, 0, 0, d, false);
                    self.slice(&[0x0F, opc]);
                    self.modrm_rr(4, d);
                    self.b(amt);
                }
                VecElem::I64 => {
                    let a = amt & 63;
                    if a > 0 {
                        // Pure SSE2 64-bit arithmetic right shift: `(d >>u a) | (sign_mask << (64 - a))`.
                        self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), d); // pshufd xmm15, d, 0xF5
                        self.b(0xF5);
                        self.b(0x66);
                        self.rex(false, 0, 0, self.sx(), false);
                        self.slice(&[0x0F, 0x72]); // psrad xmm15, 31
                        self.modrm_rr(4, self.sx());
                        self.b(31);
                        self.b(0x66);
                        self.rex(false, 0, 0, self.sx(), false);
                        self.slice(&[0x0F, 0x73]); // psllq xmm15, 64 - a
                        self.modrm_rr(6, self.sx());
                        self.b(64 - a);
                        self.b(0x66);
                        self.rex(false, 0, 0, d, false);
                        self.slice(&[0x0F, 0x73]); // psrlq d, a
                        self.modrm_rr(2, d);
                        self.b(a);
                        self.emit_sse_rr(Some(0x66), None, 0xEB, d, self.sx()); // por d, xmm15
                    }
                }
                _ => return None,
            },
            VecUnOp::ExtLoU | VecUnOp::ExtHiU => {
                let opc = match (op, elem) {
                    (VecUnOp::ExtLoU, VecElem::I8) => 0x60,  // punpcklbw
                    (VecUnOp::ExtLoU, VecElem::I16) => 0x61, // punpcklwd
                    (VecUnOp::ExtLoU, VecElem::I32) => 0x62, // punpckldq
                    (VecUnOp::ExtHiU, VecElem::I8) => 0x68,  // punpckhbw
                    (VecUnOp::ExtHiU, VecElem::I16) => 0x69, // punpckhwd
                    (VecUnOp::ExtHiU, VecElem::I32) => 0x6A, // punpckhdq
                    _ => return None,
                };
                self.emit_sse_rr(Some(0x66), None, 0xEF, self.sx(), self.sx()); // pxor xmm15, xmm15
                self.emit_sse_rr(Some(0x66), None, opc, d, self.sx());
            }
            VecUnOp::ExtLoS | VecUnOp::ExtHiS => match elem {
                VecElem::I8 => {
                    let unpck = if op == VecUnOp::ExtLoS { 0x60 } else { 0x68 };
                    self.emit_sse_rr(Some(0x66), None, unpck, d, d); // punpck{l,h}bw d, d
                    self.b(0x66);
                    self.rex(false, 0, 0, d, false);
                    self.slice(&[0x0F, 0x71]); // psraw d, 8
                    self.modrm_rr(4, d);
                    self.b(8);
                }
                VecElem::I16 => {
                    let unpck = if op == VecUnOp::ExtLoS { 0x61 } else { 0x69 };
                    self.emit_sse_rr(Some(0x66), None, unpck, d, d); // punpck{l,h}wd d, d
                    self.b(0x66);
                    self.rex(false, 0, 0, d, false);
                    self.slice(&[0x0F, 0x72]); // psrad d, 16
                    self.modrm_rr(4, d);
                    self.b(16);
                }
                VecElem::I32 => {
                    let unpck = if op == VecUnOp::ExtLoS { 0x62 } else { 0x6A };
                    self.emit_movaps_rr(self.sx(), d);
                    self.b(0x66);
                    self.rex(false, 0, 0, self.sx(), false);
                    self.slice(&[0x0F, 0x72]); // psrad xmm15, 31
                    self.modrm_rr(4, self.sx());
                    self.b(31);
                    self.emit_sse_rr(Some(0x66), None, unpck, d, self.sx()); // punpck{l,h}dq d, xmm15
                }
                _ => return None,
            },
            // Never created for x86-64: `vectorize::target::supports` does not offer them.
            _ => return None,
        }
        Some(())
    }

    fn emit_vec_insert_in_place(&mut self, has_sse41: bool, d: u8, elem: VecElem, lane: u8, s: u8) -> Option<()> {
        match elem {
            VecElem::I8 => {
                // SSE4.1 `pinsrb d, s32, lane` (`66 0F 3A 20 /r ib`).
                self.b(0x66);
                self.rex(false, d, 0, s, false);
                self.slice(&[0x0F, 0x3A, 0x20]);
                self.modrm_rr(d, s);
                self.b(lane & 15);
            }
            VecElem::I16 => {
                // SSE2 `pinsrw d, s32, lane` (`66 0F C4 /r ib`).
                self.b(0x66);
                self.rex(false, d, 0, s, false);
                self.slice(&[0x0F, 0xC4]);
                self.modrm_rr(d, s);
                self.b(lane & 7);
            }
            VecElem::I32 => {
                // SSE4.1 `pinsrd d, s32, lane` (`66 0F 3A 22 /r ib`).
                self.b(0x66);
                self.rex(false, d, 0, s, false);
                self.slice(&[0x0F, 0x3A, 0x22]);
                self.modrm_rr(d, s);
                self.b(lane & 3);
            }
            VecElem::I64 => {
                if has_sse41 {
                    // SSE4.1 `pinsrq d, s64, lane` (`66 REX.W 0F 3A 22 /r ib`).
                    self.b(0x66);
                    self.rex(true, d, 0, s, false);
                    self.slice(&[0x0F, 0x3A, 0x22]);
                    self.modrm_rr(d, s);
                    self.b(lane & 1);
                } else {
                    // Pure baseline SSE2: `movq xmm15, s64` + `movsd d, xmm15` (lane 0) or `punpcklqdq d, xmm15` (lane 1)!
                    self.emit_mov_gpr_xmm(true, self.sx(), s, true);
                    if (lane & 1) == 0 {
                        self.emit_sse_rr(Some(0xF2), None, 0x10, d, self.sx()); // movsd d, xmm15
                    } else {
                        self.emit_sse_rr(Some(0x66), None, 0x6C, d, self.sx()); // punpcklqdq d, xmm15
                    }
                }
            }
            VecElem::F32 => {
                // SSE4.1 `insertps d, s, (lane << 4)` (`66 0F 3A 21 /r ib`).
                self.b(0x66);
                self.rex(false, d, 0, s, false);
                self.slice(&[0x0F, 0x3A, 0x21]);
                self.modrm_rr(d, s);
                self.b((lane & 3) << 4);
            }
            VecElem::F64 => {
                // SSE2 `movsd d, s` (lane 0) or `unpcklpd d, s` (lane 1).
                if (lane & 1) == 0 {
                    self.emit_sse_rr(Some(0xF2), None, 0x10, d, s);
                } else {
                    self.emit_sse_rr(Some(0x66), None, 0x14, d, s);
                }
            }
        }
        Some(())
    }

    /// Fused `Mov(tmp, c); VecUn(I64, SShrImm(a), tmp); VecUn(I64, Abs, c)` (or swapped order): computes the 64-bit
    /// sign mask `psrad(pshufd(c, 0xF5), 31)` ONCE in `SCRATCH_XMM` and reuses it for BOTH `abs` and `sshr`!
    fn emit_fused_i64_abs_and_sshr(&mut self, abs_r: u8, shr_r: u8, src_r: u8, amt: u8) {
        let a = amt & 63;
        self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), src_r); // pshufd xmm15, src, 0xF5
        self.b(0xF5);
        if abs_r != src_r {
            self.emit_movaps_rr(abs_r, src_r);
        }
        if shr_r != src_r {
            self.emit_movaps_rr(shr_r, src_r);
        }
        self.b(0x66);
        self.rex(false, 0, 0, self.sx(), false);
        self.slice(&[0x0F, 0x72]); // psrad xmm15, 31
        self.modrm_rr(4, self.sx());
        self.b(31);
        self.emit_sse_rr(Some(0x66), None, 0xEF, abs_r, self.sx()); // pxor abs_r, xmm15
        self.emit_sse_rr(Some(0x66), None, 0xFB, abs_r, self.sx()); // psubq abs_r, xmm15
        if a > 0 {
            self.b(0x66);
            self.rex(false, 0, 0, self.sx(), false);
            self.slice(&[0x0F, 0x73]); // psllq xmm15, 64 - a
            self.modrm_rr(6, self.sx());
            self.b(64 - a);
            self.b(0x66);
            self.rex(false, 0, 0, shr_r, false);
            self.slice(&[0x0F, 0x73]); // psrlq shr_r, a
            self.modrm_rr(2, shr_r);
            self.b(a);
            self.emit_sse_rr(Some(0x66), None, 0xEB, shr_r, self.sx()); // por shr_r, xmm15
        }
    }

    fn emit_vec_reduce_add(&mut self, d: u8, elem: VecElem, v: u8) -> Option<()> {
        match elem {
            VecElem::I64 => {
                self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), v); // pshufd xmm15, v, 0xEE
                self.b(0xEE);
                self.emit_sse_rr(Some(0x66), None, 0xD4, self.sx(), v); // paddq xmm15, v
                self.emit_mov_gpr_xmm(true, self.sx(), d, false);
            }
            VecElem::I32 => {
                self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), v); // pshufd xmm15, v, 0xEE
                self.b(0xEE);
                self.emit_sse_rr(Some(0x66), None, 0xFE, self.sx(), v); // paddd xmm15, v
                self.emit_mov_gpr_xmm(true, self.sx(), self.sg(), false);
                self.emit_mov_rr(false, d, self.sg());
                self.emit_shift_imm(true, X64ShiftOp::Shr, self.sg(), 32);
                self.emit_alu_rr(false, X64AluOp::Add, d, self.sg());
            }
            VecElem::I16 => {
                self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), v);
                self.b(0xEE);
                self.emit_sse_rr(Some(0x66), None, 0xFD, self.sx(), v); // paddw
                self.emit_mov_gpr_xmm(true, self.sx(), self.sg(), false);
                self.emit_mov_rr(false, d, self.sg());
                for _ in 0..3 {
                    self.emit_shift_imm(true, X64ShiftOp::Shr, self.sg(), 16);
                    self.emit_alu_rr(false, X64AluOp::Add, d, self.sg());
                }
                self.emit_movzx16(d, d);
            }
            VecElem::I8 => {
                self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), v);
                self.b(0xEE);
                self.emit_sse_rr(Some(0x66), None, 0xFC, self.sx(), v); // paddb
                self.emit_mov_gpr_xmm(true, self.sx(), self.sg(), false);
                self.emit_mov_rr(false, d, self.sg());
                for _ in 0..7 {
                    self.emit_shift_imm(true, X64ShiftOp::Shr, self.sg(), 8);
                    self.emit_alu_rr(false, X64AluOp::Add, d, self.sg());
                }
                self.emit_movzx8(d, d);
            }
            VecElem::F64 => {
                self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), v); // high f64 -> low
                self.b(0xEE);
                if d != v {
                    self.emit_movaps_rr(d, v);
                }
                self.emit_sse_rr(Some(0xF2), None, 0x58, d, self.sx()); // addsd d, xmm15
            }
            VecElem::F32 => {
                self.emit_sse_rr(Some(0x66), None, 0x70, self.sx(), v); // [2, 3, 2, 3]
                self.b(0xEE);
                self.emit_sse_rr(None, None, 0x58, self.sx(), v); // addps -> [0+2, 1+3, ...]
                self.emit_sse_rr(Some(0x66), None, 0x70, d, self.sx()); // [1+3, ...]
                self.b(0x55);
                self.emit_sse_rr(Some(0xF3), None, 0x58, d, self.sx()); // addss d, xmm15
            }
        }
        Some(())
    }
}

/// True if `inst` writes ZERO callee-saved GPRs (`rbx, rbp, r12..r15`), reads only caller-saved GPRs or read-only
/// pinned `I-02` entry GPRs (`pinned_read_mask`), touches ZERO stack/RSP/RBP memory, and CANNOT call, trap, or unwind —
/// safe to execute BEFORE the function prologue (x86_64 entry shrink-wrapping!).
fn inst_is_prologue_free_x64(inst: &X64Inst, pinned_read_mask: u16) -> bool {
    let dst_ok = |r: X64Reg| r.is_phys() && !matches!(r.phys_num(), 3 | 4 | 5 | 12..=15);
    let src_ok = |r: X64Reg| {
        r.is_phys()
            && (!matches!(r.phys_num(), 3 | 4 | 5 | 12..=15)
                || (pinned_read_mask & (1u16 << r.phys_num())) != 0)
    };
    let mem_ok = |m: &X64Mem| match *m {
        X64Mem::BaseDisp { base, .. } => src_ok(base),
        X64Mem::Sib { base, idx, .. } => src_ok(base) && src_ok(idx),
        X64Mem::TlsLocalExec { .. } => true,
        X64Mem::Slot { .. } | X64Mem::Spill { .. } | X64Mem::StackParam { .. } | X64Mem::StackArg { .. } => false,
    };
    match inst {
        X64Inst::Nop | X64Inst::Jmp(_) | X64Inst::Jcc { .. } | X64Inst::JmpFcc { .. } | X64Inst::Ret { .. } => true,
        X64Inst::Mov { dst, src, class } => match class {
            X64RegClass::Gpr => dst_ok(*dst) && src_ok(*src),
            X64RegClass::Xmm => dst.is_phys() && src.is_phys(),
        },
        X64Inst::MovImm { dst, .. }
        | X64Inst::GlobalAddr { dst, .. }
        | X64Inst::TlsAddr { dst, .. }
        | X64Inst::SetCc { dst, .. }
        | X64Inst::SetFcc { dst, .. } => dst_ok(*dst),
        X64Inst::Lea { dst, mem } => dst_ok(*dst) && mem_ok(mem),
        X64Inst::Alu { dst, lhs, rhs, .. }
        | X64Inst::Andn { dst, not_lhs: lhs, rhs, .. }
        | X64Inst::BmiShift { dst, lhs, rhs, .. }
        | X64Inst::ShldShrdImm { dst, lhs, src: rhs, .. }
        | X64Inst::AdcSbb { dst, lhs, rhs, .. } => {
            dst_ok(*dst) && src_ok(*lhs) && src_ok(*rhs)
        }
        X64Inst::AluImm { dst, lhs, .. }
        | X64Inst::AdcSbbImm { dst, lhs, .. }
        | X64Inst::ShiftImm { dst, lhs, .. }
        | X64Inst::ShiftCl { dst, lhs, .. }
        | X64Inst::Rorx { dst, src: lhs, .. } => dst_ok(*dst) && src_ok(*lhs),
        X64Inst::AluMem { dst, lhs, mem, .. } | X64Inst::ImulMem { dst, lhs, mem, .. } => {
            dst_ok(*dst) && src_ok(*lhs) && mem_ok(mem)
        }
        X64Inst::ImulMemImm { dst, mem, .. } => dst_ok(*dst) && mem_ok(mem),
        X64Inst::AluToMem { mem, src, .. } => src_ok(*src) && mem_ok(mem),
        X64Inst::AluToMemImm { mem, .. } | X64Inst::Prefetch { mem, .. } => mem_ok(mem),
        X64Inst::Imul { dst, lhs, rhs, .. } => dst_ok(*dst) && src_ok(*lhs) && src_ok(*rhs),
        X64Inst::Bzhi { dst, src, idx, .. } => dst_ok(*dst) && src_ok(*src) && src_ok(*idx),
        X64Inst::Mulx { dst_hi, dst_lo, rhs, .. } => {
            dst_ok(*dst_hi) && dst_lo.is_none_or(dst_ok) && src_ok(*rhs)
        }
        X64Inst::ImulImm { dst, src, .. }
        | X64Inst::Unary { dst, src, .. }
        | X64Inst::Extend { dst, src, .. } => dst_ok(*dst) && src_ok(*src),
        X64Inst::Cmp { lhs, rhs, .. }
        | X64Inst::Test { lhs, rhs, .. }
        | X64Inst::Bt { lhs, bit: rhs, .. } => src_ok(*lhs) && src_ok(*rhs),
        X64Inst::CmpImm { lhs, .. }
        | X64Inst::CmpImm8 { lhs, .. }
        | X64Inst::TestImm { lhs, .. }
        | X64Inst::BtImm { lhs, .. } => src_ok(*lhs),
        X64Inst::CmpMem { lhs, mem, .. } => src_ok(*lhs) && mem_ok(mem),
        X64Inst::CmpMemImm { mem, .. } | X64Inst::TestMemImm { mem, .. } | X64Inst::StoreImm { mem, .. } => {
            mem_ok(mem)
        }
        X64Inst::CMov { dst, fval, tval, .. } => dst_ok(*dst) && src_ok(*fval) && src_ok(*tval),
        X64Inst::CMovMem { dst, fval, mem, .. } => dst_ok(*dst) && src_ok(*fval) && mem_ok(mem),
        // All 16 XMM registers are caller-saved on SysV AMD64 -> pure float/SIMD ops never require a prologue!
        X64Inst::FltBin { .. }
        | X64Inst::Fma { .. }
        | X64Inst::FltMinMax { .. }
        | X64Inst::FltUn { .. }
        | X64Inst::UComi { .. }
        | X64Inst::FpCvt { .. }
        | X64Inst::VecConst { .. }
        | X64Inst::VecBin { .. }
        | X64Inst::VecUn { .. }
        | X64Inst::VecBsl { .. }
        | X64Inst::VecBlendv { .. }
        | X64Inst::VecTbl { .. }
        | X64Inst::VecUnpackLo64 { .. }
        | X64Inst::PTest { .. } => true,
        X64Inst::FltBinMem { mem, .. }
        | X64Inst::FltMinMaxMem { mem, .. }
        | X64Inst::UComiMem { mem, .. }
        | X64Inst::VecBinMem { mem, .. } => mem_ok(mem),
        X64Inst::IntToFlt { src, .. } | X64Inst::MovGprXmm { src, to_xmm: true, .. } => src_ok(*src),
        X64Inst::FltToInt { dst, .. }
        | X64Inst::MovGprXmm { dst, to_xmm: false, .. }
        | X64Inst::VecAnyTrue { dst, .. }
        | X64Inst::VecFirstTrue { dst, .. } => dst_ok(*dst),
        X64Inst::VecSplat { elem, src, .. } => {
            matches!(elem, VecElem::F32 | VecElem::F64) || src_ok(*src)
        }
        X64Inst::VecExtract { dst, elem, .. } | X64Inst::VecReduceAdd { dst, elem, .. } => {
            matches!(elem, VecElem::F32 | VecElem::F64) || dst_ok(*dst)
        }
        X64Inst::VecInsert { elem, val, .. } => {
            matches!(elem, VecElem::F32 | VecElem::F64) || src_ok(*val)
        }
        X64Inst::JmpTable { idx, tmp, .. } => src_ok(*idx) && (!tmp.is_phys() || dst_ok(*tmp)),
        X64Inst::Load { dst, size, mem } => {
            mem_ok(mem) && (size.class() == X64RegClass::Xmm || dst_ok(*dst))
        }
        X64Inst::Store { src, size, mem } => {
            mem_ok(mem) && (size.class() == X64RegClass::Xmm || src_ok(*src))
        }
        X64Inst::TailCall { target, .. } => match *target {
            X64CallTarget::Direct(_) | X64CallTarget::Ext(_) => true,
            X64CallTarget::Indirect(reg) => src_ok(reg),
            X64CallTarget::Tlv(_) | X64CallTarget::TlsDesc(_) => false,
        },
        _ => false,
    }
}

/// Shrink-wrapping plan over the x86_64 CFG: `framed[bi]` is `true` for blocks that execute inside the
/// stack frame (after a prologue), and `prologue_entries` marks the exact boundary blocks where `emit_prologue` runs.
/// Blocks with `!framed[bi]` execute BEFORE any prologue (bare `ret` / bare tail `jmp` with zero `push`/`pop`!).
struct ShrinkWrapPlan {
    framed: Vec<bool>,
    prologue_entries: Vec<bool>,
}

/// Generalized CFG shrink-wrapping on x86_64:
/// - Marks every block needing a frame (any `Call`, `TlsAddr`, stack/slot/spill/param access, callee-saved GPR,
///   or landing pad) and forward-closes `framed` across all outgoing CFG edges.
/// - If `bb0` is NOT framed (`!framed[0]`), finds all boundary blocks `v` (`framed[v]` entered from `!framed[u]`).
/// - Succeeds iff every boundary block has ZERO incoming edges from inside `framed` (so prologue executes at most once
///   on every dynamic path!) and `1 <= entries <= 2` (zero code bloat; covers cold-only-call leaves, 1-guard & 2-guard
///   early returns, AND fast-path tail calls!).
fn detect_shrink_wrap_x64(mf: &X64Func) -> Option<ShrinkWrapPlan> {
    let has_prologue = mf.has_fp || mf.saved_gpr_mask != 0 || mf.frame_bytes > 0;
    let nb = mf.blocks.len();
    if !has_prologue || nb < 2 || mf.blocks[0].is_cold || mf.blocks[0].insts.is_empty() {
        return None;
    }

    let mut saved_phys_mask = 0u16;
    for (bit, &reg) in CALLEE_SAVED_GPRS.iter().enumerate() {
        if (mf.saved_gpr_mask & (1u16 << bit)) != 0 {
            saved_phys_mask |= 1u16 << reg;
        }
    }
    let pinned_read_mask = mf.pinned_entry_gpr_mask & !saved_phys_mask;

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];
    let mut framed = vec![false; nb];
    let mut any_non_empty = false;
    for (bi, blk) in mf.blocks.iter().enumerate() {
        if blk.insts.is_empty() {
            continue;
        }
        any_non_empty = true;
        let mut falls = true;
        for inst in &blk.insts {
            if !inst_is_prologue_free_x64(inst, pinned_read_mask) {
                framed[bi] = true;
            }
            match inst {
                X64Inst::Jmp(t) => {
                    if (*t as usize) < nb {
                        succs[bi].push(*t as usize);
                    }
                    falls = false;
                }
                X64Inst::Jcc { target: t, .. } | X64Inst::JmpFcc { target: t, .. } => {
                    if (*t as usize) < nb {
                        succs[bi].push(*t as usize);
                    }
                }
                X64Inst::JmpTable { targets, .. } => {
                    for &t in targets {
                        if (t as usize) < nb {
                            succs[bi].push(t as usize);
                        }
                    }
                    falls = false;
                }
                X64Inst::Call { lpad: Some(lp), .. } => {
                    if (*lp as usize) < nb {
                        framed[*lp as usize] = true;
                        succs[bi].push(*lp as usize);
                    }
                }
                X64Inst::Ret { .. } | X64Inst::TailCall { .. } | X64Inst::Trap => {
                    falls = false;
                }
                _ => {}
            }
        }
        if falls
            && let Some(nxt) = ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty())
        {
            succs[bi].push(nxt);
        }
    }
    if !any_non_empty || framed[0] {
        return None;
    }

    // Forward-close `framed`: every block reachable from a framed block executes inside the frame.
    let mut wl: Vec<usize> = (0..nb).filter(|&b| framed[b]).collect();
    while let Some(u) = wl.pop() {
        for &v in &succs[u] {
            if !framed[v] {
                framed[v] = true;
                wl.push(v);
            }
        }
    }
    if framed[0] {
        return None;
    }

    // Identify boundary entries (`!framed[u] -> framed[v]`) and reject if any entry is also reachable from `framed`.
    let mut prologue_entries = vec![false; nb];
    let mut framed_has_pred_from_framed = vec![false; nb];
    for u in 0..nb {
        for &v in &succs[u] {
            if !framed[u] && framed[v] {
                prologue_entries[v] = true;
            } else if framed[u] && framed[v] {
                framed_has_pred_from_framed[v] = true;
            }
        }
    }
    let mut n_entries = 0usize;
    for b in 0..nb {
        if prologue_entries[b] {
            if framed_has_pred_from_framed[b] {
                return None;
            }
            n_entries += 1;
        }
    }
    if n_entries > 2 {
        return None;
    }
    // Must actually save a prologue on at least one `!framed` exit (`Ret` or `TailCall`)!
    let has_fast_exit = (0..nb).any(|b| {
        !framed[b]
            && matches!(mf.blocks[b].insts.last(), Some(X64Inst::Ret { .. } | X64Inst::TailCall { .. }))
    });
    if !has_fast_exit {
        return None;
    }
    Some(ShrinkWrapPlan { framed, prologue_entries })
}

/// Exact encoded byte length of `emit_epilogue(mf) + ret` for shared-epilogue profitability gating.
fn epilogue_byte_len(mf: &X64Func) -> usize {
    let mut n = 1usize; // `ret` (`0xC3`)
    if mf.frame_bytes > 0 {
        n += if mf.frame_bytes <= 127 { 4 } else { 7 }; // `add rsp, imm8/imm32`
    }
    for bit in 0..CALLEE_SAVED_GPRS.len() {
        if (mf.saved_gpr_mask & (1 << bit)) != 0 {
            n += if CALLEE_SAVED_GPRS[bit] >= 8 { 2 } else { 1 };
        }
    }
    if mf.has_fp {
        n += 1; // `pop rbp`
    }
    n
}

/// Emits a register-allocated, peepholed [`X64Func`] into raw x86_64 machine code + relocs + unwind metadata.
pub fn emit_fn(mf: &X64Func) -> Option<X64CompiledFn> {
    emit_fn_with_cold_split(mf, false)
}

/// Like [`emit_fn`], optionally emitting an inline [`X64_COLD_SPLIT_NOP`] + [`X64_COLD_SPLIT_MAGIC2`] boundary header
/// between hot basic blocks and a splittable cold/landing-pad suffix so the Linux ELF64 linker can split the cold tail
/// directly into `.text.cold` while keeping unsplit code 100% executable.
pub fn emit_fn_with_cold_split(mf: &X64Func, allow_cold_split: bool) -> Option<X64CompiledFn> {
    if mf.blocks.is_empty() {
        return None;
    }

    let shrink_wrap = detect_shrink_wrap_x64(mf);

    // Shared hot epilogue planning: when `epilogue_byte_len >= 6` and >= 2 framed `Ret` sites exist,
    // emit the full epilogue inline at the primary hot `Ret` site (zero extra branches on the hottest return!)
    // and emit a tiny 2-byte `jmp rel8` (or 5-byte `jmp rel32`) at every secondary/cold `Ret` site!
    let shared_epi_canon: Option<(usize, usize)> = if epilogue_byte_len(mf) >= 6 {
        let mut first_hot: Option<(usize, usize)> = None;
        let mut first_any: Option<(usize, usize)> = None;
        let mut count = 0usize;
        for (bi, blk) in mf.blocks.iter().enumerate() {
            if shrink_wrap.as_ref().is_some_and(|sw| !sw.framed[bi]) {
                continue;
            }
            for (ii, inst) in blk.insts.iter().enumerate() {
                if matches!(inst, X64Inst::Ret { .. }) {
                    count += 1;
                    if first_any.is_none() {
                        first_any = Some((bi, ii));
                    }
                    if !blk.is_cold && first_hot.is_none() {
                        first_hot = Some((bi, ii));
                    }
                }
            }
        }
        if count >= 2 { first_hot.or(first_any) } else { None }
    } else {
        None
    };
    let shared_epi_bb = mf.blocks.len() as u32;

    // Plan basic-block `.text.cold` tail split (Linux ELF64 only; 0 bytes emitted on macOS/Rosetta 2).
    let split_plan: Option<(usize, usize)> = if allow_cold_split && shrink_wrap.is_none() && mf.blocks.len() >= 2 {
        let nb = mf.blocks.len();
        let mut has_unsupported = false;
        let mut is_lpad = vec![false; nb];
        for blk in &mf.blocks {
            for inst in &blk.insts {
                match *inst {
                    X64Inst::JmpTable { .. } | X64Inst::FltToInt { .. } => {
                        has_unsupported = true;
                        break;
                    }
                    X64Inst::Call { lpad: Some(lp), .. } if (lp as usize) < nb => {
                        is_lpad[lp as usize] = true;
                    }
                    _ => {}
                }
            }
            if has_unsupported {
                break;
            }
        }
        if has_unsupported {
            None
        } else {
            // Find the longest trailing suffix of non-loop cold / landing-pad / empty blocks starting at `k > 0`.
            let mut k = nb;
            while k > 1 {
                let b = &mf.blocks[k - 1];
                if (b.is_cold && b.loop_depth == 0) || is_lpad[k - 1] || b.insts.is_empty() {
                    k -= 1;
                } else {
                    break;
                }
            }
            if k < nb {
                let hot_insts: usize = mf.blocks[..k].iter().map(|b| b.insts.len()).sum();
                let cold_insts: usize = mf.blocks[k..].iter().map(|b| b.insts.len()).sum();
                let hot_ends_uncond = matches!(
                    mf.blocks[k - 1].insts.last(),
                    Some(X64Inst::Ret { .. } | X64Inst::TailCall { .. } | X64Inst::Jmp(_) | X64Inst::Trap)
                );
                // Reject any cold call whose landing pad lives in the hot prefix (unsigned ULEB128 LSDA invariant).
                let cold_lpad_ok = mf.blocks[k..].iter().all(|b| {
                    b.insts.iter().all(|inst| match *inst {
                        X64Inst::Call { lpad: Some(lp), .. } => (lp as usize) >= k,
                        _ => true,
                    })
                });
                if hot_ends_uncond && cold_lpad_ok && hot_insts >= 3 && cold_insts >= 2 {
                    let epi_cold = shared_epi_canon.is_some_and(|(cbi, _)| cbi >= k);
                    let mut n_cross = 0usize;
                    for (bi, blk) in mf.blocks.iter().enumerate() {
                        let src_cold = bi >= k;
                        for (ii, inst) in blk.insts.iter().enumerate() {
                            match *inst {
                                X64Inst::Jmp(t) | X64Inst::Jcc { target: t, .. } => {
                                    if src_cold != ((t as usize) >= k) {
                                        n_cross += 1;
                                    }
                                }
                                X64Inst::JmpFcc { op, target: t } => {
                                    if src_cold != ((t as usize) >= k) {
                                        n_cross += if op == FCmpOp::Ne { 2 } else { 1 };
                                    }
                                }
                                X64Inst::Ret { .. } => {
                                    if let Some((cbi, cii)) = shared_epi_canon
                                        && (bi != cbi || ii != cii)
                                        && src_cold != epi_cold
                                    {
                                        n_cross += 1;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    Some((k, n_cross))
                } else {
                    None
                }
            } else {
                None
            }
        }
    } else {
        None
    };

    // Reuse thread-local emitter scratch across relaxation rounds AND across functions (zero re-allocations!).
    let mut guard = EmitScratchGuard::take();
    let EmitScratch { em, is_loop_header, bb_pc, bad_idxs } = &mut guard.0;
    em.split_bb = split_plan.map_or(usize::MAX, |(k, _)| k);
    em.shared_epi_bb = shared_epi_bb;
    em.shared_epi_is_cold = split_plan.is_some_and(|(k, _)| shared_epi_canon.is_some_and(|(cbi, _)| cbi >= k));

    // Identify true hot loop headers from NON-COLD backward branches (including `JmpTable` dispatch backedges!).
    is_loop_header.clear();
    is_loop_header.resize(mf.blocks.len(), false);
    let mut mark_backedge = |src_bi: usize, t: usize| {
        if t <= src_bi
            && t < mf.blocks.len()
            && t < em.split_bb
            && mf.blocks[t].loop_depth >= 1
            && !mf.blocks[t].is_cold
            && !mf.blocks[t].insts.is_empty()
        {
            is_loop_header[t] = true;
        }
    };
    for (src_bi, b) in mf.blocks.iter().enumerate() {
        if b.is_cold {
            continue;
        }
        for inst in &b.insts {
            match inst {
                X64Inst::Jmp(t) | X64Inst::Jcc { target: t, .. } | X64Inst::JmpFcc { target: t, .. } => {
                    mark_backedge(src_bi, *t as usize);
                }
                X64Inst::JmpTable { targets, .. } => {
                    for &t in targets {
                        mark_backedge(src_bi, t as usize);
                    }
                }
                _ => {}
            }
        }
    }

    let est_bytes = mf.blocks.iter().map(|b| b.insts.len() * 5).sum::<usize>() + 64;
    em.short_br.clear();
    let mut promote_rounds = 0u32;
    let mut ever_demoted = false;
    bb_pc.clear();
    bb_pc.resize(mf.blocks.len() + 1, 0);

    let mut split_hot_end;
    // Iterative monotonic short-branch relaxation: starts with conservative `rel32` (5B/6B) and promotes branches
    // within ±124 bytes to 2-byte `EB rel8` / `7x rel8` (up to 3 cascading rounds so shrinking inner branches also
    // shrinks enclosing loop backedges!), with strict monotonic fallback if 16B loop alignment pushes one outside `i8`.
    loop {
        em.reset_round(est_bytes);
        split_hot_end = 0;
        if shrink_wrap.is_none() {
            em.emit_prologue(mf)?;
        }
        for (bi, blk) in mf.blocks.iter().enumerate() {
            em.cur_bb = bi;
            if is_loop_header[bi] && em.pc() > 0 {
                // Avoid inserting multi-byte alignment NOPs on hot in-loop fallthrough edges (e.g. an outer
                // loop falling straight into an inner probe loop on every query): executing 1-2 NOPs per
                // outer iteration hurts more than aligning an inner header that typically exits on iter 0.
                let in_loop_fallthrough = bi > 0 && {
                    let mut p = bi - 1;
                    while p > 0 && mf.blocks[p].insts.is_empty() {
                        p -= 1;
                    }
                    !mf.blocks[p].insts.is_empty()
                        && mf.blocks[p].loop_depth >= 1
                        && !mf.blocks[p].is_cold
                        && !matches!(
                            mf.blocks[p].insts.last(),
                            Some(
                                X64Inst::Jmp(_)
                                    | X64Inst::Ret { .. }
                                    | X64Inst::TailCall { .. }
                                    | X64Inst::Trap
                                    | X64Inst::JmpTable { .. }
                            )
                        )
                };
                if !in_loop_fallthrough {
                    let rem = em.pc() & 15;
                    if rem != 0 {
                        em.emit_nops(16 - rem);
                    }
                }
            }
            if let Some((sb, n_cross)) = split_plan
                && bi == sb
            {
                split_hot_end = em.pc();
                let cold_start = (split_hot_end + 20 + 4 * n_cross) as u32;
                em.slice(&X64_COLD_SPLIT_NOP);
                em.slice(&X64_COLD_SPLIT_MAGIC2);
                em.u32(cold_start);
                em.u32(n_cross as u32);
                for _ in 0..n_cross {
                    em.u32(0);
                }
            }
            bb_pc[bi] = em.pc();
            if shrink_wrap.as_ref().is_some_and(|sw| sw.prologue_entries[bi]) {
                em.emit_prologue(mf)?;
            }
            let is_bare_bb = shrink_wrap.as_ref().is_some_and(|sw| !sw.framed[bi]);
            let mut ii = 0usize;
            while ii < blk.insts.len() {
                if ii + 2 < blk.insts.len()
                    && let X64Inst::Mov { dst: tmp, src: orig, class: X64RegClass::Xmm } = blk.insts[ii]
                    && tmp != orig
                    && tmp.is_phys()
                    && orig.is_phys()
                {
                    let fused = match (&blk.insts[ii + 1], &blk.insts[ii + 2]) {
                        (
                            &X64Inst::VecUn { dst: d1, elem: VecElem::I64, op: VecUnOp::SShrImm(a), src: s1 },
                            &X64Inst::VecUn { dst: d2, elem: VecElem::I64, op: VecUnOp::Abs, src: s2 },
                        ) if d1 == tmp && s1 == tmp && d2 == orig && s2 == orig => {
                            em.emit_fused_i64_abs_and_sshr(orig.phys_num(), tmp.phys_num(), orig.phys_num(), a);
                            true
                        }
                        (
                            &X64Inst::VecUn { dst: d1, elem: VecElem::I64, op: VecUnOp::Abs, src: s1 },
                            &X64Inst::VecUn { dst: d2, elem: VecElem::I64, op: VecUnOp::SShrImm(a), src: s2 },
                        ) if d1 == tmp && s1 == tmp && d2 == orig && s2 == orig => {
                            em.emit_fused_i64_abs_and_sshr(tmp.phys_num(), orig.phys_num(), orig.phys_num(), a);
                            true
                        }
                        _ => false,
                    };
                    if fused {
                        ii += 3;
                        continue;
                    }
                }
                if is_bare_bb {
                    match blk.insts[ii] {
                        X64Inst::Ret { .. } => {
                            em.b(0xC3); // bare `ret` (no prologue was executed!)
                            ii += 1;
                            continue;
                        }
                        X64Inst::TailCall { target, .. } => {
                            // Bare tail jump (no prologue was executed!)
                            match target {
                                X64CallTarget::Direct(func) => {
                                    em.b(0xE9);
                                    let off = em.pc() as u32;
                                    em.i32(0);
                                    em.relocs.push(X64Reloc::Rel32Func { off, func, is_tail: true });
                                }
                                X64CallTarget::Ext(import) => {
                                    em.slice(&[0xFF, 0x25]);
                                    let off = em.pc() as u32;
                                    em.i32(0);
                                    em.relocs.push(X64Reloc::GotRel32Ext { off, import, is_tail: true });
                                }
                                X64CallTarget::Indirect(reg) => {
                                    let c = r(reg)?;
                                    em.rex(false, 0, 0, c, false);
                                    em.b(0xFF);
                                    em.modrm_rr(4, c);
                                }
                                X64CallTarget::Tlv(_) | X64CallTarget::TlsDesc(_) => return None,
                            }
                            ii += 1;
                            continue;
                        }
                        _ => {}
                    }
                } else if let Some((cbi, cii)) = shared_epi_canon
                    && matches!(blk.insts[ii], X64Inst::Ret { .. })
                {
                    if bi == cbi && ii == cii {
                        bb_pc[shared_epi_bb as usize] = em.pc();
                        em.emit_epilogue(mf);
                        em.b(0xC3);
                    } else {
                        em.emit_jmp_rel32(shared_epi_bb);
                    }
                    ii += 1;
                    continue;
                }
                em.emit_inst(&blk.insts[ii], mf)?;
                ii += 1;
            }
        }

        for si in 0..em.saturate.len() {
            let c = Saturate {
                jump: em.saturate[si].jump,
                dst: em.saturate[si].dst,
                src: em.saturate[si].src,
                dst_64: em.saturate[si].dst_64,
                src_64: em.saturate[si].src_64,
                signed: em.saturate[si].signed,
            };
            em.emit_saturate(&c)?;
        }

        // Verify all short branches fit in `i8` (monotonic fallback to `rel32` if 16B alignment pad pushed one out).
        bad_idxs.clear();
        for fx in &em.fixups {
            if fx.is_short {
                let target_pc = *bb_pc.get(fx.target_bb as usize)?;
                let rel = (target_pc as isize) - (fx.disp_off as isize + 1);
                if !(-128..=127).contains(&rel) {
                    bad_idxs.push(fx.br_idx);
                }
            }
        }
        if !bad_idxs.is_empty() {
            ever_demoted = true;
            for &idx in bad_idxs.iter() {
                em.short_br[idx] = false;
            }
            continue;
        }

        if !ever_demoted && promote_rounds < 3 && !em.fixups.is_empty() {
            if em.short_br.len() < em.next_br {
                em.short_br.resize(em.next_br, false);
            }
            let mut any_short = false;
            for fx in &em.fixups {
                if !fx.crosses_split && !em.short_br[fx.br_idx] {
                    let target_pc = *bb_pc.get(fx.target_bb as usize)?;
                    let rel = (target_pc as isize) - (fx.disp_off as isize + 4);
                    if (-124..=124).contains(&rel) {
                        em.short_br[fx.br_idx] = true;
                        any_short = true;
                    }
                }
            }
            if any_short {
                promote_rounds += 1;
                continue;
            }
        }
        break;
    }

    // Emit inline 4-byte aligned PIE PC-relative `i32` jump tables right after all blocks (zero relocs!).
    let jump_tables = std::mem::take(&mut em.jump_tables);
    for jt in &jump_tables {
        let rem = em.pc() & 3;
        if rem != 0 {
            em.emit_nops(4 - rem);
        }
        let table_pc = em.pc();
        let lea_rel = i32::try_from((table_pc as isize) - (jt.lea_disp_off as isize + 4)).ok()?;
        em.bytes[jt.lea_disp_off..jt.lea_disp_off + 4].copy_from_slice(&lea_rel.to_le_bytes());
        for &t_bb in &jt.targets {
            let target_pc = *bb_pc.get(t_bb as usize)?;
            let rel = i32::try_from((target_pc as isize) - (table_pc as isize)).ok()?;
            em.i32(rel);
        }
    }

    // Patch intra-function `rel8` / `rel32` branch displacements.
    let mut cross_written = 0usize;
    for fx in &em.fixups {
        let target_pc = *bb_pc.get(fx.target_bb as usize)?;
        if fx.is_short {
            let rel = i8::try_from((target_pc as isize) - (fx.disp_off as isize + 1)).ok()?;
            em.bytes[fx.disp_off] = rel as u8;
        } else {
            let rel = i32::try_from((target_pc as isize) - (fx.disp_off as isize + 4)).ok()?;
            em.bytes[fx.disp_off..fx.disp_off + 4].copy_from_slice(&rel.to_le_bytes());
            if fx.crosses_split && split_plan.is_some() {
                let slot = split_hot_end + 20 + 4 * cross_written;
                em.bytes[slot..slot + 4].copy_from_slice(&(fx.disp_off as u32).to_le_bytes());
                cross_written += 1;
            }
        }
    }
    if let Some((_, n_cross)) = split_plan {
        debug_assert_eq!(cross_written, n_cross, "x64 cold-split cross-boundary fixup count mismatch");
    }

    let call_sites: Vec<X64CallSite> = em
        .pending_cs
        .iter()
        .map(|cs| {
            let lpad_off = *bb_pc.get(cs.lpad_bb as usize)? as u32;
            Some(X64CallSite { call_end_m1: cs.call_end_m1, lpad_off, is_catch: cs.is_catch })
        })
        .collect::<Option<Vec<_>>>()?;

    let fully_frameless = shrink_wrap.as_ref().is_some_and(|sw| !sw.prologue_entries.iter().any(|&e| e));
    Some(X64CompiledFn {
        bytes: em.bytes.clone(),
        relocs: em.relocs.clone(),
        unwind: if fully_frameless {
            X64Unwind { frame_bytes: 0, saved_gpr_mask: 0, has_fp: false, frameless: true }
        } else {
            X64Unwind {
                frame_bytes: mf.frame_bytes,
                saved_gpr_mask: mf.saved_gpr_mask,
                has_fp: mf.has_fp,
                frameless: mf.frameless,
            }
        },
        call_sites,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x64::mir::{CALLER_SAVED_GPR_MASK, CALLER_SAVED_XMM_MASK};
    use crate::x64::mir::{R12, RDI, RSI, X64Block};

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
            pinned_entry_gpr_mask: 0,
            features: super::super::X64Features::LINUX,
        }
    }

    fn one_block(insts: Vec<X64Inst>) -> X64Func {
        make_func(vec![X64Block { insts, succs: vec![], loop_depth: 0, is_cold: false }])
    }

    #[test]
    fn stack_allocation_touches_every_page() {
        let bytes = |frame: u32| {
            let mut mf = one_block(vec![X64Inst::Ret { ret_gpr_mask: 0, ret_xmm_mask: 0 }]);
            (mf.frame_bytes, mf.frameless) = (frame, false);
            emit_fn(&mf).expect("a frame").bytes
        };
        let touch = [0x48, 0xC7, 0x04, 0x24, 0, 0, 0, 0]; // mov qword ptr [rsp], 0
        let touches = |b: &[u8]| b.windows(8).filter(|w| *w == touch).count();
        assert_eq!(touches(&bytes(4088)), 0);
        assert_eq!(touches(&bytes(4096)), 1);
        assert_eq!(touches(&bytes(3 * 4096 + 8)), 3);
        // More pages: a loop until rsp reaches r11.
        let b = bytes(39 * 4096 + 16);
        assert_eq!(touches(&b), 1);
        assert_eq!(b[..8], [0x4C, 0x8D, 0x9C, 0x24, 0, 0x90, 0xFD, 0xFF]); // lea r11, [rsp - 39 * 4096]
        assert_eq!(b[23..28], [0x4C, 0x39, 0xDC, 0x75, 0xEC]); // cmp rsp, r11; jne (back to the sub)
    }

    #[test]
    fn thread_locals_call_through_their_descriptors() {
        let call = |target| X64Inst::Call {
            target,
            arg_gpr_mask: 0,
            arg_xmm_mask: 0,
            ret_gpr_mask: 1 << RAX,
            ret_xmm_mask: 0,
            clobber_gpr: CALLER_SAVED_GPR_MASK,
            clobber_xmm: CALLER_SAVED_XMM_MASK,
            lpad: None,
            lpad_catch: false,
        };
        let ret = X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 };
        let out = emit_fn(&one_block(vec![call(X64CallTarget::Tlv(5)), ret.clone()])).unwrap();
        // Darwin: lea rdi, [rip + descriptor]; call [rdi]; ret
        assert_eq!(out.bytes, [0x48, 0x8D, 0x3D, 0, 0, 0, 0, 0xFF, 0x17, 0xC3]);
        assert!(matches!(out.relocs[..], [X64Reloc::TlvDesc { off: 3, tlv: 5 }]));
        assert!(out.call_sites.is_empty(), "nothing unwinds out of it");
        let out = emit_fn(&one_block(vec![call(X64CallTarget::TlsDesc(6)), ret])).unwrap();
        // Linux libraries: lea rax, [rip + descriptor]; call [rax]; add rax, fs:[0]; ret
        assert_eq!(out.bytes[..9], [0x48, 0x8D, 0x05, 0, 0, 0, 0, 0xFF, 0x10]);
        assert_eq!(out.bytes[9..], [0x64, 0x48, 0x03, 0x04, 0x25, 0, 0, 0, 0, 0xC3]);
        assert!(matches!(out.relocs[..], [X64Reloc::TlsDescGot { off: 3, tlv: 6 }]));
    }

    #[test]
    fn float_to_integer_saturates_out_of_line() {
        let conv = |dst_64, signed| {
            let i = X64Inst::FltToInt { dst: X64Reg::phys(RAX), dst_64, src_64: true, signed, src: X64Reg::phys(0) };
            emit_fn(&one_block(vec![i, X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 }])).unwrap().bytes
        };
        // cvttsd2si eax, xmm0; cmp eax, 1; jo rare; ret
        let i32_ = conv(false, true);
        assert_eq!(i32_[..14], [0xF2, 0x0F, 0x2C, 0xC0, 0x83, 0xF8, 1, 0x0F, 0x80, 1, 0, 0, 0, 0xC3]);
        // cvttsd2si rax, xmm0; mov r11d, eax; cmp r11, rax; jne rare; ret
        let u32_ = conv(false, false);
        assert_eq!(
            u32_[..18],
            [0xF2, 0x48, 0x0F, 0x2C, 0xC0, 0x41, 0x89, 0xC3, 0x49, 0x39, 0xC3, 0x0F, 0x85, 1, 0, 0, 0, 0xC3]
        );
        // Every path back jumps to the instruction after the conversion's branch, here the `ret`.
        for (code, after) in [(i32_, 13), (u32_, 17), (conv(true, true), 15), (conv(true, false), 14)] {
            assert_eq!(code[after], 0xC3);
            let last = code.len() - 5;
            assert_eq!(code[last], 0xE9);
            let rel = i32::from_le_bytes(code[last + 1..].try_into().unwrap());
            assert_eq!(code.len() as i32 + rel, after as i32);
        }
    }

    #[test]
    fn an_operand_in_the_scratch_register_is_refused_by_expansions_that_need_it() {
        let copy = X64Inst::MemCpy { dst: X64Reg::phys(SCRATCH_GPR), src: X64Reg::phys(RAX), len: 5 };
        let r = std::panic::catch_unwind(|| emit_fn(&one_block(vec![copy])).is_none());
        assert!(r.unwrap_or(true));
    }

    #[test]
    fn compare_memory_with_immediate() {
        let mem = X64Mem::BaseDisp { base: X64Reg::phys(RDI), disp: 0 };
        let enc = |size, imm| emit_fn(&one_block(vec![X64Inst::CmpMemImm { size, mem, imm }])).unwrap().bytes;
        assert_eq!(enc(X64MemSize::U64, -1), [0x48, 0x83, 0x3F, 0xFF]);
        assert_eq!(enc(X64MemSize::U32, 1000), [0x81, 0x3F, 0xE8, 3, 0, 0]);
        assert_eq!(enc(X64MemSize::U16, 1000), [0x66, 0x81, 0x3F, 0xE8, 3]);
        assert_eq!(enc(X64MemSize::U8, 200), [0x80, 0x3F, 200]);
    }

    #[test]
    fn emit_zero_idiom_lea_sib_loop_align_and_relocs() {
        // 1. Frameless leaf: `xor eax, eax; lea rax, [rdi + rsi*8 + 16]; ret`
        let mf = make_func(vec![X64Block {
            insts: vec![
                X64Inst::MovImm { dst: X64Reg::phys(RAX), is64: true, val: 0 },
                X64Inst::Lea {
                    dst: X64Reg::phys(RAX),
                    mem: X64Mem::Sib { base: X64Reg::phys(RDI), idx: X64Reg::phys(RSI), scale: 8, disp: 16 },
                },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        }]);
        let out = emit_fn(&mf).expect("emit frameless leaf");
        // `xor eax, eax` = [31, c0]; `lea rax, [rdi + rsi*8 + 16]` = [48, 8d, 44, f7, 10]; `ret` = [c3]
        assert_eq!(out.bytes, vec![0x31, 0xC0, 0x48, 0x8D, 0x44, 0xF7, 0x10, 0xC3]);
        assert!(out.unwind.frameless && !out.unwind.has_fp);

        // 2. Framed function with `R12` saved, 16-byte loop alignment, `sub; jne` backedge, and `CallExt` reloc!
        let mut mf2 = make_func(vec![
            X64Block {
                insts: vec![
                    X64Inst::Call {
                        target: X64CallTarget::Ext(3),
                        arg_gpr_mask: 0,
                        arg_xmm_mask: 0,
                        ret_gpr_mask: 1 << RAX,
                        ret_xmm_mask: 0,
                        clobber_gpr: CALLER_SAVED_GPR_MASK,
                        clobber_xmm: CALLER_SAVED_XMM_MASK,
                        lpad: Some(2),
                        lpad_catch: false,
                    },
                ],
                succs: vec![1],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block {
                insts: vec![
                    X64Inst::AluImm {
                        dst: X64Reg::phys(R12),
                        is64: true,
                        op: X64AluOp::Sub,
                        lhs: X64Reg::phys(R12),
                        imm: 1,
                    },
                    X64Inst::Jcc { cc: X64Cc::Ne, target: 1 },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ],
                succs: vec![1],
                loop_depth: 1,
                is_cold: false,
            },
            X64Block {
                insts: vec![X64Inst::Trap],
                succs: vec![],
                loop_depth: 0,
                is_cold: true,
            },
        ]);
        mf2.has_fp = true;
        mf2.frameless = false;
        mf2.has_calls = true;
        mf2.saved_gpr_mask = 1 << 1; // R12
        mf2.frame_bytes = 8; // keeps 16-byte stack alignment: 8(ret)+8(rbp)+8(r12)+8(frame)=32

        let out2 = emit_fn(&mf2).expect("emit framed fn");
        assert_eq!(&out2.bytes[..6], &[0x55, 0x48, 0x89, 0xE5, 0x41, 0x54]); // push rbp; mov rbp, rsp; push r12
        assert_eq!(out2.relocs, vec![X64Reloc::GotRel32Ext { off: 12, import: 3, is_tail: false }]);
        assert_eq!(out2.call_sites.len(), 1);
        assert_eq!(out2.call_sites[0].call_end_m1, 15);
        // Loop header block 1 MUST start at 16-byte aligned offset 16 (`0x10`) and use 2-byte short `jne rel8` (`0x75`)!
        assert_eq!(&out2.bytes[16..20], &[0x49, 0x83, 0xEC, 0x01]); // sub r12, 1
        assert_eq!(out2.bytes[20], 0x75); // short jne rel8
        let rel = out2.bytes[21] as i8 as i32;
        assert_eq!(22 + rel, 16, "backedge jne must jump to 16-byte aligned loop header at offset 16");
        // Landing pad block 2 holds `ud2` (`0x0F, 0x0B`).
        let lp = out2.call_sites[0].lpad_off as usize;
        assert_eq!(&out2.bytes[lp..lp + 2], &[0x0F, 0x0B]);
    }

    #[test]
    fn emit_pie_jump_table_and_simd_ops() {
        let mf = make_func(vec![
            X64Block {
                insts: vec![
                    X64Inst::VecUn {
                        dst: X64Reg::phys(0),
                        elem: VecElem::I64,
                        op: VecUnOp::SShrImm(13),
                        src: X64Reg::phys(0),
                    },
                    X64Inst::VecReduceAdd { dst: X64Reg::phys(RAX), elem: VecElem::I64, vec: X64Reg::phys(0) },
                    X64Inst::JmpTable { idx: X64Reg::phys(RDI), tmp: X64Reg::INVALID, targets: vec![1, 2] },
                ],
                succs: vec![1, 2],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block {
                insts: vec![X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 }],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block {
                insts: vec![X64Inst::Trap],
                succs: vec![],
                loop_depth: 0,
                is_cold: true,
            },
        ]);
        let out = emit_fn(&mf).expect("emit jump table + I64 SIMD");
        assert!(out.relocs.is_empty(), "inline PIE jump table must require 0 relocs");
        assert!(out.bytes.len() > 24);
    }

    #[test]
    fn emit_bitops_ovf_atomics_tls_and_nop_padding() {
        let mut mf = make_func(vec![
            X64Block {
                insts: vec![
                    // 2-byte `xor eax, eax` leaves PC=2 before hot loop header -> forces 14 bytes of multi-byte NOPs!
                    X64Inst::MovImm { dst: X64Reg::phys(RAX), is64: true, val: 0 },
                ],
                succs: vec![1],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block {
                insts: vec![
                    X64Inst::Unary { dst: X64Reg::phys(RAX), is64: true, op: X64UnaryOp::Lzcnt, src: X64Reg::phys(RDI) },
                    X64Inst::Unary { dst: X64Reg::phys(RCX), is64: true, op: X64UnaryOp::Tzcnt, src: X64Reg::phys(RSI) },
                    X64Inst::Unary { dst: X64Reg::phys(RDX), is64: false, op: X64UnaryOp::BitRev, src: X64Reg::phys(RDX) },
                    X64Inst::IntOvf {
                        dst_val: X64Reg::phys(RAX),
                        dst_ovf: X64Reg::phys(RDX),
                        ty: Ty::I64,
                        op: OvfOp::MulU,
                        lhs: X64Reg::phys(RDI),
                        rhs: X64Reg::phys(RSI),
                    },
                    X64Inst::AtomicCas {
                        dst_ok: X64Reg::phys(RCX),
                        ty: Ty::I64,
                        ord: AtomicOrd::AcqRel,
                        ptr: X64Reg::phys(RDI),
                        desired: X64Reg::phys(RSI),
                    },
                    X64Inst::AtomicRmw {
                        dst: X64Reg::phys(RCX),
                        ty: Ty::I16,
                        op: AtomicRmwOp::UMax,
                        ord: AtomicOrd::AcqRel,
                        ptr: X64Reg::phys(RDI),
                        val: X64Reg::phys(RSI),
                    },
                    X64Inst::TlsAddr { dst: X64Reg::phys(R12), tlv: 7 },
                    X64Inst::UComi { is64: true, lhs: X64Reg::phys(0), rhs: X64Reg::phys(1) },
                    X64Inst::SetFcc { dst: X64Reg::phys(RAX), op: FCmpOp::Eq },
                    X64Inst::IntToFlt { dst: X64Reg::phys(0), dst_64: true, src_64: true, signed: false, src: X64Reg::phys(RDI) },
                    X64Inst::FltToInt { dst: X64Reg::phys(RAX), dst_64: true, src_64: true, signed: false, src: X64Reg::phys(0) },
                    X64Inst::Jcc { cc: X64Cc::Ne, target: 1 },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ],
                succs: vec![1],
                loop_depth: 1,
                is_cold: false,
            },
        ]);
        mf.saved_gpr_mask = 0;
        let out = emit_fn(&mf).expect("emit bitops/ovf/atomics/tls");
        // Block 0: `[0x31, 0xC0]` (2 bytes) + 14 bytes NOP padding -> Block 1 starts at offset 16 (`test rdi, rdi` = `48 85 FF`).
        assert_eq!(&out.bytes[0..2], &[0x31, 0xC0]);
        assert_eq!(&out.bytes[16..19], &[0x48, 0x85, 0xFF], "Lzcnt must start cleanly with `test rdi, rdi` at aligned PC=16");
        assert_eq!(out.relocs.len(), 1);
        assert!(matches!(out.relocs[0], X64Reloc::TlsLocalExec { tlv: 7, .. }));
    }
}
