//! CPU Twin of `shaders/cg_x86.metal`: measures exact byte lengths and emits x86_64 machine code from `X86Tables`
//! with Rule-0 Direct-Register `0..28`-byte synthesis (zero stack spills for cached operands & `FLAG_REG_ONLY_D`).
//!
//! Keep every helper here in exact 1-to-1 lockstep with `shaders/cg_x86.metal` so `GPU bytes == CPU bytes` bit-for-bit.

use crate::ir::Op;
use crate::opcodes::*;

use super::asm::*;
use super::table::{X86_NO_STENCIL, X86Tables};

#[inline]
fn ty_bytes(ty: u8) -> u8 {
    1 << TY_LOG2[ty as usize]
}

#[inline]
fn is_gpr_scalar(ty: u8) -> bool {
    ty <= TY_I64 || ty == TY_PTR
}

/// Returns `(slot_off, byte_width)` if `ca` (register-cache tag for `S_A`) applies to `op`, else `(0, 0)`.
#[inline]
pub fn ca_slot_width(op: &Op) -> (u32, u8) {
    match op.code {
        OP_LOAD | OP_ATOMIC_LOAD | OP_LOAD_IDX | OP_PTRIDX | OP_CALLIND | OP_TAILCALLIND => (op.a, 8),
        OP_ZEXT | OP_SEXT | OP_SITOFP | OP_UITOFP => (op.a, ty_bytes(op.flags as u8 & 7)),
        OP_TRUNC => (op.a, ty_bytes(op.ty)),
        OP_JMPNZ | OP_JMPZ => (op.a, 1),
        OP_STORE | OP_ATOMIC_STORE | OP_STORE_IDX => {
            if is_gpr_scalar(op.ty) { (op.a, ty_bytes(op.ty)) } else { (0, 0) }
        }
        OP_COPY
        | OP_ADD..=OP_ASHRI
        | OP_XORI
        | OP_NEG
        | OP_NOT
        | OP_ADDOVF_U..=OP_MULOVF_S
        | OP_ICMP_EQ..=OP_ICMP_SLE
        | OP_JMP_EQ..=OP_JMP_SLE
        | OP_ARG
        | OP_ARGS
        | OP_ARGSTK
        | OP_RETI => {
            if is_gpr_scalar(op.ty) { (op.a, ty_bytes(op.ty)) } else { (0, 0) }
        }
        _ => (0, 0),
    }
}

/// Returns `(slot_off, byte_width)` if `cb` (register-cache tag for `S_B` or `S_D` ptr) applies to `op`, else `(0, 0)`.
#[inline]
pub fn cb_slot_width(op: &Op) -> (u32, u8) {
    match op.code {
        OP_STORE | OP_ATOMIC_STORE | OP_STORE_IDX => (op.d, 8),
        OP_LOAD_IDX | OP_PTRIDX => (op.b, 8),
        OP_ADD..=OP_SREM => {
            if is_gpr_scalar(op.ty) { (op.b, ty_bytes(op.ty)) } else { (0, 0) }
        }
        OP_ICMP_EQ..=OP_ICMP_SLE | OP_JMP_EQ..=OP_JMP_SLE if (op.flags & 7) == 0 => {
            if is_gpr_scalar(op.ty) { (op.b, ty_bytes(op.ty)) } else { (0, 0) }
        }
        OP_ADDOVF_U..=OP_MULOVF_S if (op.flags & 7) != 3 => {
            if is_gpr_scalar(op.ty) { (op.b, ty_bytes(op.ty)) } else { (0, 0) }
        }
        _ => (0, 0),
    }
}

/// Returns `(src_reg, byte_width)` for post-stencil `fd` mirror (`mov r_fd, src_reg`), else `(0xFF, 0)`.
#[inline]
pub fn fd_src_width(op: &Op) -> (u8, u8) {
    match op.code {
        OP_STORE_IDX => (0xFF, 0), // `fd` on OP_STORE_IDX caches index `op.b` (pre-stencil sync)
        OP_PARAM => {
            let sub = (op.flags & 7) as usize;
            if is_gpr_scalar(op.ty) && sub < 6 { (SYSV_GPRS[sub], ty_bytes(op.ty)) } else { (0xFF, 0) }
        }
        OP_RETVAL => {
            let sub = op.flags & 7;
            if sub == 1 && op.ty == TY_I64 {
                (RDX, 8)
            } else if sub == 0 && is_gpr_scalar(op.ty) {
                (RAX, ty_bytes(op.ty))
            } else {
                (0xFF, 0)
            }
        }
        OP_ICMP_EQ..=OP_ICMP_SLE | OP_FCMP_EQ..=OP_FCMP_GE => (RAX, 1),
        OP_CONST
        | OP_COPY
        | OP_FRAMEADDR
        | OP_GLOBALADDR
        | OP_FUNCADDR
        | OP_PARAMADDR
        | OP_TLSADDR
        | OP_LOAD
        | OP_LOAD_IDX
        | OP_PTRIDX
        | OP_ADD..=OP_ASHRI
        | OP_XORI
        | OP_NEG
        | OP_NOT
        | OP_ZEXT
        | OP_SEXT
        | OP_TRUNC
        | OP_FPTOSI
        | OP_FPTOUI
        | OP_ATOMIC_LOAD
        | OP_ATOMIC_XCHG
        | OP_FETCH_ADD..=OP_FETCH_NAND => {
            if is_gpr_scalar(op.ty) { (RAX, ty_bytes(op.ty)) } else { (0xFF, 0) }
        }
        OP_ADDOVF_U..=OP_SUBOVF_S if matches!(op.flags & 7, 2 | 3) => {
            if is_gpr_scalar(op.ty) { (RAX, ty_bytes(op.ty)) } else { (0xFF, 0) }
        }
        _ => (0xFF, 0),
    }
}

#[inline]
fn st_rsp_len(reg: u8, bytes: u8) -> usize {
    match bytes {
        1 => 7 + usize::from(reg >= 4),
        2 => 8 + usize::from(reg >= 8),
        4 => 7 + usize::from(reg >= 8),
        _ => 8,
    }
}

#[inline]
fn mov_from_reg_len(dst: u8, src: u8, bytes: u8) -> usize {
    match bytes {
        1 => {
            let rex = 0x40 | (((dst >> 3) & 1) << 2) | ((src >> 3) & 1);
            3 + usize::from(rex != 0x40 || src >= 4)
        }
        2 => {
            let rex = 0x40 | (((dst >> 3) & 1) << 2) | ((src >> 3) & 1);
            3 + usize::from(rex != 0x40)
        }
        4 => {
            let rex = 0x40 | (((src >> 3) & 1) << 2) | ((dst >> 3) & 1);
            2 + usize::from(rex != 0x40)
        }
        _ => 3,
    }
}

// ============================================================================
// Direct-Register x86_64 Synthesis (exact 1-to-1 twin of `shaders/cg_x86.metal`)
// ============================================================================

struct DBuf {
    b: [u8; 48],
    n: usize,
}

impl DBuf {
    #[inline]
    fn new() -> Self {
        Self { b: [0; 48], n: 0 }
    }
    #[inline]
    fn put(&mut self, v: u8) {
        self.b[self.n] = v;
        self.n += 1;
    }
    #[inline]
    fn u32(&mut self, v: u32) {
        self.b[self.n..self.n + 4].copy_from_slice(&v.to_le_bytes());
        self.n += 4;
    }
    #[inline]
    fn u64(&mut self, v: u64) {
        self.b[self.n..self.n + 8].copy_from_slice(&v.to_le_bytes());
        self.n += 8;
    }
    #[inline]
    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8, force: bool) {
        let v = 0x40
            | (u8::from(w) << 3)
            | (((r >> 3) & 1) << 2)
            | (((x >> 3) & 1) << 1)
            | ((b >> 3) & 1);
        if v != 0x40 || force {
            self.put(v);
        }
    }
    #[inline]
    fn modrm_rr(&mut self, reg: u8, rm: u8) {
        self.put(0xC0 | ((reg & 7) << 3) | (rm & 7));
    }
    #[inline]
    fn mem_disp(&mut self, reg: u8, base: u8, disp: i32) {
        let r3 = reg & 7;
        let b3 = base & 7;
        if disp == 0 && b3 != 5 {
            self.put((r3 << 3) | b3);
            if b3 == 4 {
                self.put(0x24);
            }
        } else if (-128..=127).contains(&disp) {
            self.put(0x40 | (r3 << 3) | b3);
            if b3 == 4 {
                self.put(0x24);
            }
            self.put(disp as i8 as u8);
        } else {
            self.put(0x80 | (r3 << 3) | b3);
            if b3 == 4 {
                self.put(0x24);
            }
            self.u32(disp as u32);
        }
    }
    #[inline]
    fn mem_idx(&mut self, reg: u8, base: u8, idx: u8, scale: u8) {
        let r3 = reg & 7;
        let b3 = base & 7;
        let i3 = idx & 7;
        let sib = (scale << 6) | (i3 << 3) | b3;
        if b3 == 5 {
            self.put(0x40 | (r3 << 3) | 4);
            self.put(sib);
            self.put(0);
        } else {
            self.put((r3 << 3) | 4);
            self.put(sib);
        }
    }
    /// Copy an already zero-extended cached register `src` to `dst` at width `sz` (`0 B` when `dst == src`).
    #[inline]
    fn mov_copy(&mut self, dst: u8, src: u8, sz: u8) {
        if dst == src {
            return;
        }
        let w = sz == 8;
        self.rex(w, src, 0, dst, false);
        self.put(0x89);
        self.modrm_rr(src, dst);
    }
    /// Zero-extending move from `src` (whose upper bits may be dirty, e.g. SysV param/retval or trunc) to `dst`.
    #[inline]
    fn mov_zext(&mut self, dst: u8, src: u8, sz: u8) {
        match sz {
            1 => {
                self.rex(false, dst, 0, src, src >= 4);
                self.put(0x0F);
                self.put(0xB6);
                self.modrm_rr(dst, src);
            }
            2 => {
                self.rex(false, dst, 0, src, false);
                self.put(0x0F);
                self.put(0xB7);
                self.modrm_rr(dst, src);
            }
            4 => {
                self.rex(false, src, 0, dst, false);
                self.put(0x89);
                self.modrm_rr(src, dst);
            }
            _ => {
                if dst != src {
                    self.rex(true, src, 0, dst, false);
                    self.put(0x89);
                    self.modrm_rr(src, dst);
                }
            }
        }
    }
    #[inline]
    fn mov_sext(&mut self, dst: u8, src: u8, src_sz: u8, w64: bool) {
        match src_sz {
            1 => {
                self.rex(w64, dst, 0, src, src >= 4);
                self.put(0x0F);
                self.put(0xBE);
                self.modrm_rr(dst, src);
            }
            2 => {
                self.rex(w64, dst, 0, src, false);
                self.put(0x0F);
                self.put(0xBF);
                self.modrm_rr(dst, src);
            }
            _ => {
                self.rex(true, dst, 0, src, false);
                self.put(0x63); // movsxd
                self.modrm_rr(dst, src);
            }
        }
    }
    #[inline]
    fn load_mem(&mut self, dst: u8, base: u8, disp: i32, sz: u8) {
        match sz {
            1 => {
                self.rex(false, dst, 0, base, false);
                self.put(0x0F);
                self.put(0xB6);
                self.mem_disp(dst, base, disp);
            }
            2 => {
                self.rex(false, dst, 0, base, false);
                self.put(0x0F);
                self.put(0xB7);
                self.mem_disp(dst, base, disp);
            }
            4 => {
                self.rex(false, dst, 0, base, false);
                self.put(0x8B);
                self.mem_disp(dst, base, disp);
            }
            _ => {
                self.rex(true, dst, 0, base, false);
                self.put(0x8B);
                self.mem_disp(dst, base, disp);
            }
        }
    }
    #[inline]
    fn store_mem(&mut self, src: u8, base: u8, disp: i32, sz: u8) {
        match sz {
            1 => {
                self.rex(false, src, 0, base, src >= 4);
                self.put(0x88);
                self.mem_disp(src, base, disp);
            }
            2 => {
                self.put(0x66);
                self.rex(false, src, 0, base, false);
                self.put(0x89);
                self.mem_disp(src, base, disp);
            }
            4 => {
                self.rex(false, src, 0, base, false);
                self.put(0x89);
                self.mem_disp(src, base, disp);
            }
            _ => {
                self.rex(true, src, 0, base, false);
                self.put(0x89);
                self.mem_disp(src, base, disp);
            }
        }
    }
    #[inline]
    fn load_idx(&mut self, dst: u8, base: u8, idx: u8, scale: u8, sz: u8) {
        match sz {
            1 => {
                self.rex(false, dst, idx, base, false);
                self.put(0x0F);
                self.put(0xB6);
                self.mem_idx(dst, base, idx, scale);
            }
            2 => {
                self.rex(false, dst, idx, base, false);
                self.put(0x0F);
                self.put(0xB7);
                self.mem_idx(dst, base, idx, scale);
            }
            4 => {
                self.rex(false, dst, idx, base, false);
                self.put(0x8B);
                self.mem_idx(dst, base, idx, scale);
            }
            _ => {
                self.rex(true, dst, idx, base, false);
                self.put(0x8B);
                self.mem_idx(dst, base, idx, scale);
            }
        }
    }
    #[inline]
    fn store_idx(&mut self, src: u8, base: u8, idx: u8, scale: u8, sz: u8) {
        match sz {
            1 => {
                self.rex(false, src, idx, base, src >= 4);
                self.put(0x88);
                self.mem_idx(src, base, idx, scale);
            }
            2 => {
                self.put(0x66);
                self.rex(false, src, idx, base, false);
                self.put(0x89);
                self.mem_idx(src, base, idx, scale);
            }
            4 => {
                self.rex(false, src, idx, base, false);
                self.put(0x89);
                self.mem_idx(src, base, idx, scale);
            }
            _ => {
                self.rex(true, src, idx, base, false);
                self.put(0x89);
                self.mem_idx(src, base, idx, scale);
            }
        }
    }
    #[inline]
    fn imm_const(&mut self, dst: u8, raw: u64, sz: u8) {
        let v = match sz {
            1 => raw & 0xFF,
            2 => raw & 0xFFFF,
            4 => raw & 0xFFFF_FFFF,
            _ => raw,
        };
        if v == 0 {
            self.rex(false, dst, 0, dst, false);
            self.put(0x31);
            self.modrm_rr(dst, dst);
        } else if v <= 0xFFFF_FFFF {
            self.rex(false, 0, 0, dst, false);
            self.put(0xB8 | (dst & 7));
            self.u32(v as u32);
        } else if (v as i64) >= i32::MIN as i64 && (v as i64) <= i32::MAX as i64 {
            self.rex(true, 0, 0, dst, false);
            self.put(0xC7);
            self.modrm_rr(0, dst);
            self.u32(v as u32);
        } else {
            self.rex(true, 0, 0, dst, false);
            self.put(0xB8 | (dst & 7));
            self.u64(v);
        }
    }
    #[inline]
    fn alu_rr(&mut self, op32: u8, dst: u8, src: u8, w64: bool) {
        self.rex(w64, src, 0, dst, false);
        self.put(op32);
        self.modrm_rr(src, dst);
    }
    #[inline]
    fn alu_ri(&mut self, ext: u8, dst: u8, imm: u32, w64: bool) {
        self.rex(w64, 0, 0, dst, false);
        if imm <= 127 {
            self.put(0x83);
            self.modrm_rr(ext, dst);
            self.put(imm as u8);
        } else {
            self.put(0x81);
            self.modrm_rr(ext, dst);
            self.u32(imm);
        }
    }
    #[inline]
    fn cmp_exact(&mut self, lhs: u8, rhs: u8, sz: u8) {
        match sz {
            1 => {
                self.rex(false, rhs, 0, lhs, lhs >= 4 || rhs >= 4);
                self.put(0x38);
                self.modrm_rr(rhs, lhs);
            }
            2 => {
                self.put(0x66);
                self.rex(false, rhs, 0, lhs, false);
                self.put(0x39);
                self.modrm_rr(rhs, lhs);
            }
            4 => {
                self.rex(false, rhs, 0, lhs, false);
                self.put(0x39);
                self.modrm_rr(rhs, lhs);
            }
            _ => {
                self.rex(true, rhs, 0, lhs, false);
                self.put(0x39);
                self.modrm_rr(rhs, lhs);
            }
        }
    }
    #[inline]
    fn shift_ri(&mut self, ext: u8, dst: u8, amt: u8, w64: bool) {
        self.rex(w64, 0, 0, dst, false);
        if amt == 1 {
            self.put(0xD1);
            self.modrm_rr(ext, dst);
        } else {
            self.put(0xC1);
            self.modrm_rr(ext, dst);
            self.put(amt);
        }
    }
    #[inline]
    fn setcc_zext(&mut self, cc: u8, dst: u8) {
        self.rex(false, 0, 0, dst, dst >= 4);
        self.put(0x0F);
        self.put(0x90 | cc);
        self.modrm_rr(0, dst);
        self.rex(false, dst, 0, dst, dst >= 4);
        self.put(0x0F);
        self.put(0xB6);
        self.modrm_rr(dst, dst);
    }
    #[inline]
    fn rel32_hole(&mut self, target: u64, pc0: u64, do_patch: bool, bad: &mut bool) {
        if do_patch {
            let pc_next = pc0 + (self.n as u64) + 4;
            let rel = (target as i64).wrapping_sub(pc_next as i64);
            if rel < i32::MIN as i64 || rel > i32::MAX as i64 {
                *bad = true;
            }
            self.u32(rel as i32 as u32);
        } else {
            self.u32(0);
        }
    }
    #[inline]
    fn epilogue(&mut self, n_saved: usize) {
        const SAVED: [u8; 5] = [RBX, R12, R13, R14, R15];
        for (i, &r) in SAVED[..n_saved].iter().enumerate() {
            let disp = -((i as i8 + 1) * 8);
            self.rex(true, r, 0, RBP, false);
            self.put(0x8B);
            self.put(0x40 | ((r & 7) << 3) | 5);
            self.put(disp as u8);
        }
        self.rex(true, RBP, 0, RSP, false);
        self.put(0x89);
        self.modrm_rr(RBP, RSP);
        self.put(0x58 | RBP);
        self.put(0xC3);
    }
}

#[inline]
fn cmp_cc(code: u8) -> u8 {
    match code {
        OP_ICMP_EQ | OP_JMP_EQ => CC_E,
        OP_ICMP_NE | OP_JMP_NE => CC_NE,
        OP_ICMP_ULT | OP_JMP_ULT => CC_B,
        OP_ICMP_ULE | OP_JMP_ULE => CC_BE,
        OP_ICMP_SLT | OP_JMP_SLT => CC_L,
        _ => CC_LE,
    }
}

/// Attempt direct-register / compact x86_64 emission into `db` (exact 1-to-1 twin of `x86_try_direct` in
/// `shaders/cg_x86.metal`). Returns `Some(status)` if handled directly (skipping the stack stencil), or `None` to
/// fall back to the stencil table.
fn try_direct(ctx: Option<&X86EmitCtx<'_>>, op: &Op, pc0: u64, db: &mut DBuf) -> Option<X86OpStatus> {
    let sub = (op.flags & 7) as u8;
    let ty = op.ty;
    let ra = x86_cache_reg(unpack_ca(op.flags));
    let rb = x86_cache_reg(unpack_cb(op.flags));
    let rd = x86_cache_reg(unpack_fd(op.flags));
    let reg_only = (op.flags & FLAG_REG_ONLY_D) != 0 && rd != 0xFF;
    let mut st = X86OpStatus::default();
    let do_patch = ctx.is_some();

    match op.code {
        OP_CONST if sub == 0 && is_gpr_scalar(ty) && op.d <= 0x7FFF_FFFF => {
            let sz = ty_bytes(ty);
            let val = if sz == 8 { (op.a as u64) | ((op.b as u64) << 32) } else { op.a as u64 };
            let dst = if rd != 0xFF { rd } else { RAX };
            db.imm_const(dst, val, sz);
            if !reg_only {
                db.store_mem(dst, RSP, op.d as i32, sz);
            }
            return Some(st);
        }
        OP_COPY if sub == 0 && is_gpr_scalar(ty) && op.a <= 0x7FFF_FFFF && op.d <= 0x7FFF_FFFF => {
            let sz = ty_bytes(ty);
            if ra != 0xFF && rd != 0xFF {
                db.mov_copy(rd, ra, sz);
                if !reg_only {
                    db.store_mem(rd, RSP, op.d as i32, sz);
                }
                return Some(st);
            }
            if ra != 0xFF {
                db.store_mem(ra, RSP, op.d as i32, sz);
                return Some(st);
            }
            if rd != 0xFF {
                db.load_mem(rd, RSP, op.a as i32, sz);
                if !reg_only {
                    db.store_mem(rd, RSP, op.d as i32, sz);
                }
                return Some(st);
            }
        }
        OP_FRAMEADDR if ty == TY_PTR && sub <= 1 && op.a <= 0x7FFF_FFFF && op.d <= 0x7FFF_FFFF => {
            let dst = if rd != 0xFF { rd } else { RAX };
            db.rex(true, dst, 0, RSP, false);
            db.put(0x8D);
            db.mem_disp(dst, RSP, op.a as i32);
            if !reg_only {
                db.store_mem(dst, RSP, op.d as i32, 8);
            }
            return Some(st);
        }
        OP_PARAMADDR if ty == TY_PTR && sub == 0 && op.a <= 0x7FFF_FFFF && op.d <= 0x7FFF_FFFF => {
            let dst = if rd != 0xFF { rd } else { RAX };
            db.rex(true, dst, 0, RBP, false);
            db.put(0x8D);
            db.mem_disp(dst, RBP, op.a as i32);
            if !reg_only {
                db.store_mem(dst, RSP, op.d as i32, 8);
            }
            return Some(st);
        }
        OP_GLOBALADDR if ty == TY_PTR && sub <= 2 && rd != 0xFF && reg_only => {
            let src = if sub == 0 { S_DATA_A } else if sub == 1 { S_RODATA_A } else { S_GOT_A };
            let target = match ctx {
                Some(c) => match c.src_value(src as u32, op) {
                    Some(v) => v,
                    None => {
                        st.bad_id = true;
                        0
                    }
                },
                None => 0,
            };
            db.rex(true, rd, 0, 0, false);
            db.put(if sub == 2 { 0x8B } else { 0x8D });
            db.put(((rd & 7) << 3) | 5);
            db.rel32_hole(target, pc0, do_patch, &mut st.bad);
            return Some(st);
        }
        OP_FUNCADDR if ty == TY_PTR && sub == 0 && rd != 0xFF && reg_only => {
            let target = match ctx {
                Some(c) => match c.src_value(S_FUNC_A as u32, op) {
                    Some(v) => v,
                    None => {
                        st.bad_id = true;
                        0
                    }
                },
                None => 0,
            };
            db.rex(true, rd, 0, 0, false);
            db.put(0x8D);
            db.put(((rd & 7) << 3) | 5);
            db.rel32_hole(target, pc0, do_patch, &mut st.bad);
            return Some(st);
        }
        OP_PARAM if is_gpr_scalar(ty) && sub < 6 && rd != 0xFF && op.d <= 0x7FFF_FFFF => {
            let sz = ty_bytes(ty);
            let preg = SYSV_GPRS[sub as usize];
            db.mov_zext(rd, preg, sz);
            if !reg_only {
                db.store_mem(rd, RSP, op.d as i32, sz);
            }
            return Some(st);
        }
        OP_ARG if is_gpr_scalar(ty) && sub < 6 && ra != 0xFF => {
            let sz = ty_bytes(ty);
            let areg = SYSV_GPRS[sub as usize];
            db.mov_copy(areg, ra, sz);
            return Some(st);
        }
        OP_ARGS if ra != 0xFF => {
            if ty == TY_PTR && sub == 0 {
                db.mov_copy(RDI, ra, 8);
                return Some(st);
            }
            if matches!(ty, TY_I8 | TY_I16) && sub < 6 {
                let areg = SYSV_GPRS[sub as usize];
                db.mov_sext(areg, ra, ty_bytes(ty), true);
                return Some(st);
            }
        }
        OP_ARGSTK if is_gpr_scalar(ty) && sub <= 1 && ra != 0xFF && op.b <= 0x7FFF_FFFF => {
            let sz = if sub == 0 { 8 } else { ty_bytes(ty) };
            db.store_mem(ra, RSP, op.b as i32, sz);
            return Some(st);
        }
        OP_RETVAL if rd != 0xFF && op.d <= 0x7FFF_FFFF => {
            if sub == 0 && is_gpr_scalar(ty) {
                let sz = ty_bytes(ty);
                db.mov_zext(rd, RAX, sz);
                if !reg_only {
                    db.store_mem(rd, RSP, op.d as i32, sz);
                }
                return Some(st);
            }
            if sub == 1 && ty == TY_I64 {
                db.mov_zext(rd, RDX, 8);
                if !reg_only {
                    db.store_mem(rd, RSP, op.d as i32, 8);
                }
                return Some(st);
            }
        }
        OP_RETI if is_gpr_scalar(ty) && sub <= 5 && ra != 0xFF => {
            db.mov_copy(RAX, ra, ty_bytes(ty));
            if sub == 1 {
                db.put(0xC3);
            } else {
                let n_saved = match sub {
                    0 => 0,
                    2 => 2,
                    3 => 4,
                    _ => 5,
                };
                db.epilogue(n_saved);
            }
            return Some(st);
        }
        OP_CALLIND if ty == TY_I64 && sub == 0 && ra != 0xFF => {
            db.imm_const(RAX, op.d as u64, 4);
            db.rex(false, 0, 0, ra, false);
            db.put(0xFF);
            db.modrm_rr(2, ra);
            return Some(st);
        }
        OP_LOAD if sub == 0 && is_gpr_scalar(ty) && op.b <= 0x7FFF_FFFF && op.d <= 0x7FFF_FFFF => {
            let sz = ty_bytes(ty);
            if ra != 0xFF && rd != 0xFF {
                db.load_mem(rd, ra, op.b as i32, sz);
                if !reg_only {
                    db.store_mem(rd, RSP, op.d as i32, sz);
                }
                return Some(st);
            }
            if ra != 0xFF {
                db.load_mem(RAX, ra, op.b as i32, sz);
                db.store_mem(RAX, RSP, op.d as i32, sz);
                return Some(st);
            }
            if rd != 0xFF && op.a <= 0x7FFF_FFFF {
                db.load_mem(RAX, RSP, op.a as i32, 8);
                db.load_mem(rd, RAX, op.b as i32, sz);
                if !reg_only {
                    db.store_mem(rd, RSP, op.d as i32, sz);
                }
                return Some(st);
            }
        }
        OP_STORE if sub == 0 && is_gpr_scalar(ty) && op.b <= 0x7FFF_FFFF => {
            let sz = ty_bytes(ty);
            if ra != 0xFF && rb != 0xFF {
                db.store_mem(ra, rb, op.b as i32, sz);
                return Some(st);
            }
            if ra != 0xFF && op.d <= 0x7FFF_FFFF {
                db.load_mem(RCX, RSP, op.d as i32, 8);
                db.store_mem(ra, RCX, op.b as i32, sz);
                return Some(st);
            }
            if rb != 0xFF && op.a <= 0x7FFF_FFFF {
                db.load_mem(RAX, RSP, op.a as i32, sz);
                db.store_mem(RAX, rb, op.b as i32, sz);
                return Some(st);
            }
        }
        OP_LOAD_IDX
            if sub <= 3 && is_gpr_scalar(ty) && ra != 0xFF && rb != 0xFF && rd != 0xFF && op.d <= 0x7FFF_FFFF =>
        {
            let sz = ty_bytes(ty);
            db.load_idx(rd, ra, rb, sub, sz);
            if !reg_only {
                db.store_mem(rd, RSP, op.d as i32, sz);
            }
            return Some(st);
        }
        OP_STORE_IDX if sub <= 3 && is_gpr_scalar(ty) && ra != 0xFF && rb != 0xFF && rd != 0xFF => {
            let sz = ty_bytes(ty);
            db.store_idx(ra, rb, rd, sub, sz);
            return Some(st);
        }
        OP_PTRIDX if ty == TY_PTR && sub <= 3 && ra != 0xFF && rb != 0xFF && rd != 0xFF && op.d <= 0x7FFF_FFFF => {
            db.rex(true, rd, rb, ra, false);
            db.put(0x8D);
            db.mem_idx(rd, ra, rb, sub);
            if !reg_only {
                db.store_mem(rd, RSP, op.d as i32, 8);
            }
            return Some(st);
        }
        OP_ADD | OP_AND | OP_OR | OP_XOR | OP_MUL if sub == 0 && ra != 0xFF && rb != 0xFF && rd != 0xFF => {
            let narrow_ok = matches!(op.code, OP_AND | OP_OR | OP_XOR) && is_gpr_scalar(ty);
            let wide_ok = matches!(ty, TY_I32 | TY_I64 | TY_PTR) && (op.code != OP_MUL || ty != TY_PTR);
            if (narrow_ok || wide_ok) && op.d <= 0x7FFF_FFFF {
                let sz = ty_bytes(ty);
                let w64 = sz == 8;
                if op.code == OP_ADD && rd != ra && rd != rb {
                    // 3-address `lea rd, [ra + rb]` (4-5 B, zero mov!)
                    db.rex(w64, rd, rb, ra, false);
                    db.put(0x8D);
                    db.mem_idx(rd, ra, rb, 0);
                } else {
                    let rhs = if rd == ra {
                        rb
                    } else if rd == rb {
                        ra
                    } else {
                        db.mov_copy(rd, ra, sz);
                        rb
                    };
                    if op.code == OP_MUL {
                        db.rex(w64, rd, 0, rhs, false);
                        db.put(0x0F);
                        db.put(0xAF);
                        db.modrm_rr(rd, rhs);
                    } else {
                        let opc = match op.code {
                            OP_ADD => 0x01,
                            OP_OR => 0x09,
                            OP_AND => 0x21,
                            _ => 0x31,
                        };
                        db.alu_rr(opc, rd, rhs, w64);
                    }
                }
                if !reg_only {
                    db.store_mem(rd, RSP, op.d as i32, sz);
                }
                return Some(st);
            }
        }
        OP_SUB
            if sub == 0
                && matches!(ty, TY_I32 | TY_I64 | TY_PTR)
                && ra != 0xFF
                && rb != 0xFF
                && rd != 0xFF
                && op.d <= 0x7FFF_FFFF =>
        {
            let sz = ty_bytes(ty);
            let w64 = sz == 8;
            if rd == ra {
                db.alu_rr(0x29, rd, rb, w64);
            } else if rd == rb {
                db.mov_copy(RAX, ra, sz);
                db.alu_rr(0x29, RAX, rb, w64);
                db.mov_copy(rd, RAX, sz);
            } else {
                db.mov_copy(rd, ra, sz);
                db.alu_rr(0x29, rd, rb, w64);
            }
            if !reg_only {
                db.store_mem(rd, RSP, op.d as i32, sz);
            }
            return Some(st);
        }
        OP_SHL | OP_LSHR | OP_ASHR
            if sub == 0
                && matches!(ty, TY_I32 | TY_I64)
                && ra != 0xFF
                && rb != 0xFF
                && rd != 0xFF
                && op.d <= 0x7FFF_FFFF =>
        {
            let sz = ty_bytes(ty);
            let w64 = sz == 8;
            let ext = if op.code == OP_SHL { 4 } else if op.code == OP_LSHR { 5 } else { 7 };
            // Load shift count into `ecx` first (so `rd == rb` never clobbers `cl`!).
            db.mov_copy(RCX, rb, 4);
            db.mov_copy(rd, ra, sz);
            db.rex(w64, 0, 0, rd, false);
            db.put(0xD3);
            db.modrm_rr(ext, rd);
            if !reg_only {
                db.store_mem(rd, RSP, op.d as i32, sz);
            }
            return Some(st);
        }
        OP_ADDI
            if sub == 0
                && matches!(ty, TY_I32 | TY_I64 | TY_PTR)
                && ra != 0xFF
                && rd != 0xFF
                && op.b <= 0x7FFF_FFFF
                && op.d <= 0x7FFF_FFFF =>
        {
            let sz = ty_bytes(ty);
            let w64 = sz == 8;
            if op.b == 0 {
                db.mov_copy(rd, ra, sz);
            } else if rd != ra {
                db.rex(w64, rd, 0, ra, false);
                db.put(0x8D);
                db.mem_disp(rd, ra, op.b as i32);
            } else {
                db.alu_ri(0, rd, op.b, w64);
            }
            if !reg_only {
                db.store_mem(rd, RSP, op.d as i32, sz);
            }
            return Some(st);
        }
        OP_SUBI
            if sub == 0
                && matches!(ty, TY_I32 | TY_I64 | TY_PTR)
                && ra != 0xFF
                && rd != 0xFF
                && op.b <= 0x7FFF_FFFF
                && op.d <= 0x7FFF_FFFF =>
        {
            let sz = ty_bytes(ty);
            let w64 = sz == 8;
            db.mov_copy(rd, ra, sz);
            if op.b != 0 {
                db.alu_ri(5, rd, op.b, w64);
            }
            if !reg_only {
                db.store_mem(rd, RSP, op.d as i32, sz);
            }
            return Some(st);
        }
        OP_ANDI if sub == 0 && is_gpr_scalar(ty) && ra != 0xFF && rd != 0xFF && op.d <= 0x7FFF_FFFF => {
            let sz = ty_bytes(ty);
            // 32-bit `and rd32, imm` zero-extends upper 32 bits to 0 (exact for all `u32` `op.b`, even on `TY_I64`!).
            db.mov_copy(rd, ra, 4);
            db.alu_ri(4, rd, op.b, false);
            if !reg_only {
                db.store_mem(rd, RSP, op.d as i32, sz);
            }
            return Some(st);
        }
        OP_ORI | OP_XORI
            if sub == 0
                && is_gpr_scalar(ty)
                && ra != 0xFF
                && rd != 0xFF
                && op.b <= 0x7FFF_FFFF
                && op.d <= 0x7FFF_FFFF =>
        {
            let sz = ty_bytes(ty);
            let imm_ok = match ty {
                TY_I8 => op.b < 256,
                TY_I16 => op.b < 65536,
                _ => true,
            };
            if imm_ok {
                let w64 = sz == 8;
                db.mov_copy(rd, ra, sz);
                if op.b != 0 {
                    db.alu_ri(if op.code == OP_ORI { 1 } else { 6 }, rd, op.b, w64);
                }
                if !reg_only {
                    db.store_mem(rd, RSP, op.d as i32, sz);
                }
                return Some(st);
            }
        }
        OP_SHLI | OP_LSHRI | OP_ASHRI if sub == 0 && ra != 0xFF && rd != 0xFF && op.d <= 0x7FFF_FFFF => {
            let ok = if op.code == OP_LSHRI { is_gpr_scalar(ty) } else { matches!(ty, TY_I32 | TY_I64 | TY_PTR) };
            if ok {
                let sz = ty_bytes(ty);
                let amt = (op.b & ((sz as u32) * 8 - 1)) as u8;
                let ext = if op.code == OP_SHLI { 4 } else if op.code == OP_LSHRI { 5 } else { 7 };
                db.mov_copy(rd, ra, sz);
                if amt != 0 {
                    db.shift_ri(ext, rd, amt, sz == 8);
                }
                if !reg_only {
                    db.store_mem(rd, RSP, op.d as i32, sz);
                }
                return Some(st);
            }
        }
        OP_NEG | OP_NOT
            if sub == 0 && matches!(ty, TY_I32 | TY_I64) && ra != 0xFF && rd != 0xFF && op.d <= 0x7FFF_FFFF =>
        {
            let sz = ty_bytes(ty);
            let w64 = sz == 8;
            db.mov_copy(rd, ra, sz);
            db.rex(w64, 0, 0, rd, false);
            db.put(0xF7);
            db.modrm_rr(if op.code == OP_NEG { 3 } else { 2 }, rd);
            if !reg_only {
                db.store_mem(rd, RSP, op.d as i32, sz);
            }
            return Some(st);
        }
        OP_ZEXT
            if (TY_I16..=TY_I64).contains(&ty)
                && sub < ty
                && ra != 0xFF
                && rd != 0xFF
                && op.d <= 0x7FFF_FFFF =>
        {
            db.mov_zext(rd, ra, ty_bytes(sub));
            if !reg_only {
                db.store_mem(rd, RSP, op.d as i32, ty_bytes(ty));
            }
            return Some(st);
        }
        OP_SEXT
            if (TY_I16..=TY_I64).contains(&ty)
                && sub < ty
                && ra != 0xFF
                && rd != 0xFF
                && op.d <= 0x7FFF_FFFF =>
        {
            db.mov_sext(rd, ra, ty_bytes(sub), ty == TY_I64);
            if ty == TY_I16 {
                db.mov_zext(rd, rd, 2);
            }
            if !reg_only {
                db.store_mem(rd, RSP, op.d as i32, ty_bytes(ty));
            }
            return Some(st);
        }
        OP_TRUNC if ty <= TY_I64 && sub == 0 && ra != 0xFF && rd != 0xFF && op.d <= 0x7FFF_FFFF => {
            let sz = ty_bytes(ty);
            db.mov_zext(rd, ra, sz);
            if !reg_only {
                db.store_mem(rd, RSP, op.d as i32, sz);
            }
            return Some(st);
        }
        OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S
            if matches!(sub, 2 | 3)
                && matches!(ty, TY_I32 | TY_I64)
                && ra != 0xFF
                && rd != 0xFF
                && op.d <= 0x7FFF_FFFF =>
        {
            let is_sub = matches!(op.code, OP_SUBOVF_U | OP_SUBOVF_S);
            let sz = ty_bytes(ty);
            let w64 = sz == 8;
            if sub == 2 && rb != 0xFF {
                if !is_sub {
                    let rhs = if rd == ra {
                        rb
                    } else if rd == rb {
                        ra
                    } else {
                        db.mov_copy(rd, ra, sz);
                        rb
                    };
                    db.alu_rr(0x01, rd, rhs, w64);
                } else if rd == ra {
                    db.alu_rr(0x29, rd, rb, w64);
                } else if rd == rb {
                    db.mov_copy(RAX, ra, sz);
                    db.alu_rr(0x29, RAX, rb, w64);
                    db.mov_copy(rd, RAX, sz);
                } else {
                    db.mov_copy(rd, ra, sz);
                    db.alu_rr(0x29, rd, rb, w64);
                }
                if !reg_only {
                    db.store_mem(rd, RSP, op.d as i32, sz);
                }
                return Some(st);
            }
            if sub == 3 && op.b <= 0x7FFF_FFFF {
                db.mov_copy(rd, ra, sz);
                db.alu_ri(if is_sub { 5 } else { 0 }, rd, op.b, w64);
                if !reg_only {
                    db.store_mem(rd, RSP, op.d as i32, sz);
                }
                return Some(st);
            }
        }
        OP_ICMP_EQ..=OP_ICMP_SLE if rd != 0xFF && ra != 0xFF && op.d <= 0x7FFF_FFFF => {
            let allow_ptr = op.code <= OP_ICMP_ULE;
            let ty_ok = if allow_ptr { is_gpr_scalar(ty) } else { ty <= TY_I64 };
            if ty_ok {
                let sz = ty_bytes(ty);
                let cc = cmp_cc(op.code);
                if sub == 0 && rb != 0xFF {
                    db.cmp_exact(ra, rb, sz);
                    db.setcc_zext(cc, rd);
                    if !reg_only {
                        db.store_mem(rd, RSP, op.d as i32, 1);
                    }
                    return Some(st);
                }
                if sub == 1 && op.b <= 0x7FFF_FFFF {
                    if allow_ptr {
                        db.alu_ri(7, ra, op.b, true);
                    } else if sz == 8 {
                        db.alu_ri(7, ra, op.b, true);
                    } else if sz == 4 {
                        db.alu_ri(7, ra, op.b, false);
                    } else {
                        db.mov_sext(RAX, ra, sz, true);
                        db.alu_ri(7, RAX, op.b, true);
                    }
                    db.setcc_zext(cc, rd);
                    if !reg_only {
                        db.store_mem(rd, RSP, op.d as i32, 1);
                    }
                    return Some(st);
                }
            }
        }
        OP_JMPNZ | OP_JMPZ if ty == TY_I8 && sub == 0 && ra != 0xFF => {
            let target = match ctx {
                Some(c) => match c.src_value(S_BLOCK_B as u32, op) {
                    Some(v) => v,
                    None => {
                        st.bad_id = true;
                        0
                    }
                },
                None => 0,
            };
            db.rex(false, ra, 0, ra, ra >= 4);
            db.put(0x84); // test ra8, ra8
            db.modrm_rr(ra, ra);
            db.put(0x0F);
            db.put(0x80 | if op.code == OP_JMPZ { CC_E } else { CC_NE });
            db.rel32_hole(target, pc0, do_patch, &mut st.bad);
            return Some(st);
        }
        OP_JMP_EQ..=OP_JMP_SLE if ra != 0xFF => {
            let allow_ptr = op.code <= OP_JMP_ULE;
            let ty_ok = if allow_ptr { is_gpr_scalar(ty) } else { ty <= TY_I64 };
            if ty_ok && ((sub == 0 && rb != 0xFF) || (sub == 1 && op.b <= 0x7FFF_FFFF)) {
                let sz = ty_bytes(ty);
                let cc = cmp_cc(op.code);
                let target = match ctx {
                    Some(c) => match c.src_value(S_BLOCK_D as u32, op) {
                        Some(v) => v,
                        None => {
                            st.bad_id = true;
                            0
                        }
                    },
                    None => 0,
                };
                if sub == 0 {
                    db.cmp_exact(ra, rb, sz);
                } else if allow_ptr || sz == 8 {
                    db.alu_ri(7, ra, op.b, true);
                } else if sz == 4 {
                    db.alu_ri(7, ra, op.b, false);
                } else {
                    db.mov_sext(RAX, ra, sz, true);
                    db.alu_ri(7, RAX, op.b, true);
                }
                db.put(0x0F);
                db.put(0x80 | cc);
                db.rel32_hole(target, pc0, do_patch, &mut st.bad);
                return Some(st);
            }
        }
        _ => {}
    }
    None
}

/// Exact emitted byte count of `op` (0 if missing stencil). Matches `x86_measure` in `cg_x86.metal` line for line.
#[inline]
pub fn measure_op(t: &X86Tables, op: &Op) -> u32 {
    let id = t.stencil_id(op);
    if id == X86_NO_STENCIL {
        return 0;
    }
    let mut db = DBuf::new();
    if try_direct(None, op, 0, &mut db).is_some() {
        return db.n as u32;
    }
    let (_, mut len, _, _) = t.info(id);
    let ra = x86_cache_reg(unpack_ca(op.flags));
    if ra != 0xFF {
        let (_, w) = ca_slot_width(op);
        if w != 0 {
            len += st_rsp_len(ra, w);
        }
    }
    let rb = x86_cache_reg(unpack_cb(op.flags));
    if rb != 0xFF {
        let (_, w) = cb_slot_width(op);
        if w != 0 {
            len += st_rsp_len(rb, w);
        }
    }
    let rd = x86_cache_reg(unpack_fd(op.flags));
    if rd != 0xFF {
        if op.code == OP_STORE_IDX {
            len += st_rsp_len(rd, 8);
        } else {
            let (src_r, w) = fd_src_width(op);
            if src_r != 0xFF {
                len += mov_from_reg_len(rd, src_r, w);
            }
        }
    }
    len as u32
}

#[derive(Clone, Copy)]
pub struct X86EmitCtx<'a> {
    pub t: &'a X86Tables,
    /// Per-op byte offset relative to `text_vm` (length `n_ops`).
    pub op_byte_off: &'a [u32],
    pub block_first: &'a [u32],
    pub func_first: &'a [u32],
    /// Layout fields: `LF_TEXT_VM`, `LF_RODATA_VM`, `LF_GOT_VM`, `LF_DATA_VM`, `LF_TVARS_REL`.
    pub layout: &'a [u64; N_LAYOUT],
    /// Optional per-function-id byte offset relative to `text_vm` (used when dead-stripped).
    pub func_byte_off: Option<&'a [u32]>,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct X86OpStatus {
    pub no_stencil: bool,
    pub bad: bool,
    pub bad_id: bool,
}

#[inline]
fn plus_addend(p: u32) -> u64 {
    match p {
        1 => 1,
        2 => 2,
        3 => 4,
        4 => 8,
        _ => 0,
    }
}

impl X86EmitCtx<'_> {
    fn block_vm(&self, b: u32) -> Option<u64> {
        let o = *self.block_first.get(b as usize)? as usize;
        Some(self.layout[LF_TEXT_VM as usize] + *self.op_byte_off.get(o)? as u64)
    }

    fn func_vm(&self, f: u32) -> Option<u64> {
        let off = match self.func_byte_off {
            Some(fo) => *fo.get(f as usize)?,
            None => *self.op_byte_off.get(*self.func_first.get(f as usize)? as usize)?,
        };
        Some(self.layout[LF_TEXT_VM as usize] + off as u64)
    }

    fn src_value(&self, src: u32, op: &Op) -> Option<u64> {
        let l = self.layout;
        let v = match (src & 15) as u8 {
            S_D => op.d as u64,
            S_A => op.a as u64,
            S_B => op.b as u64,
            S_IMM64 => op.a as u64 | ((op.b as u64) << 32),
            S_BLOCK_A => self.block_vm(op.a)?,
            S_BLOCK_B => self.block_vm(op.b)?,
            S_BLOCK_D => self.block_vm(op.d)?,
            S_FUNC_A => self.func_vm(op.a)?,
            S_DATA_A => l[LF_DATA_VM as usize] + op.a as u64,
            S_RODATA_A => l[LF_RODATA_VM as usize] + op.a as u64,
            S_GOT_A => l[LF_GOT_VM as usize] + 8 * op.a as u64,
            S_TVAR_A => l[LF_DATA_VM as usize] + l[LF_TVARS_REL as usize] + 24 * op.a as u64,
            _ => 0,
        };
        Some(v.wrapping_add(plus_addend((src >> 4) & 15)))
    }
}

/// Emit `op` into `out` (exact length `measure_op(ctx.t, op)`) at virtual address `pc0`.
/// Mirrors `x86_emit` in `shaders/cg_x86.metal` byte for byte.
pub fn emit_op(ctx: &X86EmitCtx<'_>, op: &Op, out: &mut [u8], pc0: u64) -> X86OpStatus {
    let id = ctx.t.stencil_id(op);
    if id == X86_NO_STENCIL {
        return X86OpStatus { no_stencil: true, bad: false, bad_id: false };
    }
    let mut db = DBuf::new();
    if let Some(st) = try_direct(Some(ctx), op, pc0, &mut db) {
        out[..db.n].copy_from_slice(&db.b[..db.n]);
        return st;
    }

    let mut st = X86OpStatus::default();
    let mut pos = 0usize;

    // 1. Pre-stencil register-cache operand syncs (`ca`, `cb`, and `OP_STORE_IDX` `fd`).
    let ra = x86_cache_reg(unpack_ca(op.flags));
    if ra != 0xFF {
        let (slot, w) = ca_slot_width(op);
        if w != 0 {
            pos += XAsm::emit_st_rsp_raw(&mut out[pos..], ra, w, slot);
        }
    }
    let rb = x86_cache_reg(unpack_cb(op.flags));
    if rb != 0xFF {
        let (slot, w) = cb_slot_width(op);
        if w != 0 {
            pos += XAsm::emit_st_rsp_raw(&mut out[pos..], rb, w, slot);
        }
    }
    let rd = x86_cache_reg(unpack_fd(op.flags));
    if rd != 0xFF && op.code == OP_STORE_IDX {
        pos += XAsm::emit_st_rsp_raw(&mut out[pos..], rd, 8, op.b);
    }

    // 2. Stencil body copy + hole patching.
    let (byte_off, n_bytes, hole_off, n_holes) = ctx.t.info(id);
    let body_start = pos;
    out[body_start..body_start + n_bytes].copy_from_slice(&ctx.t.bytes[byte_off..byte_off + n_bytes]);
    for h in 0..n_holes {
        let packed = ctx.t.holes[hole_off + h];
        let hoff = (packed & 0xFF) as usize;
        let kind = ((packed >> 8) & 0xFF) as u8;
        let src = (packed >> 16) & 0xFF;
        let Some(v) = ctx.src_value(src, op) else {
            st.bad_id = true;
            continue;
        };
        let at = body_start + hoff;
        match kind {
            XK_DISP32 => {
                out[at..at + 4].copy_from_slice(&(v as u32).to_le_bytes());
            }
            XK_IMM64 => {
                out[at..at + 8].copy_from_slice(&v.to_le_bytes());
            }
            XK_REL32 => {
                let pc_next = pc0 + (at as u64) + 4;
                let rel = (v as i64).wrapping_sub(pc_next as i64);
                if rel < i32::MIN as i64 || rel > i32::MAX as i64 {
                    st.bad = true;
                }
                out[at..at + 4].copy_from_slice(&(rel as i32).to_le_bytes());
            }
            XK_IMM8 => {
                out[at] = v as u8;
            }
            _ => {}
        }
    }
    pos += n_bytes;

    // 3. Post-stencil register-cache destination mirror (`fd`).
    if rd != 0xFF && op.code != OP_STORE_IDX {
        let (src_r, w) = fd_src_width(op);
        if src_r != 0xFF {
            pos += XAsm::emit_mov_from_reg_raw(&mut out[pos..], rd, src_r, w);
        }
    }
    debug_assert_eq!(pos, out.len());
    st
}
