//! CPU Twin of `shaders/cg_x86.metal`: measures exact byte lengths and emits x86_64 machine code from `X86Tables`.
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

/// Exact emitted byte count of `op` (0 if missing stencil). Matches `x86_measure` in `cg_x86.metal` line for line.
#[inline]
pub fn measure_op(t: &X86Tables, op: &Op) -> u32 {
    let id = t.stencil_id(op);
    if id == X86_NO_STENCIL {
        return 0;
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
