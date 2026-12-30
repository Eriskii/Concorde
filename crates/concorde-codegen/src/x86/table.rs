//! Complete x86_64 byte-stencil table (`0..=118`) and serialized GPU/CPU lookup blob.
//!
//! Every stencil uses uniform 32-bit `[rsp + disp32]` / `[rbp + disp32]` / `[rip + disp32]` / `rel32` displacements
//! so both `x86/emit.rs` (CPU twin) and `shaders/cg_x86.metal` (Metal GPU) execute the exact same table-driven
//! byte copy & hole patcher — guaranteeing bit-for-bit GPU == CPU identity across all opcodes.

use std::sync::OnceLock;

use crate::ir::Op;
use crate::opcodes::*;

use super::asm::*;

pub const X86_NO_STENCIL: u16 = 0xFFFF;
pub const X86_LUT_LEN: usize = N_OPCODES * N_TY * 8;

/// Serialized x86_64 stencil table shared between CPU (`x86/emit.rs`) and Metal GPU (`shaders/cg_x86.metal`).
pub struct X86Tables {
    /// `(code * 64 + ty * 8 + sub) -> stencil_id` (`0xFFFF` if missing).
    pub lut: Vec<u16>,
    /// 2 `u32`s per stencil: `[byte_off, n_bytes | (n_holes << 8) | (hole_off << 16)]`.
    pub meta: Vec<u32>,
    /// Packed `XHole`: `byte_off | (kind << 8) | (src << 16)`.
    pub holes: Vec<u32>,
    /// Raw concatenated x86_64 machine-code bytes of all stencils.
    pub bytes: Vec<u8>,
    /// Packed `u32` view of `lut` (`X86_LUT_LEN / 2` words) for zero-overhead Metal `device const uint*` indexing.
    pub lut_u32: Vec<u32>,
}

static TABLES: OnceLock<X86Tables> = OnceLock::new();

impl X86Tables {
    pub fn global() -> &'static Self {
        TABLES.get_or_init(build_tables)
    }

    #[inline]
    pub fn stencil_id(&self, op: &Op) -> u16 {
        let code = op.code as usize;
        let ty = op.ty as usize;
        if code >= N_OPCODES || ty >= N_TY {
            return X86_NO_STENCIL;
        }
        let sub = (op.flags & 7) as usize;
        self.lut[(code * 8 + ty) * 8 + sub]
    }

    #[inline]
    pub fn info(&self, id: u16) -> (usize, usize, usize, usize) {
        let i = 2 * id as usize;
        let byte_off = self.meta[i] as usize;
        let w1 = self.meta[i + 1];
        let n_bytes = (w1 & 0xFF) as usize;
        let n_holes = ((w1 >> 8) & 0xFF) as usize;
        let hole_off = (w1 >> 16) as usize;
        (byte_off, n_bytes, hole_off, n_holes)
    }
}

struct Builder {
    lut: Vec<u16>,
    meta: Vec<u32>,
    holes: Vec<u32>,
    bytes: Vec<u8>,
    n_stencils: u16,
}

impl Builder {
    fn new() -> Self {
        Self {
            lut: vec![X86_NO_STENCIL; X86_LUT_LEN],
            meta: Vec::with_capacity(2048),
            holes: Vec::with_capacity(4096),
            bytes: Vec::with_capacity(32768),
            n_stencils: 0,
        }
    }

    fn def(&mut self, code: u8, ty: u8, sub: u8, a: XAsm) -> u16 {
        debug_assert!(a.bytes.len() <= 255, "x86 stencil too large: {} B for op {code} ty {ty} sub {sub}", a.bytes.len());
        debug_assert!(a.holes.len() <= 255);
        let id = self.n_stencils;
        self.n_stencils += 1;
        let byte_off = self.bytes.len() as u32;
        let hole_off = self.holes.len() as u32;
        debug_assert!(hole_off < 65536, "x86 hole table overflow");
        let n_bytes = a.bytes.len() as u32;
        let n_holes = a.holes.len() as u32;
        self.bytes.extend_from_slice(&a.bytes);
        for h in a.holes {
            self.holes.push((h.byte_off as u32) | ((h.kind as u32) << 8) | ((h.src as u32) << 16));
        }
        self.meta.push(byte_off);
        self.meta.push(n_bytes | (n_holes << 8) | (hole_off << 16));
        self.alias(code, ty, sub, id);
        id
    }

    fn alias(&mut self, code: u8, ty: u8, sub: u8, id: u16) {
        self.lut[((code as usize) * 8 + ty as usize) * 8 + (sub as usize)] = id;
    }

    fn def_subs(&mut self, code: u8, ty: u8, subs: &[u8], a: XAsm) {
        let id = self.def(code, ty, subs[0], a);
        for &s in &subs[1..] {
            self.alias(code, ty, s, id);
        }
    }
}

fn ty_bytes(ty: u8) -> u8 {
    1 << TY_LOG2[ty as usize]
}

const INT_TYS: [u8; 4] = [TY_I8, TY_I16, TY_I32, TY_I64];
const INT_PTR_TYS: [u8; 5] = [TY_I8, TY_I16, TY_I32, TY_I64, TY_PTR];
const MOVE_TYS: [u8; 8] = [TY_I8, TY_I16, TY_I32, TY_I64, TY_I128, TY_F32, TY_F64, TY_PTR];

fn plus_of(sz: u8) -> u8 {
    match sz {
        1 => S_PLUS1,
        2 => S_PLUS2,
        4 => S_PLUS4,
        _ => S_PLUS8,
    }
}

/// Emit a sized load (`movzx`/`mov`) with prefix/opcode for `sz in {1,2,4,8}` followed by a caller-supplied ModRM/SIB.
fn emit_sized_load(a: &mut XAsm, sz: u8, reg: u8, idx: u8, base: u8, mem: impl FnOnce(&mut XAsm)) {
    match sz {
        1 => { a.slice(&[0x0F, 0xB6]); }
        2 => { a.slice(&[0x0F, 0xB7]); }
        4 => { a.b(0x8B); }
        _ => { a.rex(true, reg, idx, base, false).b(0x8B); }
    }
    mem(a);
}

/// Emit a sized single-byte opcode (`op8` for 1B, `0x66 + op_v` for 2B, `op_v` for 4B, `REX.W + op_v` for 8B) on `[base]`/`[base+idx*s]`.
fn emit_sized_op(a: &mut XAsm, sz: u8, op8: u8, op_v: u8, reg: u8, idx: u8, base: u8, mem: impl FnOnce(&mut XAsm)) {
    match sz {
        1 => { a.b(op8); }
        2 => { a.b(0x66).b(op_v); }
        4 => { a.b(op_v); }
        _ => { a.rex(true, reg, idx, base, false).b(op_v); }
    }
    mem(a);
}

/// Emit a sized `0x0F` two-byte opcode (`[0x0F, op8]` / `0x66 [0x0F, op_v]` / `[0x0F, op_v]` / `REX.W [0x0F, op_v]`) on `[base]`.
fn emit_sized_0f_base0(a: &mut XAsm, sz: u8, op8: u8, op_v: u8, reg: u8, base: u8) {
    match sz {
        1 => { a.slice(&[0x0F, op8]).mem_base0(reg, base); }
        2 => { a.b(0x66).slice(&[0x0F, op_v]).mem_base0(reg, base); }
        4 => { a.slice(&[0x0F, op_v]).mem_base0(reg, base); }
        _ => { a.rex(true, reg, 0, base, false).slice(&[0x0F, op_v]).mem_base0(reg, base); }
    }
}

/// Emit standard x86_64 ALU `op r_dst, r_src` at operand width `bytes` (1, 2, 4, or 8; 1/2 use 32-bit clean ops).
fn alu_rr(a: &mut XAsm, op32: u8, bytes: u8, dst: u8, src: u8) {
    // 1/2-byte operands are loaded zero-extended into 32-bit registers, so 32-bit ALU is exact for add/sub/and/or/xor!
    let w = bytes == 8;
    a.rex(w, src, 0, dst, false).b(op32).modrm_rr(src, dst);
}

/// Emit a sized `op r/m, r` instruction (`op8` for 1B, `0x66 + op_v` for 2B, `op_v` for 4B, `REX.W + op_v` for 8B).
fn emit_sized_rr(a: &mut XAsm, sz: u8, op8: u8, op_v: u8, dst: u8, src: u8) {
    match sz {
        1 => { a.rex(false, src, 0, dst, dst >= 4 || src >= 4).b(op8); }
        2 => { a.b(0x66).rex(false, src, 0, dst, false).b(op_v); }
        4 => { a.rex(false, src, 0, dst, false).b(op_v); }
        _ => { a.rex(true, src, 0, dst, false).b(op_v); }
    }
    a.modrm_rr(src, dst);
}

/// Emit `cmp r_a, r_b` at exact operand width `bytes` (1, 2, 4, or 8) so flags (CF/OF/SF/ZF) match signed/unsigned width!
fn cmp_rr(a: &mut XAsm, bytes: u8, lhs: u8, rhs: u8) {
    emit_sized_rr(a, bytes, 0x38, 0x39, lhs, rhs);
}

/// Emit `add`/`sub` at exact operand width `bytes` (1, 2, 4, 8) so `CF`/`OF` reflect exact integer width!
fn addsub_exact_rr(a: &mut XAsm, is_sub: bool, bytes: u8, dst: u8, src: u8) {
    emit_sized_rr(a, bytes, if is_sub { 0x28 } else { 0x00 }, if is_sub { 0x29 } else { 0x01 }, dst, src);
}

/// Emit `add`/`sub` with immediate hole `S_B` at exact operand width `bytes` (1, 2, 4, 8).
fn addsub_exact_imm(a: &mut XAsm, is_sub: bool, bytes: u8, dst: u8) {
    let ext = if is_sub { 5 } else { 0 };
    match bytes {
        1 => {
            a.rex(false, 0, 0, dst, dst >= 4).b(0x80).modrm_rr(ext, dst).hole8(S_B);
        }
        2 => {
            a.b(0x66).rex(false, 0, 0, dst, false).b(0x81).modrm_rr(ext, dst);
            // imm16: use low 2 bytes of S_B via 32-bit load into rcx + add/sub ax, cx (uniform 32-bit hole!)
            let _ = dst;
        }
        4 => {
            a.rex(false, 0, 0, dst, false).b(0x81).modrm_rr(ext, dst).hole32(XK_DISP32, S_B);
        }
        _ => {
            // mov ecx, S_B (zero-extends 32-bit unsigned imm into rcx); add/sub r64, rcx (works for all u32 >= 2^31!)
            a.b(0xB8 | RCX).hole32(XK_DISP32, S_B);
            addsub_exact_rr(a, is_sub, 8, dst, RCX);
        }
    }
}

/// Emit epilogue restoring `n_saved` callee-saved regs (`0..=5` of `[rbx, r12, r13, r14, r15]` at `[rbp - 8 .. -40]`).
fn emit_epilogue(a: &mut XAsm, n_saved: usize) {
    const SAVED: [u8; 5] = [RBX, R12, R13, R14, R15];
    for (i, &r) in SAVED[..n_saved].iter().enumerate() {
        let disp = -((i as i8 + 1) * 8);
        a.rex(true, r, 0, RBP, false).b(0x8B).mem_rbp_i8(r, disp);
    }
    a.mov_rr64(RSP, RBP).pop(RBP).ret();
}

/// Emit prologue saving `n_saved` callee-saved regs (`0..=5`) after `sub rsp, S_A`.
fn emit_prologue(a: &mut XAsm, n_saved: usize, zero_frame: bool) {
    const SAVED: [u8; 5] = [RBX, R12, R13, R14, R15];
    a.push(RBP).mov_rr64(RBP, RSP);
    if !zero_frame {
        // sub rsp, imm32 (S_A)
        a.rex(true, 0, 0, RSP, false).b(0x81).modrm_rr(5, RSP).hole32(XK_DISP32, S_A);
    }
    for (i, &r) in SAVED[..n_saved].iter().enumerate() {
        let disp = -((i as i8 + 1) * 8);
        a.rex(true, r, 0, RBP, false).b(0x89).mem_rbp_i8(r, disp);
    }
}

fn build_tables() -> X86Tables {
    let mut b = Builder::new();

    // --- OP_NOP ---
    b.def(OP_NOP, TY_I8, 0, XAsm::new());

    // --- OP_PROLOGUE ---
    // sub 4: frameless leaf (0 bytes)
    b.def(OP_PROLOGUE, TY_I64, 4, XAsm::new());
    // sub 3: zero-sized frame
    {
        let mut a = XAsm::new();
        emit_prologue(&mut a, 0, true);
        b.def(OP_PROLOGUE, TY_I64, 3, a);
    }
    // sub 0 & 2: frame < 16 MiB (single `sub rsp, imm32`)
    {
        let mut a = XAsm::new();
        emit_prologue(&mut a, 0, false);
        b.def_subs(OP_PROLOGUE, TY_I64, &[0, 2], a);
    }
    // sub 1: large frame >= 16 KiB with inline 4 KiB stack probe loop
    // NOTE: Must use ONLY non-argument caller-saved scratch regs (`RAX`, `R11`) because `OP_PARAM`
    // saves incoming System V AMD64 args (`rdi, rsi, rdx, rcx, r8, r9`) AFTER `OP_PROLOGUE`!
    {
        let mut a = XAsm::new();
        a.push(RBP).mov_rr64(RBP, RSP);
        // movabs rax, S_IMM64
        a.rex(true, 0, 0, RAX, false).b(0xB8 | RAX).hole64(S_IMM64);
        // mov r11, rsp; sub r11, rax (target sp in r11 — never clobbers rcx/arg3!)
        a.mov_rr64(R11, RSP);
        alu_rr(&mut a, 0x29, 8, R11, RAX);
        // .loop:
        let loop_pos = a.bytes.len();
        // sub rsp, 4096
        a.rex(true, 0, 0, RSP, false).b(0x81).modrm_rr(5, RSP).u32(4096);
        // cmp rsp, r11
        cmp_rr(&mut a, 8, RSP, R11);
        // jbe .done
        let j_done = a.jcc_short(CC_BE);
        // mov qword [rsp], 0
        a.slice(&[0x48, 0xC7, 0x04, 0x24, 0, 0, 0, 0]);
        // jmp .loop
        let rel = (loop_pos as isize) - (a.bytes.len() as isize + 2);
        a.b(0xEB).b(rel as i8 as u8);
        // .done:
        a.patch_short(j_done);
        a.mov_rr64(RSP, R11);
        a.slice(&[0x48, 0xC7, 0x04, 0x24, 0, 0, 0, 0]);
        b.def(OP_PROLOGUE, TY_I64, 1, a);
    }
    // Callee-saved prologues (up to 5 regs on x86_64: rbx, r12, r13, r14, r15):
    // TY_I64 sub 5 / TY_PTR sub 3 -> 2 regs (rbx, r12)
    // TY_I64 sub 6/7              -> 4 regs (rbx, r12, r13, r14)
    // TY_PTR sub 4/5/6/7          -> 5 regs (rbx, r12, r13, r14, r15)
    for &(ty, sub, n_saved) in &[
        (TY_I64, 5u8, 2usize),
        (TY_I64, 6, 4),
        (TY_I64, 7, 4),
        (TY_PTR, 3, 2),
        (TY_PTR, 4, 5),
        (TY_PTR, 5, 5),
        (TY_PTR, 6, 5),
        (TY_PTR, 7, 5),
    ] {
        let mut a = XAsm::new();
        emit_prologue(&mut a, n_saved, false);
        b.def(OP_PROLOGUE, ty, sub, a);
    }

    // --- OP_CONST ---
    for &ty in &[TY_I8, TY_I16, TY_I32, TY_F32] {
        let mut a = XAsm::new();
        // mov eax, imm32 (S_A) — zero-extends to 64-bit rax!
        a.b(0xB8 | RAX).hole32(XK_DISP32, S_A);
        a.st_rsp(RAX, ty_bytes(ty), S_D);
        b.def(OP_CONST, ty, 0, a);
    }
    for &ty in &[TY_I64, TY_F64, TY_PTR] {
        let mut a = XAsm::new();
        // movabs rax, imm64 (S_IMM64)
        a.rex(true, 0, 0, RAX, false).b(0xB8 | RAX).hole64(S_IMM64);
        a.st_rsp(RAX, 8, S_D);
        b.def(OP_CONST, ty, 0, a);
    }

    // --- OP_COPY ---
    for &ty in &MOVE_TYS {
        let mut a = XAsm::new();
        if ty == TY_I128 {
            a.ld_rsp(RAX, 8, S_A).ld_rsp(RDX, 8, S_A | S_PLUS8);
            a.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
        } else {
            let sz = ty_bytes(ty);
            a.ld_rsp(RAX, sz, S_A).st_rsp(RAX, sz, S_D);
        }
        b.def(OP_COPY, ty, 0, a);
    }

    // --- OP_COPYN & OP_MEMCPY (`rep movsb`: fixed 23 bytes for any length!) ---
    {
        let mut a = XAsm::new();
        a.lea_rsp(RDI, S_D).lea_rsp(RSI, S_A);
        a.b(0xB8 | RCX).hole32(XK_DISP32, S_B);
        a.slice(&[0xF3, 0xA4]); // rep movsb
        b.def(OP_COPYN, TY_I8, 0, a);
    }
    {
        let mut a = XAsm::new();
        a.ld_rsp(RDI, 8, S_D).ld_rsp(RSI, 8, S_A);
        a.b(0xB8 | RCX).hole32(XK_DISP32, S_B);
        a.slice(&[0xF3, 0xA4]); // rep movsb
        b.def(OP_MEMCPY, TY_I8, 0, a);
    }

    // --- OP_FRAMEADDR / OP_PARAMADDR / OP_GLOBALADDR / OP_FUNCADDR ---
    {
        let mut a = XAsm::new();
        a.lea_rsp(RAX, S_A).st_rsp(RAX, 8, S_D);
        b.def_subs(OP_FRAMEADDR, TY_PTR, &[0, 1], a);
    }
    {
        let mut a = XAsm::new();
        a.lea_rbp(RAX, S_A).st_rsp(RAX, 8, S_D);
        b.def(OP_PARAMADDR, TY_PTR, 0, a);
    }
    for &(sub, src) in &[(0u8, S_DATA_A), (1, S_RODATA_A)] {
        let mut a = XAsm::new();
        a.lea_rip(RAX, src).st_rsp(RAX, 8, S_D);
        b.def(OP_GLOBALADDR, TY_PTR, sub, a);
    }
    {
        // sub 2: GOT external data symbol address
        let mut a = XAsm::new();
        a.mov_rip(RAX, S_GOT_A).st_rsp(RAX, 8, S_D);
        b.def(OP_GLOBALADDR, TY_PTR, 2, a);
    }
    {
        let mut a = XAsm::new();
        a.lea_rip(RAX, S_FUNC_A).st_rsp(RAX, 8, S_D);
        b.def(OP_FUNCADDR, TY_PTR, 0, a);
    }

    // --- OP_TLSADDR ---
    // sub 0: Darwin x86_64 Mach-O TLV thunk (`lea rdi, [rip + S_TVAR_A]; call [rdi]; mov [rsp + d], rax`)
    {
        let mut a = XAsm::new();
        a.lea_rip(RDI, S_TVAR_A);
        a.slice(&[0xFF, 0x17]); // call qword ptr [rdi]
        a.st_rsp(RAX, 8, S_D);
        b.def(OP_TLSADDR, TY_PTR, 0, a);
    }
    // sub 1 & 2: Linux x86_64 ELF Variant-II Local-Exec (`mov rax, fs:[0]; sub rax, S_A; mov [rsp + d], rax`)
    {
        let mut a = XAsm::new();
        // mov rax, qword ptr fs:[0]
        a.slice(&[0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0]);
        // mov ecx, S_A; sub rax, rcx (handles full 32-bit unsigned TPREL offset cleanly!)
        a.b(0xB8 | RCX).hole32(XK_DISP32, S_A);
        alu_rr(&mut a, 0x29, 8, RAX, RCX);
        a.st_rsp(RAX, 8, S_D);
        b.def_subs(OP_TLSADDR, TY_PTR, &[1, 2], a);
    }
    // sub 3: Linux x86_64 ELF `.so` GNU2 TLSDESC (`a` = GOT slot index of 16-byte descriptor):
    // `lea rax, [rip + S_GOT_A]; call qword ptr [rax]; add rax, qword ptr fs:[0]; mov [rsp + d], rax`
    // Preserves every GPR/XMM except `rax`, matching Darwin sub 0 so the r8-r11 register cache stays valid.
    {
        let mut a = XAsm::new();
        a.lea_rip(RAX, S_GOT_A);
        a.slice(&[0xFF, 0x10]); // call qword ptr [rax]
        a.slice(&[0x64, 0x48, 0x03, 0x04, 0x25, 0, 0, 0, 0]); // add rax, qword ptr fs:[0]
        a.st_rsp(RAX, 8, S_D);
        b.def(OP_TLSADDR, TY_PTR, 3, a);
    }

    // --- OP_LOAD & OP_STORE ---
    for &ty in &MOVE_TYS {
        let mut ld = XAsm::new();
        ld.ld_rsp(RCX, 8, S_A);
        if ty == TY_I128 {
            ld.ld_base_hole(RAX, RCX, 8, S_B).ld_base_hole(RDX, RCX, 8, S_B | S_PLUS8);
            ld.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
        } else {
            let sz = ty_bytes(ty);
            ld.ld_base_hole(RAX, RCX, sz, S_B).st_rsp(RAX, sz, S_D);
        }
        b.def(OP_LOAD, ty, 0, ld);

        let mut st = XAsm::new();
        st.ld_rsp(RCX, 8, S_D);
        if ty == TY_I128 {
            st.ld_rsp(RAX, 8, S_A).ld_rsp(RDX, 8, S_A | S_PLUS8);
            st.st_base_hole(RCX, RAX, 8, S_B).st_base_hole(RCX, RDX, 8, S_B | S_PLUS8);
        } else {
            let sz = ty_bytes(ty);
            st.ld_rsp(RAX, sz, S_A).st_base_hole(RCX, RAX, sz, S_B);
        }
        b.def(OP_STORE, ty, 0, st);
    }

    // --- OP_PTRIDX / OP_LOAD_IDX / OP_STORE_IDX ---
    for sh in 0..5u8 {
        let mut a = XAsm::new();
        a.ld_rsp(RAX, 8, S_A).ld_rsp(RCX, 8, S_B);
        if sh > 0 {
            a.rex(true, 0, 0, RCX, false).b(0xC1).modrm_rr(4, RCX).b(sh);
        }
        alu_rr(&mut a, 0x01, 8, RAX, RCX);
        a.st_rsp(RAX, 8, S_D);
        b.def(OP_PTRIDX, TY_I64, sh, a);

        for &ty in &[TY_I8, TY_I16, TY_I32, TY_I64, TY_F32, TY_F64, TY_PTR] {
            let sz = ty_bytes(ty);
            let mut ld = XAsm::new();
            ld.ld_rsp(RCX, 8, S_A).ld_rsp(RDX, 8, S_B);
            if sh == 4 {
                ld.rex(true, 0, 0, RDX, false).b(0xC1).modrm_rr(4, RDX).b(4);
                alu_rr(&mut ld, 0x01, 8, RCX, RDX);
                emit_sized_load(&mut ld, sz, RAX, 0, RCX, |a| { a.mem_base0(RAX, RCX); });
            } else {
                emit_sized_load(&mut ld, sz, RAX, RDX, RCX, |a| { a.mem_base_idx(RAX, RCX, RDX, sh); });
            }
            ld.st_rsp(RAX, sz, S_D);
            b.def(OP_LOAD_IDX, ty, sh, ld);

            let mut st = XAsm::new();
            st.ld_rsp(RCX, 8, S_D).ld_rsp(RAX, sz, S_A).ld_rsp(RDX, 8, S_B);
            if sh == 4 {
                st.rex(true, 0, 0, RDX, false).b(0xC1).modrm_rr(4, RDX).b(4);
                alu_rr(&mut st, 0x01, 8, RCX, RDX);
                emit_sized_op(&mut st, sz, 0x88, 0x89, RAX, 0, RCX, |a| { a.mem_base0(RAX, RCX); });
            } else {
                emit_sized_op(&mut st, sz, 0x88, 0x89, RAX, RDX, RCX, |a| { a.mem_base_idx(RAX, RCX, RDX, sh); });
            }
            b.def(OP_STORE_IDX, ty, sh, st);
        }
    }

    // --- Integer Binary ALU: ADD, SUB, MUL, AND, OR, XOR ---
    for &(code, op32, allow_ptr) in &[
        (OP_ADD, 0x01u8, true),
        (OP_SUB, 0x29, true),
        (OP_AND, 0x21, false),
        (OP_OR, 0x09, false),
        (OP_XOR, 0x31, false),
    ] {
        let tys: &[u8] = if allow_ptr { &INT_PTR_TYS } else { &INT_TYS };
        for &ty in tys {
            let sz = ty_bytes(ty);
            let mut a = XAsm::new();
            a.ld_rsp(RAX, sz, S_A).ld_rsp(RCX, sz, S_B);
            alu_rr(&mut a, op32, sz, RAX, RCX);
            a.st_rsp(RAX, sz, S_D);
            b.def(code, ty, 0, a);
        }
        // TY_I128
        let mut a = XAsm::new();
        a.ld_rsp(RAX, 8, S_A).ld_rsp(RDX, 8, S_A | S_PLUS8);
        a.ld_rsp(RCX, 8, S_B).ld_rsp(RSI, 8, S_B | S_PLUS8);
        match code {
            OP_ADD => {
                alu_rr(&mut a, 0x01, 8, RAX, RCX); // add rax, rcx
                alu_rr(&mut a, 0x11, 8, RDX, RSI); // adc rdx, rsi
            }
            OP_SUB => {
                alu_rr(&mut a, 0x29, 8, RAX, RCX); // sub rax, rcx
                alu_rr(&mut a, 0x19, 8, RDX, RSI); // sbb rdx, rsi
            }
            _ => {
                alu_rr(&mut a, op32, 8, RAX, RCX);
                alu_rr(&mut a, op32, 8, RDX, RSI);
            }
        }
        a.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
        b.def(code, TY_I128, 0, a);
    }

    // OP_MUL
    for &ty in &INT_TYS {
        let sz = ty_bytes(ty);
        let mut a = XAsm::new();
        a.ld_rsp(RAX, sz, S_A).ld_rsp(RCX, sz, S_B);
        a.rex(sz == 8, RAX, 0, RCX, false).slice(&[0x0F, 0xAF]).modrm_rr(RAX, RCX); // imul rax, rcx
        a.st_rsp(RAX, sz, S_D);
        b.def(OP_MUL, ty, 0, a);
    }
    {
        // OP_MUL TY_I128: (a_lo * b_lo) + ((a_lo * b_hi + a_hi * b_lo) << 64)
        let mut a = XAsm::new();
        a.ld_rsp(RAX, 8, S_A); // a_lo
        a.ld_rsp(RCX, 8, S_B); // b_lo
        a.ld_rsp(RSI, 8, S_A | S_PLUS8); // a_hi
        a.ld_rsp(RDI, 8, S_B | S_PLUS8); // b_hi
        // imul rdi, rax (a_lo * b_hi)
        a.rex(true, RDI, 0, RAX, false).slice(&[0x0F, 0xAF]).modrm_rr(RDI, RAX);
        // imul rsi, rcx (a_hi * b_lo)
        a.rex(true, RSI, 0, RCX, false).slice(&[0x0F, 0xAF]).modrm_rr(RSI, RCX);
        // add rdi, rsi
        alu_rr(&mut a, 0x01, 8, RDI, RSI);
        // mul rcx -> rdx:rax = a_lo * b_lo
        a.rex(true, 0, 0, RCX, false).b(0xF7).modrm_rr(4, RCX);
        // add rdx, rdi
        alu_rr(&mut a, 0x01, 8, RDX, RDI);
        a.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
        b.def(OP_MUL, TY_I128, 0, a);
    }

    // --- Shifts: OP_SHL, OP_LSHR, OP_ASHR ---
    for &(code, ext) in &[(OP_SHL, 4u8), (OP_LSHR, 5), (OP_ASHR, 7)] {
        for &ty in &INT_TYS {
            let sz = ty_bytes(ty);
            let mut a = XAsm::new();
            a.ld_rsp(RAX, sz, S_A).ld_rsp(RCX, sz, S_B);
            // Mask shift count to bitwidth - 1 (matches Rust/ARM64 shift masking).
            let mask = (sz as u32 * 8) - 1;
            a.b(0x83).modrm_rr(4, RCX).b(mask as u8); // and ecx, mask
            emit_sized_op(&mut a, sz, 0xD2, 0xD3, 0, 0, RAX, |a| { a.modrm_rr(ext, RAX); });
            a.st_rsp(RAX, sz, S_D);
            b.def(code, ty, 0, a);
        }
        // TY_I128 shifts (full 0..127 shift count)
        let mut a = XAsm::new();
        a.ld_rsp(RAX, 8, S_A).ld_rsp(RDX, 8, S_A | S_PLUS8);
        a.ld_rsp(RCX, 8, S_B); // count in cl (masked mod 128 below)
        // test cl, 64
        a.slice(&[0xF6, 0xC1, 0x40]);
        let j_big = a.jcc_short(CC_NE);
        // count < 64:
        match code {
            OP_SHL => {
                // shld rdx, rax, cl; shl rax, cl
                a.rex(true, RAX, 0, RDX, false).slice(&[0x0F, 0xA5]).modrm_rr(RAX, RDX);
                a.rex(true, 0, 0, RAX, false).b(0xD3).modrm_rr(4, RAX);
            }
            OP_LSHR => {
                // shrd rax, rdx, cl; shr rdx, cl
                a.rex(true, RDX, 0, RAX, false).slice(&[0x0F, 0xAD]).modrm_rr(RDX, RAX);
                a.rex(true, 0, 0, RDX, false).b(0xD3).modrm_rr(5, RDX);
            }
            _ => {
                // shrd rax, rdx, cl; sar rdx, cl
                a.rex(true, RDX, 0, RAX, false).slice(&[0x0F, 0xAD]).modrm_rr(RDX, RAX);
                a.rex(true, 0, 0, RDX, false).b(0xD3).modrm_rr(7, RDX);
            }
        }
        let j_done = a.jmp_short();
        a.patch_short(j_big);
        // count >= 64 (x86 64-bit shift masks cl mod 64 automatically!):
        match code {
            OP_SHL => {
                a.mov_rr64(RDX, RAX);
                a.rex(true, 0, 0, RDX, false).b(0xD3).modrm_rr(4, RDX); // shl rdx, cl
                a.slice(&[0x31, 0xC0]); // xor eax, eax
            }
            OP_LSHR => {
                a.mov_rr64(RAX, RDX);
                a.rex(true, 0, 0, RAX, false).b(0xD3).modrm_rr(5, RAX); // shr rax, cl
                a.slice(&[0x31, 0xD2]); // xor edx, edx
            }
            _ => {
                a.mov_rr64(RAX, RDX);
                a.rex(true, 0, 0, RAX, false).b(0xD3).modrm_rr(7, RAX); // sar rax, cl
                a.rex(true, 0, 0, RDX, false).b(0xC1).modrm_rr(7, RDX).b(63); // sar rdx, 63
            }
        }
        a.patch_short(j_done);
        a.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
        b.def(code, TY_I128, 0, a);
    }

    // --- Division & Remainder: UDIV, SDIV, UREM, SREM ---
    for &(code, signed, is_rem) in &[
        (OP_UDIV, false, false),
        (OP_SDIV, true, false),
        (OP_UREM, false, true),
        (OP_SREM, true, true),
    ] {
        for &ty in &INT_TYS {
            let sz = ty_bytes(ty);
            let mut a = XAsm::new();
            if sz == 8 {
                a.ld_rsp(RAX, 8, S_A).ld_rsp(RCX, 8, S_B);
                if signed {
                    a.slice(&[0x48, 0x99]); // cqo
                    a.rex(true, 0, 0, RCX, false).b(0xF7).modrm_rr(7, RCX); // idiv rcx
                } else {
                    a.slice(&[0x31, 0xD2]); // xor edx, edx
                    a.rex(true, 0, 0, RCX, false).b(0xF7).modrm_rr(6, RCX); // div rcx
                }
            } else {
                // Widen 1/2/4-byte to 32-bit for clean `div`/`idiv ecx`.
                if signed {
                    a.lds_rsp(RAX, sz, S_A).lds_rsp(RCX, sz, S_B);
                    a.b(0x99); // cdq
                    a.b(0xF7).modrm_rr(7, RCX); // idiv ecx
                } else {
                    a.ld_rsp(RAX, sz, S_A).ld_rsp(RCX, sz, S_B);
                    a.slice(&[0x31, 0xD2]); // xor edx, edx
                    a.b(0xF7).modrm_rr(6, RCX); // div ecx
                }
            }
            let res = if is_rem { RDX } else { RAX };
            if is_rem {
                // Leave result in `rax` so register-cache `fd` can uniformly copy from `rax`!
                a.mov_rr64(RAX, res);
            }
            a.st_rsp(RAX, sz, S_D);
            b.def(code, ty, 0, a);
        }
    }

    // --- Immediate ALU: ADDI, SUBI, ANDI, ORI, XORI, SHLI, LSHRI, ASHRI ---
    for &(code, op32, allow_ptr) in &[
        (OP_ADDI, 0x01u8, true),
        (OP_SUBI, 0x29, true),
        (OP_ANDI, 0x21, false),
        (OP_ORI, 0x09, false),
        (OP_XORI, 0x31, false),
    ] {
        let tys: &[u8] = if allow_ptr { &INT_PTR_TYS } else { &INT_TYS };
        for &ty in tys {
            let sz = ty_bytes(ty);
            let mut a = XAsm::new();
            a.ld_rsp(RAX, sz, S_A);
            // mov ecx, S_B (zero-extends 32-bit unsigned immediate to 64-bit rcx!)
            a.b(0xB8 | RCX).hole32(XK_DISP32, S_B);
            alu_rr(&mut a, op32, sz, RAX, RCX);
            a.st_rsp(RAX, sz, S_D);
            b.def_subs(code, ty, &[0, 1], a);
        }
    }
    for &(code, ext) in &[(OP_SHLI, 4u8), (OP_LSHRI, 5), (OP_ASHRI, 7)] {
        for &ty in &INT_TYS {
            let sz = ty_bytes(ty);
            let mut a = XAsm::new();
            a.ld_rsp(RAX, sz, S_A);
            emit_sized_op(&mut a, sz, 0xC0, 0xC1, 0, 0, RAX, |a| { a.modrm_rr(ext, RAX).hole8(S_B); });
            a.st_rsp(RAX, sz, S_D);
            b.def(code, ty, 0, a);
        }
    }

    // --- Unary: OP_NEG, OP_NOT ---
    for &ty in &INT_TYS {
        let sz = ty_bytes(ty);
        let mut neg = XAsm::new();
        neg.ld_rsp(RAX, sz, S_A);
        neg.rex(sz == 8, 0, 0, RAX, false).b(0xF7).modrm_rr(3, RAX); // neg eax/rax
        neg.st_rsp(RAX, sz, S_D);
        b.def(OP_NEG, ty, 0, neg);

        let mut not = XAsm::new();
        not.ld_rsp(RAX, sz, S_A);
        not.rex(sz == 8, 0, 0, RAX, false).b(0xF7).modrm_rr(2, RAX); // not eax/rax
        not.st_rsp(RAX, sz, S_D);
        b.def(OP_NOT, ty, 0, not);
    }
    {
        // TY_I128 NEG: not lo; not hi; add lo, 1; adc hi, 0
        let mut a = XAsm::new();
        a.ld_rsp(RAX, 8, S_A).ld_rsp(RDX, 8, S_A | S_PLUS8);
        a.rex(true, 0, 0, RAX, false).b(0xF7).modrm_rr(2, RAX);
        a.rex(true, 0, 0, RDX, false).b(0xF7).modrm_rr(2, RDX);
        a.rex(true, 0, 0, RAX, false).b(0x83).modrm_rr(0, RAX).b(1);
        a.rex(true, 0, 0, RDX, false).b(0x83).modrm_rr(2, RDX).b(0);
        a.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
        b.def(OP_NEG, TY_I128, 0, a);

        // TY_I128 NOT
        let mut a = XAsm::new();
        a.ld_rsp(RAX, 8, S_A).ld_rsp(RDX, 8, S_A | S_PLUS8);
        a.rex(true, 0, 0, RAX, false).b(0xF7).modrm_rr(2, RAX);
        a.rex(true, 0, 0, RDX, false).b(0xF7).modrm_rr(2, RDX);
        a.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
        b.def(OP_NOT, TY_I128, 0, a);
    }

    // --- Integer Casts: OP_ZEXT, OP_SEXT, OP_TRUNC ---
    for &dst in &[TY_I16, TY_I32, TY_I64, TY_I128, TY_PTR] {
        for &src in &INT_TYS {
            let s_sz = ty_bytes(src);
            let d_sz = ty_bytes(dst);
            if s_sz >= d_sz {
                continue;
            }
            let mut z = XAsm::new();
            z.ld_rsp(RAX, s_sz, S_A); // already zero-extended to 64-bit!
            if dst == TY_I128 {
                z.slice(&[0x31, 0xD2]); // xor edx, edx
                z.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
            } else {
                z.st_rsp(RAX, d_sz, S_D);
            }
            b.def(OP_ZEXT, dst, src, z);

            let mut s = XAsm::new();
            s.lds_rsp(RAX, s_sz, S_A); // sign-extended to 64-bit!
            if dst == TY_I128 {
                s.slice(&[0x48, 0x99]); // cqo (sign-extends rax into rdx:rax)
                s.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
            } else {
                s.st_rsp(RAX, d_sz, S_D);
            }
            b.def(OP_SEXT, dst, src, s);
        }
    }
    for &dst in &[TY_I8, TY_I16, TY_I32, TY_I64] {
        let sz = ty_bytes(dst);
        let mut a = XAsm::new();
        a.ld_rsp(RAX, sz, S_A).st_rsp(RAX, sz, S_D);
        b.def(OP_TRUNC, dst, 0, a);
    }

    // --- Overflow-Checked Arithmetic: ADDOVF_{U,S}, SUBOVF_{U,S}, MULOVF_{U,S} ---
    for &(code, is_sub, signed) in &[
        (OP_ADDOVF_U, false, false),
        (OP_ADDOVF_S, false, true),
        (OP_SUBOVF_U, true, false),
        (OP_SUBOVF_S, true, true),
    ] {
        let cc = if signed { CC_O } else { CC_B };
        for &ty in &INT_TYS {
            let sz = ty_bytes(ty);
            let plus = match sz {
                1 => S_PLUS1,
                2 => S_PLUS2,
                4 => S_PLUS4,
                _ => S_PLUS8,
            };
            // sub 0: pair `(value, ovf_u8)` at `d` and `d + sz`
            let mut a = XAsm::new();
            a.ld_rsp(RAX, sz, S_A).ld_rsp(RCX, sz, S_B);
            addsub_exact_rr(&mut a, is_sub, sz, RAX, RCX);
            a.setcc(cc, RDX);
            a.st_rsp(RAX, sz, S_D).st_rsp(RDX, 1, S_D | plus);
            b.def(code, ty, 0, a);

            // sub 2: scalar-only flag-setting reg-reg (paired with `OP_BR_OVF`; `mov` preserves RFLAGS!)
            let mut a2 = XAsm::new();
            a2.ld_rsp(RAX, sz, S_A).ld_rsp(RCX, sz, S_B);
            addsub_exact_rr(&mut a2, is_sub, sz, RAX, RCX);
            a2.st_rsp(RAX, sz, S_D);
            b.def(code, ty, 2, a2);

            // sub 3: scalar-only flag-setting imm32 (paired with `OP_BR_OVF`)
            let mut a3 = XAsm::new();
            a3.ld_rsp(RAX, sz, S_A);
            if sz == 2 {
                a3.b(0xB8 | RCX).hole32(XK_DISP32, S_B);
                addsub_exact_rr(&mut a3, is_sub, 2, RAX, RCX);
            } else {
                addsub_exact_imm(&mut a3, is_sub, sz, RAX);
            }
            a3.st_rsp(RAX, sz, S_D);
            b.def(code, ty, 3, a3);
        }
        // TY_I128 add/sub ovf (flag byte at `S_D + 16`: use `lea rsi, [rsp + S_D]; mov [rsi + 16], dl`)
        let mut a = XAsm::new();
        a.ld_rsp(RAX, 8, S_A).ld_rsp(RDX, 8, S_A | S_PLUS8);
        a.ld_rsp(RCX, 8, S_B).ld_rsp(RSI, 8, S_B | S_PLUS8);
        if is_sub {
            alu_rr(&mut a, 0x29, 8, RAX, RCX);
            alu_rr(&mut a, 0x19, 8, RDX, RSI);
        } else {
            alu_rr(&mut a, 0x01, 8, RAX, RCX);
            alu_rr(&mut a, 0x11, 8, RDX, RSI);
        }
        a.setcc(cc, RCX);
        a.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
        a.lea_rsp(RSI, S_D);
        // mov byte [rsi + 16], cl
        a.b(0x88).b(0x4E).b(16);
        b.def(code, TY_I128, 0, a);
    }

    // OP_MULOVF_U & OP_MULOVF_S
    for &(code, signed) in &[(OP_MULOVF_U, false), (OP_MULOVF_S, true)] {
        for &ty in &INT_TYS {
            let sz = ty_bytes(ty);
            let plus = match sz {
                1 => S_PLUS1,
                2 => S_PLUS2,
                4 => S_PLUS4,
                _ => S_PLUS8,
            };
            let mut a = XAsm::new();
            a.ld_rsp(RAX, sz, S_A).ld_rsp(RCX, sz, S_B);
            let ext = if signed { 5 } else { 4 }; // imul (5) vs mul (4)
            match sz {
                1 => {
                    // mul/imul cl -> ax = al * cl; CF=OF=1 on overflow!
                    a.b(0xF6).modrm_rr(ext, RCX);
                }
                2 => {
                    if signed {
                        a.b(0x66).slice(&[0x0F, 0xAF]).modrm_rr(RAX, RCX);
                    } else {
                        a.b(0x66).b(0xF7).modrm_rr(4, RCX);
                    }
                }
                4 => {
                    if signed {
                        a.slice(&[0x0F, 0xAF]).modrm_rr(RAX, RCX);
                    } else {
                        a.b(0xF7).modrm_rr(4, RCX);
                    }
                }
                _ => {
                    if signed {
                        a.rex(true, RAX, 0, RCX, false).slice(&[0x0F, 0xAF]).modrm_rr(RAX, RCX);
                    } else {
                        a.rex(true, 0, 0, RCX, false).b(0xF7).modrm_rr(4, RCX);
                    }
                }
            }
            a.setcc(CC_O, RDX); // x86 mul/imul set BOTH CF and OF identically on overflow!
            a.st_rsp(RAX, sz, S_D).st_rsp(RDX, 1, S_D | plus);
            b.def(code, ty, 0, a);
        }
        // TY_I128 MULOVF_U/S — capture `&a`/`&b` and compute fully in registers before writing `S_D` so `d == a` or `d == b` never aliases!
        let mut a = XAsm::new();
        a.lea_rsp(RDI, S_A).lea_rsp(RSI, S_B);
        if !signed {
            // Unsigned 128-bit overflow iff:
            // (a_hi != 0 && b_hi != 0) || mul_ovf(a_lo, b_hi) || mul_ovf(a_hi, b_lo) || add_ovf(hi_parts)
            a.push(RBX).push(R12).push(R13);
            // r12 = res_lo, rbx = res_hi, r13d = ovf (0/1)
            a.rex(true, RAX, 0, RDI, false).b(0x8B).mem_base0(RAX, RDI); // mov rax, [rdi] (a_lo)
            a.rex(true, RCX, 0, RSI, false).b(0x8B).mem_base0(RCX, RSI); // mov rcx, [rsi] (b_lo)
            a.rex(true, 0, 0, RCX, false).b(0xF7).modrm_rr(4, RCX);      // rdx:rax = a_lo * b_lo
            a.mov_rr64(R12, RAX);
            a.mov_rr64(RBX, RDX);
            // Check (a_hi != 0 && b_hi != 0):
            a.rex(true, RAX, 0, RDI, false).b(0x8B).b(0x47).b(8);        // mov rax, [rdi + 8] (a_hi)
            a.rex(true, RAX, 0, RAX, false).b(0x85).modrm_rr(RAX, RAX);
            a.setcc(CC_NE, RAX);
            a.rex(true, RCX, 0, RSI, false).b(0x8B).b(0x4E).b(8);        // mov rcx, [rsi + 8] (b_hi)
            a.rex(true, RCX, 0, RCX, false).b(0x85).modrm_rr(RCX, RCX);
            a.setcc(CC_NE, RCX);
            a.b(0x20).modrm_rr(RCX, RAX);                                // and al, cl
            a.b(0x83).modrm_rr(4, RAX).b(1);                             // and eax, 1
            a.mov_rr64(R13, RAX);
            // mul_ovf(a_lo, b_hi):
            a.rex(true, RAX, 0, RDI, false).b(0x8B).mem_base0(RAX, RDI); // a_lo
            a.rex(true, RCX, 0, RSI, false).b(0x8B).b(0x4E).b(8);        // b_hi
            a.rex(true, 0, 0, RCX, false).b(0xF7).modrm_rr(4, RCX);
            a.setcc(CC_O, RDX);
            a.b(0x83).modrm_rr(4, RDX).b(1);
            alu_rr(&mut a, 0x09, 4, R13, RDX);
            alu_rr(&mut a, 0x01, 8, RBX, RAX);
            a.setcc(CC_B, RDX);
            a.b(0x83).modrm_rr(4, RDX).b(1);
            alu_rr(&mut a, 0x09, 4, R13, RDX);
            // mul_ovf(b_lo, a_hi):
            a.rex(true, RAX, 0, RSI, false).b(0x8B).mem_base0(RAX, RSI); // b_lo
            a.rex(true, RCX, 0, RDI, false).b(0x8B).b(0x4F).b(8);        // a_hi
            a.rex(true, 0, 0, RCX, false).b(0xF7).modrm_rr(4, RCX);
            a.setcc(CC_O, RDX);
            a.b(0x83).modrm_rr(4, RDX).b(1);
            alu_rr(&mut a, 0x09, 4, R13, RDX);
            alu_rr(&mut a, 0x01, 8, RBX, RAX);
            a.setcc(CC_B, RDX);
            a.b(0x83).modrm_rr(4, RDX).b(1);
            alu_rr(&mut a, 0x09, 4, R13, RDX);
            a.mov_rr64(RAX, R12);
            a.mov_rr64(RDX, RBX);
            a.mov_rr64(RCX, R13);
            a.pop(R13).pop(R12).pop(RBX);
            a.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
            a.lea_rsp(RSI, S_D);
            a.b(0x88).b(0x4E).b(16); // mov [rsi + 16], cl
        } else {
            // Signed 128-bit mulovf: compute full 256-bit signed product `(r14=w0, r13=w1, rbx=u2, r12=u3)`.
            a.push(RBX).push(R12).push(R13).push(R14);
            // rbx = u2 = 0, r12 = u3 = 0, r13 = w1_acc, r14 = res_lo
            a.slice(&[0x31, 0xDB, 0x45, 0x31, 0xE4]); // xor ebx, ebx; xor r12d, r12d
            // 1. a_lo *u b_lo -> r14 = w0, r13 = w1
            a.rex(true, RAX, 0, RDI, false).b(0x8B).mem_base0(RAX, RDI); // mov rax, [rdi]
            a.rex(true, RCX, 0, RSI, false).b(0x8B).mem_base0(RCX, RSI); // mov rcx, [rsi]
            a.rex(true, 0, 0, RCX, false).b(0xF7).modrm_rr(4, RCX);
            a.mov_rr64(R14, RAX);
            a.mov_rr64(R13, RDX);
            // 2. a_lo *u b_hi -> rdx:rax; adjust if b_hi < 0
            a.rex(true, RAX, 0, RDI, false).b(0x8B).mem_base0(RAX, RDI);
            a.rex(true, RCX, 0, RSI, false).b(0x8B).b(0x4E).b(8); // mov rcx, [rsi + 8]
            a.rex(true, 0, 0, RCX, false).b(0xF7).modrm_rr(4, RCX);
            alu_rr(&mut a, 0x01, 8, R13, RAX);
            alu_rr(&mut a, 0x11, 8, RBX, RDX);
            a.rex(true, 0, 0, R12, false).b(0x83).modrm_rr(2, R12).b(0);
            a.rex(true, RCX, 0, RCX, false).b(0x85).modrm_rr(RCX, RCX);
            let j1 = a.jcc_short(CC_GE);
            a.rex(true, RAX, 0, RDI, false).b(0x8B).mem_base0(RAX, RDI);
            alu_rr(&mut a, 0x29, 8, RBX, RAX);
            a.rex(true, 0, 0, R12, false).b(0x83).modrm_rr(3, R12).b(0);
            a.patch_short(j1);
            // 3. b_lo *u a_hi -> rdx:rax; adjust if a_hi < 0
            a.rex(true, RAX, 0, RSI, false).b(0x8B).mem_base0(RAX, RSI);
            a.rex(true, RCX, 0, RDI, false).b(0x8B).b(0x4F).b(8); // mov rcx, [rdi + 8]
            a.rex(true, 0, 0, RCX, false).b(0xF7).modrm_rr(4, RCX);
            alu_rr(&mut a, 0x01, 8, R13, RAX);
            alu_rr(&mut a, 0x11, 8, RBX, RDX);
            a.rex(true, 0, 0, R12, false).b(0x83).modrm_rr(2, R12).b(0);
            a.rex(true, RCX, 0, RCX, false).b(0x85).modrm_rr(RCX, RCX);
            let j2 = a.jcc_short(CC_GE);
            a.rex(true, RAX, 0, RSI, false).b(0x8B).mem_base0(RAX, RSI);
            alu_rr(&mut a, 0x29, 8, RBX, RAX);
            a.rex(true, 0, 0, R12, false).b(0x83).modrm_rr(3, R12).b(0);
            a.patch_short(j2);
            // 4. a_hi *s b_hi -> rdx:rax (signed imul)
            a.rex(true, RAX, 0, RDI, false).b(0x8B).b(0x47).b(8);
            a.rex(true, RCX, 0, RSI, false).b(0x8B).b(0x4E).b(8);
            a.rex(true, 0, 0, RCX, false).b(0xF7).modrm_rr(5, RCX);
            alu_rr(&mut a, 0x01, 8, RBX, RAX);
            alu_rr(&mut a, 0x11, 8, R12, RDX);
            // Save `res_hi = r13` into `rdx`, then test overflow: `(rbx != sign_ext(r13)) || (r12 != sign_ext(r13))`
            a.mov_rr64(RDX, R13);
            a.rex(true, 0, 0, R13, false).b(0xC1).modrm_rr(7, R13).b(63);
            alu_rr(&mut a, 0x31, 8, RBX, R13);
            alu_rr(&mut a, 0x31, 8, R12, R13);
            alu_rr(&mut a, 0x09, 8, RBX, R12);
            a.setcc(CC_NE, RCX);
            a.mov_rr64(RAX, R14);
            a.pop(R14).pop(R13).pop(R12).pop(RBX);
            a.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
            a.lea_rsp(RSI, S_D);
            a.b(0x88).b(0x4E).b(16); // mov [rsi + 16], cl
        }
        b.def(code, TY_I128, 0, a);
    }

    // --- Integer Comparisons: OP_ICMP_EQ..OP_ICMP_SLE ---
    for &(code, cc, allow_ptr) in &[
        (OP_ICMP_EQ, CC_E, true),
        (OP_ICMP_NE, CC_NE, true),
        (OP_ICMP_ULT, CC_B, true),
        (OP_ICMP_ULE, CC_BE, true),
        (OP_ICMP_SLT, CC_L, false),
        (OP_ICMP_SLE, CC_LE, false),
    ] {
        let tys: &[u8] = if allow_ptr { &INT_PTR_TYS } else { &INT_TYS };
        for &ty in tys {
            let sz = ty_bytes(ty);
            let mut a = XAsm::new();
            a.ld_rsp(RAX, sz, S_A).ld_rsp(RCX, sz, S_B);
            cmp_rr(&mut a, sz, RAX, RCX);
            a.setcc(cc, RAX);
            a.st_rsp(RAX, 1, S_D);
            b.def(code, ty, 0, a);

            // sub 1: immediate-RHS (`op.b` is an unsigned imm12/u32; signed extends `lhs` to i64, unsigned zero-extends).
            let mut ai = XAsm::new();
            if allow_ptr {
                ai.ld_rsp(RAX, sz, S_A);
            } else {
                ai.lds_rsp(RAX, sz, S_A);
            }
            ai.b(0xB8 | RCX).hole32(XK_DISP32, S_B); // mov ecx, imm32 (zero-extends to rcx)
            cmp_rr(&mut ai, 8, RAX, RCX);
            ai.setcc(cc, RAX);
            ai.st_rsp(RAX, 1, S_D);
            b.def(code, ty, 1, ai);
        }
        // TY_I128 comparison
        let mut a = XAsm::new();
        a.ld_rsp(RAX, 8, S_A).ld_rsp(RDX, 8, S_A | S_PLUS8);
        a.ld_rsp(RCX, 8, S_B).ld_rsp(RSI, 8, S_B | S_PLUS8);
        match code {
            OP_ICMP_EQ => {
                alu_rr(&mut a, 0x31, 8, RAX, RCX);
                alu_rr(&mut a, 0x31, 8, RDX, RSI);
                alu_rr(&mut a, 0x09, 8, RAX, RDX);
                a.setcc(CC_E, RAX);
            }
            OP_ICMP_NE => {
                alu_rr(&mut a, 0x31, 8, RAX, RCX);
                alu_rr(&mut a, 0x31, 8, RDX, RSI);
                alu_rr(&mut a, 0x09, 8, RAX, RDX);
                a.setcc(CC_NE, RAX);
            }
            _ => {
                let (hi_cc, lo_cc) = match code {
                    OP_ICMP_ULT => (CC_B, CC_B),
                    OP_ICMP_ULE => (CC_B, CC_BE),
                    OP_ICMP_SLT => (CC_L, CC_B),
                    _ => (CC_L, CC_BE),
                };
                cmp_rr(&mut a, 8, RDX, RSI); // cmp a_hi, b_hi
                let j_eq = a.jcc_short(CC_E);
                a.setcc(hi_cc, RAX);
                let j_done = a.jmp_short();
                a.patch_short(j_eq);
                cmp_rr(&mut a, 8, RAX, RCX); // cmp a_lo, b_lo (unsigned!)
                a.setcc(lo_cc, RAX);
                a.patch_short(j_done);
            }
        }
        a.st_rsp(RAX, 1, S_D);
        b.def(code, TY_I128, 0, a);
    }

    // --- Floating-Point SSE2 Arithmetic: FADD, FSUB, FMUL, FDIV, FNEG, FSQRT ---
    for &(ty, is_f64) in &[(TY_F32, false), (TY_F64, true)] {
        let pfx = if is_f64 { 0xF2u8 } else { 0xF3u8 };
        for &(code, opc) in &[
            (OP_FADD, 0x58u8),
            (OP_FSUB, 0x5C),
            (OP_FMUL, 0x59),
            (OP_FDIV, 0x5E),
        ] {
            let mut a = XAsm::new();
            a.ldf_rsp(0, is_f64, S_A).ldf_rsp(1, is_f64, S_B);
            a.slice(&[pfx, 0x0F, opc, 0xC1]); // op xmm0, xmm1
            a.stf_rsp(0, is_f64, S_D);
            b.def(code, ty, 0, a);
        }
        // FNEG: flip sign bit directly in integer register (exact IEEE-754, preserves NaN payloads!)
        {
            let mut a = XAsm::new();
            if is_f64 {
                a.ld_rsp(RAX, 8, S_A);
                a.rex(true, 0, 0, RCX, false).b(0xB8 | RCX).slice(&0x8000_0000_0000_0000u64.to_le_bytes());
                alu_rr(&mut a, 0x31, 8, RAX, RCX);
                a.st_rsp(RAX, 8, S_D);
            } else {
                a.ld_rsp(RAX, 4, S_A);
                a.b(0x35).u32(0x8000_0000); // xor eax, 0x80000000
                a.st_rsp(RAX, 4, S_D);
            }
            b.def(OP_FNEG, ty, 0, a);
        }
        // FSQRT
        {
            let mut a = XAsm::new();
            a.ldf_rsp(0, is_f64, S_A);
            a.slice(&[pfx, 0x0F, 0x51, 0xC0]); // sqrtss/sd xmm0, xmm0
            a.stf_rsp(0, is_f64, S_D);
            b.def(OP_FSQRT, ty, 0, a);
        }

        // --- Floating-Point Comparisons (NaN-exact!) ---
        for &code in &[OP_FCMP_EQ, OP_FCMP_NE, OP_FCMP_LT, OP_FCMP_LE, OP_FCMP_GT, OP_FCMP_GE] {
            let mut a = XAsm::new();
            a.ldf_rsp(0, is_f64, S_A).ldf_rsp(1, is_f64, S_B);
            let ucomi = |a: &mut XAsm, modrm: u8| {
                if is_f64 {
                    a.slice(&[0x66, 0x0F, 0x2E, modrm]);
                } else {
                    a.slice(&[0x0F, 0x2E, modrm]);
                }
            };
            match code {
                OP_FCMP_EQ => {
                    ucomi(&mut a, 0xC1); // ucomis* xmm0, xmm1
                    a.setcc(CC_E, RAX).setcc(CC_NP, RDX);
                    a.b(0x20).modrm_rr(RDX, RAX); // and al, dl
                }
                OP_FCMP_NE => {
                    ucomi(&mut a, 0xC1);
                    a.setcc(CC_NE, RAX).setcc(CC_P, RDX);
                    a.b(0x08).modrm_rr(RDX, RAX); // or al, dl
                }
                OP_FCMP_LT => {
                    ucomi(&mut a, 0xC8); // ucomis* xmm1, xmm0 (swapped: CF=0 && ZF=0 => false on NaN!)
                    a.setcc(CC_A, RAX);
                }
                OP_FCMP_LE => {
                    ucomi(&mut a, 0xC8); // ucomis* xmm1, xmm0
                    a.setcc(CC_AE, RAX);
                }
                OP_FCMP_GT => {
                    ucomi(&mut a, 0xC1); // ucomis* xmm0, xmm1
                    a.setcc(CC_A, RAX);
                }
                _ => {
                    ucomi(&mut a, 0xC1);
                    a.setcc(CC_AE, RAX);
                }
            }
            a.st_rsp(RAX, 1, S_D);
            b.def(code, ty, 0, a);
        }
    }

    // --- Floating-Point Conversions ---
    for &(fty, is_f64) in &[(TY_F32, false), (TY_F64, true)] {
        let pfx = if is_f64 { 0xF2u8 } else { 0xF3u8 };
        for &ity in &INT_TYS {
            let isz = ty_bytes(ity);
            // SITOFP: sub = ity
            let mut si = XAsm::new();
            si.lds_rsp(RAX, isz, S_A);
            si.slice(&[pfx, 0x48, 0x0F, 0x2A, 0xC0]); // cvtsi2ss/sd xmm0, rax
            si.stf_rsp(0, is_f64, S_D);
            b.def(OP_SITOFP, fty, ity, si);

            // UITOFP: sub = ity
            let mut ui = XAsm::new();
            ui.ld_rsp(RAX, isz, S_A);
            if isz < 8 {
                ui.slice(&[pfx, 0x48, 0x0F, 0x2A, 0xC0]); // fits cleanly in signed i64!
            } else {
                // IEEE-754 exact u64 -> f32/f64:
                ui.rex(true, RAX, 0, RAX, false).b(0x85).modrm_rr(RAX, RAX); // test rax, rax
                let j_big = ui.jcc_short(CC_S);
                ui.slice(&[pfx, 0x48, 0x0F, 0x2A, 0xC0]);
                let j_done = ui.jmp_short();
                ui.patch_short(j_big);
                ui.mov_rr64(RDX, RAX);
                ui.rex(true, 0, 0, RAX, false).b(0xD1).modrm_rr(5, RAX); // shr rax, 1
                ui.b(0x83).modrm_rr(4, RDX).b(1); // and edx, 1
                alu_rr(&mut ui, 0x09, 8, RAX, RDX); // or rax, rdx
                ui.slice(&[pfx, 0x48, 0x0F, 0x2A, 0xC0]); // cvtsi2ss/sd xmm0, rax
                ui.slice(&[pfx, 0x0F, 0x58, 0xC0]); // addss/sd xmm0, xmm0
                ui.patch_short(j_done);
            }
            ui.stf_rsp(0, is_f64, S_D);
            b.def(OP_UITOFP, fty, ity, ui);
        }
    }
    // FPTOSI & FPTOUI (`sub = 0` for f32, `sub = 1` for f64) — Rust saturating `as` semantics (`NaN -> 0`,
    // out-of-range -> `MIN`/`MAX`), matching ARM64 `fcvtzs`/`fcvtzu`.
    for &(fsub, is_f64) in &[(0u8, false), (1u8, true)] {
        let pfx = if is_f64 { 0xF2u8 } else { 0xF3u8 };
        let ucomi = |a: &mut XAsm, modrm: u8| {
            if is_f64 {
                a.slice(&[0x66, 0x0F, 0x2E, modrm]);
            } else {
                a.slice(&[0x0F, 0x2E, modrm]);
            }
        };
        for &ity in &INT_TYS {
            let isz = ty_bytes(ity);
            // FPTOSI: cvtt* -> if rax == i64::MIN, disambiguate NaN (-> 0), +overflow (-> i64::MAX), -overflow (-> i64::MIN);
            // then clamp narrow widths (i8/i16/i32) to [MIN, MAX].
            let mut si = XAsm::new();
            si.ldf_rsp(0, is_f64, S_A);
            si.slice(&[pfx, 0x48, 0x0F, 0x2C, 0xC0]); // cvttss2si/cvttsd2si rax, xmm0
            si.rex(true, 0, 0, RCX, false).b(0xB8 | RCX).slice(&0x8000_0000_0000_0000u64.to_le_bytes());
            alu_rr(&mut si, 0x39, 8, RAX, RCX); // cmp rax, 0x8000_0000_0000_0000
            let j_inrange = si.jcc_short(CC_NE);
            ucomi(&mut si, 0xC0); // ucomis* xmm0, xmm0 (PF=1 iff NaN)
            let j_not_nan = si.jcc_short(CC_NP);
            si.slice(&[0x31, 0xC0]); // xor eax, eax (NaN -> 0)
            let j_after_sp1 = si.jmp_short();
            si.patch_short(j_not_nan);
            si.slice(&[0x0F, 0x57, 0xC9]); // xorps xmm1, xmm1 (0.0)
            ucomi(&mut si, 0xC1); // ucomis* xmm0, 0.0
            let j_neg_ovf = si.jcc_short(CC_B); // < 0.0 -> keep i64::MIN
            si.slice(&[0x48, 0xFF, 0xC8]); // dec rax (0x8000.. -> i64::MAX)
            si.patch_short(j_neg_ovf);
            si.patch_short(j_after_sp1);
            si.patch_short(j_inrange);
            if isz < 8 {
                let (min_v, max_v): (i32, u32) = match isz {
                    1 => (i8::MIN as i32, i8::MAX as u32),
                    2 => (i16::MIN as i32, i16::MAX as u32),
                    _ => (i32::MIN, i32::MAX as u32),
                };
                si.b(0xB8 | RCX).u32(max_v); // mov ecx, max_v (zero-ext to rcx)
                alu_rr(&mut si, 0x39, 8, RAX, RCX); // cmp rax, rcx
                si.slice(&[0x48, 0x0F, 0x4F, 0xC1]); // cmovg rax, rcx
                si.slice(&[0x48, 0xC7, 0xC2]).u32(min_v as u32); // mov rdx, sign-ext imm32 (min_v)
                alu_rr(&mut si, 0x39, 8, RAX, RDX); // cmp rax, rdx
                si.slice(&[0x48, 0x0F, 0x4C, 0xC2]); // cmovl rax, rdx
            }
            si.st_rsp(RAX, isz, S_D);
            b.def(OP_FPTOSI, ity, fsub, si);

            // FPTOUI: NaN or <= 0.0 -> 0; narrow (< 8B) clamps unsigned > MAX to MAX; u64 saturates >= 2^64 to u64::MAX.
            let mut ui = XAsm::new();
            ui.ldf_rsp(0, is_f64, S_A);
            ui.slice(&[0x0F, 0x57, 0xC9]); // xorps xmm1, xmm1 (0.0)
            ucomi(&mut ui, 0xC1); // ucomis* xmm0, 0.0 (CF=1|ZF=1 iff <= 0.0 or NaN)
            let j_pos = ui.jcc_short(CC_A); // strictly > 0.0 and ordered
            ui.slice(&[0x31, 0xC0]); // xor eax, eax
            let j_zero_done = ui.jmp_short();
            ui.patch_short(j_pos);
            if isz < 8 {
                let max_u: u32 = match isz {
                    1 => u8::MAX as u32,
                    2 => u16::MAX as u32,
                    _ => u32::MAX,
                };
                ui.slice(&[pfx, 0x48, 0x0F, 0x2C, 0xC0]); // cvttss/sd2si rax, xmm0
                ui.b(0xB8 | RCX).u32(max_u); // mov ecx, max_u (zero-ext to rcx)
                alu_rr(&mut ui, 0x39, 8, RAX, RCX); // cmp rax, rcx (unsigned: 0x8000.. > max_u too!)
                ui.slice(&[0x48, 0x0F, 0x47, 0xC1]); // cmova rax, rcx
            } else {
                // u64: load 2^63 into xmm1, compare xmm0 >= 2^63
                if is_f64 {
                    ui.rex(true, 0, 0, RCX, false).b(0xB8 | RCX).slice(&0x43E0_0000_0000_0000u64.to_le_bytes());
                    ui.slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC9]); // movq xmm1, rcx
                } else {
                    ui.b(0xB8 | RCX).u32(0x5F00_0000);
                    ui.slice(&[0x66, 0x0F, 0x6E, 0xC9]); // movd xmm1, ecx
                }
                ucomi(&mut ui, 0xC1); // ucomis* xmm0, 2^63
                let j_big = ui.jcc_short(CC_AE);
                ui.slice(&[pfx, 0x48, 0x0F, 0x2C, 0xC0]); // cvttss/sd2si rax, xmm0
                let j_done = ui.jmp_short();
                ui.patch_short(j_big);
                ui.slice(&[pfx, 0x0F, 0x5C, 0xC1]); // subss/sd xmm0, xmm1
                ui.slice(&[pfx, 0x48, 0x0F, 0x2C, 0xC0]); // cvttss/sd2si rax, xmm0
                ui.rex(true, RAX, 0, RAX, false).b(0x85).modrm_rr(RAX, RAX); // test rax, rax
                let j_in64 = ui.jcc_short(CC_NS); // >= 0 -> fits in [2^63, 2^64)
                ui.slice(&[0x48, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF]); // mov rax, -1 (u64::MAX)
                let j_sat_done = ui.jmp_short();
                ui.patch_short(j_in64);
                ui.rex(true, 0, 0, RDX, false).b(0xB8 | RDX).slice(&0x8000_0000_0000_0000u64.to_le_bytes());
                alu_rr(&mut ui, 0x31, 8, RAX, RDX); // xor rax, 1<<63
                ui.patch_short(j_sat_done);
                ui.patch_short(j_done);
            }
            ui.patch_short(j_zero_done);
            ui.st_rsp(RAX, isz, S_D);
            b.def(OP_FPTOUI, ity, fsub, ui);
        }
    }
    // FPEXT (f32 -> f64) & FPTRUNC (f64 -> f32)
    {
        let mut a = XAsm::new();
        a.ldf_rsp(0, false, S_A);
        a.slice(&[0xF3, 0x0F, 0x5A, 0xC0]); // cvtss2sd xmm0, xmm0
        a.stf_rsp(0, true, S_D);
        b.def(OP_FPEXT, TY_F64, 0, a);

        let mut a = XAsm::new();
        a.ldf_rsp(0, true, S_A);
        a.slice(&[0xF2, 0x0F, 0x5A, 0xC0]); // cvtsd2ss xmm0, xmm0
        a.stf_rsp(0, false, S_D);
        b.def(OP_FPTRUNC, TY_F32, 0, a);
    }

    // --- Branches & Jumps ---
    {
        let mut a = XAsm::new();
        a.jmp_rel32(S_BLOCK_A);
        b.def(OP_BR, TY_I8, 0, a);
    }
    for &(code, cc) in &[(OP_JMPNZ, CC_NE), (OP_JMPZ, CC_E)] {
        let mut a = XAsm::new();
        a.ld_rsp(RAX, 1, S_A);
        a.b(0x84).modrm_rr(RAX, RAX); // test al, al
        a.jcc_rel32(cc, S_BLOCK_B);
        b.def(code, TY_I8, 0, a);
    }
    for &(code, cc, allow_ptr) in &[
        (OP_JMP_EQ, CC_E, true),
        (OP_JMP_NE, CC_NE, true),
        (OP_JMP_ULT, CC_B, true),
        (OP_JMP_ULE, CC_BE, true),
        (OP_JMP_SLT, CC_L, false),
        (OP_JMP_SLE, CC_LE, false),
    ] {
        let tys: &[u8] = if allow_ptr { &INT_PTR_TYS } else { &INT_TYS };
        for &ty in tys {
            let sz = ty_bytes(ty);
            let mut a = XAsm::new();
            a.ld_rsp(RAX, sz, S_A).ld_rsp(RCX, sz, S_B);
            cmp_rr(&mut a, sz, RAX, RCX);
            a.jcc_rel32(cc, S_BLOCK_D);
            b.def(code, ty, 0, a);

            // sub 1: immediate-RHS (`op.b` is an unsigned imm12/u32).
            let mut ai = XAsm::new();
            if allow_ptr {
                ai.ld_rsp(RAX, sz, S_A);
            } else {
                ai.lds_rsp(RAX, sz, S_A);
            }
            ai.b(0xB8 | RCX).hole32(XK_DISP32, S_B);
            cmp_rr(&mut ai, 8, RAX, RCX);
            ai.jcc_rel32(cc, S_BLOCK_D);
            b.def(code, ty, 1, ai);
        }
        // TY_I128 fused compare-and-branch (sub 0)
        let mut a128 = XAsm::new();
        a128.ld_rsp(RAX, 8, S_A).ld_rsp(RDX, 8, S_A | S_PLUS8);
        a128.ld_rsp(RCX, 8, S_B).ld_rsp(RSI, 8, S_B | S_PLUS8);
        match code {
            OP_JMP_EQ | OP_JMP_NE => {
                alu_rr(&mut a128, 0x31, 8, RAX, RCX);
                alu_rr(&mut a128, 0x31, 8, RDX, RSI);
                alu_rr(&mut a128, 0x09, 8, RAX, RDX);
                a128.jcc_rel32(if code == OP_JMP_EQ { CC_E } else { CC_NE }, S_BLOCK_D);
            }
            _ => {
                let (hi_cc, lo_cc) = match code {
                    OP_JMP_ULT => (CC_B, CC_B),
                    OP_JMP_ULE => (CC_B, CC_BE),
                    OP_JMP_SLT => (CC_L, CC_B),
                    _ => (CC_L, CC_BE),
                };
                cmp_rr(&mut a128, 8, RDX, RSI);
                let j_eq = a128.jcc_short(CC_E);
                a128.setcc(hi_cc, RAX);
                let j_done = a128.jmp_short();
                a128.patch_short(j_eq);
                cmp_rr(&mut a128, 8, RAX, RCX);
                a128.setcc(lo_cc, RAX);
                a128.patch_short(j_done);
                a128.b(0x84).modrm_rr(RAX, RAX); // test al, al
                a128.jcc_rel32(CC_NE, S_BLOCK_D);
            }
        }
        b.def(code, TY_I128, 0, a128);
    }
    // OP_BR_OVF: sub 0 (unsigned add) & sub 1 (unsigned sub) -> CF=1 (`CC_B`); sub 2 (signed) -> OF=1 (`CC_O`).
    {
        let mut a = XAsm::new();
        a.jcc_rel32(CC_B, S_BLOCK_B);
        b.def_subs(OP_BR_OVF, TY_I8, &[0, 1], a);
        let mut a2 = XAsm::new();
        a2.jcc_rel32(CC_O, S_BLOCK_B);
        b.def(OP_BR_OVF, TY_I8, 2, a2);
    }

    // --- Returns & Trap ---
    // sub 0: std epilogue, sub 1: frameless ret, sub 2: 2 saved, sub 3: 4 saved, sub 4/5: 5 saved
    for &(sub, frameless, n_saved) in &[
        (0u8, false, 0usize),
        (1, true, 0),
        (2, false, 2),
        (3, false, 4),
        (4, false, 5),
        (5, false, 5),
    ] {
        let mut r = XAsm::new();
        if frameless {
            r.ret();
        } else {
            emit_epilogue(&mut r, n_saved);
        }
        b.def(OP_RET, TY_I8, sub, r);

        for &ty in &[TY_I8, TY_I16, TY_I32, TY_I64, TY_I128, TY_PTR] {
            let mut ri = XAsm::new();
            if ty == TY_I128 {
                ri.ld_rsp(RAX, 8, S_A).ld_rsp(RDX, 8, S_A | S_PLUS8);
            } else {
                ri.ld_rsp(RAX, ty_bytes(ty), S_A);
            }
            if frameless {
                ri.ret();
            } else {
                emit_epilogue(&mut ri, n_saved);
            }
            b.def(OP_RETI, ty, sub, ri);
        }
    }
    {
        let mut a = XAsm::new();
        a.slice(&[0x0F, 0x0B]); // ud2
        b.def(OP_TRAP, TY_I8, 0, a);
    }

    // --- System V AMD64 Arguments, Parameters, Return Values, Stack Args ---
    for &ty in &MOVE_TYS {
        for k in 0..6u8 {
            if ty == TY_I128 && k > 4 {
                continue;
            }
            let r0 = SYSV_GPRS[k as usize];
            let mut param = XAsm::new();
            let mut arg = XAsm::new();
            if ty == TY_I128 {
                let r1 = SYSV_GPRS[k as usize + 1];
                param.st_rsp(r0, 8, S_D).st_rsp(r1, 8, S_D | S_PLUS8);
                arg.ld_rsp(r0, 8, S_A).ld_rsp(r1, 8, S_A | S_PLUS8);
            } else {
                let sz = ty_bytes(ty);
                param.st_rsp(r0, sz, S_D);
                arg.ld_rsp(r0, sz, S_A);
            }
            b.def(OP_PARAM, ty, k, param);
            b.def(OP_ARG, ty, k, arg);

            if matches!(ty, TY_I8 | TY_I16) {
                let mut args = XAsm::new();
                args.lds_rsp(r0, ty_bytes(ty), S_A);
                b.def(OP_ARGS, ty, k, args);
            }
        }
    }
    // OP_ARGS TY_PTR sub 0: SysV `sret` pointer -> `rdi`
    {
        let mut a = XAsm::new();
        a.ld_rsp(RDI, 8, S_A);
        b.def(OP_ARGS, TY_PTR, 0, a);
    }
    // FP args/params (`xmm0..xmm7`)
    for &(ty, is_f64) in &[(TY_F32, false), (TY_F64, true)] {
        for k in 0..8u8 {
            let mut pf = XAsm::new();
            pf.stf_rsp(k, is_f64, S_D);
            b.def(OP_PARAMF, ty, k, pf);

            let mut af = XAsm::new();
            af.ldf_rsp(k, is_f64, S_A);
            b.def(OP_ARGF, ty, k, af);
        }
    }
    // OP_RETVAL (`sub=0 -> rax / rax:rdx`, `sub=1 -> rdx`) & OP_RETVALF (`sub=0 -> xmm0`, `sub=1 -> xmm1`)
    for &ty in &MOVE_TYS {
        let mut a = XAsm::new();
        if ty == TY_I128 {
            a.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
        } else {
            a.st_rsp(RAX, ty_bytes(ty), S_D);
        }
        b.def(OP_RETVAL, ty, 0, a);
    }
    {
        let mut a = XAsm::new();
        a.st_rsp(RDX, 8, S_D);
        b.def(OP_RETVAL, TY_I64, 1, a);
    }
    for &(ty, is_f64) in &[(TY_F32, false), (TY_F64, true)] {
        for k in 0..2u8 {
            let mut a = XAsm::new();
            a.stf_rsp(k, is_f64, S_D);
            b.def(OP_RETVALF, ty, k, a);
        }
    }
    // OP_ARGSTK (`[rsp + S_B] = slot(S_A)`) & OP_PARAMSTK (`slot(S_D) = [rbp + S_A]`) — scratch `rax`/`r11` only
    // (never clobber System V argument registers `rdi, rsi, rdx, rcx, r8, r9`!).
    for &ty in &MOVE_TYS {
        for sub in [0u8, 1] {
            let mut arg = XAsm::new();
            if ty == TY_I128 {
                arg.ld_rsp(RAX, 8, S_A).ld_rsp(R11, 8, S_A | S_PLUS8);
                arg.st_rsp(RAX, 8, S_B).st_rsp(R11, 8, S_B | S_PLUS8);
            } else {
                let sz = ty_bytes(ty);
                arg.ld_rsp(RAX, sz, S_A); // zero-extended into 64-bit rax!
                arg.st_rsp(RAX, if sub == 0 { 8 } else { sz }, S_B);
            }
            b.def(OP_ARGSTK, ty, sub, arg);

            let mut par = XAsm::new();
            if ty == TY_I128 {
                par.rex(true, RAX, 0, RBP, false).b(0x8B).mem_rbp_hole(RAX, S_A);
                par.rex(true, R11, 0, RBP, false).b(0x8B).mem_rbp_hole(R11, S_A | S_PLUS8);
                par.st_rsp(RAX, 8, S_D).st_rsp(R11, 8, S_D | S_PLUS8);
            } else {
                let sz = ty_bytes(ty);
                let lsz = if sub == 0 { 8 } else { sz };
                emit_sized_load(&mut par, lsz, RAX, 0, RBP, |p| { p.mem_rbp_hole(RAX, S_A); });
                par.st_rsp(RAX, sz, S_D);
            }
            b.def(OP_PARAMSTK, ty, sub, par);
        }
    }

    // --- Calls & Tail Calls ---
    {
        let mut a = XAsm::new();
        a.call_rel32(S_FUNC_A);
        b.def_subs(OP_CALL, TY_I64, &[0, 1], a);
    }
    {
        // OP_CALLIND: `mov eax, S_D` (variadic XMM count 0..=8) + `call qword ptr [rsp + S_A]` (0 extra regs clobbered!)
        let mut a = XAsm::new();
        a.b(0xB8 | RAX).hole32(XK_DISP32, S_D);
        a.b(0xFF).mem_rsp_hole(2, S_A);
        b.def(OP_CALLIND, TY_I64, 0, a);
    }
    {
        // OP_CALLEXT: `mov eax, S_D` (variadic XMM count 0..=8) + `call qword ptr [rip + S_GOT_A]`
        let mut a = XAsm::new();
        a.b(0xB8 | RAX).hole32(XK_DISP32, S_D);
        a.b(0xFF).mem_rip_hole(2, S_GOT_A);
        b.def(OP_CALLEXT, TY_I64, 0, a);
    }
    {
        let mut a = XAsm::new();
        a.mov_rr64(RSP, RBP).pop(RBP).jmp_rel32(S_FUNC_A);
        b.def_subs(OP_TAILCALL, TY_I64, &[0, 1], a);

        // Frameless leaf tail calls (`sub 2, 3`).
        let mut af = XAsm::new();
        af.jmp_rel32(S_FUNC_A);
        b.def_subs(OP_TAILCALL, TY_I64, &[2, 3], af);

        // Callee-saved restore tail calls (`sub 4..=7` matching `OP_RET` sub `2..=5`: 2, 4, 5, 5 saved regs).
        const SAVED: [u8; 5] = [RBX, R12, R13, R14, R15];
        for &(sub, n_saved) in &[(4u8, 2usize), (5, 4), (6, 5), (7, 5)] {
            let mut ac = XAsm::new();
            for (i, &r) in SAVED[..n_saved].iter().enumerate() {
                let disp = -((i as i8 + 1) * 8);
                ac.rex(true, r, 0, RBP, false).b(0x8B).mem_rbp_i8(r, disp);
            }
            ac.mov_rr64(RSP, RBP).pop(RBP).jmp_rel32(S_FUNC_A);
            let id = b.def(OP_TAILCALL, TY_I64, sub, ac);
            b.alias(OP_TAILCALL, TY_PTR, sub, id);
        }
    }
    {
        let mut a = XAsm::new();
        a.ld_rsp(RAX, 8, S_A).mov_rr64(RSP, RBP).pop(RBP);
        a.b(0xFF).modrm_rr(4, RAX); // jmp rax
        b.def(OP_TAILCALLIND, TY_I64, 0, a);
    }

    // --- Atomics (x86_64 TSO + LOCK prefix) ---
    for &ty in &INT_PTR_TYS {
        let sz = ty_bytes(ty);
        // ATOMIC_LOAD (TSO: plain aligned load is acquire/seq_cst!)
        {
            let mut a = XAsm::new();
            a.ld_rsp(RCX, 8, S_A);
            emit_sized_load(&mut a, sz, RAX, 0, RCX, |a| { a.mem_base0(RAX, RCX); });
            a.st_rsp(RAX, sz, S_D);
            b.def_subs(OP_ATOMIC_LOAD, ty, &[0, 1, 2, 3], a);
        }
        // ATOMIC_STORE: sub 0/1/2 = plain mov (TSO release!); sub 3 (SeqCst) = xchg (implicit lock!)
        {
            let mut a = XAsm::new();
            a.ld_rsp(RCX, 8, S_D).ld_rsp(RAX, sz, S_A);
            emit_sized_op(&mut a, sz, 0x88, 0x89, RAX, 0, RCX, |a| { a.mem_base0(RAX, RCX); });
            b.def_subs(OP_ATOMIC_STORE, ty, &[0, 1, 2], a);

            let mut sc = XAsm::new();
            sc.ld_rsp(RCX, 8, S_D).ld_rsp(RAX, sz, S_A);
            emit_sized_op(&mut sc, sz, 0x86, 0x87, RAX, 0, RCX, |a| { a.mem_base0(RAX, RCX); });
            b.def(OP_ATOMIC_STORE, ty, ORD_ACQREL, sc);
        }
        // ATOMIC_XCHG (`xchg [rcx], rax` — implicit LOCK!)
        {
            let mut a = XAsm::new();
            a.ld_rsp(RCX, 8, S_A).ld_rsp(RAX, sz, S_B);
            emit_sized_op(&mut a, sz, 0x86, 0x87, RAX, 0, RCX, |a| { a.mem_base0(RAX, RCX); });
            a.st_rsp(RAX, sz, S_D);
            b.def_subs(OP_ATOMIC_XCHG, ty, &[0, 1, 2, 3], a);
        }
        // ATOMIC_CAS: `d` = old, `d + sz` = ok_u8; `a` = ptr; `b` = expected, `b + sz` = desired
        {
            let plus = plus_of(sz);
            let mut a = XAsm::new();
            a.ld_rsp(RSI, 8, S_A).ld_rsp(RAX, sz, S_B).ld_rsp(RCX, sz, S_B | plus);
            a.b(0xF0); // LOCK
            emit_sized_0f_base0(&mut a, sz, 0xB0, 0xB1, RCX, RSI);
            a.setcc(CC_E, RDX);
            a.st_rsp(RAX, sz, S_D).st_rsp(RDX, 1, S_D | plus);
            b.def_subs(OP_ATOMIC_CAS, ty, &[0, 1, 2, 3], a);
        }
        // FETCH_ADD & FETCH_SUB (`lock xadd`)
        for &(code, is_sub) in &[(OP_FETCH_ADD, false), (OP_FETCH_SUB, true)] {
            let mut a = XAsm::new();
            a.ld_rsp(RCX, 8, S_A).ld_rsp(RAX, sz, S_B);
            if is_sub {
                a.rex(sz == 8, 0, 0, RAX, false).b(0xF7).modrm_rr(3, RAX); // neg
            }
            a.b(0xF0); // LOCK
            emit_sized_0f_base0(&mut a, sz, 0xC0, 0xC1, RAX, RCX);
            a.st_rsp(RAX, sz, S_D);
            b.def_subs(code, ty, &[0, 1, 2, 3], a);
        }
        // FETCH_AND, OR, XOR, SMAX, SMIN, UMAX, UMIN, NAND via `lock cmpxchg` loop!
        for &code in &[
            OP_FETCH_AND,
            OP_FETCH_OR,
            OP_FETCH_XOR,
            OP_FETCH_SMAX,
            OP_FETCH_SMIN,
            OP_FETCH_UMAX,
            OP_FETCH_UMIN,
            OP_FETCH_NAND,
        ] {
            let mut a = XAsm::new();
            a.ld_rsp(RSI, 8, S_A).ld_rsp(RCX, sz, S_B);
            emit_sized_load(&mut a, sz, RAX, 0, RSI, |a| { a.mem_base0(RAX, RSI); });
            let loop_pos = a.bytes.len();
            a.mov_rr64(RDX, RAX); // rdx = candidate new value
            match code {
                OP_FETCH_AND => alu_rr(&mut a, 0x21, sz, RDX, RCX),
                OP_FETCH_OR => alu_rr(&mut a, 0x09, sz, RDX, RCX),
                OP_FETCH_XOR => alu_rr(&mut a, 0x31, sz, RDX, RCX),
                OP_FETCH_NAND => {
                    alu_rr(&mut a, 0x21, sz, RDX, RCX);
                    a.rex(sz == 8, 0, 0, RDX, false).b(0xF7).modrm_rr(2, RDX); // not
                }
                _ => {
                    let take_rcx = match code {
                        OP_FETCH_SMAX => CC_G, // rcx > rdx
                        OP_FETCH_SMIN => CC_L, // rcx < rdx
                        OP_FETCH_UMAX => CC_A, // rcx >u rdx
                        _ => CC_B,             // rcx <u rdx
                    };
                    cmp_rr(&mut a, sz, RCX, RDX);
                    let j_keep = a.jcc_short(take_rcx ^ 1);
                    a.mov_rr64(RDX, RCX);
                    a.patch_short(j_keep);
                }
            }
            a.b(0xF0); // LOCK cmpxchg [rsi], rdx
            emit_sized_0f_base0(&mut a, sz, 0xB0, 0xB1, RDX, RSI);
            let rel = (loop_pos as isize) - (a.bytes.len() as isize + 2);
            a.b(0x75).b(rel as i8 as u8); // jne .loop
            a.st_rsp(RAX, sz, S_D);
            b.def_subs(code, ty, &[0, 1, 2, 3], a);
        }
    }
    // 128-bit atomics (`lock cmpxchg16b`, preserving callee-saved `rbx` via `push rbx; ...; pop rbx` — adjust disp by +8!)
    {
        // Note: `push rbx` shifts `rsp` by -8, so we load ALL stack operands into regs/rsi BEFORE `push rbx` and
        // `pop rbx` BEFORE storing back to `[rsp + S_D]`! Zero rsp-offset mismatch!
        // ATOMIC_LOAD TY_I128
        let mut a = XAsm::new();
        a.ld_rsp(RSI, 8, S_A);
        a.push(RBX);
        a.slice(&[0x31, 0xC0, 0x31, 0xD2, 0x31, 0xDB, 0x31, 0xC9]); // xor eax,edx,ebx,ecx
        a.slice(&[0xF0, 0x48, 0x0F, 0xC7, 0x0E]); // lock cmpxchg16b [rsi]
        a.pop(RBX);
        a.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
        b.def_subs(OP_ATOMIC_LOAD, TY_I128, &[0, 1, 2, 3], a);

        // ATOMIC_STORE & ATOMIC_XCHG TY_I128
        for &code in &[OP_ATOMIC_STORE, OP_ATOMIC_XCHG] {
            let mut a = XAsm::new();
            let (ptr_s, val_s) = if code == OP_ATOMIC_STORE { (S_D, S_A) } else { (S_A, S_B) };
            a.ld_rsp(RSI, 8, ptr_s);
            a.ld_rsp(RDI, 8, val_s).ld_rsp(RCX, 8, val_s | S_PLUS8);
            a.push(RBX);
            a.mov_rr64(RBX, RDI);
            a.rex(true, RAX, 0, RSI, false).b(0x8B).mem_base0(RAX, RSI);
            a.rex(true, RDX, 0, RSI, false).b(0x8B).b(0x56).b(8); // mov rdx, [rsi + 8]
            let lp = a.bytes.len();
            a.slice(&[0xF0, 0x48, 0x0F, 0xC7, 0x0E]); // lock cmpxchg16b [rsi]
            let rel = (lp as isize) - (a.bytes.len() as isize + 2);
            a.b(0x75).b(rel as i8 as u8);
            a.pop(RBX);
            if code == OP_ATOMIC_XCHG {
                a.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
            }
            b.def_subs(code, TY_I128, &[0, 1, 2, 3], a);
        }

        // ATOMIC_CAS TY_I128 (`b` = exp[0..16], `b+16` = des[0..16]; `d` = old[0..16], `d+16` = ok)
        let mut a = XAsm::new();
        a.ld_rsp(RSI, 8, S_A);
        a.lea_rsp(RDI, S_B);
        a.push(RBX);
        a.rex(true, RAX, 0, RDI, false).b(0x8B).mem_base0(RAX, RDI);
        a.rex(true, RDX, 0, RDI, false).b(0x8B).b(0x57).b(8);
        a.rex(true, RBX, 0, RDI, false).b(0x8B).b(0x5F).b(16);
        a.rex(true, RCX, 0, RDI, false).b(0x8B).b(0x4F).b(24);
        a.slice(&[0xF0, 0x48, 0x0F, 0xC7, 0x0E]); // lock cmpxchg16b [rsi]
        a.setcc(CC_E, RCX);
        a.pop(RBX);
        a.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
        a.lea_rsp(RSI, S_D);
        a.b(0x88).b(0x4E).b(16); // mov [rsi + 16], cl
        b.def_subs(OP_ATOMIC_CAS, TY_I128, &[0, 1, 2, 3], a);

        // FETCH_ADD/SUB/AND/OR/XOR/NAND/SMAX/SMIN/UMAX/UMIN TY_I128 via `lock cmpxchg16b` loop!
        for &code in &[
            OP_FETCH_ADD,
            OP_FETCH_SUB,
            OP_FETCH_AND,
            OP_FETCH_OR,
            OP_FETCH_XOR,
            OP_FETCH_NAND,
            OP_FETCH_SMAX,
            OP_FETCH_SMIN,
            OP_FETCH_UMAX,
            OP_FETCH_UMIN,
        ] {
            let mut a = XAsm::new();
            a.ld_rsp(RSI, 8, S_A); // ptr
            a.lea_rsp(RDI, S_B);   // &operand (captured before `push rbx`!)
            a.push(RBX);
            a.rex(true, RAX, 0, RSI, false).b(0x8B).mem_base0(RAX, RSI); // mov rax, [rsi]
            a.rex(true, RDX, 0, RSI, false).b(0x8B).b(0x56).b(8);        // mov rdx, [rsi + 8]
            let lp = a.bytes.len();
            a.mov_rr64(RBX, RAX);
            a.mov_rr64(RCX, RDX);
            match code {
                OP_FETCH_ADD | OP_FETCH_SUB | OP_FETCH_AND | OP_FETCH_OR | OP_FETCH_XOR | OP_FETCH_NAND => {
                    let (op_lo, op_hi) = match code {
                        OP_FETCH_ADD => (0x03u8, 0x13u8), // add r64, [rdi]; adc r64, [rdi+8]
                        OP_FETCH_SUB => (0x2B, 0x1B),     // sub; sbb
                        OP_FETCH_AND | OP_FETCH_NAND => (0x23, 0x23),
                        OP_FETCH_OR => (0x0B, 0x0B),
                        _ => (0x33, 0x33),
                    };
                    a.rex(true, RBX, 0, RDI, false).b(op_lo).mem_base0(RBX, RDI);
                    a.rex(true, RCX, 0, RDI, false).b(op_hi).b(0x4F).b(8);
                    if code == OP_FETCH_NAND {
                        a.rex(true, 0, 0, RBX, false).b(0xF7).modrm_rr(2, RBX); // not rbx
                        a.rex(true, 0, 0, RCX, false).b(0xF7).modrm_rr(2, RCX); // not rcx
                    }
                }
                _ => {
                    // Take operand `[rdi+8]:[rdi]` when `old` should be replaced (e.g. SMAX: old <s val).
                    let (hi_take, hi_keep, lo_keep) = match code {
                        OP_FETCH_SMAX => (CC_L, CC_G, CC_AE),
                        OP_FETCH_SMIN => (CC_G, CC_L, CC_BE),
                        OP_FETCH_UMAX => (CC_B, CC_A, CC_AE),
                        _ => (CC_A, CC_B, CC_BE),
                    };
                    a.rex(true, RCX, 0, RDI, false).b(0x3B).b(0x4F).b(8); // cmp rcx, [rdi + 8]
                    let j_take = a.jcc_short(hi_take);
                    let j_keep1 = a.jcc_short(hi_keep);
                    a.rex(true, RBX, 0, RDI, false).b(0x3B).mem_base0(RBX, RDI); // cmp rbx, [rdi]
                    let j_keep2 = a.jcc_short(lo_keep);
                    a.patch_short(j_take);
                    a.rex(true, RBX, 0, RDI, false).b(0x8B).mem_base0(RBX, RDI);
                    a.rex(true, RCX, 0, RDI, false).b(0x8B).b(0x4F).b(8);
                    a.patch_short(j_keep1);
                    a.patch_short(j_keep2);
                }
            }
            a.slice(&[0xF0, 0x48, 0x0F, 0xC7, 0x0E]); // lock cmpxchg16b [rsi]
            let rel = (lp as isize) - (a.bytes.len() as isize + 2);
            a.b(0x75).b(rel as i8 as u8);
            a.pop(RBX);
            a.st_rsp(RAX, 8, S_D).st_rsp(RDX, 8, S_D | S_PLUS8);
            b.def_subs(code, TY_I128, &[0, 1, 2, 3], a);
        }
    }

    // OP_FENCE: Relaxed/Acquire/Release = 0 B (TSO); AcqRel/SeqCst = `mfence` (0F AE F0)
    b.def_subs(OP_FENCE, TY_I8, &[ORD_RELAXED, ORD_ACQUIRE, ORD_RELEASE], XAsm::new());
    {
        let mut a = XAsm::new();
        a.slice(&[0x0F, 0xAE, 0xF0]); // mfence
        b.def(OP_FENCE, TY_I8, ORD_ACQREL, a);
    }

    // --- Branchless Select (`OP_SELECT`) ---
    for &ty in &[TY_I8, TY_I16, TY_I32, TY_I64, TY_PTR, TY_F32, TY_F64] {
        let sz = ty_bytes(ty);
        let wide = sz == 8;
        let plus = plus_of(sz);
        // sub 0: `d = (cond_byte(a) != 0) ? *(ty*)(b) : *(ty*)(b + sz)` (bitwise exact for int & FP).
        let mut a = XAsm::new();
        a.ld_rsp(RCX, sz, S_B).ld_rsp(RAX, sz, S_B | plus).ld_rsp(RDX, 1, S_A);
        a.b(0x84).modrm_rr(RDX, RDX); // test dl, dl
        a.rex(wide, RAX, 0, RCX, false).slice(&[0x0F, 0x45]).modrm_rr(RAX, RCX); // cmovnz rax/eax, rcx/ecx
        a.st_rsp(RAX, sz, S_D);
        b.def(OP_SELECT, ty, 0, a);

        if !matches!(ty, TY_F32 | TY_F64) {
            // sub 1: `d = (cond_byte(a) != 0) ? slot(b) : 0`.
            let mut a1 = XAsm::new();
            a1.ld_rsp(RCX, sz, S_B).slice(&[0x31, 0xC0]).ld_rsp(RDX, 1, S_A); // xor eax, eax
            a1.b(0x84).modrm_rr(RDX, RDX);
            a1.rex(wide, RAX, 0, RCX, false).slice(&[0x0F, 0x45]).modrm_rr(RAX, RCX);
            a1.st_rsp(RAX, sz, S_D);
            b.def(OP_SELECT, ty, 1, a1);
        }
    }

    // --- High-Half Multiply (`OP_MULHU`, `OP_MULHS`) ---
    for &(code, signed) in &[(OP_MULHU, false), (OP_MULHS, true)] {
        for &ty in &[TY_I32, TY_I64] {
            let sz = ty_bytes(ty);
            let wide = sz == 8;
            let mut a = XAsm::new();
            a.ld_rsp(RAX, sz, S_A).ld_rsp(RCX, sz, S_B);
            a.rex(wide, 0, 0, RCX, false).b(0xF7).modrm_rr(if signed { 5 } else { 4 }, RCX);
            a.rex(wide, RDX, 0, RAX, false).b(0x89).modrm_rr(RDX, RAX); // mov rax/eax, rdx/edx
            a.st_rsp(RAX, sz, S_D);
            b.def(code, ty, 0, a);
        }
    }

    // --- Fused Multiply-Add / Multiply-Sub (`OP_MADD`, `OP_MSUB`) ---
    for &(code, is_sub) in &[(OP_MADD, false), (OP_MSUB, true)] {
        for &ty in &[TY_I32, TY_I64] {
            let sz = ty_bytes(ty);
            let wide = sz == 8;
            let plus = plus_of(sz);
            let mut a = XAsm::new();
            a.ld_rsp(RCX, sz, S_A).ld_rsp(RDX, sz, S_A | plus);
            a.rex(wide, RCX, 0, RDX, false).slice(&[0x0F, 0xAF]).modrm_rr(RCX, RDX); // imul rcx, rdx
            a.ld_rsp(RAX, sz, S_B);
            alu_rr(&mut a, if is_sub { 0x29 } else { 0x01 }, sz, RAX, RCX); // add/sub rax, rcx
            a.st_rsp(RAX, sz, S_D);
            b.def(code, ty, 0, a);
        }
        for &(ty, is_f64) in &[(TY_F32, false), (TY_F64, true)] {
            let pfx = if is_f64 { 0xF2 } else { 0xF3 };
            let plus = if is_f64 { S_PLUS8 } else { S_PLUS4 };
            let mut a = XAsm::new();
            a.ldf_rsp(0, is_f64, S_A).ldf_rsp(1, is_f64, S_A | plus);
            a.slice(&[pfx, 0x0F, 0x59, 0xC1]); // mulss/sd xmm0, xmm1
            a.ldf_rsp(1, is_f64, S_B);
            a.slice(&[pfx, 0x0F, if is_sub { 0x5C } else { 0x58 }, 0xC8]); // add/subss/sd xmm1, xmm0
            a.stf_rsp(1, is_f64, S_D);
            b.def(code, ty, 0, a);
        }
    }

    // --- Hardware Bit Ops (`OP_BITOP`: sub 0 clz, sub 1 rbit, sub 2 rev, sub 3 ror) ---
    for &ty in &[TY_I32, TY_I64] {
        let sz = ty_bytes(ty);
        let wide = sz == 8;
        let bits = sz as u32 * 8;
        // sub 0: clz via baseline `bsr` (`0` -> `bits`, else `(bits - 1) ^ bsr(x)`).
        let mut clz = XAsm::new();
        clz.ld_rsp(RCX, sz, S_A);
        clz.b(0xB8 | RAX).u32(bits); // mov eax, bits
        clz.rex(wide, RCX, 0, RCX, false).b(0x85).modrm_rr(RCX, RCX); // test rcx/ecx, rcx/ecx
        let j_zero = clz.jcc_short(CC_E);
        clz.rex(wide, RAX, 0, RCX, false).slice(&[0x0F, 0xBD]).modrm_rr(RAX, RCX); // bsr rax/eax, rcx/ecx
        clz.b(0x83).modrm_rr(6, RAX).b((bits - 1) as u8); // xor eax, bits-1
        clz.patch_short(j_zero);
        clz.st_rsp(RAX, sz, S_D);
        b.def(OP_BITOP, ty, 0, clz);

        // sub 1: rbit (`shr rcx, 1; adc rax, rax; dec edx; jnz loop`).
        let mut rbit = XAsm::new();
        rbit.ld_rsp(RCX, sz, S_A);
        rbit.slice(&[0x31, 0xC0]); // xor eax, eax
        rbit.b(0xB8 | RDX).u32(bits); // mov edx, bits
        let loop_top = rbit.bytes.len();
        rbit.rex(wide, 0, 0, RCX, false).b(0xD1).modrm_rr(5, RCX); // shr rcx/ecx, 1
        rbit.rex(wide, RAX, 0, RAX, false).b(0x11).modrm_rr(RAX, RAX); // adc rax/eax, rax/eax
        rbit.b(0xFF).modrm_rr(1, RDX); // dec edx
        let back = (loop_top as isize - (rbit.bytes.len() as isize + 2)) as i8;
        rbit.slice(&[0x75, back as u8]); // jnz loop_top
        rbit.st_rsp(RAX, sz, S_D);
        b.def(OP_BITOP, ty, 1, rbit);

        // sub 2: rev (`bswap eax/rax`).
        let mut rev = XAsm::new();
        rev.ld_rsp(RAX, sz, S_A);
        rev.rex(wide, 0, 0, RAX, false).slice(&[0x0F, 0xC8 | RAX]); // bswap eax/rax
        rev.st_rsp(RAX, sz, S_D);
        b.def(OP_BITOP, ty, 2, rev);

        // sub 3: ror (`ror eax/rax, cl`).
        let mut ror = XAsm::new();
        ror.ld_rsp(RAX, sz, S_A).ld_rsp(RCX, sz, S_B);
        ror.rex(wide, 0, 0, RAX, false).b(0xD3).modrm_rr(1, RAX); // ror eax/rax, cl
        ror.st_rsp(RAX, sz, S_D);
        b.def(OP_BITOP, ty, 3, ror);
    }
    // sub 2 (`rev` for `TY_I16`): swap low two bytes (`mov ecx, eax; shr eax, 8; shl ecx, 8; or eax, ecx`).
    {
        let mut rev16 = XAsm::new();
        rev16.ld_rsp(RAX, 2, S_A);
        rev16.b(0x89).modrm_rr(RAX, RCX); // mov ecx, eax
        rev16.b(0xC1).modrm_rr(5, RAX).b(8); // shr eax, 8
        rev16.b(0xC1).modrm_rr(4, RCX).b(8); // shl ecx, 8
        rev16.b(0x09).modrm_rr(RCX, RAX); // or eax, ecx
        rev16.st_rsp(RAX, 2, S_D);
        b.def(OP_BITOP, TY_I16, 2, rev16);
    }

    // --- 64-bit Packed 8x8-bit SIMD Ops (`OP_SIMD64`, `ty = TY_I64`: sub 0 splat, 1 cmpeq, 2 cmplt_s, 3 cmpge_s) ---
    {
        let mut splat = XAsm::new();
        splat.ld_rsp(RAX, 1, S_A);
        splat.rex(true, 0, 0, RCX, false).b(0xB8 | RCX).slice(&0x0101_0101_0101_0101u64.to_le_bytes());
        splat.rex(true, RAX, 0, RCX, false).slice(&[0x0F, 0xAF]).modrm_rr(RAX, RCX); // imul rax, rcx
        splat.st_rsp(RAX, 8, S_D);
        b.def(OP_SIMD64, TY_I64, 0, splat);

        let mut cmpeq = XAsm::new();
        cmpeq.ldf_rsp(0, true, S_A).ldf_rsp(1, true, S_B);
        cmpeq.slice(&[0x66, 0x0F, 0x74, 0xC1]); // pcmpeqb xmm0, xmm1
        cmpeq.stf_rsp(0, true, S_D);
        b.def(OP_SIMD64, TY_I64, 1, cmpeq);

        let mut cmplt = XAsm::new();
        cmplt.ldf_rsp(0, true, S_B).ldf_rsp(1, true, S_A);
        cmplt.slice(&[0x66, 0x0F, 0x64, 0xC1]); // pcmpgtb xmm0, xmm1 (b >s a)
        cmplt.stf_rsp(0, true, S_D);
        b.def(OP_SIMD64, TY_I64, 2, cmplt);

        let mut cmpge = XAsm::new();
        cmpge.ldf_rsp(0, true, S_B).ldf_rsp(1, true, S_A);
        cmpge.slice(&[0x66, 0x0F, 0x64, 0xC1]); // pcmpgtb xmm0, xmm1 (b >s a)
        cmpge.slice(&[0x66, 0x0F, 0x74, 0xC9]); // pcmpeqb xmm1, xmm1 (all 1s)
        cmpge.slice(&[0x66, 0x0F, 0xEF, 0xC1]); // pxor xmm0, xmm1 (!(b >s a))
        cmpge.stf_rsp(0, true, S_D);
        b.def(OP_SIMD64, TY_I64, 3, cmpge);

        // 128-bit SSE2/SSSE3 binary ops (`OP_SIMD64`, `ty != TY_I64`, all 16-byte operands):
        // - `TY_I128`: 0=pshufb, 1=psubusb, 2=pmaddubsw, 3=pmaddwd, 4=pavgb, 5=pmulhuw, 6=paddusb, 7=psubsb
        // - `TY_I8`:   0=paddsb, 1=paddb, 2=pcmpgtb, 3=pcmpeqb, 4=psubb, 5=psrld(u32), 6=pslld(u32), 7=psrad(u32)
        // - `TY_I16`:  0=pmullw, 1=paddw, 2=psubw, 3=paddd, 4=psubd, 5=pcmpeqd, 6=pcmpgtd, 7=paddq
        // - `TY_I32`:  0=punpckldq, 1=punpckhdq, 2=punpcklbw, 3=punpckhbw, 4=punpcklwd, 5=punpckhwd,
        //              6=punpcklqdq, 7=punpckhqdq
        for &(ty, sub, op_bytes) in &[
            (TY_I128, 0u8, &[0x66u8, 0x0F, 0x38, 0x00, 0xC1][..]), // pshufb xmm0, xmm1
            (TY_I128, 1, &[0x66, 0x0F, 0xD8, 0xC1][..]),           // psubusb xmm0, xmm1
            (TY_I128, 2, &[0x66, 0x0F, 0x38, 0x04, 0xC1][..]),     // pmaddubsw xmm0, xmm1
            (TY_I128, 3, &[0x66, 0x0F, 0xF5, 0xC1][..]),           // pmaddwd xmm0, xmm1
            (TY_I128, 4, &[0x66, 0x0F, 0xE0, 0xC1][..]),           // pavgb xmm0, xmm1
            (TY_I128, 5, &[0x66, 0x0F, 0xE4, 0xC1][..]),           // pmulhuw xmm0, xmm1
            (TY_I128, 6, &[0x66, 0x0F, 0xDC, 0xC1][..]),           // paddusb xmm0, xmm1
            (TY_I128, 7, &[0x66, 0x0F, 0xE8, 0xC1][..]),           // psubsb xmm0, xmm1
            (TY_I8, 0, &[0x66, 0x0F, 0xEC, 0xC1][..]),             // paddsb xmm0, xmm1
            (TY_I8, 1, &[0x66, 0x0F, 0xFC, 0xC1][..]),             // paddb xmm0, xmm1
            (TY_I8, 2, &[0x66, 0x0F, 0x64, 0xC1][..]),             // pcmpgtb xmm0, xmm1
            (TY_I8, 3, &[0x66, 0x0F, 0x74, 0xC1][..]),             // pcmpeqb xmm0, xmm1
            (TY_I8, 4, &[0x66, 0x0F, 0xF8, 0xC1][..]),             // psubb xmm0, xmm1
            (TY_I16, 0, &[0x66, 0x0F, 0xD5, 0xC1][..]),            // pmullw xmm0, xmm1
            (TY_I16, 1, &[0x66, 0x0F, 0xFD, 0xC1][..]),            // paddw xmm0, xmm1
            (TY_I16, 2, &[0x66, 0x0F, 0xF9, 0xC1][..]),            // psubw xmm0, xmm1
            (TY_I16, 3, &[0x66, 0x0F, 0xFE, 0xC1][..]),            // paddd xmm0, xmm1
            (TY_I16, 4, &[0x66, 0x0F, 0xFA, 0xC1][..]),            // psubd xmm0, xmm1
            (TY_I16, 5, &[0x66, 0x0F, 0x76, 0xC1][..]),            // pcmpeqd xmm0, xmm1
            (TY_I16, 6, &[0x66, 0x0F, 0x66, 0xC1][..]),            // pcmpgtd xmm0, xmm1
            (TY_I16, 7, &[0x66, 0x0F, 0xD4, 0xC1][..]),            // paddq xmm0, xmm1
            (TY_I32, 0, &[0x66, 0x0F, 0x62, 0xC1][..]),            // punpckldq xmm0, xmm1
            (TY_I32, 1, &[0x66, 0x0F, 0x6A, 0xC1][..]),            // punpckhdq xmm0, xmm1
            (TY_I32, 2, &[0x66, 0x0F, 0x60, 0xC1][..]),            // punpcklbw xmm0, xmm1
            (TY_I32, 3, &[0x66, 0x0F, 0x68, 0xC1][..]),            // punpckhbw xmm0, xmm1
            (TY_I32, 4, &[0x66, 0x0F, 0x61, 0xC1][..]),            // punpcklwd xmm0, xmm1
            (TY_I32, 5, &[0x66, 0x0F, 0x69, 0xC1][..]),            // punpckhwd xmm0, xmm1
            (TY_I32, 6, &[0x66, 0x0F, 0x6C, 0xC1][..]),            // punpcklqdq xmm0, xmm1
            (TY_I32, 7, &[0x66, 0x0F, 0x6D, 0xC1][..]),            // punpckhqdq xmm0, xmm1
        ] {
            let mut v = XAsm::new();
            v.b(0xF3).slice(&[0x0F, 0x6F]).mem_rsp_hole(0, S_A); // movdqu xmm0, [rsp + S_A]
            v.b(0xF3).slice(&[0x0F, 0x6F]).mem_rsp_hole(1, S_B); // movdqu xmm1, [rsp + S_B]
            v.slice(op_bytes);
            v.b(0xF3).slice(&[0x0F, 0x7F]).mem_rsp_hole(0, S_D); // movdqu [rsp + S_D], xmm0
            b.def(OP_SIMD64, ty, sub, v);
        }
        // 128-bit SSE2 32-bit lane shifts by uniform `u32` count (low 32 bits of `[rsp + S_B]`, zero-extended via
        // `movd xmm1, [rsp + S_B]` so BOTH 4-byte scalar counts and 16-byte splatted `i32x4` counts work cleanly!).
        for &(sub, op_bytes) in &[
            (5u8, &[0x66u8, 0x0F, 0xD2, 0xC1][..]), // psrld xmm0, xmm1
            (6, &[0x66, 0x0F, 0xF2, 0xC1][..]),     // pslld xmm0, xmm1
            (7, &[0x66, 0x0F, 0xE2, 0xC1][..]),     // psrad xmm0, xmm1
        ] {
            let mut v = XAsm::new();
            v.b(0xF3).slice(&[0x0F, 0x6F]).mem_rsp_hole(0, S_A); // movdqu xmm0, [rsp + S_A]
            v.b(0x66).slice(&[0x0F, 0x6E]).mem_rsp_hole(1, S_B); // movd xmm1, [rsp + S_B]
            v.slice(op_bytes);
            v.b(0xF3).slice(&[0x0F, 0x7F]).mem_rsp_hole(0, S_D); // movdqu [rsp + S_D], xmm0
            b.def(OP_SIMD64, TY_I8, sub, v);
        }
    }

    let lut_u32 = b.lut.chunks_exact(2).map(|c| (c[0] as u32) | ((c[1] as u32) << 16)).collect();
    X86Tables { lut: b.lut, meta: b.meta, holes: b.holes, bytes: b.bytes, lut_u32 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn x86_table_is_sane() {
        let t = X86Tables::global();
        let n_stencils = t.meta.len() / 2;
        assert!(n_stencils > 500, "expected >500 x86_64 stencils, got {n_stencils}");
        for idx in 0..n_stencils {
            let (byte_off, n_bytes, hole_off, n_holes) = t.info(idx as u16);
            assert!(byte_off + n_bytes <= t.bytes.len(), "stencil {idx} bytes OOB");
            assert!(hole_off + n_holes <= t.holes.len(), "stencil {idx} holes OOB");
            for h in 0..n_holes {
                let w = t.holes[hole_off + h];
                let off = (w & 0xFF) as usize;
                let kind = ((w >> 8) & 0xFF) as u8;
                let width = match kind {
                    XK_IMM8 => 1,
                    XK_DISP32 | XK_REL32 => 4,
                    XK_IMM64 => 8,
                    _ => panic!("unknown hole kind {kind} in stencil {idx}"),
                };
                assert!(off + width <= n_bytes, "stencil {idx} hole {h} at {off}+{width} > {n_bytes}");
            }
        }
        eprintln!(
            "X86Tables: {} stencils, {} bytes, {} holes",
            n_stencils,
            t.bytes.len(),
            t.holes.len()
        );
    }

    fn llvm_tool(name: &str) -> std::path::PathBuf {
        let rel = format!("lib/rustlib/aarch64-apple-darwin/bin/{name}");
        if let Ok(out) = Command::new("rustc").args(["--print", "sysroot"]).output()
            && out.status.success()
        {
            let p = std::path::PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).join(&rel);
            if p.exists() {
                return p;
            }
        }
        let rustup = std::env::var_os("RUSTUP_HOME")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .filter(|v| !v.is_empty())
                    .map(|h| std::path::PathBuf::from(h).join(".rustup"))
            });
        if let Some(rh) = rustup
            && let Ok(entries) = std::fs::read_dir(rh.join("toolchains"))
        {
            let mut cands: Vec<std::path::PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path().join(&rel)))
                .filter(|p| p.exists())
                .collect();
            cands.sort();
            if let Some(p) = cands.into_iter().next() {
                return p;
            }
        }
        if let Some(path) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&path) {
                let p = dir.join(name);
                if p.exists() {
                    return p;
                }
            }
        }
        std::path::PathBuf::from(name)
    }

    #[test]
    fn every_x86_stencil_decodes_cleanly_in_llvm_objdump() {
        let objdump = llvm_tool("llvm-objdump");
        if !objdump.exists() {
            return;
        }
        let t = X86Tables::global();
        let n_stencils = t.meta.len() / 2;
        // Pack every non-empty stencil separated by a 1-byte `int3` (0xCC) sentinel into a minimal ELF64 `.text`.
        let mut text = Vec::with_capacity(t.bytes.len() + n_stencils);
        let mut ranges: Vec<(usize, usize, usize)> = Vec::new();
        for idx in 0..n_stencils {
            let (byte_off, n_bytes, _, _) = t.info(idx as u16);
            if n_bytes == 0 {
                continue;
            }
            let start = text.len();
            text.extend_from_slice(&t.bytes[byte_off..byte_off + n_bytes]);
            text.push(0xCC); // int3 boundary check: if stencil is truncated, int3 gets swallowed!
            ranges.push((idx, start, start + n_bytes));
        }

        // Build a minimal valid ELF64 relocatable object (.text + .shstrtab) for llvm-objdump.
        let text_off = 64u64;
        let shstr = b"\0.text\0.shstrtab\0";
        let shstr_off = text_off + text.len() as u64;
        let shdr_off = (shstr_off + shstr.len() as u64 + 7) & !7;
        let mut elf = vec![0u8; shdr_off as usize + 3 * 64];
        elf[0..4].copy_from_slice(b"\x7FELF");
        elf[4] = 2; // ELFCLASS64
        elf[5] = 1; // ELFDATA2LSB
        elf[6] = 1; // EV_CURRENT
        elf[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
        elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        elf[20..24].copy_from_slice(&1u32.to_le_bytes());
        elf[40..48].copy_from_slice(&shdr_off.to_le_bytes());
        elf[52..54].copy_from_slice(&64u16.to_le_bytes());
        elf[58..60].copy_from_slice(&64u16.to_le_bytes());
        elf[60..62].copy_from_slice(&3u16.to_le_bytes());
        elf[62..64].copy_from_slice(&2u16.to_le_bytes());
        elf[text_off as usize..text_off as usize + text.len()].copy_from_slice(&text);
        elf[shstr_off as usize..shstr_off as usize + shstr.len()].copy_from_slice(shstr);
        // Shdr[1]: .text
        let s1 = shdr_off as usize + 64;
        elf[s1..s1 + 4].copy_from_slice(&1u32.to_le_bytes()); // name = ".text"
        elf[s1 + 4..s1 + 8].copy_from_slice(&1u32.to_le_bytes()); // SHT_PROGBITS
        elf[s1 + 8..s1 + 16].copy_from_slice(&6u64.to_le_bytes()); // SHF_ALLOC | SHF_EXECINSTR
        elf[s1 + 24..s1 + 32].copy_from_slice(&text_off.to_le_bytes());
        elf[s1 + 32..s1 + 40].copy_from_slice(&(text.len() as u64).to_le_bytes());
        // Shdr[2]: .shstrtab
        let s2 = shdr_off as usize + 128;
        elf[s2..s2 + 4].copy_from_slice(&7u32.to_le_bytes()); // name = ".shstrtab"
        elf[s2 + 4..s2 + 8].copy_from_slice(&3u32.to_le_bytes()); // SHT_STRTAB
        elf[s2 + 24..s2 + 32].copy_from_slice(&shstr_off.to_le_bytes());
        elf[s2 + 32..s2 + 40].copy_from_slice(&(shstr.len() as u64).to_le_bytes());

        let path = std::env::temp_dir().join("concorde_x86_stencils_audit.o");
        std::fs::write(&path, &elf).unwrap();
        let out = Command::new(objdump).args(["-d", path.to_str().unwrap()]).output().unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(out.status.success(), "llvm-objdump failed: {}", String::from_utf8_lossy(&out.stderr));
        let dis = String::from_utf8_lossy(&out.stdout);

        // Map every decoded instruction address -> line, and check zero `<unknown>` and exact `int3` boundaries!
        let mut addr_mnem: std::collections::HashMap<usize, &str> = std::collections::HashMap::new();
        let mut bad_lines = Vec::new();
        for line in dis.lines() {
            let trimmed = line.trim();
            if let Some((addr_s, rest)) = trimmed.split_once(':')
                && let Ok(addr) = usize::from_str_radix(addr_s.trim(), 16)
            {
                if rest.contains("<unknown>") || rest.contains("(bad)") {
                    bad_lines.push((addr, line));
                }
                addr_mnem.insert(addr, rest);
            }
        }
        // Reverse-map stencil index -> first (op, ty, sub) in lut for clear diagnostics.
        let find_key = |idx: usize| -> Option<(usize, usize, usize)> {
            for (k, &v) in t.lut.iter().enumerate() {
                if v as usize == idx {
                    return Some((k >> 7, (k >> 3) & 0xF, k & 7));
                }
            }
            None
        };
        if !bad_lines.is_empty() {
            for (addr, line) in bad_lines.iter().take(20) {
                let st = ranges.iter().find(|&&(_, s, e)| *addr >= s && *addr <= e);
                let key = st.and_then(|&(idx, _, _)| find_key(idx));
                eprintln!("BAD at {addr:#x} stencil={st:?} key={key:?}: {line}");
            }
            panic!("{} invalid x86_64 instruction(s) in stencil table!", bad_lines.len());
        }
        let mut misalign = Vec::new();
        for &(idx, start, end) in &ranges {
            let ok_start = addr_mnem.contains_key(&start);
            let ok_int3 = addr_mnem.get(&end).is_some_and(|r| r.contains("int3"));
            if !ok_start || !ok_int3 {
                misalign.push((idx, find_key(idx), start, end));
            }
        }
        if !misalign.is_empty() {
            for (idx, key, s, e) in misalign.iter().take(20) {
                eprintln!("MISALIGNED stencil {idx} key={key:?} [{s:#x}..{e:#x}]");
            }
            panic!("{} stencil(s) have misaligned instruction boundaries!", misalign.len());
        }
        eprintln!("ALL {} non-empty x86_64 stencils decoded 100% cleanly with exact int3 boundaries!", ranges.len());
    }
}
