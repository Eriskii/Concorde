// Shared helpers for x86_measure / x86_emit (port of shaders/cg_x86.metal).

const X86_NO_STENCIL: u32 = 0xFFFFu;
const XK_DISP32: u32 = 1u;
const XK_IMM64: u32 = 2u;
const XK_REL32: u32 = 3u;
const XK_IMM8: u32 = 4u;

const X_RAX: u32 = 0u;
const X_RCX: u32 = 1u;
const X_RDX: u32 = 2u;
const X_RBX: u32 = 3u;
const X_RSP: u32 = 4u;
const X_RBP: u32 = 5u;
const X_RDI: u32 = 7u;

const X_CC_B: u32 = 2u;
const X_CC_E: u32 = 4u;
const X_CC_NE: u32 = 5u;
const X_CC_BE: u32 = 6u;
const X_CC_L: u32 = 12u;
const X_CC_LE: u32 = 14u;

struct X86Op {
    code: u32,
    ty: u32,
    flags: u32,
    d: u32,
    a: u32,
    b: u32,
}

struct EmitState {
    base: u32,
    n: u32,
    write: bool,
    bad: bool,
    bad_id: bool,
}

fn load_x86_op(gid: u32) -> X86Op {
    let base = gid * 4u;
    let w0 = ops_at(base);
    return X86Op(w0 & 0xFFu, (w0 >> 8u) & 0xFFu, (w0 >> 16u) & 0xFFFFu,
                  ops_at(base + 1u), ops_at(base + 2u), ops_at(base + 3u));
}

fn x86_ty_bytes(ty: u32) -> u32 {
    if (ty == 0u) { return 1u; }
    if (ty == 1u) { return 2u; }
    if (ty == 2u || ty == 5u) { return 4u; }
    if (ty == 4u) { return 16u; }
    return 8u;
}

fn x86_is_gpr_scalar(ty: u32) -> bool { return ty <= 3u || ty == 7u; }

fn x86_unpack_ca(flags: u32) -> u32 {
    let lo = (flags >> 3u) & 7u;
    if (lo == 0u) { return 0u; }
    return lo | ((flags >> 10u) & 8u);
}

fn x86_unpack_cb(flags: u32) -> u32 {
    let lo = (flags >> 6u) & 7u;
    if (lo == 0u) { return 0u; }
    return lo | ((flags >> 11u) & 8u);
}

fn x86_unpack_fd(flags: u32) -> u32 {
    let lo = (flags >> 9u) & 7u;
    if (lo == 0u) { return 0u; }
    return lo | ((flags >> 12u) & 8u);
}

fn x86_cache_reg(k: u32) -> u32 {
    switch (k) {
        case 1u: { return 8u; }
        case 2u: { return 9u; }
        case 3u: { return 10u; }
        case 13u: { return 11u; }
        case 4u: { return 3u; }
        case 5u: { return 12u; }
        case 6u: { return 13u; }
        case 7u: { return 14u; }
        case 9u: { return 15u; }
        default: { return 0xFFu; }
    }
}

fn x86_sysv_gpr(k: u32) -> u32 {
    switch (k) {
        case 0u: { return 7u; }
        case 1u: { return 6u; }
        case 2u: { return 2u; }
        case 3u: { return 1u; }
        case 4u: { return 8u; }
        case 5u: { return 9u; }
        default: { return 0xFFu; }
    }
}

fn x86_stencil_id(op: X86Op) -> u32 {
    let code = op.code;
    let ty = op.ty;
    if (code >= 128u || ty >= 8u) { return X86_NO_STENCIL; }
    let idx = (code * 8u + ty) * 8u + (op.flags & 7u);
    let w = lut_at(idx >> 1u);
    if ((idx & 1u) != 0u) { return w >> 16u; }
    return w & 0xFFFFu;
}

fn x86_ca_slot_width(op: X86Op) -> vec2<u32> {
    let c = op.code;
    let ty = op.ty;
    if (c == OP_LOAD || c == OP_ATOMIC_LOAD || c == OP_LOAD_IDX || c == OP_PTRIDX
        || c == OP_CALLIND || c == OP_TAILCALLIND) {
        return vec2<u32>(op.a, 8u);
    }
    if (c == OP_ZEXT || c == OP_SEXT || c == OP_SITOFP || c == OP_UITOFP) {
        return vec2<u32>(op.a, x86_ty_bytes(op.flags & 7u));
    }
    if (c == OP_TRUNC) { return vec2<u32>(op.a, x86_ty_bytes(ty)); }
    if (c == OP_JMPNZ || c == OP_JMPZ) { return vec2<u32>(op.a, 1u); }
    if (c == OP_STORE || c == OP_ATOMIC_STORE || c == OP_STORE_IDX) {
        if (x86_is_gpr_scalar(ty)) { return vec2<u32>(op.a, x86_ty_bytes(ty)); }
        return vec2<u32>(0u, 0u);
    }
    if (c == OP_COPY || (c >= OP_ADD && c <= OP_ASHRI) || c == OP_XORI || c == OP_NEG || c == OP_NOT
        || (c >= OP_ADDOVF_U && c <= OP_MULOVF_S) || (c >= OP_ICMP_EQ && c <= OP_ICMP_SLE)
        || (c >= OP_JMP_EQ && c <= OP_JMP_SLE) || c == OP_ARG || c == OP_ARGS || c == OP_ARGSTK || c == OP_RETI) {
        if (x86_is_gpr_scalar(ty)) { return vec2<u32>(op.a, x86_ty_bytes(ty)); }
        return vec2<u32>(0u, 0u);
    }
    return vec2<u32>(0u, 0u);
}

fn x86_cb_slot_width(op: X86Op) -> vec2<u32> {
    let c = op.code;
    let ty = op.ty;
    if (c == OP_STORE || c == OP_ATOMIC_STORE || c == OP_STORE_IDX) { return vec2<u32>(op.d, 8u); }
    if (c == OP_LOAD_IDX || c == OP_PTRIDX) { return vec2<u32>(op.b, 8u); }
    if (c >= OP_ADD && c <= OP_SREM) {
        if (x86_is_gpr_scalar(ty)) { return vec2<u32>(op.b, x86_ty_bytes(ty)); }
        return vec2<u32>(0u, 0u);
    }
    if (((c >= OP_ICMP_EQ && c <= OP_ICMP_SLE) || (c >= OP_JMP_EQ && c <= OP_JMP_SLE)) && (op.flags & 7u) == 0u) {
        if (x86_is_gpr_scalar(ty)) { return vec2<u32>(op.b, x86_ty_bytes(ty)); }
        return vec2<u32>(0u, 0u);
    }
    if (c >= OP_ADDOVF_U && c <= OP_MULOVF_S && (op.flags & 7u) != 3u) {
        if (x86_is_gpr_scalar(ty)) { return vec2<u32>(op.b, x86_ty_bytes(ty)); }
        return vec2<u32>(0u, 0u);
    }
    return vec2<u32>(0u, 0u);
}

fn x86_fd_src_width(op: X86Op) -> vec2<u32> {
    let c = op.code;
    let ty = op.ty;
    if (c == OP_STORE_IDX) { return vec2<u32>(0xFFu, 0u); }
    if (c == OP_PARAM) {
        let sub = op.flags & 7u;
        if (x86_is_gpr_scalar(ty) && sub < 6u) { return vec2<u32>(x86_sysv_gpr(sub), x86_ty_bytes(ty)); }
        return vec2<u32>(0xFFu, 0u);
    }
    if (c == OP_RETVAL) {
        let sub = op.flags & 7u;
        if (sub == 1u && ty == TY_I64) { return vec2<u32>(2u, 8u); }
        if (sub == 0u && x86_is_gpr_scalar(ty)) { return vec2<u32>(0u, x86_ty_bytes(ty)); }
        return vec2<u32>(0xFFu, 0u);
    }
    if ((c >= OP_ICMP_EQ && c <= OP_ICMP_SLE) || (c >= OP_FCMP_EQ && c <= OP_FCMP_GE)) {
        return vec2<u32>(0u, 1u);
    }
    if (c == OP_CONST || c == OP_COPY || c == OP_FRAMEADDR || c == OP_GLOBALADDR || c == OP_FUNCADDR
        || c == OP_PARAMADDR || c == OP_TLSADDR || c == OP_LOAD || c == OP_LOAD_IDX || c == OP_PTRIDX
        || (c >= OP_ADD && c <= OP_ASHRI) || c == OP_XORI || c == OP_NEG || c == OP_NOT
        || c == OP_ZEXT || c == OP_SEXT || c == OP_TRUNC || c == OP_FPTOSI || c == OP_FPTOUI
        || c == OP_ATOMIC_LOAD || c == OP_ATOMIC_XCHG || (c >= OP_FETCH_ADD && c <= OP_FETCH_NAND)) {
        if (x86_is_gpr_scalar(ty)) { return vec2<u32>(0u, x86_ty_bytes(ty)); }
        return vec2<u32>(0xFFu, 0u);
    }
    if (c >= OP_ADDOVF_U && c <= OP_SUBOVF_S && ((op.flags & 7u) == 2u || (op.flags & 7u) == 3u)) {
        if (x86_is_gpr_scalar(ty)) { return vec2<u32>(0u, x86_ty_bytes(ty)); }
        return vec2<u32>(0xFFu, 0u);
    }
    return vec2<u32>(0xFFu, 0u);
}

fn x86_st_rsp_len(reg: u32, bytes: u32) -> u32 {
    if (bytes == 1u) { return 7u + select(0u, 1u, reg >= 4u); }
    if (bytes == 2u) { return 8u + select(0u, 1u, reg >= 8u); }
    if (bytes == 4u) { return 7u + select(0u, 1u, reg >= 8u); }
    return 8u;
}

fn x86_mov_from_reg_len(dst: u32, src: u32, bytes: u32) -> u32 {
    if (bytes == 1u) {
        let rex = 0x40u | (((dst >> 3u) & 1u) << 2u) | ((src >> 3u) & 1u);
        return 3u + select(0u, 1u, rex != 0x40u || src >= 4u);
    }
    if (bytes == 2u) {
        let rex = 0x40u | (((dst >> 3u) & 1u) << 2u) | ((src >> 3u) & 1u);
        return 3u + select(0u, 1u, rex != 0x40u);
    }
    if (bytes == 4u) {
        let rex = 0x40u | (((src >> 3u) & 1u) << 2u) | ((dst >> 3u) & 1u);
        return 2u + select(0u, 1u, rex != 0x40u);
    }
    return 3u;
}

// ---- DBuf helpers (write directly to code_out when st.write, else only count) ----

fn db_put(st: ptr<function, EmitState>, v: u32) {
    let base = (*st).base;
    let n = (*st).n;
    if ((*st).write) {
        store_code_byte(base + n, v & 0xFFu);
    }
    (*st).n = n + 1u;
}

fn db_u32(st: ptr<function, EmitState>, v: u32) {
    db_put(st, v & 0xFFu);
    db_put(st, (v >> 8u) & 0xFFu);
    db_put(st, (v >> 16u) & 0xFFu);
    db_put(st, (v >> 24u) & 0xFFu);
}

fn db_u64(st: ptr<function, EmitState>, v: U64) {
    db_u32(st, v.lo);
    db_u32(st, v.hi);
}

fn db_rex(st: ptr<function, EmitState>, w: bool, r: u32, x: u32, b: u32, force: bool) {
    let v = 0x40u | select(0u, 8u, w) | (((r >> 3u) & 1u) << 2u) | (((x >> 3u) & 1u) << 1u) | ((b >> 3u) & 1u);
    if (v != 0x40u || force) { db_put(st, v); }
}

fn db_modrm_rr(st: ptr<function, EmitState>, reg: u32, rm: u32) {
    db_put(st, 0xC0u | ((reg & 7u) << 3u) | (rm & 7u));
}

fn db_mem_disp(st: ptr<function, EmitState>, reg: u32, base: u32, disp: i32) {
    let r3 = reg & 7u;
    let b3 = base & 7u;
    if (disp == 0i && b3 != 5u) {
        db_put(st, (r3 << 3u) | b3);
        if (b3 == 4u) { db_put(st, 0x24u); }
    } else if (disp >= -128i && disp <= 127i) {
        db_put(st, 0x40u | (r3 << 3u) | b3);
        if (b3 == 4u) { db_put(st, 0x24u); }
        db_put(st, u32(disp) & 0xFFu);
    } else {
        db_put(st, 0x80u | (r3 << 3u) | b3);
        if (b3 == 4u) { db_put(st, 0x24u); }
        db_u32(st, u32(disp));
    }
}

fn db_mem_idx(st: ptr<function, EmitState>, reg: u32, base: u32, idx: u32, scale: u32) {
    let r3 = reg & 7u;
    let b3 = base & 7u;
    let i3 = idx & 7u;
    let sib = (scale << 6u) | (i3 << 3u) | b3;
    if (b3 == 5u) {
        db_put(st, 0x40u | (r3 << 3u) | 4u);
        db_put(st, sib);
        db_put(st, 0u);
    } else {
        db_put(st, (r3 << 3u) | 4u);
        db_put(st, sib);
    }
}

fn db_mov_copy(st: ptr<function, EmitState>, dst: u32, src: u32, sz: u32) {
    if (dst == src) { return; }
    db_rex(st, sz == 8u, src, 0u, dst, false);
    db_put(st, 0x89u);
    db_modrm_rr(st, src, dst);
}

fn db_mov_zext(st: ptr<function, EmitState>, dst: u32, src: u32, sz: u32) {
    if (sz == 1u) {
        db_rex(st, false, dst, 0u, src, src >= 4u);
        db_put(st, 0x0Fu);
        db_put(st, 0xB6u);
        db_modrm_rr(st, dst, src);
    } else if (sz == 2u) {
        db_rex(st, false, dst, 0u, src, false);
        db_put(st, 0x0Fu);
        db_put(st, 0xB7u);
        db_modrm_rr(st, dst, src);
    } else if (sz == 4u) {
        db_rex(st, false, src, 0u, dst, false);
        db_put(st, 0x89u);
        db_modrm_rr(st, src, dst);
    } else if (dst != src) {
        db_rex(st, true, src, 0u, dst, false);
        db_put(st, 0x89u);
        db_modrm_rr(st, src, dst);
    }
}

fn db_mov_sext(st: ptr<function, EmitState>, dst: u32, src: u32, src_sz: u32, w64: bool) {
    if (src_sz == 1u) {
        db_rex(st, w64, dst, 0u, src, src >= 4u);
        db_put(st, 0x0Fu);
        db_put(st, 0xBEu);
        db_modrm_rr(st, dst, src);
    } else if (src_sz == 2u) {
        db_rex(st, w64, dst, 0u, src, false);
        db_put(st, 0x0Fu);
        db_put(st, 0xBFu);
        db_modrm_rr(st, dst, src);
    } else {
        db_rex(st, true, dst, 0u, src, false);
        db_put(st, 0x63u);
        db_modrm_rr(st, dst, src);
    }
}

fn db_load_mem(st: ptr<function, EmitState>, dst: u32, base: u32, disp: i32, sz: u32) {
    if (sz == 1u) {
        db_rex(st, false, dst, 0u, base, false);
        db_put(st, 0x0Fu);
        db_put(st, 0xB6u);
        db_mem_disp(st, dst, base, disp);
    } else if (sz == 2u) {
        db_rex(st, false, dst, 0u, base, false);
        db_put(st, 0x0Fu);
        db_put(st, 0xB7u);
        db_mem_disp(st, dst, base, disp);
    } else if (sz == 4u) {
        db_rex(st, false, dst, 0u, base, false);
        db_put(st, 0x8Bu);
        db_mem_disp(st, dst, base, disp);
    } else {
        db_rex(st, true, dst, 0u, base, false);
        db_put(st, 0x8Bu);
        db_mem_disp(st, dst, base, disp);
    }
}

fn db_store_mem(st: ptr<function, EmitState>, src: u32, base: u32, disp: i32, sz: u32) {
    if (sz == 1u) {
        db_rex(st, false, src, 0u, base, src >= 4u);
        db_put(st, 0x88u);
        db_mem_disp(st, src, base, disp);
    } else if (sz == 2u) {
        db_put(st, 0x66u);
        db_rex(st, false, src, 0u, base, false);
        db_put(st, 0x89u);
        db_mem_disp(st, src, base, disp);
    } else if (sz == 4u) {
        db_rex(st, false, src, 0u, base, false);
        db_put(st, 0x89u);
        db_mem_disp(st, src, base, disp);
    } else {
        db_rex(st, true, src, 0u, base, false);
        db_put(st, 0x89u);
        db_mem_disp(st, src, base, disp);
    }
}

fn db_load_idx(st: ptr<function, EmitState>, dst: u32, base: u32, idx: u32, scale: u32, sz: u32) {
    if (sz == 1u) {
        db_rex(st, false, dst, idx, base, false);
        db_put(st, 0x0Fu);
        db_put(st, 0xB6u);
        db_mem_idx(st, dst, base, idx, scale);
    } else if (sz == 2u) {
        db_rex(st, false, dst, idx, base, false);
        db_put(st, 0x0Fu);
        db_put(st, 0xB7u);
        db_mem_idx(st, dst, base, idx, scale);
    } else if (sz == 4u) {
        db_rex(st, false, dst, idx, base, false);
        db_put(st, 0x8Bu);
        db_mem_idx(st, dst, base, idx, scale);
    } else {
        db_rex(st, true, dst, idx, base, false);
        db_put(st, 0x8Bu);
        db_mem_idx(st, dst, base, idx, scale);
    }
}

fn db_store_idx(st: ptr<function, EmitState>, src: u32, base: u32, idx: u32, scale: u32, sz: u32) {
    if (sz == 1u) {
        db_rex(st, false, src, idx, base, src >= 4u);
        db_put(st, 0x88u);
        db_mem_idx(st, src, base, idx, scale);
    } else if (sz == 2u) {
        db_put(st, 0x66u);
        db_rex(st, false, src, idx, base, false);
        db_put(st, 0x89u);
        db_mem_idx(st, src, base, idx, scale);
    } else if (sz == 4u) {
        db_rex(st, false, src, idx, base, false);
        db_put(st, 0x89u);
        db_mem_idx(st, src, base, idx, scale);
    } else {
        db_rex(st, true, src, idx, base, false);
        db_put(st, 0x89u);
        db_mem_idx(st, src, base, idx, scale);
    }
}

fn db_imm_const(st: ptr<function, EmitState>, dst: u32, raw: U64, sz: u32) {
    var v = raw;
    if (sz == 1u) { v = U64(raw.lo & 0xFFu, 0u); }
    else if (sz == 2u) { v = U64(raw.lo & 0xFFFFu, 0u); }
    else if (sz == 4u) { v = U64(raw.lo, 0u); }
    if (v.lo == 0u && v.hi == 0u) {
        db_rex(st, false, dst, 0u, dst, false);
        db_put(st, 0x31u);
        db_modrm_rr(st, dst, dst);
    } else if (v.hi == 0u) {
        db_rex(st, false, 0u, 0u, dst, false);
        db_put(st, 0xB8u | (dst & 7u));
        db_u32(st, v.lo);
    } else if (u64_in_i32(v)) {
        db_rex(st, true, 0u, 0u, dst, false);
        db_put(st, 0xC7u);
        db_modrm_rr(st, 0u, dst);
        db_u32(st, v.lo);
    } else {
        db_rex(st, true, 0u, 0u, dst, false);
        db_put(st, 0xB8u | (dst & 7u));
        db_u64(st, v);
    }
}

fn db_alu_rr(st: ptr<function, EmitState>, op32: u32, dst: u32, src: u32, w64: bool) {
    db_rex(st, w64, src, 0u, dst, false);
    db_put(st, op32);
    db_modrm_rr(st, src, dst);
}

fn db_alu_ri(st: ptr<function, EmitState>, ext: u32, dst: u32, imm: u32, w64: bool) {
    db_rex(st, w64, 0u, 0u, dst, false);
    if (imm <= 127u) {
        db_put(st, 0x83u);
        db_modrm_rr(st, ext, dst);
        db_put(st, imm & 0xFFu);
    } else {
        db_put(st, 0x81u);
        db_modrm_rr(st, ext, dst);
        db_u32(st, imm);
    }
}

fn db_cmp_exact(st: ptr<function, EmitState>, lhs: u32, rhs: u32, sz: u32) {
    if (sz == 1u) {
        db_rex(st, false, rhs, 0u, lhs, lhs >= 4u || rhs >= 4u);
        db_put(st, 0x38u);
        db_modrm_rr(st, rhs, lhs);
    } else if (sz == 2u) {
        db_put(st, 0x66u);
        db_rex(st, false, rhs, 0u, lhs, false);
        db_put(st, 0x39u);
        db_modrm_rr(st, rhs, lhs);
    } else if (sz == 4u) {
        db_rex(st, false, rhs, 0u, lhs, false);
        db_put(st, 0x39u);
        db_modrm_rr(st, rhs, lhs);
    } else {
        db_rex(st, true, rhs, 0u, lhs, false);
        db_put(st, 0x39u);
        db_modrm_rr(st, rhs, lhs);
    }
}

fn db_shift_ri(st: ptr<function, EmitState>, ext: u32, dst: u32, amt: u32, w64: bool) {
    db_rex(st, w64, 0u, 0u, dst, false);
    if (amt == 1u) {
        db_put(st, 0xD1u);
        db_modrm_rr(st, ext, dst);
    } else {
        db_put(st, 0xC1u);
        db_modrm_rr(st, ext, dst);
        db_put(st, amt & 0xFFu);
    }
}

fn db_setcc_zext(st: ptr<function, EmitState>, cc: u32, dst: u32) {
    db_rex(st, false, 0u, 0u, dst, dst >= 4u);
    db_put(st, 0x0Fu);
    db_put(st, 0x90u | cc);
    db_modrm_rr(st, 0u, dst);
    db_rex(st, false, dst, 0u, dst, dst >= 4u);
    db_put(st, 0x0Fu);
    db_put(st, 0xB6u);
    db_modrm_rr(st, dst, dst);
}

fn db_rel32_hole(st: ptr<function, EmitState>, tgt: U64, pc0: U64, do_patch: bool) {
    if (do_patch) {
        let pc_next = u64_add32(u64_add32(pc0, (*st).n), 4u);
        let rel = u64_sub(tgt, pc_next);
        if (!u64_in_i32(rel)) { (*st).bad = true; }
        db_u32(st, rel.lo);
    } else {
        db_u32(st, 0u);
    }
}

fn db_epilogue(st: ptr<function, EmitState>, n_saved: u32) {
    let saved = array<u32, 5>(3u, 12u, 13u, 14u, 15u);
    for (var i = 0u; i < n_saved; i = i + 1u) {
        let r = saved[i];
        let disp = -i32((i + 1u) * 8u);
        db_rex(st, true, r, 0u, X_RBP, false);
        db_put(st, 0x8Bu);
        db_put(st, 0x40u | ((r & 7u) << 3u) | 5u);
        db_put(st, u32(disp) & 0xFFu);
    }
    db_rex(st, true, X_RBP, 0u, X_RSP, false);
    db_put(st, 0x89u);
    db_modrm_rr(st, X_RBP, X_RSP);
    db_put(st, 0x58u | X_RBP);
    db_put(st, 0xC3u);
}

fn x86_cmp_cc(code: u32) -> u32 {
    if (code == OP_ICMP_EQ || code == OP_JMP_EQ) { return X_CC_E; }
    if (code == OP_ICMP_NE || code == OP_JMP_NE) { return X_CC_NE; }
    if (code == OP_ICMP_ULT || code == OP_JMP_ULT) { return X_CC_B; }
    if (code == OP_ICMP_ULE || code == OP_JMP_ULE) { return X_CC_BE; }
    if (code == OP_ICMP_SLT || code == OP_JMP_SLT) { return X_CC_L; }
    return X_CC_LE;
}

fn x86_emit_st_rsp(out_pos: u32, reg: u32, bytes: u32, disp: u32) -> u32 {
    var n = 0u;
    if (bytes == 1u) {
        if (reg >= 4u) { store_code_byte(out_pos + n, 0x40u | (((reg >> 3u) & 1u) << 2u)); n = n + 1u; }
        store_code_byte(out_pos + n, 0x88u);
        n = n + 1u;
    } else if (bytes == 2u) {
        store_code_byte(out_pos + n, 0x66u);
        n = n + 1u;
        if (reg >= 8u) { store_code_byte(out_pos + n, 0x44u); n = n + 1u; }
        store_code_byte(out_pos + n, 0x89u);
        n = n + 1u;
    } else if (bytes == 4u) {
        if (reg >= 8u) { store_code_byte(out_pos + n, 0x44u); n = n + 1u; }
        store_code_byte(out_pos + n, 0x89u);
        n = n + 1u;
    } else {
        store_code_byte(out_pos + n, 0x48u | (((reg >> 3u) & 1u) << 2u));
        n = n + 1u;
        store_code_byte(out_pos + n, 0x89u);
        n = n + 1u;
    }
    store_code_byte(out_pos + n, 0x80u | ((reg & 7u) << 3u) | 4u);
    n = n + 1u;
    store_code_byte(out_pos + n, 0x24u);
    n = n + 1u;
    store_code_byte(out_pos + n, disp & 0xFFu);
    n = n + 1u;
    store_code_byte(out_pos + n, (disp >> 8u) & 0xFFu);
    n = n + 1u;
    store_code_byte(out_pos + n, (disp >> 16u) & 0xFFu);
    n = n + 1u;
    store_code_byte(out_pos + n, (disp >> 24u) & 0xFFu);
    n = n + 1u;
    return n;
}

fn x86_emit_mov_from_reg(out_pos: u32, dst: u32, src: u32, bytes: u32) -> u32 {
    var n = 0u;
    if (bytes == 1u) {
        let rex = 0x40u | (((dst >> 3u) & 1u) << 2u) | ((src >> 3u) & 1u);
        if (rex != 0x40u || src >= 4u) { store_code_byte(out_pos + n, rex); n = n + 1u; }
        store_code_byte(out_pos + n, 0x0Fu);
        n = n + 1u;
        store_code_byte(out_pos + n, 0xB6u);
        n = n + 1u;
        store_code_byte(out_pos + n, 0xC0u | ((dst & 7u) << 3u) | (src & 7u));
        n = n + 1u;
    } else if (bytes == 2u) {
        let rex = 0x40u | (((dst >> 3u) & 1u) << 2u) | ((src >> 3u) & 1u);
        if (rex != 0x40u) { store_code_byte(out_pos + n, rex); n = n + 1u; }
        store_code_byte(out_pos + n, 0x0Fu);
        n = n + 1u;
        store_code_byte(out_pos + n, 0xB7u);
        n = n + 1u;
        store_code_byte(out_pos + n, 0xC0u | ((dst & 7u) << 3u) | (src & 7u));
        n = n + 1u;
    } else if (bytes == 4u) {
        let rex = 0x40u | (((src >> 3u) & 1u) << 2u) | ((dst >> 3u) & 1u);
        if (rex != 0x40u) { store_code_byte(out_pos + n, rex); n = n + 1u; }
        store_code_byte(out_pos + n, 0x89u);
        n = n + 1u;
        store_code_byte(out_pos + n, 0xC0u | ((src & 7u) << 3u) | (dst & 7u));
        n = n + 1u;
    } else {
        store_code_byte(out_pos + n, 0x48u | (((src >> 3u) & 1u) << 2u) | ((dst >> 3u) & 1u));
        n = n + 1u;
        store_code_byte(out_pos + n, 0x89u);
        n = n + 1u;
        store_code_byte(out_pos + n, 0xC0u | ((src & 7u) << 3u) | (dst & 7u));
        n = n + 1u;
    }
    return n;
}

fn x86_plus_addend(p: u32) -> U64 {
    if (p == 1u) { return U64(1u, 0u); }
    if (p == 2u) { return U64(2u, 0u); }
    if (p == 3u) { return U64(4u, 0u); }
    if (p == 4u) { return U64(8u, 0u); }
    return U64(0u, 0u);
}

// ---- Direct-register synthesis (twin of try_direct in x86/emit.rs) ----

fn x86_try_direct(op: X86Op, do_patch: bool, pc0: U64, counts: vec4<u32>,
                  st: ptr<function, EmitState>) -> bool {
    let c = op.code;
    let ty = op.ty;
    let fl = op.flags;
    let sub = fl & 7u;
    let ra = x86_cache_reg(x86_unpack_ca(fl));
    let rb = x86_cache_reg(x86_unpack_cb(fl));
    let rd = x86_cache_reg(x86_unpack_fd(fl));
    let reg_only = ((fl & FLAG_REG_ONLY_D) != 0u) && (rd != 0xFFu);

    if (c == OP_CONST && sub == 0u && x86_is_gpr_scalar(ty) && op.d <= 0x7FFFFFFFu) {
        let sz = x86_ty_bytes(ty);
        var val = U64(op.a, 0u);
        if (sz == 8u) { val = U64(op.a, op.b); }
        let dst = select(X_RAX, rd, rd != 0xFFu);
        db_imm_const(st, dst, val, sz);
        if (!reg_only) { db_store_mem(st, dst, X_RSP, i32(op.d), sz); }
        return true;
    }
    if (c == OP_COPY && sub == 0u && x86_is_gpr_scalar(ty) && op.a <= 0x7FFFFFFFu && op.d <= 0x7FFFFFFFu) {
        let sz = x86_ty_bytes(ty);
        if (ra != 0xFFu && rd != 0xFFu) {
            db_mov_copy(st, rd, ra, sz);
            if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
            return true;
        }
        if (ra != 0xFFu) {
            db_store_mem(st, ra, X_RSP, i32(op.d), sz);
            return true;
        }
        if (rd != 0xFFu) {
            db_load_mem(st, rd, X_RSP, i32(op.a), sz);
            if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
            return true;
        }
        return false;
    }
    if (c == OP_FRAMEADDR && ty == TY_PTR && sub <= 1u && op.a <= 0x7FFFFFFFu && op.d <= 0x7FFFFFFFu) {
        let dst = select(X_RAX, rd, rd != 0xFFu);
        db_rex(st, true, dst, 0u, X_RSP, false);
        db_put(st, 0x8Du);
        db_mem_disp(st, dst, X_RSP, i32(op.a));
        if (!reg_only) { db_store_mem(st, dst, X_RSP, i32(op.d), 8u); }
        return true;
    }
    if (c == OP_PARAMADDR && ty == TY_PTR && sub == 0u && op.a <= 0x7FFFFFFFu && op.d <= 0x7FFFFFFFu) {
        let dst = select(X_RAX, rd, rd != 0xFFu);
        db_rex(st, true, dst, 0u, X_RBP, false);
        db_put(st, 0x8Du);
        db_mem_disp(st, dst, X_RBP, i32(op.a));
        if (!reg_only) { db_store_mem(st, dst, X_RSP, i32(op.d), 8u); }
        return true;
    }
    if (c == OP_GLOBALADDR && ty == TY_PTR && sub <= 2u && rd != 0xFFu && reg_only) {
        var src = S_GOT_A;
        if (sub == 0u) { src = S_DATA_A; }
        else if (sub == 1u) { src = S_RODATA_A; }
        var tgt = U64(0u, 0u);
        if (do_patch) { tgt = x86_src_value(src, op, counts, st); }
        db_rex(st, true, rd, 0u, 0u, false);
        db_put(st, select(0x8Du, 0x8Bu, sub == 2u));
        db_put(st, ((rd & 7u) << 3u) | 5u);
        db_rel32_hole(st, tgt, pc0, do_patch);
        return true;
    }
    if (c == OP_FUNCADDR && ty == TY_PTR && sub == 0u && rd != 0xFFu && reg_only) {
        var tgt = U64(0u, 0u);
        if (do_patch) { tgt = x86_src_value(S_FUNC_A, op, counts, st); }
        db_rex(st, true, rd, 0u, 0u, false);
        db_put(st, 0x8Du);
        db_put(st, ((rd & 7u) << 3u) | 5u);
        db_rel32_hole(st, tgt, pc0, do_patch);
        return true;
    }
    if (c == OP_PARAM && x86_is_gpr_scalar(ty) && sub < 6u && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        let sz = x86_ty_bytes(ty);
        db_mov_zext(st, rd, x86_sysv_gpr(sub), sz);
        if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
        return true;
    }
    if (c == OP_ARG && x86_is_gpr_scalar(ty) && sub < 6u && ra != 0xFFu) {
        db_mov_copy(st, x86_sysv_gpr(sub), ra, x86_ty_bytes(ty));
        return true;
    }
    if (c == OP_ARGS && ra != 0xFFu) {
        if (ty == TY_PTR && sub == 0u) {
            db_mov_copy(st, X_RDI, ra, 8u);
            return true;
        }
        if ((ty == TY_I8 || ty == TY_I16) && sub < 6u) {
            db_mov_sext(st, x86_sysv_gpr(sub), ra, x86_ty_bytes(ty), true);
            return true;
        }
        return false;
    }
    if (c == OP_ARGSTK && x86_is_gpr_scalar(ty) && sub <= 1u && ra != 0xFFu && op.b <= 0x7FFFFFFFu) {
        let sz = select(x86_ty_bytes(ty), 8u, sub == 0u);
        db_store_mem(st, ra, X_RSP, i32(op.b), sz);
        return true;
    }
    if (c == OP_RETVAL && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        if (sub == 0u && x86_is_gpr_scalar(ty)) {
            let sz = x86_ty_bytes(ty);
            db_mov_zext(st, rd, X_RAX, sz);
            if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
            return true;
        }
        if (sub == 1u && ty == TY_I64) {
            db_mov_zext(st, rd, X_RDX, 8u);
            if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), 8u); }
            return true;
        }
        return false;
    }
    if (c == OP_RETI && x86_is_gpr_scalar(ty) && sub <= 5u && ra != 0xFFu) {
        db_mov_copy(st, X_RAX, ra, x86_ty_bytes(ty));
        if (sub == 1u) {
            db_put(st, 0xC3u);
        } else {
            var n_saved = 5u;
            if (sub == 0u) { n_saved = 0u; }
            else if (sub == 2u) { n_saved = 2u; }
            else if (sub == 3u) { n_saved = 4u; }
            db_epilogue(st, n_saved);
        }
        return true;
    }
    if (c == OP_CALLIND && ty == TY_I64 && sub == 0u && ra != 0xFFu) {
        db_imm_const(st, X_RAX, U64(op.d, 0u), 4u);
        db_rex(st, false, 0u, 0u, ra, false);
        db_put(st, 0xFFu);
        db_modrm_rr(st, 2u, ra);
        return true;
    }
    if (c == OP_LOAD && sub == 0u && x86_is_gpr_scalar(ty) && op.b <= 0x7FFFFFFFu && op.d <= 0x7FFFFFFFu) {
        let sz = x86_ty_bytes(ty);
        if (ra != 0xFFu && rd != 0xFFu) {
            db_load_mem(st, rd, ra, i32(op.b), sz);
            if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
            return true;
        }
        if (ra != 0xFFu) {
            db_load_mem(st, X_RAX, ra, i32(op.b), sz);
            db_store_mem(st, X_RAX, X_RSP, i32(op.d), sz);
            return true;
        }
        if (rd != 0xFFu && op.a <= 0x7FFFFFFFu) {
            db_load_mem(st, X_RAX, X_RSP, i32(op.a), 8u);
            db_load_mem(st, rd, X_RAX, i32(op.b), sz);
            if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
            return true;
        }
        return false;
    }
    if (c == OP_STORE && sub == 0u && x86_is_gpr_scalar(ty) && op.b <= 0x7FFFFFFFu) {
        let sz = x86_ty_bytes(ty);
        if (ra != 0xFFu && rb != 0xFFu) {
            db_store_mem(st, ra, rb, i32(op.b), sz);
            return true;
        }
        if (ra != 0xFFu && op.d <= 0x7FFFFFFFu) {
            db_load_mem(st, X_RCX, X_RSP, i32(op.d), 8u);
            db_store_mem(st, ra, X_RCX, i32(op.b), sz);
            return true;
        }
        if (rb != 0xFFu && op.a <= 0x7FFFFFFFu) {
            db_load_mem(st, X_RAX, X_RSP, i32(op.a), sz);
            db_store_mem(st, X_RAX, rb, i32(op.b), sz);
            return true;
        }
        return false;
    }
    if (c == OP_LOAD_IDX && sub <= 3u && x86_is_gpr_scalar(ty) && ra != 0xFFu && rb != 0xFFu && rd != 0xFFu
        && op.d <= 0x7FFFFFFFu) {
        let sz = x86_ty_bytes(ty);
        db_load_idx(st, rd, ra, rb, sub, sz);
        if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
        return true;
    }
    if (c == OP_STORE_IDX && sub <= 3u && x86_is_gpr_scalar(ty) && ra != 0xFFu && rb != 0xFFu && rd != 0xFFu) {
        db_store_idx(st, ra, rb, rd, sub, x86_ty_bytes(ty));
        return true;
    }
    if (c == OP_PTRIDX && (ty == TY_I64 || ty == TY_PTR) && sub <= 3u && ra != 0xFFu && rb != 0xFFu && rd != 0xFFu
        && op.d <= 0x7FFFFFFFu) {
        db_rex(st, true, rd, rb, ra, false);
        db_put(st, 0x8Du);
        db_mem_idx(st, rd, ra, rb, sub);
        if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), 8u); }
        return true;
    }
    if ((c == OP_ADD || c == OP_AND || c == OP_OR || c == OP_XOR || c == OP_MUL)
        && sub == 0u && ra != 0xFFu && rb != 0xFFu && rd != 0xFFu) {
        let narrow_ok = (c == OP_AND || c == OP_OR || c == OP_XOR) && x86_is_gpr_scalar(ty);
        let wide_ok = (ty == TY_I32 || ty == TY_I64 || ty == TY_PTR) && (c != OP_MUL || ty != TY_PTR);
        if ((narrow_ok || wide_ok) && op.d <= 0x7FFFFFFFu) {
            let sz = x86_ty_bytes(ty);
            let w64 = sz == 8u;
            if (c == OP_ADD && rd != ra && rd != rb) {
                db_rex(st, w64, rd, rb, ra, false);
                db_put(st, 0x8Du);
                db_mem_idx(st, rd, ra, rb, 0u);
            } else {
                var rhs = rb;
                if (rd == ra) { rhs = rb; }
                else if (rd == rb) { rhs = ra; }
                else {
                    db_mov_copy(st, rd, ra, sz);
                    rhs = rb;
                }
                if (c == OP_MUL) {
                    db_rex(st, w64, rd, 0u, rhs, false);
                    db_put(st, 0x0Fu);
                    db_put(st, 0xAFu);
                    db_modrm_rr(st, rd, rhs);
                } else {
                    var opc = 0x31u;
                    if (c == OP_ADD) { opc = 0x01u; }
                    else if (c == OP_OR) { opc = 0x09u; }
                    else if (c == OP_AND) { opc = 0x21u; }
                    db_alu_rr(st, opc, rd, rhs, w64);
                }
            }
            if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
            return true;
        }
        return false;
    }
    if (c == OP_SUB && sub == 0u && (ty == TY_I32 || ty == TY_I64 || ty == TY_PTR)
        && ra != 0xFFu && rb != 0xFFu && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        let sz = x86_ty_bytes(ty);
        let w64 = sz == 8u;
        if (rd == ra) {
            db_alu_rr(st, 0x29u, rd, rb, w64);
        } else if (rd == rb) {
            db_mov_copy(st, X_RAX, ra, sz);
            db_alu_rr(st, 0x29u, X_RAX, rb, w64);
            db_mov_copy(st, rd, X_RAX, sz);
        } else {
            db_mov_copy(st, rd, ra, sz);
            db_alu_rr(st, 0x29u, rd, rb, w64);
        }
        if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
        return true;
    }
    if ((c == OP_SHL || c == OP_LSHR || c == OP_ASHR) && sub == 0u && (ty == TY_I32 || ty == TY_I64)
        && ra != 0xFFu && rb != 0xFFu && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        let sz = x86_ty_bytes(ty);
        let w64 = sz == 8u;
        var ext = 7u;
        if (c == OP_SHL) { ext = 4u; }
        else if (c == OP_LSHR) { ext = 5u; }
        db_mov_copy(st, X_RCX, rb, 4u);
        db_mov_copy(st, rd, ra, sz);
        db_rex(st, w64, 0u, 0u, rd, false);
        db_put(st, 0xD3u);
        db_modrm_rr(st, ext, rd);
        if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
        return true;
    }
    if (c == OP_ADDI && sub == 0u && (ty == TY_I32 || ty == TY_I64 || ty == TY_PTR)
        && ra != 0xFFu && rd != 0xFFu && op.b <= 0x7FFFFFFFu && op.d <= 0x7FFFFFFFu) {
        let sz = x86_ty_bytes(ty);
        let w64 = sz == 8u;
        if (op.b == 0u) {
            db_mov_copy(st, rd, ra, sz);
        } else if (rd != ra) {
            db_rex(st, w64, rd, 0u, ra, false);
            db_put(st, 0x8Du);
            db_mem_disp(st, rd, ra, i32(op.b));
        } else {
            db_alu_ri(st, 0u, rd, op.b, w64);
        }
        if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
        return true;
    }
    if (c == OP_SUBI && sub == 0u && (ty == TY_I32 || ty == TY_I64 || ty == TY_PTR)
        && ra != 0xFFu && rd != 0xFFu && op.b <= 0x7FFFFFFFu && op.d <= 0x7FFFFFFFu) {
        let sz = x86_ty_bytes(ty);
        let w64 = sz == 8u;
        if (op.b == 0u) {
            db_mov_copy(st, rd, ra, sz);
        } else if (rd != ra) {
            db_rex(st, w64, rd, 0u, ra, false);
            db_put(st, 0x8Du);
            db_mem_disp(st, rd, ra, -i32(op.b));
        } else {
            db_alu_ri(st, 5u, rd, op.b, w64);
        }
        if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
        return true;
    }
    if (c == OP_ANDI && sub == 0u && x86_is_gpr_scalar(ty) && ra != 0xFFu && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        let sz = x86_ty_bytes(ty);
        db_mov_copy(st, rd, ra, 4u);
        db_alu_ri(st, 4u, rd, op.b, false);
        if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
        return true;
    }
    if ((c == OP_ORI || c == OP_XORI) && sub == 0u && x86_is_gpr_scalar(ty)
        && ra != 0xFFu && rd != 0xFFu && op.b <= 0x7FFFFFFFu && op.d <= 0x7FFFFFFFu) {
        var imm_ok = true;
        if (ty == TY_I8) { imm_ok = op.b < 256u; }
        else if (ty == TY_I16) { imm_ok = op.b < 65536u; }
        if (imm_ok) {
            let sz = x86_ty_bytes(ty);
            db_mov_copy(st, rd, ra, sz);
            if (op.b != 0u) { db_alu_ri(st, select(6u, 1u, c == OP_ORI), rd, op.b, sz == 8u); }
            if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
            return true;
        }
        return false;
    }
    if ((c == OP_SHLI || c == OP_LSHRI || c == OP_ASHRI) && sub == 0u && ra != 0xFFu && rd != 0xFFu
        && op.d <= 0x7FFFFFFFu) {
        var ok = (ty == TY_I32 || ty == TY_I64 || ty == TY_PTR);
        if (c == OP_LSHRI) { ok = x86_is_gpr_scalar(ty); }
        if (ok) {
            let sz = x86_ty_bytes(ty);
            let amt = op.b & (sz * 8u - 1u);
            var ext = 7u;
            if (c == OP_SHLI) { ext = 4u; }
            else if (c == OP_LSHRI) { ext = 5u; }
            db_mov_copy(st, rd, ra, sz);
            if (amt != 0u) { db_shift_ri(st, ext, rd, amt, sz == 8u); }
            if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
            return true;
        }
        return false;
    }
    if ((c == OP_NEG || c == OP_NOT) && sub == 0u && (ty == TY_I32 || ty == TY_I64)
        && ra != 0xFFu && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        let sz = x86_ty_bytes(ty);
        db_mov_copy(st, rd, ra, sz);
        db_rex(st, sz == 8u, 0u, 0u, rd, false);
        db_put(st, 0xF7u);
        db_modrm_rr(st, select(2u, 3u, c == OP_NEG), rd);
        if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
        return true;
    }
    if (c == OP_ZEXT && ty >= TY_I16 && ty <= TY_I64 && sub < ty && ra != 0xFFu && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        db_mov_zext(st, rd, ra, x86_ty_bytes(sub));
        if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), x86_ty_bytes(ty)); }
        return true;
    }
    if (c == OP_SEXT && ty >= TY_I16 && ty <= TY_I64 && sub < ty && ra != 0xFFu && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        db_mov_sext(st, rd, ra, x86_ty_bytes(sub), ty == TY_I64);
        if (ty == TY_I16) { db_mov_zext(st, rd, rd, 2u); }
        if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), x86_ty_bytes(ty)); }
        return true;
    }
    if (c == OP_TRUNC && ty <= TY_I64 && sub == 0u && ra != 0xFFu && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        let sz = x86_ty_bytes(ty);
        db_mov_zext(st, rd, ra, sz);
        if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
        return true;
    }
    if (c >= OP_ADDOVF_U && c <= OP_SUBOVF_S && (sub == 2u || sub == 3u) && (ty == TY_I32 || ty == TY_I64)
        && ra != 0xFFu && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        let is_sub = (c == OP_SUBOVF_U || c == OP_SUBOVF_S);
        let sz = x86_ty_bytes(ty);
        let w64 = sz == 8u;
        if (sub == 2u && rb != 0xFFu) {
            if (!is_sub) {
                var rhs = rb;
                if (rd == ra) { rhs = rb; }
                else if (rd == rb) { rhs = ra; }
                else {
                    db_mov_copy(st, rd, ra, sz);
                    rhs = rb;
                }
                db_alu_rr(st, 0x01u, rd, rhs, w64);
            } else if (rd == ra) {
                db_alu_rr(st, 0x29u, rd, rb, w64);
            } else if (rd == rb) {
                db_mov_copy(st, X_RAX, ra, sz);
                db_alu_rr(st, 0x29u, X_RAX, rb, w64);
                db_mov_copy(st, rd, X_RAX, sz);
            } else {
                db_mov_copy(st, rd, ra, sz);
                db_alu_rr(st, 0x29u, rd, rb, w64);
            }
            if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
            return true;
        }
        if (sub == 3u && op.b <= 0x7FFFFFFFu) {
            db_mov_copy(st, rd, ra, sz);
            db_alu_ri(st, select(0u, 5u, is_sub), rd, op.b, w64);
            if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), sz); }
            return true;
        }
        return false;
    }
    if (c >= OP_ICMP_EQ && c <= OP_ICMP_SLE && rd != 0xFFu && ra != 0xFFu && op.d <= 0x7FFFFFFFu) {
        let allow_ptr = c <= OP_ICMP_ULE;
        let ty_ok = select(ty <= TY_I64, x86_is_gpr_scalar(ty), allow_ptr);
        if (ty_ok) {
            let sz = x86_ty_bytes(ty);
            let cc = x86_cmp_cc(c);
            if (sub == 0u && rb != 0xFFu) {
                db_cmp_exact(st, ra, rb, sz);
                db_setcc_zext(st, cc, rd);
                if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), 1u); }
                return true;
            }
            if (sub == 1u && op.b <= 0x7FFFFFFFu) {
                if (allow_ptr || sz == 8u) {
                    db_alu_ri(st, 7u, ra, op.b, true);
                } else if (sz == 4u) {
                    db_alu_ri(st, 7u, ra, op.b, false);
                } else {
                    db_mov_sext(st, X_RAX, ra, sz, true);
                    db_alu_ri(st, 7u, X_RAX, op.b, true);
                }
                db_setcc_zext(st, cc, rd);
                if (!reg_only) { db_store_mem(st, rd, X_RSP, i32(op.d), 1u); }
                return true;
            }
        }
        return false;
    }
    if ((c == OP_JMPNZ || c == OP_JMPZ) && ty == TY_I8 && sub == 0u && ra != 0xFFu) {
        var tgt = U64(0u, 0u);
        if (do_patch) { tgt = x86_src_value(S_BLOCK_B, op, counts, st); }
        db_rex(st, false, ra, 0u, ra, ra >= 4u);
        db_put(st, 0x84u);
        db_modrm_rr(st, ra, ra);
        db_put(st, 0x0Fu);
        db_put(st, 0x80u | select(X_CC_NE, X_CC_E, c == OP_JMPZ));
        db_rel32_hole(st, tgt, pc0, do_patch);
        return true;
    }
    if (c >= OP_JMP_EQ && c <= OP_JMP_SLE && ra != 0xFFu) {
        let allow_ptr = c <= OP_JMP_ULE;
        let ty_ok = select(ty <= TY_I64, x86_is_gpr_scalar(ty), allow_ptr);
        if (ty_ok && ((sub == 0u && rb != 0xFFu) || (sub == 1u && op.b <= 0x7FFFFFFFu))) {
            let sz = x86_ty_bytes(ty);
            let cc = x86_cmp_cc(c);
            var tgt = U64(0u, 0u);
            if (do_patch) { tgt = x86_src_value(S_BLOCK_D, op, counts, st); }
            if (sub == 0u) {
                db_cmp_exact(st, ra, rb, sz);
            } else if (allow_ptr || sz == 8u) {
                db_alu_ri(st, 7u, ra, op.b, true);
            } else if (sz == 4u) {
                db_alu_ri(st, 7u, ra, op.b, false);
            } else {
                db_mov_sext(st, X_RAX, ra, sz, true);
                db_alu_ri(st, 7u, X_RAX, op.b, true);
            }
            db_put(st, 0x0Fu);
            db_put(st, 0x80u | cc);
            db_rel32_hole(st, tgt, pc0, do_patch);
            return true;
        }
        return false;
    }
    return false;
}
