// Metal GPU x86_64 variable-length byte-stencil backend (`x86_measure` + `x86_emit`).
// Exact GPU twin of `crates/concorde-codegen/src/x86/emit.rs` (Rule 0: byte-identical GPU == CPU).

#include <metal_stdlib>
using namespace metal;

struct X86Op {
    uchar  code;
    uchar  ty;
    ushort flags;
    uint   d;
    uint   a;
    uint   b;
};

constant uint X86_NO_STENCIL = 0xFFFFu;
constant uint XK_DISP32 = 1u;
constant uint XK_IMM64  = 2u;
constant uint XK_REL32  = 3u;
constant uint XK_IMM8   = 4u;

// Opcodes & types not already #defined in `cg_consts.metal` (exact match to `opcodes.rs`).
#ifndef TY_I64
#define TY_I64 3u
#endif
#ifndef OP_FRAMEADDR
#define OP_FRAMEADDR 5u
#endif
#ifndef OP_GLOBALADDR
#define OP_GLOBALADDR 6u
#endif
#ifndef OP_FUNCADDR
#define OP_FUNCADDR 7u
#endif
#ifndef OP_SREM
#define OP_SREM 24u
#endif
#ifndef OP_MULOVF_S
#define OP_MULOVF_S 42u
#endif
#ifndef OP_FCMP_EQ
#define OP_FCMP_EQ 55u
#endif
#ifndef OP_FCMP_GE
#define OP_FCMP_GE 60u
#endif
#ifndef OP_SITOFP
#define OP_SITOFP 61u
#endif
#ifndef OP_UITOFP
#define OP_UITOFP 62u
#endif
#ifndef OP_FPTOSI
#define OP_FPTOSI 63u
#endif
#ifndef OP_FPTOUI
#define OP_FPTOUI 64u
#endif
#ifndef OP_RETI
#define OP_RETI 77u
#endif
#ifndef OP_ARGS
#define OP_ARGS 82u
#endif
#ifndef OP_CALLIND
#define OP_CALLIND 85u
#endif
#ifndef OP_ATOMIC_LOAD
#define OP_ATOMIC_LOAD 89u
#endif
#ifndef OP_ATOMIC_XCHG
#define OP_ATOMIC_XCHG 91u
#endif
#ifndef OP_FETCH_ADD
#define OP_FETCH_ADD 93u
#endif
#ifndef OP_FETCH_NAND
#define OP_FETCH_NAND 102u
#endif
#ifndef OP_TLSADDR
#define OP_TLSADDR 104u
#endif
#ifndef OP_ARGSTK
#define OP_ARGSTK 105u
#endif
#ifndef OP_TAILCALLIND
#define OP_TAILCALLIND 113u
#endif
#ifndef OP_PARAMADDR
#define OP_PARAMADDR 114u
#endif

inline uint x86_ty_bytes(uint ty) {
    return (ty == 0u) ? 1u : (ty == 1u) ? 2u : (ty == 2u || ty == 5u) ? 4u : (ty == 4u) ? 16u : 8u;
}

inline bool x86_is_gpr_scalar(uint ty) {
    return ty <= 3u || ty == 7u;
}

inline uint x86_unpack_ca(uint flags) {
    uint lo = (flags >> 3u) & 7u;
    return (lo == 0u) ? 0u : (lo | ((flags >> 10u) & 8u));
}

inline uint x86_unpack_cb(uint flags) {
    uint lo = (flags >> 6u) & 7u;
    return (lo == 0u) ? 0u : (lo | ((flags >> 11u) & 8u));
}

inline uint x86_unpack_fd(uint flags) {
    uint lo = (flags >> 9u) & 7u;
    return (lo == 0u) ? 0u : (lo | ((flags >> 12u) & 8u));
}

inline uint x86_cache_reg(uint k) {
    switch (k) {
        case 1u:  return 8u;  // r8
        case 2u:  return 9u;  // r9
        case 3u:  return 10u; // r10
        case 13u: return 11u; // r11
        case 4u:  return 3u;  // rbx
        case 5u:  return 12u; // r12
        case 6u:  return 13u; // r13
        case 7u:  return 14u; // r14
        case 9u:  return 15u; // r15
        default:  return 0xFFu;
    }
}

inline uint x86_sysv_gpr(uint k) {
    switch (k) {
        case 0u: return 7u; // rdi
        case 1u: return 6u; // rsi
        case 2u: return 2u; // rdx
        case 3u: return 1u; // rcx
        case 4u: return 8u; // r8
        case 5u: return 9u; // r9
        default: return 0xFFu;
    }
}

inline uint x86_stencil_id(device const uint* lut_u32, X86Op op) {
    uint code = uint(op.code);
    uint ty = uint(op.ty);
    if (code >= 128u || ty >= 8u) return X86_NO_STENCIL;
    uint idx = (code * 8u + ty) * 8u + (uint(op.flags) & 7u);
    uint w = lut_u32[idx >> 1];
    return ((idx & 1u) != 0u) ? (w >> 16) : (w & 0xFFFFu);
}

inline uint2 x86_ca_slot_width(X86Op op) {
    uint c = uint(op.code);
    uint ty = uint(op.ty);
    if (c == OP_LOAD || c == OP_ATOMIC_LOAD || c == OP_LOAD_IDX || c == OP_PTRIDX
        || c == OP_CALLIND || c == OP_TAILCALLIND) {
        return uint2(op.a, 8u);
    }
    if (c == OP_ZEXT || c == OP_SEXT || c == OP_SITOFP || c == OP_UITOFP) {
        return uint2(op.a, x86_ty_bytes(uint(op.flags) & 7u));
    }
    if (c == OP_TRUNC) return uint2(op.a, x86_ty_bytes(ty));
    if (c == OP_JMPNZ || c == OP_JMPZ) return uint2(op.a, 1u);
    if (c == OP_STORE || c == OP_ATOMIC_STORE || c == OP_STORE_IDX) {
        return x86_is_gpr_scalar(ty) ? uint2(op.a, x86_ty_bytes(ty)) : uint2(0u, 0u);
    }
    if (c == OP_COPY || (c >= OP_ADD && c <= OP_ASHRI) || c == OP_XORI || c == OP_NEG || c == OP_NOT
        || (c >= OP_ADDOVF_U && c <= OP_MULOVF_S) || (c >= OP_ICMP_EQ && c <= OP_ICMP_SLE)
        || (c >= OP_JMP_EQ && c <= OP_JMP_SLE) || c == OP_ARG || c == OP_ARGS || c == OP_ARGSTK || c == OP_RETI) {
        return x86_is_gpr_scalar(ty) ? uint2(op.a, x86_ty_bytes(ty)) : uint2(0u, 0u);
    }
    return uint2(0u, 0u);
}

inline uint2 x86_cb_slot_width(X86Op op) {
    uint c = uint(op.code);
    uint ty = uint(op.ty);
    if (c == OP_STORE || c == OP_ATOMIC_STORE || c == OP_STORE_IDX) return uint2(op.d, 8u);
    if (c == OP_LOAD_IDX || c == OP_PTRIDX) return uint2(op.b, 8u);
    if (c >= OP_ADD && c <= OP_SREM) {
        return x86_is_gpr_scalar(ty) ? uint2(op.b, x86_ty_bytes(ty)) : uint2(0u, 0u);
    }
    if (((c >= OP_ICMP_EQ && c <= OP_ICMP_SLE) || (c >= OP_JMP_EQ && c <= OP_JMP_SLE)) && (uint(op.flags) & 7u) == 0u) {
        return x86_is_gpr_scalar(ty) ? uint2(op.b, x86_ty_bytes(ty)) : uint2(0u, 0u);
    }
    if (c >= OP_ADDOVF_U && c <= OP_MULOVF_S && (uint(op.flags) & 7u) != 3u) {
        return x86_is_gpr_scalar(ty) ? uint2(op.b, x86_ty_bytes(ty)) : uint2(0u, 0u);
    }
    return uint2(0u, 0u);
}

inline uint2 x86_fd_src_width(X86Op op) {
    uint c = uint(op.code);
    uint ty = uint(op.ty);
    if (c == OP_STORE_IDX) return uint2(0xFFu, 0u);
    if (c == OP_PARAM) {
        uint sub = uint(op.flags) & 7u;
        return (x86_is_gpr_scalar(ty) && sub < 6u) ? uint2(x86_sysv_gpr(sub), x86_ty_bytes(ty)) : uint2(0xFFu, 0u);
    }
    if (c == OP_RETVAL) {
        uint sub = uint(op.flags) & 7u;
        if (sub == 1u && ty == TY_I64) return uint2(2u, 8u); // rdx
        if (sub == 0u && x86_is_gpr_scalar(ty)) return uint2(0u, x86_ty_bytes(ty)); // rax
        return uint2(0xFFu, 0u);
    }
    if ((c >= OP_ICMP_EQ && c <= OP_ICMP_SLE) || (c >= OP_FCMP_EQ && c <= OP_FCMP_GE)) return uint2(0u, 1u);
    if (c == OP_CONST || c == OP_COPY || c == OP_FRAMEADDR || c == OP_GLOBALADDR || c == OP_FUNCADDR
        || c == OP_PARAMADDR || c == OP_TLSADDR || c == OP_LOAD || c == OP_LOAD_IDX || c == OP_PTRIDX
        || (c >= OP_ADD && c <= OP_ASHRI) || c == OP_XORI || c == OP_NEG || c == OP_NOT
        || c == OP_ZEXT || c == OP_SEXT || c == OP_TRUNC || c == OP_FPTOSI || c == OP_FPTOUI
        || c == OP_ATOMIC_LOAD || c == OP_ATOMIC_XCHG || (c >= OP_FETCH_ADD && c <= OP_FETCH_NAND)) {
        return x86_is_gpr_scalar(ty) ? uint2(0u, x86_ty_bytes(ty)) : uint2(0xFFu, 0u);
    }
    if (c >= OP_ADDOVF_U && c <= OP_SUBOVF_S && ((uint(op.flags) & 7u) == 2u || (uint(op.flags) & 7u) == 3u)) {
        return x86_is_gpr_scalar(ty) ? uint2(0u, x86_ty_bytes(ty)) : uint2(0xFFu, 0u);
    }
    return uint2(0xFFu, 0u);
}

inline uint x86_st_rsp_len(uint reg, uint bytes) {
    if (bytes == 1u) return 7u + ((reg >= 4u) ? 1u : 0u);
    if (bytes == 2u) return 8u + ((reg >= 8u) ? 1u : 0u);
    if (bytes == 4u) return 7u + ((reg >= 8u) ? 1u : 0u);
    return 8u;
}

inline uint x86_mov_from_reg_len(uint dst, uint src, uint bytes) {
    if (bytes == 1u) {
        uint rex = 0x40u | (((dst >> 3) & 1u) << 2) | ((src >> 3) & 1u);
        return 3u + ((rex != 0x40u || src >= 4u) ? 1u : 0u);
    }
    if (bytes == 2u) {
        uint rex = 0x40u | (((dst >> 3) & 1u) << 2) | ((src >> 3) & 1u);
        return 3u + ((rex != 0x40u) ? 1u : 0u);
    }
    if (bytes == 4u) {
        uint rex = 0x40u | (((src >> 3) & 1u) << 2) | ((dst >> 3) & 1u);
        return 2u + ((rex != 0x40u) ? 1u : 0u);
    }
    return 3u;
}

inline uint x86_emit_st_rsp(device uchar* out, uint reg, uint bytes, uint disp) {
    uint n = 0u;
    if (bytes == 1u) {
        if (reg >= 4u) out[n++] = uchar(0x40u | (((reg >> 3) & 1u) << 2));
        out[n++] = 0x88u;
    } else if (bytes == 2u) {
        out[n++] = 0x66u;
        if (reg >= 8u) out[n++] = 0x44u;
        out[n++] = 0x89u;
    } else if (bytes == 4u) {
        if (reg >= 8u) out[n++] = 0x44u;
        out[n++] = 0x89u;
    } else {
        out[n++] = uchar(0x48u | (((reg >> 3) & 1u) << 2));
        out[n++] = 0x89u;
    }
    out[n++] = uchar(0x80u | ((reg & 7u) << 3) | 4u);
    out[n++] = 0x24u;
    out[n++] = uchar(disp & 0xFFu);
    out[n++] = uchar((disp >> 8) & 0xFFu);
    out[n++] = uchar((disp >> 16) & 0xFFu);
    out[n++] = uchar((disp >> 24) & 0xFFu);
    return n;
}

inline uint x86_emit_mov_from_reg(device uchar* out, uint dst, uint src, uint bytes) {
    uint n = 0u;
    if (bytes == 1u) {
        uint rex = 0x40u | (((dst >> 3) & 1u) << 2) | ((src >> 3) & 1u);
        if (rex != 0x40u || src >= 4u) out[n++] = uchar(rex);
        out[n++] = 0x0Fu;
        out[n++] = 0xB6u;
        out[n++] = uchar(0xC0u | ((dst & 7u) << 3) | (src & 7u));
    } else if (bytes == 2u) {
        uint rex = 0x40u | (((dst >> 3) & 1u) << 2) | ((src >> 3) & 1u);
        if (rex != 0x40u) out[n++] = uchar(rex);
        out[n++] = 0x0Fu;
        out[n++] = 0xB7u;
        out[n++] = uchar(0xC0u | ((dst & 7u) << 3) | (src & 7u));
    } else if (bytes == 4u) {
        uint rex = 0x40u | (((src >> 3) & 1u) << 2) | ((dst >> 3) & 1u);
        if (rex != 0x40u) out[n++] = uchar(rex);
        out[n++] = 0x89u;
        out[n++] = uchar(0xC0u | ((src & 7u) << 3) | (dst & 7u));
    } else {
        out[n++] = uchar(0x48u | (((src >> 3) & 1u) << 2) | ((dst >> 3) & 1u));
        out[n++] = 0x89u;
        out[n++] = uchar(0xC0u | ((src & 7u) << 3) | (dst & 7u));
    }
    return n;
}

inline ulong x86_plus_addend(uint p) {
    return (p == 1u) ? 1ul : (p == 2u) ? 2ul : (p == 3u) ? 4ul : (p == 4u) ? 8ul : 0ul;
}

inline ulong x86_first_vm(uint id, device const uint* first, uint n, device const uint* op_byte_off,
                          uint n_ops, ulong text_vm, thread bool& bad_id) {
    if (id >= n) { bad_id = true; return 0ul; }
    uint o = first[id];
    if (o >= n_ops) { bad_id = true; return 0ul; }
    return text_vm + ulong(op_byte_off[o]);
}

inline ulong x86_src_value(uint src, X86Op op, device const uint* op_byte_off, device const uint* block_first,
                           device const uint* func_first, device const ulong* L, uint4 counts, thread bool& bad_id) {
    uint id = src & 15u;
    ulong v = 0ul;
    ulong text_vm = L[LF_TEXT_VM];
    switch (id) {
        case S_D:        v = ulong(op.d); break;
        case S_A:        v = ulong(op.a); break;
        case S_B:        v = ulong(op.b); break;
        case S_IMM64:    v = ulong(op.a) | (ulong(op.b) << 32); break;
        case S_BLOCK_A:  v = x86_first_vm(op.a, block_first, counts.z, op_byte_off, counts.x, text_vm, bad_id); break;
        case S_BLOCK_B:  v = x86_first_vm(op.b, block_first, counts.z, op_byte_off, counts.x, text_vm, bad_id); break;
        case S_BLOCK_D:  v = x86_first_vm(op.d, block_first, counts.z, op_byte_off, counts.x, text_vm, bad_id); break;
        case S_FUNC_A:   v = x86_first_vm(op.a, func_first, counts.y, op_byte_off, counts.x, text_vm, bad_id); break;
        case S_DATA_A:   v = L[LF_DATA_VM] + ulong(op.a); break;
        case S_RODATA_A: v = L[LF_RODATA_VM] + ulong(op.a); break;
        case S_GOT_A:    v = L[LF_GOT_VM] + 8ul * ulong(op.a); break;
        case S_TVAR_A:   v = L[LF_DATA_VM] + L[LF_TVARS_REL] + 24ul * ulong(op.a); break;
        default: break;
    }
    return v + x86_plus_addend((src >> 4) & 15u);
}

// Pass 1: exact byte length per op (0 for dead ops when `counts.w & 1`).
kernel void x86_measure(
    device const X86Op* ops      [[buffer(0)]],
    device const uint*  lut_u32  [[buffer(1)]],
    device const uint*  meta     [[buffer(2)]],
    device uint*        sizes    [[buffer(3)]],
    constant uint4&     counts   [[buffer(4)]], // x = n_ops, y = n_funcs, z = n_blocks, w = strip_flag
    device const uint*  op_live  [[buffer(5)]],
    constant uint&      base_gid [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    uint gid = base_gid + tid;
    if (gid >= counts.x) return;
    if ((counts.w & 1u) != 0u && ((op_live[gid >> 5] >> (gid & 31u)) & 1u) == 0u) {
        sizes[gid] = 0u;
        return;
    }
    X86Op op = ops[gid];
    uint id = x86_stencil_id(lut_u32, op);
    if (id == X86_NO_STENCIL) {
        sizes[gid] = 0u;
        return;
    }
    uint len = meta[2u * id + 1u] & 0xFFu;
    uint ra = x86_cache_reg(x86_unpack_ca(uint(op.flags)));
    if (ra != 0xFFu) {
        uint2 sw = x86_ca_slot_width(op);
        if (sw.y != 0u) len += x86_st_rsp_len(ra, sw.y);
    }
    uint rb = x86_cache_reg(x86_unpack_cb(uint(op.flags)));
    if (rb != 0xFFu) {
        uint2 sw = x86_cb_slot_width(op);
        if (sw.y != 0u) len += x86_st_rsp_len(rb, sw.y);
    }
    uint rd = x86_cache_reg(x86_unpack_fd(uint(op.flags)));
    if (rd != 0xFFu) {
        if (op.code == OP_STORE_IDX) {
            len += x86_st_rsp_len(rd, 8u);
        } else {
            uint2 fw = x86_fd_src_width(op);
            if (fw.x != 0xFFu) len += x86_mov_from_reg_len(rd, fw.x, fw.y);
        }
    }
    sizes[gid] = len;
}

// Pass 2: emit exact x86_64 bytes and patch all holes (`XK_DISP32`, `XK_IMM64`, `XK_REL32`, `XK_IMM8`).
kernel void x86_emit(
    device const X86Op* ops         [[buffer(0)]],
    device const uint*  op_byte_off [[buffer(1)]],
    device const uint*  lut_u32     [[buffer(2)]],
    device const uint*  meta        [[buffer(3)]],
    device const uint*  holes       [[buffer(4)]],
    device const uchar* sbytes      [[buffer(5)]],
    device const uint*  block_first [[buffer(6)]],
    device const uint*  func_first  [[buffer(7)]],
    device const ulong* L           [[buffer(8)]],
    device uchar*       code_out    [[buffer(9)]],
    device atomic_uint* status      [[buffer(10)]], // [0]=no_stencil, [1]=bad, [2]=bad_id
    constant uint4&     counts      [[buffer(11)]],
    device const uint*  op_live     [[buffer(12)]],
    constant uint&      base_gid    [[buffer(13)]],
    uint tid [[thread_position_in_grid]]
) {
    uint gid = base_gid + tid;
    if (gid >= counts.x) return;
    if ((counts.w & 1u) != 0u && ((op_live[gid >> 5] >> (gid & 31u)) & 1u) == 0u) return;

    X86Op op = ops[gid];
    uint id = x86_stencil_id(lut_u32, op);
    if (id == X86_NO_STENCIL) {
        atomic_fetch_max_explicit(&status[0], gid + 1u, memory_order_relaxed);
        return;
    }
    uint b0 = op_byte_off[gid];
    device uchar* out = code_out + b0;
    ulong pc0 = L[LF_TEXT_VM] + ulong(b0);
    bool bad = false, bad_id = false;
    uint pos = 0u;

    // 1. Pre-stencil register-cache operand syncs.
    uint ra = x86_cache_reg(x86_unpack_ca(uint(op.flags)));
    if (ra != 0xFFu) {
        uint2 sw = x86_ca_slot_width(op);
        if (sw.y != 0u) pos += x86_emit_st_rsp(out + pos, ra, sw.y, sw.x);
    }
    uint rb = x86_cache_reg(x86_unpack_cb(uint(op.flags)));
    if (rb != 0xFFu) {
        uint2 sw = x86_cb_slot_width(op);
        if (sw.y != 0u) pos += x86_emit_st_rsp(out + pos, rb, sw.y, sw.x);
    }
    uint rd = x86_cache_reg(x86_unpack_fd(uint(op.flags)));
    if (rd != 0xFFu && op.code == OP_STORE_IDX) {
        pos += x86_emit_st_rsp(out + pos, rd, 8u, op.b);
    }

    // 2. Stencil body copy + hole patching.
    uint byte_off = meta[2u * id];
    uint w1 = meta[2u * id + 1u];
    uint n_bytes = w1 & 0xFFu;
    uint n_holes = (w1 >> 8) & 0xFFu;
    uint hole_off = w1 >> 16;
    uint body_start = pos;
    for (uint i = 0u; i < n_bytes; i++) {
        out[body_start + i] = sbytes[byte_off + i];
    }
    for (uint h = 0u; h < n_holes; h++) {
        uint packed = holes[hole_off + h];
        uint hoff = packed & 0xFFu;
        uint kind = (packed >> 8) & 0xFFu;
        uint src  = (packed >> 16) & 0xFFu;
        ulong v = x86_src_value(src, op, op_byte_off, block_first, func_first, L, counts, bad_id);
        uint at = body_start + hoff;
        if (kind == XK_DISP32) {
            uint u = uint(v);
            out[at]      = uchar(u & 0xFFu);
            out[at + 1u] = uchar((u >> 8) & 0xFFu);
            out[at + 2u] = uchar((u >> 16) & 0xFFu);
            out[at + 3u] = uchar((u >> 24) & 0xFFu);
        } else if (kind == XK_IMM64) {
            for (uint k = 0u; k < 8u; k++) out[at + k] = uchar((v >> (8u * k)) & 0xFFul);
        } else if (kind == XK_REL32) {
            ulong pc_next = pc0 + ulong(at) + 4ul;
            long rel = long(v) - long(pc_next);
            if (rel < -2147483648l || rel > 2147483647l) bad = true;
            uint u = uint(int(rel));
            out[at]      = uchar(u & 0xFFu);
            out[at + 1u] = uchar((u >> 8) & 0xFFu);
            out[at + 2u] = uchar((u >> 16) & 0xFFu);
            out[at + 3u] = uchar((u >> 24) & 0xFFu);
        } else if (kind == XK_IMM8) {
            out[at] = uchar(v & 0xFFul);
        }
    }
    pos += n_bytes;

    // 3. Post-stencil register-cache destination mirror.
    if (rd != 0xFFu && op.code != OP_STORE_IDX) {
        uint2 fw = x86_fd_src_width(op);
        if (fw.x != 0xFFu) pos += x86_emit_mov_from_reg(out + pos, rd, fw.x, fw.y);
    }

    if (bad_id) atomic_fetch_max_explicit(&status[2], gid + 1u, memory_order_relaxed);
    if (bad)    atomic_fetch_max_explicit(&status[1], gid + 1u, memory_order_relaxed);
}
