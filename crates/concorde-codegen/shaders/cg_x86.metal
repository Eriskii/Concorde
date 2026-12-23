// Metal GPU x86_64 variable-length byte-stencil backend (`x86_measure` + `x86_emit`) with Rule-0 Direct-Register
// `0..28`-byte synthesis (zero stack spills for cached operands & `FLAG_REG_ONLY_D`).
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

#ifndef FLAG_REG_ONLY_D
#define FLAG_REG_ONLY_D 0x1000u
#endif
#ifndef TY_I8
#define TY_I8 0u
#endif
#ifndef TY_I16
#define TY_I16 1u
#endif
#ifndef TY_I32
#define TY_I32 2u
#endif
#ifndef TY_I64
#define TY_I64 3u
#endif
#ifndef TY_PTR
#define TY_PTR 7u
#endif

// Opcodes not already #defined in `cg_consts.metal` (exact match to `opcodes.rs`).
#ifndef OP_FRAMEADDR
#define OP_FRAMEADDR 5u
#endif
#ifndef OP_GLOBALADDR
#define OP_GLOBALADDR 6u
#endif
#ifndef OP_FUNCADDR
#define OP_FUNCADDR 7u
#endif
#ifndef OP_SUB
#define OP_SUB 13u
#endif
#ifndef OP_MUL
#define OP_MUL 14u
#endif
#ifndef OP_AND
#define OP_AND 15u
#endif
#ifndef OP_OR
#define OP_OR 16u
#endif
#ifndef OP_XOR
#define OP_XOR 17u
#endif
#ifndef OP_SHL
#define OP_SHL 18u
#endif
#ifndef OP_LSHR
#define OP_LSHR 19u
#endif
#ifndef OP_ASHR
#define OP_ASHR 20u
#endif
#ifndef OP_SREM
#define OP_SREM 24u
#endif
#ifndef OP_ADDI
#define OP_ADDI 25u
#endif
#ifndef OP_SUBI
#define OP_SUBI 26u
#endif
#ifndef OP_ANDI
#define OP_ANDI 27u
#endif
#ifndef OP_ORI
#define OP_ORI 28u
#endif
#ifndef OP_SHLI
#define OP_SHLI 29u
#endif
#ifndef OP_LSHRI
#define OP_LSHRI 30u
#endif
#ifndef OP_ASHRI
#define OP_ASHRI 31u
#endif
#ifndef OP_ADDOVF_S
#define OP_ADDOVF_S 38u
#endif
#ifndef OP_SUBOVF_U
#define OP_SUBOVF_U 39u
#endif
#ifndef OP_SUBOVF_S
#define OP_SUBOVF_S 40u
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

constant uint X_RAX = 0u;
constant uint X_RCX = 1u;
constant uint X_RDX = 2u;
constant uint X_RBX = 3u;
constant uint X_RSP = 4u;
constant uint X_RBP = 5u;
constant uint X_RDI = 7u;

constant uint X_CC_B  = 2u;
constant uint X_CC_E  = 4u;
constant uint X_CC_NE = 5u;
constant uint X_CC_BE = 6u;
constant uint X_CC_L  = 12u;
constant uint X_CC_LE = 14u;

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

__attribute__((always_inline)) inline ulong x86_first_vm(uint id, device const uint* first, uint n, device const uint* op_byte_off,
                          uint n_ops, ulong text_vm, thread bool& bad_id) {
    if (id >= n) { bad_id = true; return 0ul; }
    uint o = first[id];
    if (o >= n_ops) { bad_id = true; return 0ul; }
    return text_vm + ulong(op_byte_off[o]);
}

__attribute__((always_inline)) inline ulong x86_src_value(uint src, X86Op op, device const uint* op_byte_off, device const uint* block_first,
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

// ============================================================================
// Direct-Register x86_64 Synthesis (1-to-1 twin of `DBuf` + `try_direct` in `x86/emit.rs`)
// Zero thread-private array: writes directly to `out` in `x86_emit`, or counts `n` only when `out == nullptr`.
// ============================================================================

struct DBuf {
    device uchar* out;
    uint          n;
};

__attribute__((always_inline)) inline void db_put(thread DBuf& d, uchar v) {
    if (d.out != nullptr) d.out[d.n] = v;
    d.n++;
}
__attribute__((always_inline)) inline void db_u32(thread DBuf& d, uint v) {
    if (d.out != nullptr) {
        d.out[d.n]      = uchar(v & 0xFFu);
        d.out[d.n + 1u] = uchar((v >> 8) & 0xFFu);
        d.out[d.n + 2u] = uchar((v >> 16) & 0xFFu);
        d.out[d.n + 3u] = uchar((v >> 24) & 0xFFu);
    }
    d.n += 4u;
}
__attribute__((always_inline)) inline void db_u64(thread DBuf& d, ulong v) {
    db_u32(d, uint(v & 0xFFFFFFFFul));
    db_u32(d, uint(v >> 32));
}
__attribute__((always_inline)) inline void db_rex(thread DBuf& d, bool w, uint r, uint x, uint b, bool force) {
    uint v = 0x40u | (w ? 8u : 0u) | (((r >> 3) & 1u) << 2) | (((x >> 3) & 1u) << 1) | ((b >> 3) & 1u);
    if (v != 0x40u || force) db_put(d, uchar(v));
}
__attribute__((always_inline)) inline void db_modrm_rr(thread DBuf& d, uint reg, uint rm) {
    db_put(d, uchar(0xC0u | ((reg & 7u) << 3) | (rm & 7u)));
}
__attribute__((always_inline)) inline void db_mem_disp(thread DBuf& d, uint reg, uint base, int disp) {
    uint r3 = reg & 7u, b3 = base & 7u;
    if (disp == 0 && b3 != 5u) {
        db_put(d, uchar((r3 << 3) | b3));
        if (b3 == 4u) db_put(d, 0x24u);
    } else if (disp >= -128 && disp <= 127) {
        db_put(d, uchar(0x40u | (r3 << 3) | b3));
        if (b3 == 4u) db_put(d, 0x24u);
        db_put(d, uchar(disp & 0xFF));
    } else {
        db_put(d, uchar(0x80u | (r3 << 3) | b3));
        if (b3 == 4u) db_put(d, 0x24u);
        db_u32(d, uint(disp));
    }
}
__attribute__((always_inline)) inline void db_mem_idx(thread DBuf& d, uint reg, uint base, uint idx, uint scale) {
    uint r3 = reg & 7u, b3 = base & 7u, i3 = idx & 7u;
    uchar sib = uchar((scale << 6) | (i3 << 3) | b3);
    if (b3 == 5u) {
        db_put(d, uchar(0x40u | (r3 << 3) | 4u));
        db_put(d, sib);
        db_put(d, 0u);
    } else {
        db_put(d, uchar((r3 << 3) | 4u));
        db_put(d, sib);
    }
}
__attribute__((always_inline)) inline void db_mov_copy(thread DBuf& d, uint dst, uint src, uint sz) {
    if (dst == src) return;
    db_rex(d, sz == 8u, src, 0u, dst, false);
    db_put(d, 0x89u);
    db_modrm_rr(d, src, dst);
}
__attribute__((always_inline)) inline void db_mov_zext(thread DBuf& d, uint dst, uint src, uint sz) {
    if (sz == 1u) {
        db_rex(d, false, dst, 0u, src, src >= 4u);
        db_put(d, 0x0Fu); db_put(d, 0xB6u); db_modrm_rr(d, dst, src);
    } else if (sz == 2u) {
        db_rex(d, false, dst, 0u, src, false);
        db_put(d, 0x0Fu); db_put(d, 0xB7u); db_modrm_rr(d, dst, src);
    } else if (sz == 4u) {
        db_rex(d, false, src, 0u, dst, false);
        db_put(d, 0x89u); db_modrm_rr(d, src, dst);
    } else if (dst != src) {
        db_rex(d, true, src, 0u, dst, false);
        db_put(d, 0x89u); db_modrm_rr(d, src, dst);
    }
}
__attribute__((always_inline)) inline void db_mov_sext(thread DBuf& d, uint dst, uint src, uint src_sz, bool w64) {
    if (src_sz == 1u) {
        db_rex(d, w64, dst, 0u, src, src >= 4u);
        db_put(d, 0x0Fu); db_put(d, 0xBEu); db_modrm_rr(d, dst, src);
    } else if (src_sz == 2u) {
        db_rex(d, w64, dst, 0u, src, false);
        db_put(d, 0x0Fu); db_put(d, 0xBFu); db_modrm_rr(d, dst, src);
    } else {
        db_rex(d, true, dst, 0u, src, false);
        db_put(d, 0x63u); db_modrm_rr(d, dst, src);
    }
}
__attribute__((always_inline)) inline void db_load_mem(thread DBuf& d, uint dst, uint base, int disp, uint sz) {
    if (sz == 1u) {
        db_rex(d, false, dst, 0u, base, false);
        db_put(d, 0x0Fu); db_put(d, 0xB6u); db_mem_disp(d, dst, base, disp);
    } else if (sz == 2u) {
        db_rex(d, false, dst, 0u, base, false);
        db_put(d, 0x0Fu); db_put(d, 0xB7u); db_mem_disp(d, dst, base, disp);
    } else if (sz == 4u) {
        db_rex(d, false, dst, 0u, base, false);
        db_put(d, 0x8Bu); db_mem_disp(d, dst, base, disp);
    } else {
        db_rex(d, true, dst, 0u, base, false);
        db_put(d, 0x8Bu); db_mem_disp(d, dst, base, disp);
    }
}
__attribute__((always_inline)) inline void db_store_mem(thread DBuf& d, uint src, uint base, int disp, uint sz) {
    if (sz == 1u) {
        db_rex(d, false, src, 0u, base, src >= 4u);
        db_put(d, 0x88u); db_mem_disp(d, src, base, disp);
    } else if (sz == 2u) {
        db_put(d, 0x66u);
        db_rex(d, false, src, 0u, base, false);
        db_put(d, 0x89u); db_mem_disp(d, src, base, disp);
    } else if (sz == 4u) {
        db_rex(d, false, src, 0u, base, false);
        db_put(d, 0x89u); db_mem_disp(d, src, base, disp);
    } else {
        db_rex(d, true, src, 0u, base, false);
        db_put(d, 0x89u); db_mem_disp(d, src, base, disp);
    }
}
__attribute__((always_inline)) inline void db_load_idx(thread DBuf& d, uint dst, uint base, uint idx, uint scale, uint sz) {
    if (sz == 1u) {
        db_rex(d, false, dst, idx, base, false);
        db_put(d, 0x0Fu); db_put(d, 0xB6u); db_mem_idx(d, dst, base, idx, scale);
    } else if (sz == 2u) {
        db_rex(d, false, dst, idx, base, false);
        db_put(d, 0x0Fu); db_put(d, 0xB7u); db_mem_idx(d, dst, base, idx, scale);
    } else if (sz == 4u) {
        db_rex(d, false, dst, idx, base, false);
        db_put(d, 0x8Bu); db_mem_idx(d, dst, base, idx, scale);
    } else {
        db_rex(d, true, dst, idx, base, false);
        db_put(d, 0x8Bu); db_mem_idx(d, dst, base, idx, scale);
    }
}
__attribute__((always_inline)) inline void db_store_idx(thread DBuf& d, uint src, uint base, uint idx, uint scale, uint sz) {
    if (sz == 1u) {
        db_rex(d, false, src, idx, base, src >= 4u);
        db_put(d, 0x88u); db_mem_idx(d, src, base, idx, scale);
    } else if (sz == 2u) {
        db_put(d, 0x66u);
        db_rex(d, false, src, idx, base, false);
        db_put(d, 0x89u); db_mem_idx(d, src, base, idx, scale);
    } else if (sz == 4u) {
        db_rex(d, false, src, idx, base, false);
        db_put(d, 0x89u); db_mem_idx(d, src, base, idx, scale);
    } else {
        db_rex(d, true, src, idx, base, false);
        db_put(d, 0x89u); db_mem_idx(d, src, base, idx, scale);
    }
}
__attribute__((always_inline)) inline void db_imm_const(thread DBuf& d, uint dst, ulong raw, uint sz) {
    ulong v = (sz == 1u) ? (raw & 0xFFul) : (sz == 2u) ? (raw & 0xFFFFul) : (sz == 4u) ? (raw & 0xFFFFFFFFul) : raw;
    if (v == 0ul) {
        db_rex(d, false, dst, 0u, dst, false);
        db_put(d, 0x31u);
        db_modrm_rr(d, dst, dst);
    } else if (v <= 0xFFFFFFFFul) {
        db_rex(d, false, 0u, 0u, dst, false);
        db_put(d, uchar(0xB8u | (dst & 7u)));
        db_u32(d, uint(v));
    } else if (long(v) >= -2147483648l && long(v) <= 2147483647l) {
        db_rex(d, true, 0u, 0u, dst, false);
        db_put(d, 0xC7u);
        db_modrm_rr(d, 0u, dst);
        db_u32(d, uint(v));
    } else {
        db_rex(d, true, 0u, 0u, dst, false);
        db_put(d, uchar(0xB8u | (dst & 7u)));
        db_u64(d, v);
    }
}
__attribute__((always_inline)) inline void db_alu_rr(thread DBuf& d, uchar op32, uint dst, uint src, bool w64) {
    db_rex(d, w64, src, 0u, dst, false);
    db_put(d, op32);
    db_modrm_rr(d, src, dst);
}
__attribute__((always_inline)) inline void db_alu_ri(thread DBuf& d, uint ext, uint dst, uint imm, bool w64) {
    db_rex(d, w64, 0u, 0u, dst, false);
    if (imm <= 127u) {
        db_put(d, 0x83u);
        db_modrm_rr(d, ext, dst);
        db_put(d, uchar(imm));
    } else {
        db_put(d, 0x81u);
        db_modrm_rr(d, ext, dst);
        db_u32(d, imm);
    }
}
__attribute__((always_inline)) inline void db_cmp_exact(thread DBuf& d, uint lhs, uint rhs, uint sz) {
    if (sz == 1u) {
        db_rex(d, false, rhs, 0u, lhs, lhs >= 4u || rhs >= 4u);
        db_put(d, 0x38u); db_modrm_rr(d, rhs, lhs);
    } else if (sz == 2u) {
        db_put(d, 0x66u);
        db_rex(d, false, rhs, 0u, lhs, false);
        db_put(d, 0x39u); db_modrm_rr(d, rhs, lhs);
    } else if (sz == 4u) {
        db_rex(d, false, rhs, 0u, lhs, false);
        db_put(d, 0x39u); db_modrm_rr(d, rhs, lhs);
    } else {
        db_rex(d, true, rhs, 0u, lhs, false);
        db_put(d, 0x39u); db_modrm_rr(d, rhs, lhs);
    }
}
__attribute__((always_inline)) inline void db_shift_ri(thread DBuf& d, uint ext, uint dst, uint amt, bool w64) {
    db_rex(d, w64, 0u, 0u, dst, false);
    if (amt == 1u) {
        db_put(d, 0xD1u); db_modrm_rr(d, ext, dst);
    } else {
        db_put(d, 0xC1u); db_modrm_rr(d, ext, dst); db_put(d, uchar(amt));
    }
}
__attribute__((always_inline)) inline void db_setcc_zext(thread DBuf& d, uint cc, uint dst) {
    db_rex(d, false, 0u, 0u, dst, dst >= 4u);
    db_put(d, 0x0Fu); db_put(d, uchar(0x90u | cc)); db_modrm_rr(d, 0u, dst);
    db_rex(d, false, dst, 0u, dst, dst >= 4u);
    db_put(d, 0x0Fu); db_put(d, 0xB6u); db_modrm_rr(d, dst, dst);
}
__attribute__((always_inline)) inline void db_rel32_hole(thread DBuf& d, ulong target, ulong pc0, bool do_patch, thread bool& bad) {
    if (do_patch) {
        ulong pc_next = pc0 + ulong(d.n) + 4ul;
        long rel = long(target) - long(pc_next);
        if (rel < -2147483648l || rel > 2147483647l) bad = true;
        db_u32(d, uint(int(rel)));
    } else {
        db_u32(d, 0u);
    }
}
__attribute__((always_inline)) inline void db_epilogue(thread DBuf& d, uint n_saved) {
    const uint SAVED[5] = { 3u, 12u, 13u, 14u, 15u };
    for (uint i = 0u; i < n_saved; i++) {
        uint r = SAVED[i];
        int disp = -int((i + 1u) * 8u);
        db_rex(d, true, r, 0u, X_RBP, false);
        db_put(d, 0x8Bu);
        db_put(d, uchar(0x40u | ((r & 7u) << 3) | 5u));
        db_put(d, uchar(disp & 0xFF));
    }
    db_rex(d, true, X_RBP, 0u, X_RSP, false);
    db_put(d, 0x89u);
    db_modrm_rr(d, X_RBP, X_RSP);
    db_put(d, uchar(0x58u | X_RBP));
    db_put(d, 0xC3u);
}
inline uint x86_cmp_cc(uint code) {
    if (code == OP_ICMP_EQ || code == OP_JMP_EQ) return X_CC_E;
    if (code == OP_ICMP_NE || code == OP_JMP_NE) return X_CC_NE;
    if (code == OP_ICMP_ULT || code == OP_JMP_ULT) return X_CC_B;
    if (code == OP_ICMP_ULE || code == OP_JMP_ULE) return X_CC_BE;
    if (code == OP_ICMP_SLT || code == OP_JMP_SLT) return X_CC_L;
    return X_CC_LE;
}

// Returns true if emitted directly into `db` (skipping the stack stencil).
__attribute__((always_inline)) inline bool x86_try_direct(
    X86Op op, bool do_patch, ulong pc0,
    device const uint* op_byte_off, device const uint* block_first, device const uint* func_first,
    device const ulong* L, uint4 counts,
    thread DBuf& db, thread bool& bad, thread bool& bad_id
) {
    uint c = uint(op.code);
    uint ty = uint(op.ty);
    uint fl = uint(op.flags);
    uint sub = fl & 7u;
    uint ra = x86_cache_reg(x86_unpack_ca(fl));
    uint rb = x86_cache_reg(x86_unpack_cb(fl));
    uint rd = x86_cache_reg(x86_unpack_fd(fl));
    bool reg_only = ((fl & FLAG_REG_ONLY_D) != 0u) && (rd != 0xFFu);

    if (c == OP_CONST && sub == 0u && x86_is_gpr_scalar(ty) && op.d <= 0x7FFFFFFFu) {
        uint sz = x86_ty_bytes(ty);
        ulong val = (sz == 8u) ? (ulong(op.a) | (ulong(op.b) << 32)) : ulong(op.a);
        uint dst = (rd != 0xFFu) ? rd : X_RAX;
        db_imm_const(db, dst, val, sz);
        if (!reg_only) db_store_mem(db, dst, X_RSP, int(op.d), sz);
        return true;
    }
    if (c == OP_COPY && sub == 0u && x86_is_gpr_scalar(ty) && op.a <= 0x7FFFFFFFu && op.d <= 0x7FFFFFFFu) {
        uint sz = x86_ty_bytes(ty);
        if (ra != 0xFFu && rd != 0xFFu) {
            db_mov_copy(db, rd, ra, sz);
            if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
            return true;
        }
        if (ra != 0xFFu) {
            db_store_mem(db, ra, X_RSP, int(op.d), sz);
            return true;
        }
        if (rd != 0xFFu) {
            db_load_mem(db, rd, X_RSP, int(op.a), sz);
            if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
            return true;
        }
        return false;
    }
    if (c == OP_FRAMEADDR && ty == TY_PTR && sub <= 1u && op.a <= 0x7FFFFFFFu && op.d <= 0x7FFFFFFFu) {
        uint dst = (rd != 0xFFu) ? rd : X_RAX;
        db_rex(db, true, dst, 0u, X_RSP, false);
        db_put(db, 0x8Du);
        db_mem_disp(db, dst, X_RSP, int(op.a));
        if (!reg_only) db_store_mem(db, dst, X_RSP, int(op.d), 8u);
        return true;
    }
    if (c == OP_PARAMADDR && ty == TY_PTR && sub == 0u && op.a <= 0x7FFFFFFFu && op.d <= 0x7FFFFFFFu) {
        uint dst = (rd != 0xFFu) ? rd : X_RAX;
        db_rex(db, true, dst, 0u, X_RBP, false);
        db_put(db, 0x8Du);
        db_mem_disp(db, dst, X_RBP, int(op.a));
        if (!reg_only) db_store_mem(db, dst, X_RSP, int(op.d), 8u);
        return true;
    }
    if (c == OP_GLOBALADDR && ty == TY_PTR && sub <= 2u && rd != 0xFFu && reg_only) {
        uint src = (sub == 0u) ? S_DATA_A : (sub == 1u) ? S_RODATA_A : S_GOT_A;
        ulong target = do_patch ? x86_src_value(src, op, op_byte_off, block_first, func_first, L, counts, bad_id) : 0ul;
        db_rex(db, true, rd, 0u, 0u, false);
        db_put(db, (sub == 2u) ? 0x8Bu : 0x8Du);
        db_put(db, uchar(((rd & 7u) << 3) | 5u));
        db_rel32_hole(db, target, pc0, do_patch, bad);
        return true;
    }
    if (c == OP_FUNCADDR && ty == TY_PTR && sub == 0u && rd != 0xFFu && reg_only) {
        ulong target = do_patch ? x86_src_value(S_FUNC_A, op, op_byte_off, block_first, func_first, L, counts, bad_id) : 0ul;
        db_rex(db, true, rd, 0u, 0u, false);
        db_put(db, 0x8Du);
        db_put(db, uchar(((rd & 7u) << 3) | 5u));
        db_rel32_hole(db, target, pc0, do_patch, bad);
        return true;
    }
    if (c == OP_PARAM && x86_is_gpr_scalar(ty) && sub < 6u && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        uint sz = x86_ty_bytes(ty);
        db_mov_zext(db, rd, x86_sysv_gpr(sub), sz);
        if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
        return true;
    }
    if (c == OP_ARG && x86_is_gpr_scalar(ty) && sub < 6u && ra != 0xFFu) {
        db_mov_copy(db, x86_sysv_gpr(sub), ra, x86_ty_bytes(ty));
        return true;
    }
    if (c == OP_ARGS && ra != 0xFFu) {
        if (ty == TY_PTR && sub == 0u) {
            db_mov_copy(db, X_RDI, ra, 8u);
            return true;
        }
        if ((ty == TY_I8 || ty == TY_I16) && sub < 6u) {
            db_mov_sext(db, x86_sysv_gpr(sub), ra, x86_ty_bytes(ty), true);
            return true;
        }
        return false;
    }
    if (c == OP_ARGSTK && x86_is_gpr_scalar(ty) && sub <= 1u && ra != 0xFFu && op.b <= 0x7FFFFFFFu) {
        uint sz = (sub == 0u) ? 8u : x86_ty_bytes(ty);
        db_store_mem(db, ra, X_RSP, int(op.b), sz);
        return true;
    }
    if (c == OP_RETVAL && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        if (sub == 0u && x86_is_gpr_scalar(ty)) {
            uint sz = x86_ty_bytes(ty);
            db_mov_zext(db, rd, X_RAX, sz);
            if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
            return true;
        }
        if (sub == 1u && ty == TY_I64) {
            db_mov_zext(db, rd, X_RDX, 8u);
            if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), 8u);
            return true;
        }
        return false;
    }
    if (c == OP_RETI && x86_is_gpr_scalar(ty) && sub <= 5u && ra != 0xFFu) {
        db_mov_copy(db, X_RAX, ra, x86_ty_bytes(ty));
        if (sub == 1u) {
            db_put(db, 0xC3u);
        } else {
            uint n_saved = (sub == 0u) ? 0u : (sub == 2u) ? 2u : (sub == 3u) ? 4u : 5u;
            db_epilogue(db, n_saved);
        }
        return true;
    }
    if (c == OP_CALLIND && ty == TY_I64 && sub == 0u && ra != 0xFFu) {
        db_imm_const(db, X_RAX, ulong(op.d), 4u);
        db_rex(db, false, 0u, 0u, ra, false);
        db_put(db, 0xFFu);
        db_modrm_rr(db, 2u, ra);
        return true;
    }
    if (c == OP_LOAD && sub == 0u && x86_is_gpr_scalar(ty) && op.b <= 0x7FFFFFFFu && op.d <= 0x7FFFFFFFu) {
        uint sz = x86_ty_bytes(ty);
        if (ra != 0xFFu && rd != 0xFFu) {
            db_load_mem(db, rd, ra, int(op.b), sz);
            if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
            return true;
        }
        if (ra != 0xFFu) {
            db_load_mem(db, X_RAX, ra, int(op.b), sz);
            db_store_mem(db, X_RAX, X_RSP, int(op.d), sz);
            return true;
        }
        if (rd != 0xFFu && op.a <= 0x7FFFFFFFu) {
            db_load_mem(db, X_RAX, X_RSP, int(op.a), 8u);
            db_load_mem(db, rd, X_RAX, int(op.b), sz);
            if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
            return true;
        }
        return false;
    }
    if (c == OP_STORE && sub == 0u && x86_is_gpr_scalar(ty) && op.b <= 0x7FFFFFFFu) {
        uint sz = x86_ty_bytes(ty);
        if (ra != 0xFFu && rb != 0xFFu) {
            db_store_mem(db, ra, rb, int(op.b), sz);
            return true;
        }
        if (ra != 0xFFu && op.d <= 0x7FFFFFFFu) {
            db_load_mem(db, X_RCX, X_RSP, int(op.d), 8u);
            db_store_mem(db, ra, X_RCX, int(op.b), sz);
            return true;
        }
        if (rb != 0xFFu && op.a <= 0x7FFFFFFFu) {
            db_load_mem(db, X_RAX, X_RSP, int(op.a), sz);
            db_store_mem(db, X_RAX, rb, int(op.b), sz);
            return true;
        }
        return false;
    }
    if (c == OP_LOAD_IDX && sub <= 3u && x86_is_gpr_scalar(ty) && ra != 0xFFu && rb != 0xFFu && rd != 0xFFu
        && op.d <= 0x7FFFFFFFu) {
        uint sz = x86_ty_bytes(ty);
        db_load_idx(db, rd, ra, rb, sub, sz);
        if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
        return true;
    }
    if (c == OP_STORE_IDX && sub <= 3u && x86_is_gpr_scalar(ty) && ra != 0xFFu && rb != 0xFFu && rd != 0xFFu) {
        db_store_idx(db, ra, rb, rd, sub, x86_ty_bytes(ty));
        return true;
    }
    if (c == OP_PTRIDX && (ty == TY_I64 || ty == TY_PTR) && sub <= 3u && ra != 0xFFu && rb != 0xFFu && rd != 0xFFu
        && op.d <= 0x7FFFFFFFu) {
        db_rex(db, true, rd, rb, ra, false);
        db_put(db, 0x8Du);
        db_mem_idx(db, rd, ra, rb, sub);
        if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), 8u);
        return true;
    }
    if ((c == OP_ADD || c == OP_AND || c == OP_OR || c == OP_XOR || c == OP_MUL)
        && sub == 0u && ra != 0xFFu && rb != 0xFFu && rd != 0xFFu) {
        bool narrow_ok = (c == OP_AND || c == OP_OR || c == OP_XOR) && x86_is_gpr_scalar(ty);
        bool wide_ok = (ty == TY_I32 || ty == TY_I64 || ty == TY_PTR) && (c != OP_MUL || ty != TY_PTR);
        if ((narrow_ok || wide_ok) && op.d <= 0x7FFFFFFFu) {
            uint sz = x86_ty_bytes(ty);
            bool w64 = sz == 8u;
            if (c == OP_ADD && rd != ra && rd != rb) {
                db_rex(db, w64, rd, rb, ra, false);
                db_put(db, 0x8Du);
                db_mem_idx(db, rd, ra, rb, 0u);
            } else {
                uint rhs;
                if (rd == ra) { rhs = rb; }
                else if (rd == rb) { rhs = ra; }
                else { db_mov_copy(db, rd, ra, sz); rhs = rb; }
                if (c == OP_MUL) {
                    db_rex(db, w64, rd, 0u, rhs, false);
                    db_put(db, 0x0Fu); db_put(db, 0xAFu); db_modrm_rr(db, rd, rhs);
                } else {
                    uchar opc = (c == OP_ADD) ? 0x01u : (c == OP_OR) ? 0x09u : (c == OP_AND) ? 0x21u : 0x31u;
                    db_alu_rr(db, opc, rd, rhs, w64);
                }
            }
            if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
            return true;
        }
        return false;
    }
    if (c == OP_SUB && sub == 0u && (ty == TY_I32 || ty == TY_I64 || ty == TY_PTR)
        && ra != 0xFFu && rb != 0xFFu && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        uint sz = x86_ty_bytes(ty);
        bool w64 = sz == 8u;
        if (rd == ra) {
            db_alu_rr(db, 0x29u, rd, rb, w64);
        } else if (rd == rb) {
            db_mov_copy(db, X_RAX, ra, sz);
            db_alu_rr(db, 0x29u, X_RAX, rb, w64);
            db_mov_copy(db, rd, X_RAX, sz);
        } else {
            db_mov_copy(db, rd, ra, sz);
            db_alu_rr(db, 0x29u, rd, rb, w64);
        }
        if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
        return true;
    }
    if ((c == OP_SHL || c == OP_LSHR || c == OP_ASHR) && sub == 0u && (ty == TY_I32 || ty == TY_I64)
        && ra != 0xFFu && rb != 0xFFu && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        uint sz = x86_ty_bytes(ty);
        bool w64 = sz == 8u;
        uint ext = (c == OP_SHL) ? 4u : (c == OP_LSHR) ? 5u : 7u;
        db_mov_copy(db, X_RCX, rb, 4u);
        db_mov_copy(db, rd, ra, sz);
        db_rex(db, w64, 0u, 0u, rd, false);
        db_put(db, 0xD3u);
        db_modrm_rr(db, ext, rd);
        if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
        return true;
    }
    if (c == OP_ADDI && sub == 0u && (ty == TY_I32 || ty == TY_I64 || ty == TY_PTR)
        && ra != 0xFFu && rd != 0xFFu && op.b <= 0x7FFFFFFFu && op.d <= 0x7FFFFFFFu) {
        uint sz = x86_ty_bytes(ty);
        bool w64 = sz == 8u;
        if (op.b == 0u) {
            db_mov_copy(db, rd, ra, sz);
        } else if (rd != ra) {
            db_rex(db, w64, rd, 0u, ra, false);
            db_put(db, 0x8Du);
            db_mem_disp(db, rd, ra, int(op.b));
        } else {
            db_alu_ri(db, 0u, rd, op.b, w64);
        }
        if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
        return true;
    }
    if (c == OP_SUBI && sub == 0u && (ty == TY_I32 || ty == TY_I64 || ty == TY_PTR)
        && ra != 0xFFu && rd != 0xFFu && op.b <= 0x7FFFFFFFu && op.d <= 0x7FFFFFFFu) {
        uint sz = x86_ty_bytes(ty);
        bool w64 = sz == 8u;
        if (op.b == 0u) {
            db_mov_copy(db, rd, ra, sz);
        } else if (rd != ra) {
            db_rex(db, w64, rd, 0u, ra, false);
            db_put(db, 0x8Du);
            db_mem_disp(db, rd, ra, -int(op.b));
        } else {
            db_alu_ri(db, 5u, rd, op.b, w64);
        }
        if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
        return true;
    }
    if (c == OP_ANDI && sub == 0u && x86_is_gpr_scalar(ty) && ra != 0xFFu && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        uint sz = x86_ty_bytes(ty);
        db_mov_copy(db, rd, ra, 4u);
        db_alu_ri(db, 4u, rd, op.b, false);
        if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
        return true;
    }
    if ((c == OP_ORI || c == OP_XORI) && sub == 0u && x86_is_gpr_scalar(ty)
        && ra != 0xFFu && rd != 0xFFu && op.b <= 0x7FFFFFFFu && op.d <= 0x7FFFFFFFu) {
        bool imm_ok = (ty == TY_I8) ? (op.b < 256u) : (ty == TY_I16) ? (op.b < 65536u) : true;
        if (imm_ok) {
            uint sz = x86_ty_bytes(ty);
            db_mov_copy(db, rd, ra, sz);
            if (op.b != 0u) db_alu_ri(db, (c == OP_ORI) ? 1u : 6u, rd, op.b, sz == 8u);
            if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
            return true;
        }
        return false;
    }
    if ((c == OP_SHLI || c == OP_LSHRI || c == OP_ASHRI) && sub == 0u && ra != 0xFFu && rd != 0xFFu
        && op.d <= 0x7FFFFFFFu) {
        bool ok = (c == OP_LSHRI) ? x86_is_gpr_scalar(ty) : (ty == TY_I32 || ty == TY_I64 || ty == TY_PTR);
        if (ok) {
            uint sz = x86_ty_bytes(ty);
            uint amt = op.b & (sz * 8u - 1u);
            uint ext = (c == OP_SHLI) ? 4u : (c == OP_LSHRI) ? 5u : 7u;
            db_mov_copy(db, rd, ra, sz);
            if (amt != 0u) db_shift_ri(db, ext, rd, amt, sz == 8u);
            if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
            return true;
        }
        return false;
    }
    if ((c == OP_NEG || c == OP_NOT) && sub == 0u && (ty == TY_I32 || ty == TY_I64)
        && ra != 0xFFu && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        uint sz = x86_ty_bytes(ty);
        db_mov_copy(db, rd, ra, sz);
        db_rex(db, sz == 8u, 0u, 0u, rd, false);
        db_put(db, 0xF7u);
        db_modrm_rr(db, (c == OP_NEG) ? 3u : 2u, rd);
        if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
        return true;
    }
    if (c == OP_ZEXT && ty >= TY_I16 && ty <= TY_I64 && sub < ty && ra != 0xFFu && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        db_mov_zext(db, rd, ra, x86_ty_bytes(sub));
        if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), x86_ty_bytes(ty));
        return true;
    }
    if (c == OP_SEXT && ty >= TY_I16 && ty <= TY_I64 && sub < ty && ra != 0xFFu && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        db_mov_sext(db, rd, ra, x86_ty_bytes(sub), ty == TY_I64);
        if (ty == TY_I16) db_mov_zext(db, rd, rd, 2u);
        if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), x86_ty_bytes(ty));
        return true;
    }
    if (c == OP_TRUNC && ty <= TY_I64 && sub == 0u && ra != 0xFFu && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        uint sz = x86_ty_bytes(ty);
        db_mov_zext(db, rd, ra, sz);
        if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
        return true;
    }
    if (c >= OP_ADDOVF_U && c <= OP_SUBOVF_S && (sub == 2u || sub == 3u) && (ty == TY_I32 || ty == TY_I64)
        && ra != 0xFFu && rd != 0xFFu && op.d <= 0x7FFFFFFFu) {
        bool is_sub = (c == OP_SUBOVF_U || c == OP_SUBOVF_S);
        uint sz = x86_ty_bytes(ty);
        bool w64 = sz == 8u;
        if (sub == 2u && rb != 0xFFu) {
            if (!is_sub) {
                uint rhs;
                if (rd == ra) { rhs = rb; }
                else if (rd == rb) { rhs = ra; }
                else { db_mov_copy(db, rd, ra, sz); rhs = rb; }
                db_alu_rr(db, 0x01u, rd, rhs, w64);
            } else if (rd == ra) {
                db_alu_rr(db, 0x29u, rd, rb, w64);
            } else if (rd == rb) {
                db_mov_copy(db, X_RAX, ra, sz);
                db_alu_rr(db, 0x29u, X_RAX, rb, w64);
                db_mov_copy(db, rd, X_RAX, sz);
            } else {
                db_mov_copy(db, rd, ra, sz);
                db_alu_rr(db, 0x29u, rd, rb, w64);
            }
            if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
            return true;
        }
        if (sub == 3u && op.b <= 0x7FFFFFFFu) {
            db_mov_copy(db, rd, ra, sz);
            db_alu_ri(db, is_sub ? 5u : 0u, rd, op.b, w64);
            if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), sz);
            return true;
        }
        return false;
    }
    if (c >= OP_ICMP_EQ && c <= OP_ICMP_SLE && rd != 0xFFu && ra != 0xFFu && op.d <= 0x7FFFFFFFu) {
        bool allow_ptr = c <= OP_ICMP_ULE;
        bool ty_ok = allow_ptr ? x86_is_gpr_scalar(ty) : (ty <= TY_I64);
        if (ty_ok) {
            uint sz = x86_ty_bytes(ty);
            uint cc = x86_cmp_cc(c);
            if (sub == 0u && rb != 0xFFu) {
                db_cmp_exact(db, ra, rb, sz);
                db_setcc_zext(db, cc, rd);
                if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), 1u);
                return true;
            }
            if (sub == 1u && op.b <= 0x7FFFFFFFu) {
                if (allow_ptr || sz == 8u) {
                    db_alu_ri(db, 7u, ra, op.b, true);
                } else if (sz == 4u) {
                    db_alu_ri(db, 7u, ra, op.b, false);
                } else {
                    db_mov_sext(db, X_RAX, ra, sz, true);
                    db_alu_ri(db, 7u, X_RAX, op.b, true);
                }
                db_setcc_zext(db, cc, rd);
                if (!reg_only) db_store_mem(db, rd, X_RSP, int(op.d), 1u);
                return true;
            }
        }
        return false;
    }
    if ((c == OP_JMPNZ || c == OP_JMPZ) && ty == TY_I8 && sub == 0u && ra != 0xFFu) {
        ulong target = do_patch ? x86_src_value(S_BLOCK_B, op, op_byte_off, block_first, func_first, L, counts, bad_id) : 0ul;
        db_rex(db, false, ra, 0u, ra, ra >= 4u);
        db_put(db, 0x84u);
        db_modrm_rr(db, ra, ra);
        db_put(db, 0x0Fu);
        db_put(db, uchar(0x80u | ((c == OP_JMPZ) ? X_CC_E : X_CC_NE)));
        db_rel32_hole(db, target, pc0, do_patch, bad);
        return true;
    }
    if (c >= OP_JMP_EQ && c <= OP_JMP_SLE && ra != 0xFFu) {
        bool allow_ptr = c <= OP_JMP_ULE;
        bool ty_ok = allow_ptr ? x86_is_gpr_scalar(ty) : (ty <= TY_I64);
        if (ty_ok && ((sub == 0u && rb != 0xFFu) || (sub == 1u && op.b <= 0x7FFFFFFFu))) {
            uint sz = x86_ty_bytes(ty);
            uint cc = x86_cmp_cc(c);
            ulong target = do_patch ? x86_src_value(S_BLOCK_D, op, op_byte_off, block_first, func_first, L, counts, bad_id) : 0ul;
            if (sub == 0u) {
                db_cmp_exact(db, ra, rb, sz);
            } else if (allow_ptr || sz == 8u) {
                db_alu_ri(db, 7u, ra, op.b, true);
            } else if (sz == 4u) {
                db_alu_ri(db, 7u, ra, op.b, false);
            } else {
                db_mov_sext(db, X_RAX, ra, sz, true);
                db_alu_ri(db, 7u, X_RAX, op.b, true);
            }
            db_put(db, 0x0Fu);
            db_put(db, uchar(0x80u | cc));
            db_rel32_hole(db, target, pc0, do_patch, bad);
            return true;
        }
        return false;
    }
    return false;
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
    DBuf db;
    db.out = nullptr;
    db.n = 0u;
    bool bad = false, bad_id = false;
    if (x86_try_direct(op, false, 0ul, nullptr, nullptr, nullptr, nullptr, counts, db, bad, bad_id)) {
        sizes[gid] = db.n;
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

    DBuf db;
    db.out = out;
    db.n = 0u;
    if (x86_try_direct(op, true, pc0, op_byte_off, block_first, func_first, L, counts, db, bad, bad_id)) {
        if (bad_id) atomic_fetch_max_explicit(&status[2], gid + 1u, memory_order_relaxed);
        if (bad)    atomic_fetch_max_explicit(&status[1], gid + 1u, memory_order_relaxed);
        return;
    }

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
