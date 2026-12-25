// Shared by the measure and emit kernels: op record, stencil table access, constant materialization plan.
#include <metal_stdlib>
using namespace metal;

struct Op {
    uchar code;
    uchar ty;
    ushort flags;
    uint d;
    uint a;
    uint b;
};

constant uint NO_STENCIL = 0xFFFFu;
constant uint NO_DIRECT = 0xFFu;
constant uint SHORT_BR_OPS = 8192u;

// Whether `op` at `gid` is a redundant fallthrough `OP_BR` (skipping up to 3 `OP_NOP`s) to the next op in the same
// function (twin: `is_fallthrough_br` in `ir.rs`).
inline bool is_fallthrough_br(
    device const Op* ops,
    Op op,
    uint gid,
    uint end,
    device const uint* block_first,
    uint n_blocks,
    device const uint* op_live,
    bool strip
) {
    if (op.code != OP_BR || op.ty != 0u || (uint(op.flags) & 7u) != 0u || op.a >= n_blocks) return false;
    uint t = block_first[op.a];
    if (t <= gid || t >= end || (t - gid) > 4u) return false;
    for (uint j = gid + 1u; j < t; j++) {
        if ((strip && ((op_live[j >> 5] >> (j & 31u)) & 1u) == 0u) || ops[j].code != OP_NOP) return false;
    }
    if (strip && ((op_live[t >> 5] >> (t & 31u)) & 1u) == 0u) return false;
    return ops[t].code != OP_PROLOGUE;
}

// Promotes intra-function conditional branches within `SHORT_BR_OPS` ops to their 1-word `K_B19` variant (`sub |= 4`).
// Twin: `with_short_branch` in `ir.rs`.
inline Op with_short_branch(Op op, uint gid, uint end, device const uint* block_first, uint n_blocks) {
    uint sub = uint(op.flags) & 7u;
    uint tb = 0xFFFFFFFFu;
    if ((op.code == OP_JMPNZ || op.code == OP_JMPZ) && sub == 0u) tb = op.b;
    else if (op.code == OP_BR_OVF && sub <= 2u) tb = op.b;
    else if (op.code >= OP_JMP_EQ && op.code <= OP_JMP_SLE && sub <= 1u) tb = op.d;
    if (tb < n_blocks) {
        uint target = block_first[tb];
        uint dist = (target >= gid) ? (target - gid) : (gid - target);
        if (target < end && dist < SHORT_BR_OPS) {
            op.flags |= 4u;
        }
    }
    return op;
}

// 4-bit register-cache tag extraction & `FLAG_DEAD_D` guard (bit 15 = `FLAG_FD_HI` when `fd_lo != 0`, else `FLAG_DEAD_D`).
// Twin: `unpack_ca`, `unpack_cb`, `unpack_fd`, `has_dead_d` in `opcodes.rs`.
inline uint unpack_ca(uint flags) {
    uint lo = (flags >> 3u) & 7u;
    return (lo == 0u) ? 0u : (lo | ((flags >> 10u) & 8u));
}

inline uint unpack_cb(uint flags) {
    uint lo = (flags >> 6u) & 7u;
    return (lo == 0u) ? 0u : (lo | ((flags >> 11u) & 8u));
}

inline uint unpack_fd(uint flags) {
    uint lo = (flags >> 9u) & 7u;
    return (lo == 0u) ? 0u : (lo | ((flags >> 12u) & 8u));
}

inline bool has_dead_d(uint flags) {
    return ((flags & 0x8000u) != 0u) && (((flags >> 9u) & 7u) == 0u);
}

// Register-cache slot `k` -> ARM64 GPR number (or `0` if uncached/invalid):
// `1..=3 -> x12..x14`, `13 -> x15` (4 intra-block caller-saved scratch);
// `4..=7 -> x19..x22`, `9..=12 -> x23..x26` (8 whole-function callee-saved).
inline uint cache_reg(uint k) {
    if (k >= 1u && k <= 3u) return 11u + k;
    if (k >= 4u && k <= 7u) return 15u + k;
    if (k >= 9u && k <= 12u) return 14u + k;
    if (k == 13u) return 15u;
    return 0u;
}

// Cached pointer register `r` (`12..=15` / `19..=26`) when word 0 (`ldr x9, [sp, #ptr]`) of `OP_LOAD` /
// `OP_LOAD_IDX` / `OP_STORE` / `OP_STORE_IDX` can be skipped and `rn = 9` patched directly to `r` in the stencil's
// memory/address word(s). Twin: `skip_x9_base_reg` in `cpu/tables.rs`.
inline uint skip_x9_base_reg(Op op) {
    uint flags = uint(op.flags);
    if (op.code == OP_LOAD || op.code == OP_LOAD_IDX) {
        uint ra = cache_reg(unpack_ca(flags));
        return (ra != 0u && (op.a & 7u) == 0u && (op.a >> 3u) < 4096u) ? ra : 0u;
    }
    if (op.code == OP_STORE || op.code == OP_STORE_IDX) {
        uint rb = cache_reg(unpack_cb(flags));
        return (rb != 0u && (op.d & 7u) == 0u && (op.d >> 3u) < 4096u) ? rb : 0u;
    }
    return 0u;
}

// Cache register `rd` (`12..=15` / `19..=26`) when `OP_CONST` writes directly into `w/x{rd}` via `movz`/`movn`/`movk`
// (with zero `mov rd, r0`, and zero stack store when `FLAG_REG_ONLY_D` is set), else `0`. Twin: `const_direct_reg`.
inline uint const_direct_reg(Op op) {
    if (op.code == OP_CONST && (op.ty <= 3u || op.ty == 7u)) {
        return cache_reg(unpack_fd(uint(op.flags)));
    }
    return 0u;
}

inline bool direct_store_ok(Op op) {
    uint s = (op.code >= OP_ICMP_EQ && op.code <= OP_ICMP_SLE) ? 0u : ((op.ty == 7u) ? 3u : uint(op.ty));
    return s <= 3u && (op.d & ((1u << s) - 1u)) == 0u && (op.d >> s) < 4096u;
}

inline uint direct_reg_store(Op op) {
    uint rd = cache_reg(unpack_fd(uint(op.flags)));
    uint s = (op.code >= OP_ICMP_EQ && op.code <= OP_ICMP_SLE) ? 0u : ((op.ty == 7u) ? 3u : uint(op.ty));
    return 0x390003E0u | (s << 30u) | ((op.d >> s) << 10u) | rd;
}

// Direct register-patched ARM64 instruction count (`0`, `1`, `2`, `3`, or `4` words, else `NO_DIRECT`) when all
// operands of `op` (with valid `id != NO_STENCIL`) already live in cached registers (`x12..x15` / `x19..x26`) and any
// scalar output either is register-only (`FLAG_REG_ONLY_D = 0x1000`) or mirrors cleanly to `[sp, #op.d]`.
// Twin: `direct_reg_words` in `cpu/tables.rs`.
__attribute__((noinline)) uint direct_reg_words(Op op, uint id) {
    if (id == NO_STENCIL) return NO_DIRECT;
    uint flags = uint(op.flags);
    uint rd = cache_reg(unpack_fd(flags));
    bool reg_only = (flags & 0x1000u) != 0u;
    bool d_ok = rd != 0u && (reg_only || direct_store_ok(op));
    uint st_w = reg_only ? 0u : 1u;
    uint ty = uint(op.ty);
    if (op.code == OP_FRAMEADDR) {
        return ((flags & 7u) == 0u && op.a < 4096u && ty == 7u && d_ok) ? (1u + st_w) : NO_DIRECT;
    }
    if (op.code == OP_PARAMADDR) {
        return ((flags & 7u) == 0u && op.a < 4096u && ty == 7u && d_ok) ? (1u + st_w) : NO_DIRECT;
    }
    uint ra = cache_reg(unpack_ca(flags));
    if (ra == 0u) return NO_DIRECT;
    uint rb = cache_reg(unpack_cb(flags));
    switch (uint(op.code)) {
        case OP_COPY:
            if (ty <= 3u || ty == 7u) {
                if (d_ok) {
                    return ((ra == rd) ? 0u : 1u) + st_w;
                }
                if (rd == 0u && !has_dead_d(flags)) {
                    uint s = (ty == 7u) ? 3u : ty;
                    return ((op.d & ((1u << s) - 1u)) == 0u && (op.d >> s) < 4096u) ? 1u : NO_DIRECT;
                }
            }
            return NO_DIRECT;
        case OP_ADD: case OP_SUB: case OP_MUL:
        case OP_SHL: case OP_LSHR: case OP_ASHR:
            return (rb != 0u && d_ok && (ty == 2u || ty == 3u || ty == 7u)) ? (1u + st_w) : NO_DIRECT;
        case OP_AND: case OP_OR: case OP_XOR:
            return (rb != 0u && d_ok && (ty <= 3u || ty == 7u)) ? (1u + st_w) : NO_DIRECT;
        case OP_ADDI: case OP_SUBI:
            if (d_ok && (ty == 2u || ty == 3u || ty == 7u) && op.b < 4096u) {
                return (op.b == 0u && ra == rd && (ty == 3u || ty == 7u)) ? st_w : (1u + st_w);
            }
            return NO_DIRECT;
        case OP_ANDI: case OP_ORI: case OP_XORI: {
            uint b = op.b;
            uint max_b = (ty == 0u) ? 256u : 65536u;
            bool imm_ok = b < max_b && (b == 0u || (b & (b + 1u)) == 0u || (b & (b - 1u)) == 0u);
            bool d_imm = d_ok || (rd == 0u && !reg_only && !has_dead_d(flags) && direct_store_ok(op));
            if (d_imm && (ty <= 3u || ty == 7u) && imm_ok) {
                return ((op.code == OP_ORI || op.code == OP_XORI) && b == 0u && ra == rd) ? st_w : (1u + st_w);
            }
            return NO_DIRECT;
        }
        case OP_SHLI: case OP_ASHRI: {
            uint width = (ty == 3u || ty == 7u) ? 64u : 32u;
            bool d_imm = d_ok || (rd == 0u && !reg_only && !has_dead_d(flags) && direct_store_ok(op));
            if (d_imm && (ty == 2u || ty == 3u || ty == 7u) && op.b < width) {
                return (op.b == 0u && ra == rd && (ty == 3u || ty == 7u)) ? st_w : (1u + st_w);
            }
            return NO_DIRECT;
        }
        case OP_LSHRI: {
            uint max_sh = (ty == 0u) ? 8u : (ty == 1u) ? 16u : (ty == 2u) ? 32u : (ty == 3u || ty == 7u) ? 64u : 0u;
            bool d_imm = d_ok || (rd == 0u && !reg_only && !has_dead_d(flags) && direct_store_ok(op));
            if (d_imm && max_sh != 0u && op.b < max_sh) {
                return (op.b == 0u && ra == rd && (ty == 3u || ty == 7u)) ? st_w : (1u + st_w);
            }
            return NO_DIRECT;
        }
        case OP_NEG: case OP_NOT:
            return (d_ok && (ty == 2u || ty == 3u)) ? (1u + st_w) : NO_DIRECT;
        case OP_ZEXT:
            return (d_ok && ty >= 1u && ty <= 3u) ? (1u + st_w) : NO_DIRECT;
        case OP_SEXT:
            return (d_ok && (ty == 2u || ty == 3u)) ? (1u + st_w) : NO_DIRECT;
        case OP_TRUNC:
            if (d_ok && ty <= 3u) {
                return (ty == 3u && ra == rd) ? st_w : (1u + st_w);
            }
            return NO_DIRECT;
        case OP_LOAD:
            if (d_ok && (ty <= 3u || ty == 7u)) {
                uint s = (ty == 7u) ? 3u : ty;
                return ((op.b & ((1u << s) - 1u)) == 0u && (op.b >> s) < 4096u) ? (1u + st_w) : NO_DIRECT;
            }
            return NO_DIRECT;
        case OP_STORE:
            if (rb != 0u && (ty <= 3u || ty == 7u)) {
                uint s = (ty == 7u) ? 3u : ty;
                return ((op.b & ((1u << s) - 1u)) == 0u && (op.b >> s) < 4096u) ? 1u : NO_DIRECT;
            }
            return NO_DIRECT;
        case OP_LOAD_IDX:
            if (rb != 0u && d_ok && (ty <= 3u || ty == 7u)) {
                uint s = (ty == 7u) ? 3u : ty;
                uint sub = flags & 7u;
                return (sub == 0u || sub == s) ? (1u + st_w) : NO_DIRECT;
            }
            return NO_DIRECT;
        case OP_STORE_IDX:
            if (rb != 0u && rd != 0u && (ty <= 3u || ty == 7u)) {
                uint s = (ty == 7u) ? 3u : ty;
                uint sub = flags & 7u;
                return (sub == 0u || sub == s) ? 1u : NO_DIRECT;
            }
            return NO_DIRECT;
        case OP_PTRIDX:
            return (rb != 0u && d_ok && ty == 3u && (flags & 7u) <= 4u) ? (1u + st_w) : NO_DIRECT;
        case OP_ICMP_EQ: case OP_ICMP_NE: case OP_ICMP_ULT:
        case OP_ICMP_ULE: case OP_ICMP_SLT: case OP_ICMP_SLE: {
            bool is_signed = uint(op.code) >= OP_ICMP_SLT;
            bool ty_ok = is_signed ? (ty == 2u || ty == 3u) : (ty <= 3u || ty == 7u);
            uint sub = flags & 7u;
            return (d_ok && ty_ok && ((sub == 0u && rb != 0u) || (sub == 1u && op.b < 4096u))) ? (2u + st_w) : NO_DIRECT;
        }
        case OP_JMPNZ: case OP_JMPZ: {
            uint sub = flags & 7u;
            return (ty == 0u && (sub == 0u || sub == 4u)) ? ((sub == 4u) ? 1u : 2u) : NO_DIRECT;
        }
        case OP_JMP_EQ: case OP_JMP_NE: case OP_JMP_ULT:
        case OP_JMP_ULE: case OP_JMP_SLT: case OP_JMP_SLE: {
            bool is_signed = uint(op.code) >= OP_JMP_SLT;
            bool ty_ok = is_signed ? (ty == 2u || ty == 3u) : (ty <= 3u || ty == 7u);
            uint sub = flags & 7u;
            uint base_sub = sub & 3u;
            bool is_short = (sub & 4u) != 0u;
            return (ty_ok && ((base_sub == 0u && rb != 0u) || (base_sub == 1u && op.b < 4096u)))
                ? (is_short ? 2u : 3u)
                : NO_DIRECT;
        }
        case OP_ADDOVF_U: case OP_ADDOVF_S: case OP_SUBOVF_U: case OP_SUBOVF_S:
            if (ty == 2u || ty == 3u) {
                uint sub = flags & 7u;
                if (sub == 0u) {
                    uint s = ty;
                    return (rb != 0u && (op.d & ((1u << s) - 1u)) == 0u && op.d < 4096u - (1u << s)) ? 4u : NO_DIRECT;
                }
                if (sub == 2u) {
                    return (rb != 0u && d_ok) ? (1u + st_w) : NO_DIRECT;
                }
                if (sub == 3u) {
                    return (d_ok && op.b < 4096u) ? (1u + st_w) : NO_DIRECT;
                }
            }
            return NO_DIRECT;
        case OP_SELECT:
            return ((flags & 7u) == 1u && rb != 0u && d_ok && (ty <= 3u || ty == 7u)) ? (2u + st_w) : NO_DIRECT;
        case OP_CALLIND:
            return ((flags & 7u) == 0u && (op.a & 7u) == 0u && (op.a >> 3u) < 4096u) ? 1u : NO_DIRECT;
        default:
            return NO_DIRECT;
    }
}

// Encodes word 0 of a direct-reg op (sole word for `drw == 1`, leading `cmp` for `drw == 2`/`3`, or `adds`/`subs` for `drw == 4`).
// Twin: `direct_reg_word0` in `cpu/tables.rs`.
__attribute__((noinline)) uint direct_reg_word0(Op op) {
    uint flags = uint(op.flags);
    uint ra = cache_reg(unpack_ca(flags));
    uint rb = cache_reg(unpack_cb(flags));
    uint rd = cache_reg(unpack_fd(flags));
    bool wide = (op.ty == 3u || op.ty == 7u);
    uint sf = wide ? (1u << 31u) : 0u;
    switch (uint(op.code)) {
        case OP_COPY:
            if (rd != 0u) {
                return (wide ? 0xAA0003E0u : 0x2A0003E0u) | (ra << 16u) | rd;
            } else {
                uint s = (op.ty == 7u) ? 3u : uint(op.ty);
                return 0x390003E0u | (s << 30u) | ((op.d >> s) << 10u) | ra;
            }
        case OP_ADD:   return 0x0B000000u | sf | (rb << 16u) | (ra << 5u) | rd;
        case OP_SUB:   return 0x4B000000u | sf | (rb << 16u) | (ra << 5u) | rd;
        case OP_MUL:   return 0x1B007C00u | sf | (rb << 16u) | (ra << 5u) | rd;
        case OP_AND:   return 0x0A000000u | sf | (rb << 16u) | (ra << 5u) | rd;
        case OP_OR:    return 0x2A000000u | sf | (rb << 16u) | (ra << 5u) | rd;
        case OP_XOR:   return 0x4A000000u | sf | (rb << 16u) | (ra << 5u) | rd;
        case OP_SHL:   return 0x1AC02000u | sf | (rb << 16u) | (ra << 5u) | rd;
        case OP_LSHR:  return 0x1AC02400u | sf | (rb << 16u) | (ra << 5u) | rd;
        case OP_ASHR:  return 0x1AC02800u | sf | (rb << 16u) | (ra << 5u) | rd;
        case OP_ADDI:  return 0x11000000u | sf | (op.b << 10u) | (ra << 5u) | rd;
        case OP_SUBI:  return 0x51000000u | sf | (op.b << 10u) | (ra << 5u) | rd;
        case OP_ANDI:
        case OP_ORI:
        case OP_XORI: {
            if (op.b == 0u) {
                return (op.code == OP_ANDI)
                    ? (0x2A1F03E0u | sf | rd)
                    : ((wide ? 0xAA0003E0u : 0x2A0003E0u) | (ra << 16u) | rd);
            }
            uint base = (op.code == OP_ANDI)
                ? (wide ? 0x92400000u : 0x12000000u)
                : (op.code == OP_ORI)
                    ? (wide ? 0xB2400000u : 0x32000000u)
                    : (wide ? 0xD2400000u : 0x52000000u);
            if ((op.b & (op.b + 1u)) == 0u) {
                uint imms = popcount(op.b) - 1u;
                return base | (imms << 10u) | (ra << 5u) | rd;
            }
            uint width = wide ? 64u : 32u;
            uint immr = (width - ctz(op.b)) & (width - 1u);
            return base | (immr << 16u) | (ra << 5u) | rd;
        }
        case OP_SHLI: {
            uint width = wide ? 64u : 32u;
            uint immr = (width - op.b) & (width - 1u);
            uint imms = width - 1u - op.b;
            return (wide ? 0xD3400000u : 0x53000000u) | (immr << 16u) | (imms << 10u) | (ra << 5u) | rd;
        }
        case OP_LSHRI: {
            uint imms = wide ? 63u : 31u;
            return (wide ? 0xD3400000u : 0x53000000u) | (op.b << 16u) | (imms << 10u) | (ra << 5u) | rd;
        }
        case OP_ASHRI: {
            uint imms = wide ? 63u : 31u;
            return (wide ? 0x93400000u : 0x13000000u) | (op.b << 16u) | (imms << 10u) | (ra << 5u) | rd;
        }
        case OP_NEG:
            return 0x4B0003E0u | sf | (ra << 16u) | rd;
        case OP_NOT:
            return 0x2A2003E0u | sf | (ra << 16u) | rd;
        case OP_ZEXT: {
            uint sub = flags & 7u;
            if (sub == 0u) return 0x53001C00u | (ra << 5u) | rd;
            if (sub == 1u) return 0x53003C00u | (ra << 5u) | rd;
            return 0x2A0003E0u | (ra << 16u) | rd;
        }
        case OP_SEXT: {
            uint sub = flags & 7u;
            if (wide) {
                uint imms = (sub == 0u) ? 7u : (sub == 1u) ? 15u : 31u;
                return 0x93400000u | (imms << 10u) | (ra << 5u) | rd;
            }
            uint imms = (sub == 0u) ? 7u : 15u;
            return 0x13000000u | (imms << 10u) | (ra << 5u) | rd;
        }
        case OP_TRUNC:
            if (op.ty == 0u) return 0x53001C00u | (ra << 5u) | rd;
            if (op.ty == 1u) return 0x53003C00u | (ra << 5u) | rd;
            if (op.ty == 2u) return 0x2A0003E0u | (ra << 16u) | rd;
            return 0xAA0003E0u | (ra << 16u) | rd;
        case OP_LOAD: {
            uint s = (op.ty == 7u) ? 3u : uint(op.ty);
            return 0x39400000u | (s << 30u) | ((op.b >> s) << 10u) | (ra << 5u) | rd;
        }
        case OP_STORE: {
            uint s = (op.ty == 7u) ? 3u : uint(op.ty);
            return 0x39000000u | (s << 30u) | ((op.b >> s) << 10u) | (rb << 5u) | ra;
        }
        case OP_LOAD_IDX: {
            uint s = (op.ty == 7u) ? 3u : uint(op.ty);
            uint scaled = ((flags & 7u) != 0u) ? 1u : 0u;
            return 0x38606800u | (s << 30u) | (rb << 16u) | (scaled << 12u) | (ra << 5u) | rd;
        }
        case OP_STORE_IDX: {
            uint s = (op.ty == 7u) ? 3u : uint(op.ty);
            uint scaled = ((flags & 7u) != 0u) ? 1u : 0u;
            return 0x38206800u | (s << 30u) | (rd << 16u) | (scaled << 12u) | (rb << 5u) | ra;
        }
        case OP_FRAMEADDR:
            return 0x910003E0u | (op.a << 10u) | rd;
        case OP_PARAMADDR:
            return 0x910003A0u | (op.a << 10u) | rd;
        case OP_PTRIDX:
            return 0x8B000000u | (rb << 16u) | ((flags & 7u) << 10u) | (ra << 5u) | rd;
        case OP_SELECT:
            return 0x7100001Fu | (ra << 5u);
        case OP_CALLIND:
            return 0xD63F0000u | (ra << 5u);
        case OP_JMPNZ:
            return ((flags & 7u) == 4u) ? (0x35000000u | ra) : (0x34000040u | ra);
        case OP_JMPZ:
            return ((flags & 7u) == 4u) ? (0x34000000u | ra) : (0x35000040u | ra);
        case OP_ICMP_EQ: case OP_ICMP_NE: case OP_ICMP_ULT:
        case OP_ICMP_ULE: case OP_ICMP_SLT: case OP_ICMP_SLE:
        case OP_JMP_EQ: case OP_JMP_NE: case OP_JMP_ULT:
        case OP_JMP_ULE: case OP_JMP_SLT: case OP_JMP_SLE:
            return ((flags & 3u) == 0u)
                ? (0x6B00001Fu | sf | (rb << 16u) | (ra << 5u))
                : (0x7100001Fu | sf | (op.b << 10u) | (ra << 5u));
        case OP_ADDOVF_U: case OP_ADDOVF_S: {
            uint sub = flags & 7u;
            if (sub == 0u) return 0x2B000000u | sf | (rb << 16u) | (ra << 5u);
            if (sub == 2u) return 0x2B000000u | sf | (rb << 16u) | (ra << 5u) | rd;
            return 0x31000000u | sf | (op.b << 10u) | (ra << 5u) | rd;
        }
        case OP_SUBOVF_U: case OP_SUBOVF_S: {
            uint sub = flags & 7u;
            if (sub == 0u) return 0x6B000000u | sf | (rb << 16u) | (ra << 5u);
            if (sub == 2u) return 0x6B000000u | sf | (rb << 16u) | (ra << 5u) | rd;
            return 0x71000000u | sf | (op.b << 10u) | (ra << 5u) | rd;
        }
        default:
            return 0u;
    }
}

// Inverted condition code for `OP_ICMP_EQ..=OP_ICMP_SLE` and `OP_JMP_EQ..=OP_JMP_SLE` (twin: `direct_reg_inv_cond`).
inline uint direct_reg_inv_cond(uchar code) {
    uint k = (uint(code) >= OP_JMP_EQ) ? (uint(code) - OP_JMP_EQ) : (uint(code) - OP_ICMP_EQ);
    return (k == 0u) ? 1u
         : (k == 1u) ? 0u
         : (k == 2u) ? 2u
         : (k == 3u) ? 8u
         : (k == 4u) ? 10u : 12u;
}

// `cset w{rd}, <cond>` word for 2-word direct-reg `OP_ICMP_EQ..=OP_ICMP_SLE` (twin: `direct_reg_icmp_cset`).
inline uint direct_reg_icmp_cset(Op op) {
    uint rd = cache_reg(unpack_fd(uint(op.flags)));
    return 0x1A9F07E0u | (direct_reg_inv_cond(op.code) << 12u) | rd;
}

// `csel r{rd}, r{rb}, zr, ne` word for 2/3-word direct-reg `OP_SELECT sub=1` (twin: `direct_reg_select_csel`).
inline uint direct_reg_select_csel(Op op) {
    uint rb = cache_reg(unpack_cb(uint(op.flags)));
    uint rd = cache_reg(unpack_fd(uint(op.flags)));
    uint sf = (op.ty == 3u || op.ty == 7u) ? (1u << 31u) : 0u;
    return 0x1A9F1000u | sf | (rb << 5u) | rd;
}

// Inverted `b.<cond> .+8` word for 3-word direct-reg `OP_JMP_EQ..=OP_JMP_SLE` (twin: `direct_reg_jmp_bcond`).
inline uint direct_reg_jmp_bcond(uchar code) {
    return 0x54000040u | direct_reg_inv_cond(code);
}

// Direct `b.<cond> #0` template for 2-word short `K_B19` direct-reg `OP_JMP_EQ..=OP_JMP_SLE` (twin: `direct_reg_jmp_bcond_short`).
inline uint direct_reg_jmp_bcond_short(uchar code) {
    return 0x54000000u | (direct_reg_inv_cond(code) ^ 1u);
}

// `cset w3, <ovf>` word for 4-word direct-reg `OP_ADDOVF_*`/`OP_SUBOVF_*` (twin: `direct_reg_ovf_cset`).
inline uint direct_reg_ovf_cset(uchar code) {
    return (code == OP_ADDOVF_U) ? 0x1A9F37E3u
         : (code == OP_SUBOVF_U) ? 0x1A9F27E3u : 0x1A9F77E3u;
}

inline uint blob_lut(device const uint* blob, uint idx) {
    uint v = blob[blob[2] + (idx >> 1)];
    return (idx & 1u) ? (v >> 16) : (v & 0xFFFFu);
}

inline uint stencil_id(device const uint* blob, Op op) {
    uint code = op.code;
    uint sub = op.flags & 7u;
    uint rule = (blob[blob[6] + (code >> 2)] >> ((code & 3u) * 8u)) & 0xFFu;
    if (rule == RULE_B12) sub = (op.b >= 4096u) ? 1u : 0u;
    else if (code == OP_PROLOGUE && sub == 0u && op.a < 4096u) sub = (op.a == 0u) ? 3u : 2u;
    else if (code == OP_FRAMEADDR && sub == 0u && op.a < 4096u) sub = 2u;
    return blob_lut(blob, ((code * 8u) + op.ty) * 8u + sub);
}

inline uint stencil_words(device const uint* blob, uint id) {
    return (blob[blob[3] + 2u * id] >> 16) & 0xFFu;
}

__attribute__((noinline)) uint copyn_fast_kind(Op op) {
    if (op.code != OP_COPYN || op.a >= 4096u || op.d >= 4096u) return 0u;
    if (op.b == 1u) return 7u;
    if (op.b == 2u && (op.a & 1u) == 0u && (op.d & 1u) == 0u) return 8u;
    if (op.b == 3u && (op.a & 1u) == 0u && (op.d & 1u) == 0u && op.a <= 4092u && op.d <= 4092u) return 9u;
    if (op.b == 4u && (op.a & 3u) == 0u && (op.d & 3u) == 0u) return 1u;
    if (op.b == 8u && (op.a & 7u) == 0u && (op.d & 7u) == 0u) return 2u;
    if (op.b == 12u && (op.a & 7u) == 0u && (op.d & 7u) == 0u && op.a <= 4088u && op.d <= 4088u) return 10u;
    if (op.b == 16u) {
        if ((op.a & 15u) == 0u && (op.d & 15u) == 0u) return 3u;
        if ((op.a & 7u) == 0u && (op.d & 7u) == 0u && op.a <= 504u && op.d <= 504u) return 4u;
    }
    if (op.b == 24u && (op.a & 7u) == 0u && (op.d & 7u) == 0u && op.a <= 504u && op.d <= 504u) return 5u;
    if (op.b == 32u) {
        if ((op.a & 15u) == 0u && (op.d & 15u) == 0u && op.a <= 1008u && op.d <= 1008u) return 6u;
        if ((op.a & 7u) == 0u && (op.d & 7u) == 0u && op.a <= 488u && op.d <= 488u) return 11u;
    }
    return 0u;
}

// Exact word count emitted by CopyN / Memcpy (unrolled < 128 B, compact 4-insn loop >= 128 B, 16 B q0 tail; twin: `copy_words`).
inline uint copy_words(uint n) {
    uint q32 = n >> 5;
    uint has16 = (n >> 4) & 1u;
    uint tail = ((n >> 3) & 1u) + ((n >> 2) & 1u) + ((n >> 1) & 1u) + (n & 1u);
    uint body = (q32 >= 4u) ? (5u + ((q32 >= 65536u) ? 1u : 0u)) : (2u * q32);
    return 2u + body + 2u * (has16 + tail);
}

inline ulong const_value(Op op) {
    ulong v = ulong(op.a) | (ulong(op.b) << 32);
    switch (op.ty) {
        case 0: return v & 0xFFul;
        case 1: return v & 0xFFFFul;
        case 2: case 5: return v & 0xFFFFFFFFul;
        default: return v;
    }
}

// Whether `OP_CONST 0` emits a single `str{b,h,} wzr/xzr, [sp, #d]` (twin: `const_zero_store` in `cpu/tables.rs`).
inline bool const_zero_store(Op op) {
    uint flags = uint(op.flags);
    return op.code == OP_CONST && const_value(op) == 0ul && const_direct_reg(op) == 0u
        && cache_reg(unpack_fd(flags)) == 0u && !has_dead_d(flags);
}

// Materialization plan: `neg` selects movn, `first` is the chunk emitted by movz/movn, `count` is the number of
// move-wide instructions (the rest are movk).
__attribute__((always_inline)) inline void const_plan(Op op, thread uint& count, thread bool& neg, thread bool& wide) {
    ulong v = const_value(op);
    wide = (op.ty == 3u || op.ty == 6u || op.ty == 7u);
    uint nch = wide ? 4u : 2u;
    uint nz = 0u, nf = 0u;
    for (uint k = 0; k < nch; k++) {
        uint c = uint((v >> (16u * k)) & 0xFFFFul);
        nz += (c != 0u) ? 1u : 0u;
        nf += (c != 0xFFFFu) ? 1u : 0u;
    }
    neg = nf < nz;
    count = max(neg ? nf : nz, 1u);
}

inline uint op_words(device const uint* blob, Op op) {
    if (op.code == OP_CONST) {
        uint count; bool neg, wide;
        const_plan(op, count, neg, wide);
        return count + 1u;
    }
    if (op.code == OP_COPYN || op.code == OP_MEMCPY) {
        uint fk = copyn_fast_kind(op);
        return (fk == 0u) ? copy_words(op.b) : ((fk == 5u || fk == 9u || fk == 10u || fk == 11u) ? 4u : 2u);
    }
    if (op.code == OP_RAW_A64) return op.b;
    uint id = stencil_id(blob, op);
    return (id == NO_STENCIL) ? 0u : stencil_words(blob, id);
}

// Store-to-load forwarding kind: 0 none, 1 byte-clean `strb w0`, 2 half-clean `strh w0`, 3 zero-ext `str w0`,
// 4 `str x0`, 5 `str s0`, 6 `str d0`.
inline uint fwd_scale(uint kind) {
    return (kind <= 4u) ? (kind - 1u) : (kind - 3u);
}

__attribute__((noinline)) uint op_prod_kind_ex(device const uint* blob, Op op, bool for_fwd) {
    if (op.code == OP_CONST) {
        if (const_direct_reg(op) != 0u) return 0u;
        if (for_fwd && const_zero_store(op)) return 0u;
        if (op.ty == 0u) return 1u;
        if (op.ty == 1u) return 2u;
        if (op.ty == 2u || op.ty == 5u) return 3u;
        if (op.ty == 3u || op.ty == 6u || op.ty == 7u) return 4u;
        return 0u;
    }
    if (op.code == OP_COPYN || op.code == OP_MEMCPY || op.code == OP_RAW_A64) return 0u;
    if (op.code == OP_RETVAL && (uint(op.flags) & 7u) != 0u) return 0u;
    uint id = stencil_id(blob, op);
    if (id == NO_STENCIL || direct_reg_words(op, id) != NO_DIRECT) return 0u;
    uint info1 = blob[blob[3] + 2u * id + 1u];
    if (for_fwd && cache_reg(unpack_fd(uint(op.flags))) != 0u && ((info1 >> 29u) & 1u) != 0u) {
        return 0u;
    }
    return (info1 >> 16) & 7u;
}

inline uint op_prod_kind(device const uint* blob, Op op) {
    return op_prod_kind_ex(blob, op, true);
}

inline uint patch_ra_reg(Op op, uint info1) {
    if (((info1 >> 30u) & 1u) == 0u) return 0u;
    uint ra = cache_reg(unpack_ca(uint(op.flags)));
    if (ra == 0u) return 0u;
    uint cons = (info1 >> 19u) & 7u;
    if (cons < 1u || cons > 4u) return 0u;
    uint s = (cons <= 4u) ? (cons - 1u) : (cons - 3u);
    return ((op.a & ((1u << s) - 1u)) == 0u && (op.a >> s) < 4096u) ? ra : 0u;
}

inline uint patch_rb_reg(Op op, uint info1) {
    if (((info1 >> 31u) & 1u) == 0u) return 0u;
    uint rb = cache_reg(unpack_cb(uint(op.flags)));
    if (rb == 0u) return 0u;
    uint cons_b = (info1 >> 22u) & 7u;
    if (cons_b < 1u || cons_b > 4u) return 0u;
    uint s = (cons_b <= 4u) ? (cons_b - 1u) : (cons_b - 3u);
    return ((op.b & ((1u << s) - 1u)) == 0u && (op.b >> s) < 4096u) ? rb : 0u;
}

inline bool can_forward_ovf_w3(Op prev, Op curr) {
    return prev.code >= OP_ADDOVF_U && prev.code <= OP_MULOVF_S
        && (uint(prev.flags) & 7u) == 0u
        && prev.ty <= 3u
        && (curr.code == OP_JMPNZ || curr.code == OP_JMPZ)
        && curr.ty == 0u
        && cache_reg(unpack_ca(uint(curr.flags))) == 0u
        && curr.a < 4096u
        && curr.a == prev.d + (1u << uint(prev.ty));
}

inline uint can_forward_memcpy_mask(uint prod, Op prev, Op curr) {
    if (curr.code != OP_MEMCPY || prod != 4u
        || (curr.d & 7u) != 0u || (curr.a & 7u) != 0u
        || curr.d >= 32768u || curr.a >= 32768u) return 0u;
    return ((prev.d == curr.d) ? 1u : 0u) | ((prev.d == curr.a) ? 2u : 0u);
}

inline bool can_forward_p(uint prod, uint info1, Op prev, Op curr) {
    if (patch_ra_reg(curr, info1) != 0u) return false;
    uint cons = (info1 >> 19) & 7u;
    if (cons == 0u || prod != cons || prev.d != curr.a) return false;
    uint s = fwd_scale(cons);
    return (curr.a & ((1u << s) - 1u)) == 0u && (curr.a >> s) < 4096u;
}

__attribute__((noinline)) uint arg_fwd_mov_p(uint prod, Op prev, Op curr) {
    if (prod == 0u || prev.d != curr.a || cache_reg(unpack_ca(uint(curr.flags))) != 0u) return 0u;
    if (curr.code == OP_ARG && (curr.ty <= 3u || curr.ty == 7u)) {
        uint k = uint(curr.flags) & 7u;
        if (k == 0u) return 0u;
        uint want = (curr.ty == 7u) ? 4u : (uint(curr.ty) + 1u);
        if (prod != want) return 0u;
        uint s = want - 1u;
        if ((curr.a & ((1u << s) - 1u)) == 0u && (curr.a >> s) < 4096u) {
            return ((want == 4u) ? 0xAA0003E0u : 0x2A0003E0u) | k;
        }
    } else if (curr.code == OP_ARGS && curr.ty == 7u && (uint(curr.flags) & 7u) == 0u
               && prod == 4u && (curr.a & 7u) == 0u && (curr.a >> 3u) < 4096u) {
        return 0xAA0003E8u;
    }
    return 0u;
}

__attribute__((noinline)) uint forward_b_mov_p(uint prod, uint info1, Op prev, Op curr) {
    if (skip_x9_base_reg(curr) != 0u || patch_ra_reg(curr, info1) != 0u || patch_rb_reg(curr, info1) != 0u) return 0u;
    uint cons_b = (info1 >> 22) & 7u;
    if (cons_b == 0u) return arg_fwd_mov_p(prod, prev, curr);
    if (prod != cons_b || prev.d != curr.b || curr.a == curr.b) return 0u;
    uint s = fwd_scale(cons_b);
    if ((curr.b & ((1u << s) - 1u)) != 0u || (curr.b >> s) >= 4096u) return 0u;
    if (cons_b <= 3u) return 0x2A0003E1u;
    if (cons_b == 4u) return 0xAA0003E1u;
    return (cons_b == 5u) ? 0x1E204001u : 0x1E604001u;
}

inline bool can_forward_x9_p(uint prod, uint info1, Op prev, Op curr) {
    if (prod != 4u || skip_x9_base_reg(curr) != 0u) return false;
    uint cx9 = (info1 >> 25) & 3u;
    if (cx9 == 0u) return false;
    uint slot = (cx9 == 2u) ? curr.d : curr.a;
    return prev.d == slot && (slot & 7u) == 0u && (slot >> 3) < 4096u;
}

inline uint store_val_kind(uchar ty) {
    if (ty == 0u) return 1u;
    if (ty == 1u) return 2u;
    if (ty == 2u || ty == 5u) return 3u;
    if (ty == 3u || ty == 6u || ty == 7u) return 4u;
    return 0u;
}

inline uint store_val_cache_reg(Op op) {
    if ((op.code == OP_STORE || op.code == OP_STORE_IDX) && (op.ty <= 3u || op.ty == 7u)) {
        uint ra = cache_reg(unpack_ca(uint(op.flags)));
        uint s = (op.ty == 7u) ? 3u : uint(op.ty);
        return (ra != 0u && (op.a & ((1u << s) - 1u)) == 0u && (op.a >> s) < 4096u) ? ra : 0u;
    }
    return 0u;
}

inline uint load_idx_cache_reg(Op op) {
    if (op.code == OP_LOAD_IDX && op.ty != 4u) {
        uint rb = cache_reg(unpack_cb(uint(op.flags)));
        return (rb != 0u && (op.b & 7u) == 0u && (op.b >> 3u) < 4096u) ? rb : 0u;
    }
    return 0u;
}

inline uint store_idx_cache_reg(Op op) {
    if (op.code == OP_STORE_IDX && op.ty != 4u) {
        uint ri = cache_reg(unpack_fd(uint(op.flags)));
        return (ri != 0u && (op.b & 7u) == 0u && (op.b >> 3u) < 4096u) ? ri : 0u;
    }
    return 0u;
}

inline bool can_fwd_x9_direct(Op op) {
    return (op.code == OP_LOAD || op.code == OP_LOAD_IDX || op.code == OP_STORE || op.code == OP_STORE_IDX)
        && op.ty != 4u;
}

inline bool can_forward_store_val_p(uint prod, Op prev, Op curr) {
    if (curr.code != OP_STORE || skip_x9_base_reg(curr) == 0u || store_val_cache_reg(curr) != 0u) return false;
    uint vk = store_val_kind(curr.ty);
    if (vk == 0u || prod != vk || prev.d != curr.a) return false;
    uint s = fwd_scale(vk);
    return (curr.a & ((1u << s) - 1u)) == 0u && (curr.a >> s) < 4096u;
}

// Trailing dead-store elision: whether `curr` can omit its final `str r0, [sp, #d]` because `next` immediately
// consumes `r0` via `can_forward` (and either tears down the frame `ow == 3`, overwrites `[sp, #d]` with >= width,
// or `curr` carries `FLAG_DEAD_D = 0x8000`), OR `curr` carries `FLAG_DEAD_D` and `next` consumes `r0` via
// `forward_b_mov`, `can_forward_x9`, `can_forward_store_val`, or `can_forward_memcpy_mask` (twin: `Tables::can_skip_store`).
__attribute__((noinline)) bool can_skip_store(device const uint* blob, Op curr, Op next) {
    if (next.code == OP_CONST || next.code == OP_COPYN) return false;
    uint prod = op_prod_kind(blob, curr);
    if (prod == 0u) return false;
    if (next.code == OP_MEMCPY) {
        return has_dead_d(uint(curr.flags)) && can_forward_memcpy_mask(prod, curr, next) != 0u;
    }
    uint next_id = stencil_id(blob, next);
    if (next_id == NO_STENCIL || direct_reg_words(next, next_id) != NO_DIRECT) return false;
    uint info1 = blob[blob[3] + 2u * next_id + 1u];
    bool dead_d = has_dead_d(uint(curr.flags));
    if (can_forward_p(prod, info1, curr, next)) {
        if (dead_d) {
            uint cons_b = (info1 >> 22) & 7u;
            if (cons_b == 0u) return true;
            ulong sz = 1ul << fwd_scale(cons_b);
            ulong nb = ulong(next.b), cd = ulong(curr.d);
            return nb + sz <= cd || nb >= cd + sz;
        }
        uint ow = (info1 >> 27) & 3u;
        if (ow == 0u) return false;
        if (ow == 3u) return true;
        if (next.d != curr.d) return false;
        if (ow == 1u) return true;
        uint cons = (info1 >> 19) & 7u;
        ulong sz = 1ul << fwd_scale(cons);
        ulong nb = ulong(next.b), cd = ulong(curr.d);
        return nb + sz <= cd || nb >= cd + sz;
    }
    if (!dead_d) return false;
    if (can_forward_store_val_p(prod, curr, next)) return true;
    if (forward_b_mov_p(prod, info1, curr, next) != 0u) {
        uint cons_b = (info1 >> 22) & 7u;
        if (cons_b == 0u) return true;
        ulong sz = 1ul << fwd_scale(cons_b);
        ulong na_sz = (((info1 >> 25) & 3u) == 3u) ? 8ul : sz;
        ulong na = ulong(next.a), cd = ulong(curr.d);
        return na + na_sz <= cd || na >= cd + sz;
    }
    if (can_forward_x9_p(prod, info1, curr, next)) {
        uint cx9 = (info1 >> 25) & 3u;
        if (cx9 == 1u) return true;
        ulong cd = ulong(curr.d);
        if (cx9 == 2u) {
            ulong na = ulong(next.a);
            if (na + 16ul > cd && na < cd + 8ul) return false;
            if (next.code == OP_STORE_IDX) {
                ulong nb = ulong(next.b);
                if (nb + 8ul > cd && nb < cd + 8ul) return false;
            }
            return true;
        }
        ulong nb = ulong(next.b);
        return nb + 32ul <= cd || nb >= cd + 8ul;
    }
    return false;
}

// Register-cache mirror word `mov/uxtb/uxth r{rd}, r{src}` when `op` has a valid `unpack_fd` (`x12..x15` / `x19..x26`)
// and is a GPR `OP_PARAM` (`sub = 0..=7`), GPR `OP_RETVAL` (`sub = 0` for `TY_I8..=TY_I64|TY_PTR`, `sub = 1..=3` for
// `TY_I64` `x1..=x3`), or produces a clean GPR scalar (`op_prod_kind` in `1..=4`), else `0` (twin: `Tables::fill_d_mov`).
__attribute__((noinline)) uint fill_d_mov(device const uint* blob, Op op) {
    uint rd = cache_reg(unpack_fd(uint(op.flags)));
    if (rd == 0u || op.code == OP_STORE_IDX) return 0u;
    if (op.code == OP_PARAM || op.code == OP_RETVAL) {
        uint src = uint(op.flags) & 7u;
        if (op.code == OP_RETVAL) {
            if (src >= 1u && src <= 3u) return (op.ty == 3u) ? (0xAA0003E0u | (src << 16u) | rd) : 0u;
            if (src != 0u) return 0u;
        }
        if (op.ty == 0u) return 0x53001C00u | (src << 5u) | rd;       // uxtb w{rd}, w{src}
        if (op.ty == 1u) return 0x53003C00u | (src << 5u) | rd;       // uxth w{rd}, w{src}
        if (op.ty == 2u) return 0x2A0003E0u | (src << 16u) | rd;      // mov  w{rd}, w{src}
        if (op.ty == 3u || op.ty == 7u) return 0xAA0003E0u | (src << 16u) | rd; // mov x{rd}, x{src}
        return 0u;
    }
    uint prod = op_prod_kind_ex(blob, op, false);
    if (prod < 1u || prod > 4u) return 0u;
    return ((prod == 4u) ? 0xAA0003E0u : 0x2A0003E0u) | rd;
}

// Zero-word-delta `x12..x15` / `x19..x26` register-cache operand replacements for a stencil op: returns
// `uint3(rep_w0, rep_w1, rep_w2)` replacing word 0 / word 1 / word 2 `ldr` with `mov` when `unpack_ca` / `unpack_cb`
// / `unpack_fd` (`OP_STORE_IDX` index `op.b`) maps to a valid cache register and the replaced slot is aligned and in
// direct reach (twin: `Tables::cache_replacements`).
__attribute__((noinline)) uint3 cache_replacements(Op op, uint info1) {
    uint flags = uint(op.flags);
    uint ra = cache_reg(unpack_ca(flags));
    uint rb = cache_reg(unpack_cb(flags));
    uint cons = (info1 >> 19u) & 7u;
    uint cons_b = (info1 >> 22u) & 7u;
    uint cons_x9 = (info1 >> 25u) & 3u;
    uint rep_w0 = 0u;
    if (ra != 0u) {
        if (cons >= 1u && cons <= 4u) {
            uint s = fwd_scale(cons);
            if ((op.a & ((1u << s) - 1u)) == 0u && (op.a >> s) < 4096u) {
                rep_w0 = ((cons == 4u) ? 0xAA0003E0u : 0x2A0003E0u) | (ra << 16u);
            }
        } else if (cons_x9 == 1u || cons_x9 == 3u) {
            if ((op.a & 7u) == 0u && (op.a >> 3u) < 4096u) {
                rep_w0 = 0xAA0003E9u | (ra << 16u);
            }
        } else if (op.code == OP_ARG && (op.ty <= 3u || op.ty == 7u)) {
            uint s = (op.ty == 3u || op.ty == 7u) ? 3u : uint(op.ty);
            if ((op.a & ((1u << s) - 1u)) == 0u && (op.a >> s) < 4096u) {
                rep_w0 = ((s == 3u) ? 0xAA0003E0u : 0x2A0003E0u) | (ra << 16u) | (flags & 7u);
            }
        } else if (op.code == OP_ARGS) {
            if (op.ty == 7u && (flags & 7u) == 0u && (op.a & 7u) == 0u && (op.a >> 3u) < 4096u) {
                rep_w0 = 0xAA0003E8u | (ra << 16u);
            } else if (op.ty == 0u && op.a < 4096u) {
                rep_w0 = 0x13001C00u | (ra << 5u) | (flags & 7u);
            } else if (op.ty == 1u && (op.a & 1u) == 0u && (op.a >> 1u) < 4096u) {
                rep_w0 = 0x13003C00u | (ra << 5u) | (flags & 7u);
            }
        }
    }
    if (rep_w0 == 0u && rb != 0u && cons_x9 == 2u) {
        if ((op.d & 7u) == 0u && (op.d >> 3u) < 4096u) {
            rep_w0 = 0xAA0003E9u | (rb << 16u);
        }
    }
    uint rep_w1 = 0u;
    if (rb != 0u && cons_b >= 1u && cons_b <= 4u) {
        uint s = fwd_scale(cons_b);
        if ((op.b & ((1u << s) - 1u)) == 0u && (op.b >> s) < 4096u) {
            rep_w1 = ((cons_b == 4u) ? 0xAA0003E1u : 0x2A0003E1u) | (rb << 16u);
        }
    } else if (ra != 0u && (op.code == OP_STORE || op.code == OP_ATOMIC_STORE || op.code == OP_STORE_IDX) && (op.ty <= 3u || op.ty == 7u)) {
        uint s = (op.ty == 3u || op.ty == 7u) ? 3u : uint(op.ty);
        if ((op.a & ((1u << s) - 1u)) == 0u && (op.a >> s) < 4096u) {
            rep_w1 = ((s == 3u) ? 0xAA0003E0u : 0x2A0003E0u) | (ra << 16u);
        }
    }
    uint rep_w2 = 0u;
    if (op.code == OP_STORE_IDX) {
        uint ri = cache_reg(unpack_fd(flags));
        if (ri != 0u && (op.b & 7u) == 0u && (op.b >> 3u) < 4096u) {
            rep_w2 = 0xAA0003F0u | (ri << 16u);
        }
    }
    return uint3(rep_w0, rep_w1, rep_w2);
}
