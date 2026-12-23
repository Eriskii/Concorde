#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Legacy 8-Op Scalar Evaluator (`superopt_eval_batch`, kept 100% intact)
// ============================================================================

struct GpuInst {
    uint word0;
    uint imm;
};

struct GpuCand {
    uint header;
    uint pad;
    GpuInst insts[8];
};

struct GpuVecs {
    uint width;
    uint n_vecs;
    uint n_inputs;
    uint pad;
    ulong mask;
    ulong sign_bit;
    ulong consts[4];
    ulong inputs[64][4];
    ulong expected[64];
};

static inline long sext_i64(ulong v, uint bits) {
    uint sh = 64u - bits;
    return as_type<long>(v << sh) >> (int)sh;
}

static inline ulong bswap64(ulong x) {
    return ((x & 0x00000000000000FFul) << 56) |
           ((x & 0x000000000000FF00ul) << 40) |
           ((x & 0x0000000000FF0000ul) << 24) |
           ((x & 0x00000000FF000000ul) << 8)  |
           ((x & 0x000000FF00000000ul) >> 8)  |
           ((x & 0x0000FF0000000000ul) >> 24) |
           ((x & 0x00FF000000000000ul) >> 40) |
           ((x & 0xFF00000000000000ul) >> 56);
}

static inline ulong eval_one_inst(GpuInst inst, thread const ulong* regs, constant GpuVecs& vecs) {
    uint op = inst.word0 & 0xFFu;
    uint a  = (inst.word0 >> 8) & 0xFFu;
    uint b  = (inst.word0 >> 16) & 0xFFu;
    uint c  = (inst.word0 >> 24) & 0xFFu;
    uint bits = vecs.width;
    uint sm = bits - 1u;
    ulong mask = vecs.mask;

    ulong ra = (a < 12u) ? (regs[a] & mask) : 0ul;
    ulong rb = (b < 12u) ? (regs[b] & mask) : 0ul;
    ulong rc = (c < 12u) ? (regs[c] & mask) : 0ul;
    ulong imm = (op == 46u)
        ? (vecs.consts[inst.imm & 3u] & mask)
        : (as_type<ulong>((long)(int)inst.imm) & mask);

    ulong res = 0ul;
    switch (op) {
        case 0u:  res = 0ul; break;                                   // NOP
        case 1u:  res = imm; break;                                   // CONST
        case 46u: res = imm; break;                                   // CONST_POOL
        case 2u:  res = ra; break;                                    // COPY
        case 3u:  res = ra + rb; break;                               // ADD
        case 4u:  res = ra - rb; break;                               // SUB
        case 5u:  res = ra * rb; break;                               // MUL
        case 6u:  res = ra & rb; break;                               // AND
        case 7u:  res = ra | rb; break;                               // OR
        case 8u:  res = ra ^ rb; break;                               // XOR
        case 9u:  res = ra & ~rb; break;                              // BIC
        case 10u: res = ra | ~rb; break;                              // ORN
        case 11u: res = ra ^ ~rb; break;                              // EON
        case 12u: res = ra << ((uint)rb & sm); break;                 // LSL
        case 13u: res = ra >> ((uint)rb & sm); break;                 // LSR
        case 14u: res = as_type<ulong>(sext_i64(ra, bits) >> (int)((uint)rb & sm)); break; // ASR
        case 15u: {                                                   // ROR
            uint s = (uint)rb & sm;
            res = (s == 0u) ? ra : ((ra >> s) | (ra << (bits - s)));
            break;
        }
        case 16u: res = 0ul - ra; break;                              // NEG
        case 17u: res = ~ra; break;                                   // MVN
        case 18u: res = (ra == 0ul) ? (ulong)bits : (clz(ra) - (ulong)(64u - bits)); break; // CLZ
        case 19u: res = reverse_bits(ra) >> (64u - bits); break;      // RBIT
        case 20u: {                                                   // REV
            if (bits == 8u) {
                res = ra;
            } else if (bits == 16u) {
                res = ((ra & 0xFFul) << 8) | ((ra >> 8) & 0xFFul);
            } else if (bits == 32u) {
                res = ((ra & 0xFFul) << 24) | ((ra & 0xFF00ul) << 8) |
                      ((ra >> 8) & 0xFF00ul) | ((ra >> 24) & 0xFFul);
            } else {
                res = bswap64(ra);
            }
            break;
        }
        case 21u: res = rc + ra * rb; break;                          // MADD
        case 22u: res = rc - ra * rb; break;                          // MSUB
        case 23u: res = (ra == rb) ? 1ul : 0ul; break;                // CMP_EQ
        case 24u: res = (ra != rb) ? 1ul : 0ul; break;                // CMP_NE
        case 25u: res = (sext_i64(ra, bits) < sext_i64(rb, bits)) ? 1ul : 0ul; break; // CMP_SLT
        case 26u: res = (ra < rb) ? 1ul : 0ul; break;                 // CMP_ULT
        case 27u: res = (sext_i64(ra, bits) <= sext_i64(rb, bits)) ? 1ul : 0ul; break; // CMP_SLE
        case 28u: res = (ra <= rb) ? 1ul : 0ul; break;                // CMP_ULE
        case 29u: res = (ra != 0ul) ? rb : rc; break;                 // CSEL
        case 30u: res = (ra != 0ul) ? rb : (rc + 1ul); break;         // CSINC
        case 31u: res = (ra != 0ul) ? rb : (~rc); break;              // CSINV
        case 32u: res = (ra != 0ul) ? rb : (0ul - rc); break;         // CSNEG
        case 33u: res = ra + imm; break;                              // ADD_IMM
        case 34u: res = ra - imm; break;                              // SUB_IMM
        case 35u: res = ra & imm; break;                              // AND_IMM
        case 36u: res = ra | imm; break;                              // OR_IMM
        case 37u: res = ra ^ imm; break;                              // XOR_IMM
        case 38u: res = ra << (inst.imm & sm); break;                 // LSL_IMM
        case 39u: res = ra >> (inst.imm & sm); break;                 // LSR_IMM
        case 40u: res = as_type<ulong>(sext_i64(ra, bits) >> (int)(inst.imm & sm)); break; // ASR_IMM
        case 41u: {                                                   // ROR_IMM
            uint s = inst.imm & sm;
            res = (s == 0u) ? ra : ((ra >> s) | (ra << (bits - s)));
            break;
        }
        case 42u: {                                                   // UBFX
            uint lsb = min(b, bits - 1u);
            uint fw = clamp(c, 1u, bits - lsb);
            ulong fmask = (fw == 64u) ? ~0ul : ((1ul << fw) - 1ul);
            res = (ra >> lsb) & fmask;
            break;
        }
        case 43u: {                                                   // SBFX
            uint lsb = min(b, bits - 1u);
            uint fw = clamp(c, 1u, bits - lsb);
            uint sh = 64u - fw;
            res = as_type<ulong>(as_type<long>((ra >> lsb) << sh) >> (int)sh);
            break;
        }
        case 44u: res = (sext_i64(ra, bits) >= 0l) ? 1ul : 0ul; break; // CMP_SGE0
        case 45u: res = (ra == 0ul) ? 1ul : 0ul; break;                // CMP_EQ0
        case 47u: res = ra + (rb << (c & sm)); break;                  // ADD_LSL
        case 48u: res = ra + (rb >> (c & sm)); break;                  // ADD_LSR
        case 49u: res = ra - (rb << (c & sm)); break;                  // SUB_LSL
        case 50u: res = ra - (rb >> (c & sm)); break;                  // SUB_LSR
        case 51u: res = ra & (rb << (c & sm)); break;                  // AND_LSL
        case 52u: res = ra & (rb >> (c & sm)); break;                  // AND_LSR
        case 53u: res = ra | (rb << (c & sm)); break;                  // OR_LSL
        case 54u: res = ra | (rb >> (c & sm)); break;                  // OR_LSR
        case 55u: res = ra ^ (rb << (c & sm)); break;                  // XOR_LSL
        case 56u: res = ra ^ (rb >> (c & sm)); break;                  // XOR_LSR
        default:  res = 0ul; break;
    }
    return res & mask;
}

kernel void superopt_eval_batch(
    device const GpuCand* cands      [[buffer(0)]],
    constant GpuVecs& vecs           [[buffer(1)]],
    device atomic_uint* match_count  [[buffer(2)]],
    device uint* match_indices       [[buffer(3)]],
    constant uint& n_cands           [[buffer(4)]],
    constant uint& max_matches       [[buffer(5)]],
    uint tid                         [[thread_position_in_grid]]
) {
    if (tid >= n_cands) {
        return;
    }
    GpuCand cand = cands[tid];
    uint n_insts = min(cand.header & 0xFFu, 8u);
    uint out_reg = min((cand.header >> 8) & 0xFFu, 11u);
    uint n_in    = min(vecs.n_inputs, 4u);
    uint n_vecs  = min(vecs.n_vecs, 64u);
    ulong mask   = vecs.mask;

    ulong regs[12];
    for (uint v = 0u; v < n_vecs; ++v) {
        for (uint i = 0u; i < n_in; ++i) {
            regs[i] = vecs.inputs[v][i] & mask;
        }
        for (uint k = 0u; k < n_insts; ++k) {
            regs[n_in + k] = eval_one_inst(cand.insts[k], regs, vecs);
        }
        ulong got = regs[out_reg] & mask;
        if (got != (vecs.expected[v] & mask)) {
            return;
        }
    }

    uint slot = atomic_fetch_add_explicit(match_count, 1u, memory_order_relaxed);
    if (slot < max_matches) {
        match_indices[slot] = tid;
    }
}

// ============================================================================
// Wave 65 SOTA 128-Op ARM64 + 128-Bit NEON Evaluator & Semantic Fingerprinter
// (`262,144` candidates/dispatch, up to 24 ops, up to 8 inputs, scalar & V128)
// ============================================================================

struct GpuVal128 {
    ulong lo;
    ulong hi;
};

struct GpuSuperInst {
    uint word0; // op | (a << 8) | (b << 16) | (c << 24)
    uint imm;   // sign-extended i32, bitfield/shift imm, or pool index (0..7)
};

struct GpuSuperCand {
    uint header; // n_insts | (out_reg << 8)
    uint pad;
    GpuSuperInst insts[24];
};

struct GpuSuperVecs {
    uint ty;       // SuperType (0=I8, 1=I16, 2=I32, 3=I64, 4=V128)
    uint bits;     // 8, 16, 32, 64, 128
    uint n_vecs;   // 1..=64
    uint n_inputs; // 1..=8
    ulong mask;
    ulong pad;
    GpuVal128 consts[8];
    GpuVal128 inputs[64][8];
    GpuVal128 expected[64];
};

struct GpuFingerprint {
    ulong h0;
    ulong h1;
};

static inline ulong mix64_fp(ulong x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ul;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBul;
    return x ^ (x >> 31);
}

static inline ulong rotl64_fp(ulong x, uint r) {
    return (x << r) | (x >> (64u - r));
}

static inline GpuVal128 mask_val(GpuVal128 v, uint is_vec, ulong mask) {
    if (is_vec != 0u) {
        return v;
    }
    return GpuVal128 { v.lo & mask, 0ul };
}

static inline ulong vec_op_bytes(ulong a, ulong b, uint mode) {
    ulong out = 0ul;
    for (uint i = 0u; i < 8u; ++i) {
        uint sh = i * 8u;
        uint ba = (uint)((a >> sh) & 0xFFul);
        uint bb = (uint)((b >> sh) & 0xFFul);
        uint r = 0u;
        if (mode == 0u)      r = (ba + bb) & 0xFFu;
        else if (mode == 1u) r = (ba - bb) & 0xFFu;
        else if (mode == 2u) r = (uint)(uchar)min((char)(uchar)ba, (char)(uchar)bb);
        else if (mode == 3u) r = (uint)(uchar)max((char)(uchar)ba, (char)(uchar)bb);
        else if (mode == 4u) r = min(ba, bb);
        else if (mode == 5u) r = max(ba, bb);
        else if (mode == 6u) r = (ba == bb) ? 0xFFu : 0u;
        else if (mode == 7u) r = popcount(ba);
        out |= ((ulong)(r & 0xFFu)) << sh;
    }
    return out;
}

static inline ulong vec_op_halfs(ulong a, ulong b, uint mode) {
    ulong out = 0ul;
    for (uint i = 0u; i < 4u; ++i) {
        uint sh = i * 16u;
        uint ha = (uint)((a >> sh) & 0xFFFFul);
        uint hb = (uint)((b >> sh) & 0xFFFFul);
        uint r = 0u;
        if (mode == 0u)      r = (ha + hb) & 0xFFFFu;
        else if (mode == 1u) r = (ha - hb) & 0xFFFFu;
        else if (mode == 2u) r = (ha * hb) & 0xFFFFu;
        out |= ((ulong)(r & 0xFFFFu)) << sh;
    }
    return out;
}

static inline ulong vec_op_words(ulong a, ulong b, uint mode, uint sh_amt) {
    uint a0 = (uint)(a & 0xFFFFFFFFul);
    uint a1 = (uint)(a >> 32);
    uint b0 = (uint)(b & 0xFFFFFFFFul);
    uint b1 = (uint)(b >> 32);
    uint r0 = 0u, r1 = 0u;
    switch (mode) {
        case 0u: r0 = a0 + b0; r1 = a1 + b1; break;
        case 1u: r0 = a0 - b0; r1 = a1 - b1; break;
        case 2u: r0 = a0 * b0; r1 = a1 * b1; break;
        case 3u: {
            int s0 = as_type<int>(a0); int s1 = as_type<int>(a1);
            r0 = (s0 < 0) ? (0u - a0) : a0;
            r1 = (s1 < 0) ? (0u - a1) : a1;
            break;
        }
        case 4u: r0 = as_type<uint>(min(as_type<int>(a0), as_type<int>(b0)));
                 r1 = as_type<uint>(min(as_type<int>(a1), as_type<int>(b1))); break;
        case 5u: r0 = as_type<uint>(max(as_type<int>(a0), as_type<int>(b0)));
                 r1 = as_type<uint>(max(as_type<int>(a1), as_type<int>(b1))); break;
        case 6u: r0 = min(a0, b0); r1 = min(a1, b1); break;
        case 7u: r0 = max(a0, b0); r1 = max(a1, b1); break;
        case 8u: r0 = (a0 == b0) ? 0xFFFFFFFFu : 0u; r1 = (a1 == b1) ? 0xFFFFFFFFu : 0u; break;
        case 9u: r0 = (as_type<int>(a0) > as_type<int>(b0)) ? 0xFFFFFFFFu : 0u;
                 r1 = (as_type<int>(a1) > as_type<int>(b1)) ? 0xFFFFFFFFu : 0u; break;
        case 10u: r0 = a0 << (sh_amt & 31u); r1 = a1 << (sh_amt & 31u); break;
        case 11u: r0 = a0 >> (sh_amt & 31u); r1 = a1 >> (sh_amt & 31u); break;
        case 12u: r0 = as_type<uint>(as_type<int>(a0) >> (int)(sh_amt & 31u));
                  r1 = as_type<uint>(as_type<int>(a1) >> (int)(sh_amt & 31u)); break;
        default: break;
    }
    return ((ulong)r0) | (((ulong)r1) << 32);
}

static inline GpuVal128 eval_neon_super(uint op, GpuVal128 a, GpuVal128 b, GpuVal128 c, uint imm32, constant GpuSuperVecs& vecs) {
    switch (op) {
        case 3u:   return GpuVal128 { as_type<ulong>((long)(int)imm32), 0ul }; // ConstVec (small)
        case 129u: return vecs.consts[imm32 & 7u];                             // ConstVec (pool)
        case 87u:  return GpuVal128 { vec_op_bytes(a.lo, b.lo, 0u), vec_op_bytes(a.hi, b.hi, 0u) };
        case 88u:  return GpuVal128 { vec_op_halfs(a.lo, b.lo, 0u), vec_op_halfs(a.hi, b.hi, 0u) };
        case 89u:  return GpuVal128 { vec_op_words(a.lo, b.lo, 0u, 0u), vec_op_words(a.hi, b.hi, 0u, 0u) };
        case 90u:  return GpuVal128 { a.lo + b.lo, a.hi + b.hi };
        case 91u:  return GpuVal128 { vec_op_bytes(a.lo, b.lo, 1u), vec_op_bytes(a.hi, b.hi, 1u) };
        case 92u:  return GpuVal128 { vec_op_halfs(a.lo, b.lo, 1u), vec_op_halfs(a.hi, b.hi, 1u) };
        case 93u:  return GpuVal128 { vec_op_words(a.lo, b.lo, 1u, 0u), vec_op_words(a.hi, b.hi, 1u, 0u) };
        case 94u:  return GpuVal128 { a.lo - b.lo, a.hi - b.hi };
        case 95u:  return GpuVal128 { vec_op_words(a.lo, b.lo, 2u, 0u), vec_op_words(a.hi, b.hi, 2u, 0u) };
        case 96u:  return GpuVal128 { vec_op_halfs(a.lo, b.lo, 2u), vec_op_halfs(a.hi, b.hi, 2u) };
        case 97u:  return GpuVal128 { vec_op_words(a.lo, 0ul, 3u, 0u), vec_op_words(a.hi, 0ul, 3u, 0u) };
        case 98u:  return GpuVal128 {
            (as_type<long>(a.lo) < 0l) ? (0ul - a.lo) : a.lo,
            (as_type<long>(a.hi) < 0l) ? (0ul - a.hi) : a.hi
        };
        case 99u:  return GpuVal128 { vec_op_words(a.lo, b.lo, 4u, 0u), vec_op_words(a.hi, b.hi, 4u, 0u) };
        case 100u: return GpuVal128 { vec_op_words(a.lo, b.lo, 5u, 0u), vec_op_words(a.hi, b.hi, 5u, 0u) };
        case 101u: return GpuVal128 { vec_op_words(a.lo, b.lo, 6u, 0u), vec_op_words(a.hi, b.hi, 6u, 0u) };
        case 102u: return GpuVal128 { vec_op_words(a.lo, b.lo, 7u, 0u), vec_op_words(a.hi, b.hi, 7u, 0u) };
        case 103u: return GpuVal128 { vec_op_bytes(a.lo, b.lo, 2u), vec_op_bytes(a.hi, b.hi, 2u) };
        case 104u: return GpuVal128 { vec_op_bytes(a.lo, b.lo, 3u), vec_op_bytes(a.hi, b.hi, 3u) };
        case 105u: return GpuVal128 { vec_op_bytes(a.lo, b.lo, 4u), vec_op_bytes(a.hi, b.hi, 4u) };
        case 106u: return GpuVal128 { vec_op_bytes(a.lo, b.lo, 5u), vec_op_bytes(a.hi, b.hi, 5u) };
        case 107u: return GpuVal128 { vec_op_bytes(a.lo, b.lo, 6u), vec_op_bytes(a.hi, b.hi, 6u) };
        case 108u: return GpuVal128 { vec_op_words(a.lo, b.lo, 8u, 0u), vec_op_words(a.hi, b.hi, 8u, 0u) };
        case 109u: return GpuVal128 { vec_op_words(a.lo, b.lo, 9u, 0u), vec_op_words(a.hi, b.hi, 9u, 0u) };
        case 110u: return GpuVal128 {
            (as_type<long>(a.lo) > as_type<long>(b.lo)) ? ~0ul : 0ul,
            (as_type<long>(a.hi) > as_type<long>(b.hi)) ? ~0ul : 0ul
        };
        case 111u: return GpuVal128 { a.lo & b.lo, a.hi & b.hi };
        case 112u: return GpuVal128 { a.lo | b.lo, a.hi | b.hi };
        case 113u: return GpuVal128 { a.lo ^ b.lo, a.hi ^ b.hi };
        case 114u: return GpuVal128 { ~a.lo, ~a.hi };
        case 115u: return GpuVal128 { a.lo & ~b.lo, a.hi & ~b.hi };
        case 116u: return GpuVal128 { (a.lo & b.lo) | (~a.lo & c.lo), (a.hi & b.hi) | (~a.hi & c.hi) };
        case 117u: return GpuVal128 { (c.lo & b.lo) | (~c.lo & a.lo), (c.hi & b.hi) | (~c.hi & a.hi) };
        case 118u: return GpuVal128 { (~c.lo & b.lo) | (c.lo & a.lo), (~c.hi & b.hi) | (c.hi & a.hi) };
        case 119u: return GpuVal128 { vec_op_words(a.lo, 0ul, 10u, imm32), vec_op_words(a.hi, 0ul, 10u, imm32) };
        case 120u: return GpuVal128 { vec_op_words(a.lo, 0ul, 11u, imm32), vec_op_words(a.hi, 0ul, 11u, imm32) };
        case 121u: return GpuVal128 { vec_op_words(a.lo, 0ul, 12u, imm32), vec_op_words(a.hi, 0ul, 12u, imm32) };
        case 122u: {
            uint s = imm32 & 63u;
            return GpuVal128 { a.lo << s, a.hi << s };
        }
        case 123u: return GpuVal128 { vec_op_bytes(a.lo, 0ul, 7u), vec_op_bytes(a.hi, 0ul, 7u) };
        case 124u: {
            uint sum = 0u;
            for (uint i = 0u; i < 8u; ++i) {
                sum += (uint)((a.lo >> (i * 8u)) & 0xFFul);
                sum += (uint)((a.hi >> (i * 8u)) & 0xFFul);
            }
            return GpuVal128 { (ulong)(sum & 0xFFu), 0ul };
        }
        case 125u: {
            uint sum = (uint)(a.lo & 0xFFFFFFFFul) + (uint)(a.lo >> 32)
                     + (uint)(a.hi & 0xFFFFFFFFul) + (uint)(a.hi >> 32);
            return GpuVal128 { (ulong)sum, 0ul };
        }
        case 126u: return GpuVal128 { a.lo ^ b.lo ^ c.lo, a.hi ^ b.hi ^ c.hi };
        case 127u: {
            ulong acc_lo = 0ul, acc_hi = 0ul;
            for (uint bit = 0u; bit < 64u; ++bit) {
                if (((b.lo >> bit) & 1ul) != 0ul) {
                    acc_lo ^= (a.lo << bit);
                    if (bit > 0u) {
                        acc_hi ^= (a.lo >> (64u - bit));
                    }
                }
            }
            return GpuVal128 { acc_lo, acc_hi };
        }
        default: return GpuVal128 { 0ul, 0ul };
    }
}

static inline GpuVal128 eval_super_one(GpuSuperInst inst, thread const GpuVal128* regs, constant GpuSuperVecs& vecs) {
    uint op = inst.word0 & 0xFFu;
    uint a  = (inst.word0 >> 8) & 0xFFu;
    uint b  = (inst.word0 >> 16) & 0xFFu;
    uint c  = (inst.word0 >> 24) & 0xFFu;
    uint is_vec = (vecs.ty == 4u) ? 1u : 0u;
    ulong mask = vecs.mask;

    GpuVal128 va = (a < 32u) ? mask_val(regs[a], is_vec, mask) : GpuVal128 { 0ul, 0ul };
    GpuVal128 vb = (b < 32u) ? mask_val(regs[b], is_vec, mask) : GpuVal128 { 0ul, 0ul };
    GpuVal128 vc = (c < 32u) ? mask_val(regs[c], is_vec, mask) : GpuVal128 { 0ul, 0ul };

    if (op == 3u || op == 129u || (op >= 87u && op <= 127u)) {
        return eval_neon_super(op, va, vb, vc, inst.imm, vecs);
    }

    uint bits = min(vecs.bits, 64u);
    uint sm = bits - 1u;
    ulong ra = va.lo & mask;
    ulong rb = vb.lo & mask;
    ulong rc = vc.lo & mask;
    ulong imm = (op == 128u)
        ? (vecs.consts[inst.imm & 7u].lo & mask)
        : (as_type<ulong>((long)(int)inst.imm) & mask);

    ulong res = 0ul;
    switch (op) {
        case 0u:   res = 0ul; break;
        case 1u:   res = imm; break;
        case 128u: res = imm; break;
        case 2u:   res = ra; break;
        case 4u:   res = ra + rb; break;
        case 5u:   res = ra - rb; break;
        case 6u:   res = ra * rb; break;
        case 7u:   res = rc + ra * rb; break;
        case 8u:   res = rc - ra * rb; break;
        case 9u:   res = (bits == 64u)
            ? as_type<ulong>(mulhi(as_type<long>(ra), as_type<long>(rb)))
            : as_type<ulong>((sext_i64(ra, bits) * sext_i64(rb, bits)) >> (int)bits); break;
        case 10u:  res = (bits == 64u) ? mulhi(ra, rb) : ((ra * rb) >> bits); break;
        case 11u:  res = (rb == 0ul) ? 0ul : (ra / rb); break;
        case 12u: {
            long sa = sext_i64(ra, bits);
            long sb = sext_i64(rb, bits);
            long min_s = as_type<long>(0x8000000000000000ul) >> (int)(64u - bits);
            if (sb == 0l) res = 0ul;
            else if (sa == min_s && sb == -1l) res = as_type<ulong>(min_s);
            else res = as_type<ulong>(sa / sb);
            break;
        }
        case 13u:  res = (rb == 0ul) ? ra : (ra % rb); break;
        case 14u: {
            long sa = sext_i64(ra, bits);
            long sb = sext_i64(rb, bits);
            long min_s = as_type<long>(0x8000000000000000ul) >> (int)(64u - bits);
            if (sb == 0l) res = ra;
            else if (sa == min_s && sb == -1l) res = 0ul;
            else res = as_type<ulong>(sa % sb);
            break;
        }
        case 15u:  res = 0ul - ra; break;
        case 16u: {
            long sa = sext_i64(ra, bits);
            res = (sa < 0l) ? (0ul - as_type<ulong>(sa)) : as_type<ulong>(sa);
            break;
        }
        case 17u:  res = ra & rb; break;
        case 18u:  res = ra | rb; break;
        case 19u:  res = ra ^ rb; break;
        case 20u:  res = ~ra; break;
        case 21u:  res = ra & ~rb; break;
        case 22u:  res = ra | ~rb; break;
        case 23u:  res = ra ^ ~rb; break;
        case 24u:  res = ra << ((uint)rb & sm); break;
        case 25u:  res = ra >> ((uint)rb & sm); break;
        case 26u:  res = as_type<ulong>(sext_i64(ra, bits) >> (int)((uint)rb & sm)); break;
        case 27u: {
            uint s = (uint)rb & sm;
            res = (s == 0u) ? ra : ((ra >> s) | (ra << (bits - s)));
            break;
        }
        case 28u: {
            uint s = inst.imm & sm;
            res = (s == 0u) ? rb : ((rb >> s) | (ra << (bits - s)));
            break;
        }
        case 29u:  res = ra + imm; break;
        case 30u:  res = ra - imm; break;
        case 31u:  res = ra & imm; break;
        case 32u:  res = ra | imm; break;
        case 33u:  res = ra ^ imm; break;
        case 34u:  res = ra << (inst.imm & sm); break;
        case 35u:  res = ra >> (inst.imm & sm); break;
        case 36u:  res = as_type<ulong>(sext_i64(ra, bits) >> (int)(inst.imm & sm)); break;
        case 37u: {
            uint s = inst.imm & sm;
            res = (s == 0u) ? ra : ((ra >> s) | (ra << (bits - s)));
            break;
        }
        case 38u:  res = ra + (rb << (inst.imm & sm)); break;
        case 39u:  res = ra + (rb >> (inst.imm & sm)); break;
        case 40u:  res = ra + as_type<ulong>(sext_i64(rb, bits) >> (int)(inst.imm & sm)); break;
        case 41u:  res = ra - (rb << (inst.imm & sm)); break;
        case 42u:  res = ra - (rb >> (inst.imm & sm)); break;
        case 43u:  res = ra - as_type<ulong>(sext_i64(rb, bits) >> (int)(inst.imm & sm)); break;
        case 44u:  res = ra & (rb << (inst.imm & sm)); break;
        case 45u:  res = ra & (rb >> (inst.imm & sm)); break;
        case 46u:  res = ra & as_type<ulong>(sext_i64(rb, bits) >> (int)(inst.imm & sm)); break;
        case 47u:  res = ra | (rb << (inst.imm & sm)); break;
        case 48u:  res = ra | (rb >> (inst.imm & sm)); break;
        case 49u:  res = ra | as_type<ulong>(sext_i64(rb, bits) >> (int)(inst.imm & sm)); break;
        case 50u:  res = ra ^ (rb << (inst.imm & sm)); break;
        case 51u:  res = ra ^ (rb >> (inst.imm & sm)); break;
        case 52u:  res = ra ^ as_type<ulong>(sext_i64(rb, bits) >> (int)(inst.imm & sm)); break;
        case 53u:  res = (ra == 0ul) ? (ulong)bits : (clz(ra) - (ulong)(64u - bits)); break;
        case 54u: {
            ulong sign = (ra >> (bits - 1u)) & 1ul;
            ulong norm = (sign == 1ul) ? ((~ra) & mask) : ra;
            res = (norm == 0ul) ? (ulong)(bits - 1u) : (clz(norm) - (ulong)(64u - bits) - 1ul);
            break;
        }
        case 55u:  res = (ra == 0ul) ? (ulong)bits : ctz(ra); break;
        case 56u:  res = reverse_bits(ra) >> (64u - bits); break;
        case 57u:  res = popcount(ra); break;
        case 58u: {
            if (bits == 8u) {
                res = ra;
            } else {
                ulong o = 0ul;
                uint nh = bits / 16u;
                for (uint h = 0u; h < nh; ++h) {
                    uint sh = h * 16u;
                    ulong v = (ra >> sh) & 0xFFFFul;
                    o |= (((v & 0xFFul) << 8) | ((v >> 8) & 0xFFul)) << sh;
                }
                res = o;
            }
            break;
        }
        case 59u: {
            if (bits == 8u) res = ra;
            else if (bits == 16u) res = ((ra & 0xFFul) << 8) | ((ra >> 8) & 0xFFul);
            else if (bits == 32u) {
                res = ((ra & 0xFFul) << 24) | ((ra & 0xFF00ul) << 8) |
                      ((ra >> 8) & 0xFF00ul) | ((ra >> 24) & 0xFFul);
            } else {
                ulong lo = ra & 0xFFFFFFFFul;
                ulong hi = ra >> 32;
                lo = ((lo & 0xFFul) << 24) | ((lo & 0xFF00ul) << 8) | ((lo >> 8) & 0xFF00ul) | ((lo >> 24) & 0xFFul);
                hi = ((hi & 0xFFul) << 24) | ((hi & 0xFF00ul) << 8) | ((hi >> 8) & 0xFF00ul) | ((hi >> 24) & 0xFFul);
                res = lo | (hi << 32);
            }
            break;
        }
        case 60u: {
            if (bits == 8u) res = ra;
            else if (bits == 16u) res = ((ra & 0xFFul) << 8) | ((ra >> 8) & 0xFFul);
            else if (bits == 32u) {
                res = ((ra & 0xFFul) << 24) | ((ra & 0xFF00ul) << 8) |
                      ((ra >> 8) & 0xFF00ul) | ((ra >> 24) & 0xFFul);
            } else {
                res = bswap64(ra);
            }
            break;
        }
        case 61u: {
            uint lsb = min(inst.imm & 63u, bits - 1u);
            uint fw = clamp((inst.imm >> 8) & 63u, 1u, bits - lsb);
            ulong fmask = (fw == 64u) ? ~0ul : ((1ul << fw) - 1ul);
            res = (ra >> lsb) & fmask;
            break;
        }
        case 62u: {
            uint lsb = min(inst.imm & 63u, bits - 1u);
            uint fw = clamp((inst.imm >> 8) & 63u, 1u, bits - lsb);
            uint sh = 64u - fw;
            res = as_type<ulong>(as_type<long>((ra >> lsb) << sh) >> (int)sh);
            break;
        }
        case 63u: {
            uint lsb = min(inst.imm & 63u, bits - 1u);
            uint fw = clamp((inst.imm >> 8) & 63u, 1u, bits - lsb);
            ulong fmask = (fw == 64u) ? ~0ul : ((1ul << fw) - 1ul);
            res = (ra & ~(fmask << lsb)) | ((rb & fmask) << lsb);
            break;
        }
        case 64u:  res = (ra == rb) ? 1ul : 0ul; break;
        case 65u:  res = (ra != rb) ? 1ul : 0ul; break;
        case 66u:  res = (ra < rb) ? 1ul : 0ul; break;
        case 67u:  res = (ra <= rb) ? 1ul : 0ul; break;
        case 68u:  res = (sext_i64(ra, bits) < sext_i64(rb, bits)) ? 1ul : 0ul; break;
        case 69u:  res = (sext_i64(ra, bits) <= sext_i64(rb, bits)) ? 1ul : 0ul; break;
        case 70u:  res = (ra == 0ul) ? 1ul : 0ul; break;
        case 71u:  res = (sext_i64(ra, bits) >= 0l) ? 1ul : 0ul; break;
        case 72u:  res = (ra != 0ul) ? rb : rc; break;
        case 73u:  res = (ra != 0ul) ? rb : (rc + 1ul); break;
        case 74u:  res = (ra != 0ul) ? rb : (~rc); break;
        case 75u:  res = (ra != 0ul) ? rb : (0ul - rc); break;
        case 76u:  res = (sext_i64(ra, bits) <= sext_i64(rb, bits)) ? ra : rb; break;
        case 77u:  res = (sext_i64(ra, bits) >= sext_i64(rb, bits)) ? ra : rb; break;
        case 78u:  res = min(ra, rb); break;
        case 79u:  res = max(ra, rb); break;
        case 80u: {
            ulong sum = ra + rb;
            res = (sum < ra || sum > mask) ? mask : sum;
            break;
        }
        case 81u:  res = (ra > rb) ? (ra - rb) : 0ul; break;
        case 82u: {
            long sa = sext_i64(ra, bits);
            long sb = sext_i64(rb, bits);
            if (bits < 64u) {
                long mn = -(1l << (bits - 1u));
                long mx = (1l << (bits - 1u)) - 1l;
                res = as_type<ulong>(clamp(sa + sb, mn, mx));
            } else {
                long sum = as_type<long>(as_type<ulong>(sa) + as_type<ulong>(sb));
                if (((sa ^ sum) & (sb ^ sum)) < 0l) {
                    res = (sa >= 0l) ? 0x7FFFFFFFFFFFFFFFul : 0x8000000000000000ul;
                } else {
                    res = as_type<ulong>(sum);
                }
            }
            break;
        }
        case 83u: {
            long sa = sext_i64(ra, bits);
            long sb = sext_i64(rb, bits);
            if (bits < 64u) {
                long mn = -(1l << (bits - 1u));
                long mx = (1l << (bits - 1u)) - 1l;
                res = as_type<ulong>(clamp(sa - sb, mn, mx));
            } else {
                long diff = as_type<long>(as_type<ulong>(sa) - as_type<ulong>(sb));
                if (((sa ^ sb) & (sa ^ diff)) < 0l) {
                    res = (sa >= 0l) ? 0x7FFFFFFFFFFFFFFFul : 0x8000000000000000ul;
                } else {
                    res = as_type<ulong>(diff);
                }
            }
            break;
        }
        case 84u: {
            uint fb = clamp(inst.imm, 1u, bits);
            uint sh = 64u - fb;
            res = as_type<ulong>(as_type<long>(ra << sh) >> (int)sh);
            break;
        }
        case 85u:
        case 86u: {
            uint w = clamp(inst.imm, 1u, bits);
            ulong m = (w == 64u) ? ~0ul : ((1ul << w) - 1ul);
            res = ra & m;
            break;
        }
        default: res = 0ul; break;
    }
    return GpuVal128 { res & mask, 0ul };
}

/// Evaluates up to 262,144 `GpuSuperCand`s (up to 24 ops, 8 inputs, scalar & 128-bit NEON) against up to 64
/// adversarial + CEGIS test vectors in 1 Metal compute dispatch with vector-0 early exit.
kernel void superopt_eval_super(
    device const GpuSuperCand* cands [[buffer(0)]],
    constant GpuSuperVecs& vecs      [[buffer(1)]],
    device atomic_uint* match_count  [[buffer(2)]],
    device uint* match_indices       [[buffer(3)]],
    constant uint& n_cands           [[buffer(4)]],
    constant uint& max_matches       [[buffer(5)]],
    uint tid                         [[thread_position_in_grid]]
) {
    if (tid >= n_cands) {
        return;
    }
    GpuSuperCand cand = cands[tid];
    uint n_insts = min(cand.header & 0xFFu, 24u);
    uint out_reg = min((cand.header >> 8) & 0xFFu, 31u);
    uint n_in    = min(vecs.n_inputs, 8u);
    uint n_vecs  = min(vecs.n_vecs, 64u);
    uint is_vec  = (vecs.ty == 4u) ? 1u : 0u;
    ulong mask   = vecs.mask;

    GpuVal128 regs[32];
    for (uint v = 0u; v < n_vecs; ++v) {
        for (uint i = 0u; i < n_in; ++i) {
            regs[i] = mask_val(vecs.inputs[v][i], is_vec, mask);
        }
        for (uint k = 0u; k < n_insts; ++k) {
            regs[n_in + k] = eval_super_one(cand.insts[k], regs, vecs);
        }
        GpuVal128 got = mask_val(regs[out_reg], is_vec, mask);
        GpuVal128 exp = mask_val(vecs.expected[v], is_vec, mask);
        if (got.lo != exp.lo || got.hi != exp.hi) {
            return;
        }
    }

    uint slot = atomic_fetch_add_explicit(match_count, 1u, memory_order_relaxed);
    if (slot < max_matches) {
        match_indices[slot] = tid;
    }
}

/// Computes exact 128-bit Observational-Equivalence semantic fingerprints (`GpuFingerprint { h0, h1 }`) for up to
/// 262,144 `GpuSuperCand`s in parallel on Metal GPU (bit-for-bit identical to `isa::prog_fingerprint`).
kernel void superopt_fingerprint_super(
    device const GpuSuperCand* cands [[buffer(0)]],
    constant GpuSuperVecs& vecs      [[buffer(1)]],
    device GpuFingerprint* out_fps   [[buffer(2)]],
    constant uint& n_cands           [[buffer(3)]],
    uint tid                         [[thread_position_in_grid]]
) {
    if (tid >= n_cands) {
        return;
    }
    GpuSuperCand cand = cands[tid];
    uint n_insts = min(cand.header & 0xFFu, 24u);
    uint out_reg = min((cand.header >> 8) & 0xFFu, 31u);
    uint n_in    = min(vecs.n_inputs, 8u);
    uint n_vecs  = min(vecs.n_vecs, 64u);
    uint is_vec  = (vecs.ty == 4u) ? 1u : 0u;
    ulong mask   = vecs.mask;

    ulong h0 = 0x9E3779B97F4A7C15ul ^ (ulong)n_vecs;
    ulong h1 = 0xC2B2AE3D27D4EB4Ful ^ ((ulong)n_vecs * 0x9E3779B97F4A7C15ul);

    GpuVal128 regs[32];
    for (uint v = 0u; v < n_vecs; ++v) {
        for (uint i = 0u; i < n_in; ++i) {
            regs[i] = mask_val(vecs.inputs[v][i], is_vec, mask);
        }
        for (uint k = 0u; k < n_insts; ++k) {
            regs[n_in + k] = eval_super_one(cand.insts[k], regs, vecs);
        }
        GpuVal128 got = mask_val(regs[out_reg], is_vec, mask);
        ulong step = ((ulong)v + 1ul) * 0x517CC1B727220A95ul;
        h0 = mix64_fp(h0 ^ (got.lo + step));
        h1 = mix64_fp(h1 ^ ((got.hi + rotl64_fp(got.lo, 17u)) ^ rotl64_fp(step, 31u)));
        h0 = h0 + h1;
        h1 = rotl64_fp(h1, 23u) ^ h0;
    }
    out_fps[tid] = GpuFingerprint { h0, h1 };
}
