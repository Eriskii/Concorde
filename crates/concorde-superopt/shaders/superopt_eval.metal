// Time (docs/GPU-SAFETY.md, concorde-superopt): `FUEL_MSL` comes before this file. Every kernel pays for every step of
// every loop from the command buffer's pool before it takes it (`so_pay`); the host sizes a dispatch so that the pool and
// the longest thread stay under 50 ms in the conservative class (src/bound.rs, the same formulas). A thread without fuel
// leaves its loops, counts itself in `fuel[1]`, and the host does the batch again in smaller parts or on the CPU.

struct SoRun {
    uint n;
    uint max_matches;
    uint cap;
    uint pad;
};

// Takes `n` steps (at least one), prepaying from the pool when the current run is too short.
__attribute__((always_inline)) static inline bool so_pay(thread GpuFuel& f, uint n) {
    if (f.run >= n) {
        f.run -= n;
        return true;
    }
    uint had = f.run;
    f.chunk = max(f.chunk, n - had);
    if (!fuel_refill(f)) {
        return false;
    }
    // (The refill took one step of the new run.)
    f.run += had + 1u;
    if (f.run < n) {
        fuel_drain(f);
        return false;
    }
    f.run -= n;
    return true;
}

// The steps of a thread that evaluates a program on every vector: its instructions read once, then per vector the
// inputs, the instructions (each as many steps as its lanes are looped over) and the comparison.
static inline uint so_need(uint n_insts, uint per_vec, uint n_vecs) {
    return 1u + n_insts + n_vecs * per_vec;
}

// All of a thread's steps at once: one charge of the pool (two where the lanes are not known yet).
__attribute__((always_inline)) static inline GpuFuel so_begin(device atomic_uint* pool, uint cap, uint need) {
    GpuFuel f = fuel_begin_chunk(pool, cap, 0u, need);
    f.chunk = need;
    return f;
}

static inline uint so_weight(uint op) {
    if (op == 87u || op == 91u || (op >= 103u && op <= 107u) || op == 123u) {
        return 16u;
    }
    if (op == 88u || op == 92u || op == 96u || op == 124u) {
        return 8u;
    }
    return 1u;
}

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
    device uint* match_indices       [[buffer(2)]],
    device atomic_uint* match_count  [[buffer(3)]],
    device const SoRun& run          [[buffer(4)]],
    device atomic_uint* fuel         [[buffer(5)]],
    uint tid                         [[thread_position_in_grid]]
) {
    if (tid >= run.n) {
        return;
    }
    GpuCand cand = cands[tid];
    uint n_insts = min(cand.header & 0xFFu, 8u);
    uint out_reg = min((cand.header >> 8) & 0xFFu, 11u);
    uint n_in    = min(vecs.n_inputs, 4u);
    uint n_vecs  = min(vecs.n_vecs, 64u);
    ulong mask   = vecs.mask;
    uint per_vec = n_in + n_insts + 1u;
    GpuFuel f = so_begin(fuel, run.cap, so_need(n_insts, per_vec, n_vecs));
    bool dry = !so_pay(f, 1u + n_insts);

    ulong regs[12];
    for (uint v = 0u; v < n_vecs && !dry; ++v) {
        if (!so_pay(f, per_vec)) {
            dry = true;
            break;
        }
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
    if (dry) {
        atomic_fetch_add_explicit(&fuel[1], 1u, memory_order_relaxed);
        return;
    }

    uint slot = atomic_fetch_add_explicit(match_count, 1u, memory_order_relaxed);
    if (slot < run.max_matches) {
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

// The low half of the product without carries, with no loop: every fourth bit of the factors at a time, so that the
// carries of the ordinary product (at most 15 ones a column below the top one) end in the bits between.
static inline ulong clmul_low(ulong x, ulong y) {
    const ulong m0 = 0x1111111111111111ul, m1 = m0 << 1, m2 = m0 << 2, m3 = m0 << 3;
    ulong x0 = x & m0, x1 = x & m1, x2 = x & m2, x3 = x & m3;
    ulong y0 = y & m0, y1 = y & m1, y2 = y & m2, y3 = y & m3;
    ulong z0 = (x0 * y0) ^ (x1 * y3) ^ (x2 * y2) ^ (x3 * y1);
    ulong z1 = (x0 * y1) ^ (x1 * y0) ^ (x2 * y3) ^ (x3 * y2);
    ulong z2 = (x0 * y2) ^ (x1 * y1) ^ (x2 * y0) ^ (x3 * y3);
    ulong z3 = (x0 * y3) ^ (x1 * y2) ^ (x2 * y1) ^ (x3 * y0);
    return (z0 & m0) | (z1 & m1) | (z2 & m2) | (z3 & m3);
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
        case 127u: return GpuVal128 {
            clmul_low(a.lo, b.lo),
            reverse_bits(clmul_low(reverse_bits(a.lo), reverse_bits(b.lo))) >> 1
        };
        default: return GpuVal128 { 0ul, 0ul };
    }
}

static inline ulong eval_scalar_super(
    GpuSuperInst inst,
    thread const ulong* regs,
    uint max_regs,
    constant GpuSuperVecs& vecs,
    uint bits,
    uint sm,
    ulong mask
) {
    uint op = inst.word0 & 0xFFu;
    uint a  = (inst.word0 >> 8) & 0xFFu;
    uint b  = (inst.word0 >> 16) & 0xFFu;
    uint c  = (inst.word0 >> 24) & 0xFFu;

    ulong ra = (a < max_regs) ? regs[a] : 0ul;
    ulong rb = (b < max_regs) ? regs[b] : 0ul;
    ulong rc = (c < max_regs) ? regs[c] : 0ul;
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
                res = ((ra & 0x00FF00FF00FF00FFul) << 8) | ((ra >> 8) & 0x00FF00FF00FF00FFul);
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
    return res & mask;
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
    if (op == 2u) {
        return va;
    }
    ulong sregs[3] = { va.lo & mask, vb.lo & mask, vc.lo & mask };
    GpuSuperInst sinst = GpuSuperInst {
        (op & 0xFFu) | (0u << 8) | (1u << 16) | (2u << 24),
        inst.imm
    };
    uint bits = min(vecs.bits, 64u);
    return GpuVal128 { eval_scalar_super(sinst, sregs, 3u, vecs, bits, bits - 1u, mask), 0ul };
}

/// Evaluates up to 262,144 `GpuSuperCand`s (up to 24 ops, 8 inputs, scalar & 128-bit NEON) against up to 64
/// adversarial + CEGIS test vectors in 1 Metal compute dispatch with vector-0 early exit.
kernel void superopt_eval_super(
    device const GpuSuperCand* cands [[buffer(0)]],
    constant GpuSuperVecs& vecs      [[buffer(1)]],
    device uint* match_indices       [[buffer(2)]],
    device atomic_uint* match_count  [[buffer(3)]],
    device const SoRun& run          [[buffer(4)]],
    device atomic_uint* fuel         [[buffer(5)]],
    uint tid                         [[thread_position_in_grid]]
) {
    if (tid >= run.n) {
        return;
    }
    uint header  = cands[tid].header;
    uint n_insts = min(header & 0xFFu, 24u);
    uint out_reg = min((header >> 8) & 0xFFu, 31u);
    uint n_in    = min(vecs.n_inputs, 8u);
    uint n_vecs  = min(vecs.n_vecs, 64u);
    ulong mask   = vecs.mask;
    // The instructions are read once, to copy them or for the lanes they loop over. A thread without fuel for that leaves
    // before any loop.
    uint per_vec = n_in + n_insts + 1u;
    GpuFuel f = so_begin(fuel, run.cap, so_need(n_insts, per_vec, (vecs.ty == 4u) ? 0u : n_vecs));
    if (!so_pay(f, 1u + n_insts)) {
        atomic_fetch_add_explicit(&fuel[1], 1u, memory_order_relaxed);
        return;
    }
    if (vecs.ty == 4u) {
        uint work = 0u;
        for (uint k = 0u; k < n_insts; ++k) {
            work += so_weight(cands[tid].insts[k].word0 & 0xFFu);
        }
        per_vec = n_in + work + 1u;
        f.chunk = n_vecs * per_vec;
    }
    bool dry = false;

    if (vecs.ty != 4u) {
        uint bits = min(vecs.bits, 64u);
        uint sm = bits - 1u;
        device const GpuSuperInst* dinsts = cands[tid].insts;
        if (n_insts <= 12u && n_in + n_insts <= 16u && out_reg < 16u) {
            GpuSuperInst linsts[12];
            for (uint k = 0u; k < n_insts; ++k) {
                linsts[k] = dinsts[k];
            }
            ulong regs[16];
            for (uint v = 0u; v < n_vecs && !dry; ++v) {
                if (!so_pay(f, per_vec)) {
                    dry = true;
                    break;
                }
                for (uint i = 0u; i < n_in; ++i) {
                    regs[i] = vecs.inputs[v][i].lo & mask;
                }
                for (uint k = 0u; k < n_insts; ++k) {
                    regs[n_in + k] = eval_scalar_super(linsts[k], regs, 16u, vecs, bits, sm, mask);
                }
                if (regs[out_reg] != (vecs.expected[v].lo & mask)) {
                    return;
                }
            }
        } else {
            ulong regs[32];
            for (uint v = 0u; v < n_vecs && !dry; ++v) {
                if (!so_pay(f, per_vec)) {
                    dry = true;
                    break;
                }
                for (uint i = 0u; i < n_in; ++i) {
                    regs[i] = vecs.inputs[v][i].lo & mask;
                }
                for (uint k = 0u; k < n_insts; ++k) {
                    regs[n_in + k] = eval_scalar_super(dinsts[k], regs, 32u, vecs, bits, sm, mask);
                }
                if (regs[out_reg] != (vecs.expected[v].lo & mask)) {
                    return;
                }
            }
        }
    } else {
        device const GpuSuperInst* dinsts = cands[tid].insts;
        GpuVal128 regs[32];
        for (uint v = 0u; v < n_vecs && !dry; ++v) {
            if (!so_pay(f, per_vec)) {
                dry = true;
                break;
            }
            for (uint i = 0u; i < n_in; ++i) {
                regs[i] = vecs.inputs[v][i];
            }
            for (uint k = 0u; k < n_insts; ++k) {
                regs[n_in + k] = eval_super_one(dinsts[k], regs, vecs);
            }
            GpuVal128 got = regs[out_reg];
            GpuVal128 exp = vecs.expected[v];
            if (got.lo != exp.lo || got.hi != exp.hi) {
                return;
            }
        }
    }
    if (dry) {
        atomic_fetch_add_explicit(&fuel[1], 1u, memory_order_relaxed);
        return;
    }

    uint slot = atomic_fetch_add_explicit(match_count, 1u, memory_order_relaxed);
    if (slot < run.max_matches) {
        match_indices[slot] = tid;
    }
}

/// Computes exact 128-bit Observational-Equivalence semantic fingerprints (`GpuFingerprint { h0, h1 }`) for up to
/// 262,144 `GpuSuperCand`s in parallel on Metal GPU (bit-for-bit identical to `isa::prog_fingerprint`).
kernel void superopt_fingerprint_super(
    device const GpuSuperCand* cands [[buffer(0)]],
    constant GpuSuperVecs& vecs      [[buffer(1)]],
    device GpuFingerprint* out_fps   [[buffer(2)]],
    device const SoRun& run          [[buffer(4)]],
    device atomic_uint* fuel         [[buffer(5)]],
    uint tid                         [[thread_position_in_grid]]
) {
    if (tid >= run.n) {
        return;
    }
    uint header  = cands[tid].header;
    uint n_insts = min(header & 0xFFu, 24u);
    uint out_reg = min((header >> 8) & 0xFFu, 31u);
    uint n_in    = min(vecs.n_inputs, 8u);
    uint n_vecs  = min(vecs.n_vecs, 64u);
    ulong mask   = vecs.mask;

    ulong h0 = 0x9E3779B97F4A7C15ul ^ (ulong)n_vecs;
    ulong h1 = 0xC2B2AE3D27D4EB4Ful ^ ((ulong)n_vecs * 0x9E3779B97F4A7C15ul);
    // The instructions are read once, to copy them or for the lanes they loop over. A thread without fuel for that leaves
    // before any loop.
    uint per_vec = n_in + n_insts + 1u;
    GpuFuel f = so_begin(fuel, run.cap, so_need(n_insts, per_vec, (vecs.ty == 4u) ? 0u : n_vecs));
    if (!so_pay(f, 1u + n_insts)) {
        atomic_fetch_add_explicit(&fuel[1], 1u, memory_order_relaxed);
        return;
    }
    if (vecs.ty == 4u) {
        uint work = 0u;
        for (uint k = 0u; k < n_insts; ++k) {
            work += so_weight(cands[tid].insts[k].word0 & 0xFFu);
        }
        per_vec = n_in + work + 1u;
        f.chunk = n_vecs * per_vec;
    }
    bool dry = false;

    if (vecs.ty != 4u) {
        uint bits = min(vecs.bits, 64u);
        uint sm = bits - 1u;
        device const GpuSuperInst* dinsts = cands[tid].insts;
        if (n_insts <= 12u && n_in + n_insts <= 16u && out_reg < 16u) {
            GpuSuperInst linsts[12];
            for (uint k = 0u; k < n_insts; ++k) {
                linsts[k] = dinsts[k];
            }
            ulong regs[16];
            for (uint v = 0u; v < n_vecs && !dry; ++v) {
                if (!so_pay(f, per_vec)) {
                    dry = true;
                    break;
                }
                for (uint i = 0u; i < n_in; ++i) {
                    regs[i] = vecs.inputs[v][i].lo & mask;
                }
                for (uint k = 0u; k < n_insts; ++k) {
                    regs[n_in + k] = eval_scalar_super(linsts[k], regs, 16u, vecs, bits, sm, mask);
                }
                ulong got_lo = regs[out_reg];
                ulong step = ((ulong)v + 1ul) * 0x517CC1B727220A95ul;
                h0 = mix64_fp(h0 ^ (got_lo + step));
                h1 = mix64_fp(h1 ^ (rotl64_fp(got_lo, 17u) ^ rotl64_fp(step, 31u)));
                h0 = h0 + h1;
                h1 = rotl64_fp(h1, 23u) ^ h0;
            }
        } else {
            ulong regs[32];
            for (uint v = 0u; v < n_vecs && !dry; ++v) {
                if (!so_pay(f, per_vec)) {
                    dry = true;
                    break;
                }
                for (uint i = 0u; i < n_in; ++i) {
                    regs[i] = vecs.inputs[v][i].lo & mask;
                }
                for (uint k = 0u; k < n_insts; ++k) {
                    regs[n_in + k] = eval_scalar_super(dinsts[k], regs, 32u, vecs, bits, sm, mask);
                }
                ulong got_lo = regs[out_reg];
                ulong step = ((ulong)v + 1ul) * 0x517CC1B727220A95ul;
                h0 = mix64_fp(h0 ^ (got_lo + step));
                h1 = mix64_fp(h1 ^ (rotl64_fp(got_lo, 17u) ^ rotl64_fp(step, 31u)));
                h0 = h0 + h1;
                h1 = rotl64_fp(h1, 23u) ^ h0;
            }
        }
    } else {
        device const GpuSuperInst* dinsts = cands[tid].insts;
        GpuVal128 regs[32];
        for (uint v = 0u; v < n_vecs && !dry; ++v) {
            if (!so_pay(f, per_vec)) {
                dry = true;
                break;
            }
            for (uint i = 0u; i < n_in; ++i) {
                regs[i] = vecs.inputs[v][i];
            }
            for (uint k = 0u; k < n_insts; ++k) {
                regs[n_in + k] = eval_super_one(dinsts[k], regs, vecs);
            }
            GpuVal128 got = regs[out_reg];
            ulong step = ((ulong)v + 1ul) * 0x517CC1B727220A95ul;
            h0 = mix64_fp(h0 ^ (got.lo + step));
            h1 = mix64_fp(h1 ^ ((got.hi + rotl64_fp(got.lo, 17u)) ^ rotl64_fp(step, 31u)));
            h0 = h0 + h1;
            h1 = rotl64_fp(h1, 23u) ^ h0;
        }
    }
    if (dry) {
        atomic_fetch_add_explicit(&fuel[1], 1u, memory_order_relaxed);
    }
    out_fps[tid] = GpuFingerprint { h0, h1 };
}

struct GpuScore {
    uint bit_err;
    uint vec_mismatches;
};

/// Computes exact combined Hamming + scalar log-arithmetic distance (`bit_err`) and vector mismatch
/// count (`vec_mismatches`, 0 iff exact match on all vectors) for up to 131,072 `GpuSuperCand`s per
/// dispatch. Bit-for-bit identical to `gpu_eval::score_super_batch_cpu` (and `isa::hamming_arith_distance`).
kernel void superopt_score_super_batch(
    device const GpuSuperCand* cands [[buffer(0)]],
    constant GpuSuperVecs& vecs      [[buffer(1)]],
    device GpuScore* out_scores      [[buffer(2)]],
    device const SoRun& run          [[buffer(4)]],
    device atomic_uint* fuel         [[buffer(5)]],
    uint tid                         [[thread_position_in_grid]]
) {
    if (tid >= run.n) {
        return;
    }
    uint header  = cands[tid].header;
    uint n_insts = min(header & 0xFFu, 24u);
    uint out_reg = min((header >> 8) & 0xFFu, 31u);
    uint n_in    = min(vecs.n_inputs, 8u);
    uint n_vecs  = min(vecs.n_vecs, 64u);
    ulong mask   = vecs.mask;

    uint bit_err = 0u;
    uint vec_mismatches = 0u;
    // The instructions are read once, to copy them or for the lanes they loop over. A thread without fuel for that leaves
    // before any loop.
    uint per_vec = n_in + n_insts + 1u;
    GpuFuel f = so_begin(fuel, run.cap, so_need(n_insts, per_vec, (vecs.ty == 4u) ? 0u : n_vecs));
    if (!so_pay(f, 1u + n_insts)) {
        atomic_fetch_add_explicit(&fuel[1], 1u, memory_order_relaxed);
        return;
    }
    if (vecs.ty == 4u) {
        uint work = 0u;
        for (uint k = 0u; k < n_insts; ++k) {
            work += so_weight(cands[tid].insts[k].word0 & 0xFFu);
        }
        per_vec = n_in + work + 1u;
        f.chunk = n_vecs * per_vec;
    }
    bool dry = false;

    if (vecs.ty != 4u) {
        uint bits = min(vecs.bits, 64u);
        uint sm = bits - 1u;
        device const GpuSuperInst* dinsts = cands[tid].insts;
        if (n_insts <= 12u && n_in + n_insts <= 16u && out_reg < 16u) {
            GpuSuperInst linsts[12];
            for (uint k = 0u; k < n_insts; ++k) {
                linsts[k] = dinsts[k];
            }
            ulong regs[16];
            for (uint v = 0u; v < n_vecs && !dry; ++v) {
                if (!so_pay(f, per_vec)) {
                    dry = true;
                    break;
                }
                for (uint i = 0u; i < n_in; ++i) {
                    regs[i] = vecs.inputs[v][i].lo & mask;
                }
                for (uint k = 0u; k < n_insts; ++k) {
                    regs[n_in + k] = eval_scalar_super(linsts[k], regs, 16u, vecs, bits, sm, mask);
                }
                ulong got_lo = regs[out_reg];
                ulong exp_lo = vecs.expected[v].lo & mask;
                ulong xor_lo = got_lo ^ exp_lo;
                if (xor_lo != 0ul) {
                    vec_mismatches += 1u;
                    uint ham = (uint)popcount(xor_lo);
                    ulong d1 = got_lo - exp_lo;
                    ulong d2 = exp_lo - got_lo;
                    ulong diff = (d1 < d2) ? d1 : d2;
                    uint arith = 64u - (uint)clz(diff);
                    bit_err += ham * 4u + arith;
                }
            }
        } else {
            ulong regs[32];
            for (uint v = 0u; v < n_vecs && !dry; ++v) {
                if (!so_pay(f, per_vec)) {
                    dry = true;
                    break;
                }
                for (uint i = 0u; i < n_in; ++i) {
                    regs[i] = vecs.inputs[v][i].lo & mask;
                }
                for (uint k = 0u; k < n_insts; ++k) {
                    regs[n_in + k] = eval_scalar_super(dinsts[k], regs, 32u, vecs, bits, sm, mask);
                }
                ulong got_lo = regs[out_reg];
                ulong exp_lo = vecs.expected[v].lo & mask;
                ulong xor_lo = got_lo ^ exp_lo;
                if (xor_lo != 0ul) {
                    vec_mismatches += 1u;
                    uint ham = (uint)popcount(xor_lo);
                    ulong d1 = got_lo - exp_lo;
                    ulong d2 = exp_lo - got_lo;
                    ulong diff = (d1 < d2) ? d1 : d2;
                    uint arith = 64u - (uint)clz(diff);
                    bit_err += ham * 4u + arith;
                }
            }
        }
    } else {
        device const GpuSuperInst* dinsts = cands[tid].insts;
        GpuVal128 regs[32];
        for (uint v = 0u; v < n_vecs && !dry; ++v) {
            if (!so_pay(f, per_vec)) {
                dry = true;
                break;
            }
            for (uint i = 0u; i < n_in; ++i) {
                regs[i] = vecs.inputs[v][i];
            }
            for (uint k = 0u; k < n_insts; ++k) {
                regs[n_in + k] = eval_super_one(dinsts[k], regs, vecs);
            }
            GpuVal128 got = regs[out_reg];
            GpuVal128 exp = vecs.expected[v];
            ulong xor_lo = got.lo ^ exp.lo;
            ulong xor_hi = got.hi ^ exp.hi;
            if (xor_lo != 0ul || xor_hi != 0ul) {
                vec_mismatches += 1u;
                uint ham = (uint)popcount(xor_lo) + (uint)popcount(xor_hi);
                bit_err += ham * 4u;
            }
        }
    }
    if (dry) {
        atomic_fetch_add_explicit(&fuel[1], 1u, memory_order_relaxed);
    }
    out_scores[tid] = GpuScore { bit_err, vec_mismatches };
}

// ============================================================================
// Wave 84 On-GPU Register-Resident STOKE Mutation + Early-Exit Scoring Kernel
// (`262,144` GPU threads/dispatch, `< 13 KB` seed upload, `< 110 KB` hit readback)
// ============================================================================

struct GpuStokeParams {
    uint n_seeds;
    uint n_cands;
    uint max_ops;
    uint max_keep_dist;
    uint palette_len;
    uint imms_len;
    uint shifts_len;
    uint n_const_pool;
    ulong rng_seed;
    uint palette[64];
    uint imms[16];
    uint shifts[16];
    uint n_trials;
    uint target_max_words;
    // The first thread's number: a batch done again in parts gives the same programs.
    uint base;
    // The most steps a thread may take.
    uint cap;
};

struct GpuStokeHit {
    uint seed_idx;
    uint bit_err;
    uint vec_mismatches;
    uint approx_words;
    GpuSuperCand cand;
};

__attribute__((always_inline)) static inline ulong stoke_rng_next(thread ulong& state) {
    state += 0x9E3779B97F4A7C15ul;
    ulong z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    return z ^ (z >> 31);
}

struct StokeImmRes {
    uint out_op;
    uint imm;
    ulong rng;
};

struct StokeInstRes {
    GpuSuperInst inst;
    ulong rng;
};

__attribute__((noinline)) StokeImmRes stoke_pick_imm(
    uint op,
    device const GpuStokeParams* params,
    uint bits,
    uint sm,
    ulong rng
) {
    StokeImmRes res = { op, 0u, rng };
    uint ilen = max(params->imms_len, 1u);
    uint slen = max(params->shifts_len, 1u);
    if (op == 1u || op == 128u) {
        ulong r = stoke_rng_next(res.rng);
        if (params->n_const_pool > 0u && (r & 3u) == 0u) {
            res.out_op = 128u;
            res.imm = (uint)((r >> 8) % (ulong)params->n_const_pool);
            return res;
        }
        res.out_op = 1u;
        res.imm = params->imms[(uint)((r >> 8) % (ulong)ilen)];
        return res;
    }
    if (op >= 29u && op <= 33u) {
        res.imm = params->imms[(uint)(stoke_rng_next(res.rng) % (ulong)ilen)];
        return res;
    }
    if (op == 28u || (op >= 34u && op <= 52u)) {
        res.imm = params->shifts[(uint)(stoke_rng_next(res.rng) % (ulong)slen)] & sm;
        return res;
    }
    if (op >= 61u && op <= 63u) {
        ulong r = stoke_rng_next(res.rng);
        uint lsb;
        uint fw;
        if ((r & 1u) == 0u) {
            // 50% context-guided bitfield extraction using spec shifts & common byte/bit widths!
            uint s_pick = (uint)((r >> 1) % (ulong)(slen + 1u));
            lsb = (s_pick == 0u) ? 0u : (params->shifts[s_pick - 1u] & sm);
            uint max_fw = max(min(bits - lsb, 63u), 1u);
            uint w_sel = (uint)((r >> 16) % 7u);
            uint cand_fw = (w_sel == 0u) ? 1u : ((w_sel == 1u) ? 4u : ((w_sel == 2u) ? 8u : ((w_sel == 3u) ? 16u : ((w_sel == 4u) ? 24u : ((w_sel == 5u) ? 32u : max_fw)))));
            fw = min(cand_fw, max_fw);
        } else {
            lsb = (uint)((r >> 1) % (ulong)bits);
            uint max_fw = max(min(bits - lsb, 63u), 1u);
            fw = 1u + (uint)((r >> 16) % (ulong)max_fw);
        }
        res.imm = (lsb & 63u) | ((fw & 63u) << 8);
        return res;
    }
    if (op >= 84u && op <= 86u) {
        uint w = 8u;
        uint pick = (uint)(stoke_rng_next(res.rng) % 3u);
        if (pick == 1u && bits > 16u) w = 16u;
        else if (pick == 2u && bits > 32u) w = 32u;
        res.imm = min(w, bits);
        return res;
    }
    return res;
}

__attribute__((noinline)) StokeInstRes stoke_make_random_inst(
    uint n_avail,
    device const GpuStokeParams* params,
    uint bits,
    uint sm,
    ulong rng
) {
    uint plen = clamp(params->palette_len, 1u, 64u);
    ulong r0 = stoke_rng_next(rng);
    ulong r1 = stoke_rng_next(rng);
    uint op = params->palette[(uint)(r0 % (ulong)plen)] & 0xFFu;
    uint avail = max(n_avail, 1u);
    uint a = (uint)((r0 >> 16) % (ulong)avail);
    uint b = (uint)((r1) % (ulong)avail);
    uint c = (uint)((r1 >> 16) % (ulong)avail);
    // Bias operand `a` toward the most recent register 40% of the time for tighter DAG chains.
    if (avail > 1u && ((r0 >> 40) & 7u) < 3u) {
        a = avail - 1u;
    }
    StokeImmRes ir = stoke_pick_imm(op, params, bits, sm, rng);
    uint word0 = (ir.out_op & 0xFFu) | ((a & 0xFFu) << 8) | ((b & 0xFFu) << 16) | ((c & 0xFFu) << 24);
    return StokeInstRes { GpuSuperInst { word0, ir.imm }, ir.rng };
}

__attribute__((always_inline)) static inline uint stoke_remap_del(uint r, uint dead_reg, uint repl_reg) {
    if (r == dead_reg) return repl_reg;
    if (r > dead_reg) return r - 1u;
    return r;
}

__attribute__((always_inline)) static inline uint stoke_remap_swap(uint r, uint r0, uint r1) {
    if (r == r0) return r1;
    if (r == r1) return r0;
    return r;
}

__attribute__((always_inline)) static inline uint stoke_op_arity(uint op) {
    if (op == 0u || op == 1u || op == 128u) return 0u;
    if (op == 2u || op == 15u || op == 16u || op == 20u
        || (op >= 29u && op <= 37u)
        || (op >= 53u && op <= 62u)
        || op == 70u || op == 71u
        || (op >= 84u && op <= 86u)) return 1u;
    if (op == 7u || op == 8u || (op >= 72u && op <= 75u)) return 3u;
    return 2u;
}

__attribute__((noinline)) bool stoke_eq_seed(
    threadgroup const GpuSuperInst* linsts,
    device const GpuSuperInst* dseed,
    uint n_insts
) {
    #pragma clang loop unroll(disable)
    for (uint k = 0u; k < n_insts; ++k) {
        if (linsts[k].word0 != dseed[k].word0 || linsts[k].imm != dseed[k].imm) {
            return false;
        }
    }
    return true;
}

kernel void superopt_stoke_mutate_score(
    device const GpuSuperCand* seeds      [[buffer(0)]],
    constant GpuSuperVecs& vecs           [[buffer(1)]],
    device GpuStokeHit* out_hits          [[buffer(2)]],
    device atomic_uint* hit_counts        [[buffer(3)]],
    device const GpuStokeParams* params   [[buffer(4)]],
    device atomic_uint* fuel              [[buffer(5)]],
    uint tid                              [[thread_position_in_grid]],
    uint lid                              [[thread_index_in_threadgroup]]
) {
    // Store the mutable 16-instruction candidate in threadgroup SRAM (`128 * 16 * 8 = 16 KB`, half of Apple
    // Silicon's 32 KB SRAM limit for full 2-TG/core occupancy) so Tier-12 & Tier-16 cones stay 100% on-GPU!
    threadgroup GpuSuperInst tg_insts[128][16];
    if (lid >= 128u || tid >= params->n_cands || params->n_seeds == 0u || vecs.ty == 4u) {
        return;
    }
    uint n_in = min(vecs.n_inputs, 8u);
    if (n_in == 0u) {
        return;
    }
    uint eff_max_ops = min(params->max_ops, min(16u, 20u - n_in));
    if (eff_max_ops == 0u) {
        return;
    }
    uint bits = min(vecs.bits, 64u);
    uint sm = bits - 1u;
    ulong mask = vecs.mask;
    uint n_vecs = min(vecs.n_vecs, 64u);

    uint id = params->base + tid;
    uint seed_idx = id % params->n_seeds;
    uint header = seeds[seed_idx].header;
    uint orig_n_insts = min(header & 0xFFu, eff_max_ops);
    uint orig_out_reg = min((header >> 8) & 0xFFu, n_in + orig_n_insts);
    if (orig_n_insts > 0u && orig_out_reg >= n_in + orig_n_insts) {
        orig_out_reg = n_in + orig_n_insts - 1u;
    } else if (orig_n_insts == 0u && n_in > 0u && orig_out_reg >= n_in) {
        orig_out_reg = 0u;
    }

    device const GpuSuperInst* dseed = seeds[seed_idx].insts;
    threadgroup GpuSuperInst* linsts = tg_insts[lid];
    uint max_keep = params->max_keep_dist;
    uint n_trials = clamp(params->n_trials, 1u, 4u);
    uint target_words = (params->target_max_words > 0u) ? min(params->target_max_words, eff_max_ops) : orig_n_insts;
    uint island_bin = seed_idx & 7u;
    ulong rng = params->rng_seed ^ ((ulong)id * 0x9E3779B97F4A7C15ul) ^ 0xD1B54A32D192ED03ul;
    ulong regs[20];
    GpuFuel f = fuel_begin_chunk(fuel, params->cap, 0u, 512u);
    f.chunk = 64u;
    bool dry = false;

    // Multi-trial per-thread loop reusing L1-cached `vecs`, `params`, and `dseed` across `2-4`
    // independent mutations per GPU thread (2x-4x sustained Metal throughput with zero extra dispatch overhead!).
    #pragma clang loop unroll(disable)
    for (uint trial = 0u; trial < n_trials && !dry; ++trial) {
        uint n_insts = orig_n_insts;
        uint out_reg = orig_out_reg;
        if (!so_pay(f, 1u + n_insts)) {
            dry = true;
            break;
        }
        #pragma clang loop unroll(disable)
        for (uint k = 0u; k < n_insts; ++k) {
            linsts[k] = dseed[k];
        }

        ulong r_steps = stoke_rng_next(rng);
        // 50% 1-step, 25% 2-step, 25% 3-step SRAM-resident SSA mutations!
        uint n_steps = ((r_steps & 3u) < 2u) ? 1u : (((r_steps & 3u) == 2u) ? 2u : 3u);
        bool changed = false;

        #pragma clang loop unroll(disable)
        for (uint step = 0u; step < n_steps; ++step) {
            // (A mutation moves at most all instructions.)
            if (!so_pay(f, 1u + n_insts)) {
                dry = true;
                break;
            }
            ulong r_mv = stoke_rng_next(rng);
            uint mv = (uint)(r_mv % 7u);
            if (n_insts == 0u) {
                mv = 4u;
            } else if (mv == 4u && n_insts >= target_words && trial != 0u) {
                // Bias trials 1..3 away from useless bloating inserts into shrinking deletes / 2-op fusion / opcode swaps!
                mv = ((r_mv & 8u) == 0u) ? 6u : (((r_mv & 16u) == 0u) ? 3u : 0u);
            }
            if (mv == 0u && n_insts > 0u) {
                // Opcode swap preserving existing valid operands (and picking valid imm for new op).
                uint pos = (uint)(stoke_rng_next(rng) % (ulong)n_insts);
                uint plen = clamp(params->palette_len, 1u, 64u);
                uint new_op = params->palette[(uint)(stoke_rng_next(rng) % (ulong)plen)] & 0xFFu;
                StokeImmRes ir = stoke_pick_imm(new_op, params, bits, sm, rng);
                rng = ir.rng;
                uint w0 = (linsts[pos].word0 & 0xFFFFFF00u) | (ir.out_op & 0xFFu);
                if (w0 != linsts[pos].word0 || ir.imm != linsts[pos].imm) changed = true;
                linsts[pos] = GpuSuperInst { w0, ir.imm };
            } else if (mv == 1u && n_insts > 0u) {
                // Arity-aware operand rewire (`0..arity`) to any valid earlier register `< n_in + pos`
                // (never wastes mutations editing unused `b`/`c` slots of 1-ary/2-ary ops!).
                uint pos = (uint)(stoke_rng_next(rng) % (ulong)n_insts);
                uint ar = stoke_op_arity(linsts[pos].word0 & 0xFFu);
                if (ar > 0u) {
                    uint avail = max(n_in + pos, 1u);
                    ulong r = stoke_rng_next(rng);
                    uint which = (uint)(r % (ulong)ar);
                    uint reg = (uint)((r >> 8) % (ulong)avail);
                    uint old_w0 = linsts[pos].word0;
                    uint w0 = old_w0;
                    if (which == 0u)      w0 = (w0 & 0xFFFF00FFu) | ((reg & 0xFFu) << 8);
                    else if (which == 1u) w0 = (w0 & 0xFF00FFFFu) | ((reg & 0xFFu) << 16);
                    else                  w0 = (w0 & 0x00FFFFFFu) | ((reg & 0xFFu) << 24);
                    if (w0 != old_w0) changed = true;
                    linsts[pos].word0 = w0;
                }
            } else if (mv == 2u && n_insts > 0u) {
                // Immediate / constant perturbation (or operand rewire if op has no immediate).
                uint pos = (uint)(stoke_rng_next(rng) % (ulong)n_insts);
                uint op = linsts[pos].word0 & 0xFFu;
                if (op == 1u || op == 128u || (op >= 28u && op <= 52u) || (op >= 61u && op <= 63u) || (op >= 84u && op <= 86u)) {
                    StokeImmRes ir = stoke_pick_imm(op, params, bits, sm, rng);
                    rng = ir.rng;
                    uint nw0 = (linsts[pos].word0 & 0xFFFFFF00u) | (ir.out_op & 0xFFu);
                    if (nw0 != linsts[pos].word0 || ir.imm != linsts[pos].imm) changed = true;
                    linsts[pos].word0 = nw0;
                    linsts[pos].imm = ir.imm;
                } else {
                    uint avail = max(n_in + pos, 1u);
                    uint reg = (uint)(stoke_rng_next(rng) % (ulong)avail);
                    uint nw0 = (linsts[pos].word0 & 0xFFFF00FFu) | ((reg & 0xFFu) << 8);
                    if (nw0 != linsts[pos].word0) changed = true;
                    linsts[pos].word0 = nw0;
                }
            } else if (mv == 3u && n_insts > 1u) {
                // SSA-safe instruction delete (shrinks program by 1 instruction; forwards either `a` or `b`!).
                ulong r_del = stoke_rng_next(rng);
                uint pos = (uint)(r_del % (ulong)n_insts);
                uint dead_reg = n_in + pos;
                uint ra = (linsts[pos].word0 >> 8) & 0xFFu;
                uint rb = (linsts[pos].word0 >> 16) & 0xFFu;
                uint cand_repl = ((r_del >> 32) & 1u) == 0u ? ra : rb;
                uint repl_reg = (cand_repl < dead_reg) ? cand_repl : ((ra < dead_reg) ? ra : 0u);
                #pragma clang loop unroll(disable)
                for (uint k = pos; k + 1u < n_insts; ++k) {
                    GpuSuperInst next_i = linsts[k + 1u];
                    uint op_k = next_i.word0 & 0xFFu;
                    uint a_k = stoke_remap_del((next_i.word0 >> 8) & 0xFFu, dead_reg, repl_reg);
                    uint b_k = stoke_remap_del((next_i.word0 >> 16) & 0xFFu, dead_reg, repl_reg);
                    uint c_k = stoke_remap_del((next_i.word0 >> 24) & 0xFFu, dead_reg, repl_reg);
                    linsts[k] = GpuSuperInst { op_k | (a_k << 8) | (b_k << 16) | (c_k << 24), next_i.imm };
                }
                out_reg = stoke_remap_del(out_reg, dead_reg, repl_reg);
                n_insts -= 1u;
                changed = true;
            } else if (mv == 6u && n_insts >= 2u) {
                // Wave 96 Correlated 2-Op -> 1-Op Peephole Fusion Burst:
                // Atomically fuses `(linsts[pos], linsts[pos + 1])` into ONE palette super-op (`AddLsl`, `Bic`,
                // `Ubfx`, `MAdd`, `CSInc`, `RorImm`, `Min`/`Max`, etc.) wired straight to their merged parent operands!
                ulong r_f = stoke_rng_next(rng);
                uint pos = (uint)(r_f % (ulong)(n_insts - 1u));
                uint r_p = n_in + pos;
                uint r_p1 = r_p + 1u;
                uint w0 = linsts[pos].word0;
                uint w1 = linsts[pos + 1u].word0;
                uint a0 = (w0 >> 8) & 0xFFu;
                uint b0 = (w0 >> 16) & 0xFFu;
                uint a1 = (w1 >> 8) & 0xFFu;
                uint b1 = (w1 >> 16) & 0xFFu;
                if (a0 >= r_p) a0 = 0u;
                if (b0 >= r_p) b0 = a0;
                uint u1 = (a1 < r_p) ? a1 : a0;
                uint u2 = (b1 < r_p) ? b1 : b0;
                uint na = ((r_f >> 16) & 1u) == 0u ? ((a1 == r_p) ? a0 : u1) : a0;
                uint nb = ((r_f >> 17) & 1u) == 0u ? ((b1 == r_p) ? a0 : u2) : b0;
                uint nc = ((r_f >> 18) & 1u) == 0u ? u1 : u2;
                uint plen = clamp(params->palette_len, 1u, 64u);
                uint new_op = params->palette[(uint)(stoke_rng_next(rng) % (ulong)plen)] & 0xFFu;
                StokeImmRes ir = stoke_pick_imm(new_op, params, bits, sm, rng);
                rng = ir.rng;
                linsts[pos] = GpuSuperInst {
                    (ir.out_op & 0xFFu) | ((na & 0xFFu) << 8) | ((nb & 0xFFu) << 16) | ((nc & 0xFFu) << 24),
                    ir.imm
                };
                #pragma clang loop unroll(disable)
                for (uint k = pos + 1u; k + 1u < n_insts; ++k) {
                    GpuSuperInst next_i = linsts[k + 1u];
                    uint op_k = next_i.word0 & 0xFFu;
                    uint a_k = stoke_remap_del((next_i.word0 >> 8) & 0xFFu, r_p1, r_p);
                    uint b_k = stoke_remap_del((next_i.word0 >> 16) & 0xFFu, r_p1, r_p);
                    uint c_k = stoke_remap_del((next_i.word0 >> 24) & 0xFFu, r_p1, r_p);
                    linsts[k] = GpuSuperInst { op_k | (a_k << 8) | (b_k << 16) | (c_k << 24), next_i.imm };
                }
                out_reg = stoke_remap_del(out_reg, r_p1, r_p);
                n_insts -= 1u;
                changed = true;
            } else if (mv == 4u && n_insts < eff_max_ops) {
                // SSA-safe instruction insert at random valid position `0..=n_insts`.
                uint pos = (uint)(stoke_rng_next(rng) % (ulong)(n_insts + 1u));
                uint ins_reg = n_in + pos;
                #pragma clang loop unroll(disable)
                for (uint k = n_insts; k > pos; --k) {
                    GpuSuperInst prev_i = linsts[k - 1u];
                    uint op_k = prev_i.word0 & 0xFFu;
                    uint a_k = (prev_i.word0 >> 8) & 0xFFu;
                    uint b_k = (prev_i.word0 >> 16) & 0xFFu;
                    uint c_k = (prev_i.word0 >> 24) & 0xFFu;
                    if (a_k >= ins_reg) a_k += 1u;
                    if (b_k >= ins_reg) b_k += 1u;
                    if (c_k >= ins_reg) c_k += 1u;
                    linsts[k] = GpuSuperInst { op_k | (a_k << 8) | (b_k << 16) | (c_k << 24), prev_i.imm };
                }
                StokeInstRes nr = stoke_make_random_inst(ins_reg, params, bits, sm, rng);
                rng = nr.rng;
                linsts[pos] = nr.inst;
                if (out_reg >= ins_reg) out_reg += 1u;
                n_insts += 1u;
                changed = true;
            } else if (n_insts > 0u) {
                // Replace instruction (50%), adjacent swap (25%), or output retarget (25%).
                uint sub = (uint)(stoke_rng_next(rng) & 3u);
                if (sub < 2u) {
                    uint pos = (uint)(stoke_rng_next(rng) % (ulong)n_insts);
                    StokeInstRes nr = stoke_make_random_inst(n_in + pos, params, bits, sm, rng);
                    rng = nr.rng;
                    if (nr.inst.word0 != linsts[pos].word0 || nr.inst.imm != linsts[pos].imm) changed = true;
                    linsts[pos] = nr.inst;
                } else if (sub == 2u && n_insts >= 2u) {
                    uint pos = (uint)(stoke_rng_next(rng) % (ulong)(n_insts - 1u));
                    uint r0 = n_in + pos;
                    uint r1 = r0 + 1u;
                    uint w1 = linsts[pos + 1u].word0;
                    uint a1 = (w1 >> 8) & 0xFFu;
                    uint b1 = (w1 >> 16) & 0xFFu;
                    uint c1 = (w1 >> 24) & 0xFFu;
                    if (a1 != r0 && b1 != r0 && c1 != r0) {
                        GpuSuperInst tmp = linsts[pos];
                        linsts[pos] = linsts[pos + 1u];
                        linsts[pos + 1u] = tmp;
                        #pragma clang loop unroll(disable)
                        for (uint k = pos + 2u; k < n_insts; ++k) {
                            uint wk = linsts[k].word0;
                            uint op_k = wk & 0xFFu;
                            uint ak = stoke_remap_swap((wk >> 8) & 0xFFu, r0, r1);
                            uint bk = stoke_remap_swap((wk >> 16) & 0xFFu, r0, r1);
                            uint ck = stoke_remap_swap((wk >> 24) & 0xFFu, r0, r1);
                            linsts[k].word0 = op_k | (ak << 8) | (bk << 16) | (ck << 24);
                        }
                        out_reg = stoke_remap_swap(out_reg, r0, r1);
                        changed = true;
                    }
                } else {
                    uint total_r = n_in + n_insts;
                    ulong r = stoke_rng_next(rng);
                    uint new_out = ((r & 3u) < 2u) ? (total_r - 1u) : (uint)((r >> 8) % (ulong)total_r);
                    if (new_out != out_reg) changed = true;
                    out_reg = new_out;
                }
            }
        }
        if (dry) {
            break;
        }
        if (!changed) {
            continue;
        }

        // Wave 90 2-stage in-kernel register filter:
        // - Stage 1 (`0..fast_vecs`, `<= 16` vecs): fast early-exit scoring (`bit_err > max_keep`) — 99.9% of
        //   mutations exit in 1-4 vectors at full 16-vec GPU throughput!
        // - Stage 2 (`fast_vecs..n_vecs`, up to 64 vecs): ONLY when `vec_mismatches == 0` and `n_insts <= target_words`,
        //   confirm EVERY remaining vector in registers before claiming a Tier-0/Tier-1 slot (zero 16-vec false positives!).
        uint fast_vecs = min(n_vecs, 16u);
        uint bit_err = 0u;
        uint vec_mismatches = 0u;
        bool passed = true;
        #pragma clang loop unroll(disable)
        for (uint v = 0u; v < fast_vecs; ++v) {
            if (!so_pay(f, n_in + n_insts + 1u)) {
                dry = true;
                break;
            }
            #pragma clang loop unroll(disable)
            for (uint i = 0u; i < n_in; ++i) {
                regs[i] = vecs.inputs[v][i].lo & mask;
            }
            #pragma clang loop unroll(disable)
            for (uint k = 0u; k < n_insts; ++k) {
                GpuSuperInst inst = linsts[k];
                regs[n_in + k] = eval_scalar_super(inst, regs, 20u, vecs, bits, sm, mask);
            }
            ulong got_lo = regs[out_reg];
            ulong exp_lo = vecs.expected[v].lo & mask;
            ulong xor_lo = got_lo ^ exp_lo;
            if (xor_lo != 0ul) {
                vec_mismatches += 1u;
                uint ham = (uint)popcount(xor_lo);
                ulong d1 = got_lo - exp_lo;
                ulong d2 = exp_lo - got_lo;
                ulong diff = (d1 < d2) ? d1 : d2;
                uint arith = 64u - (uint)clz(diff);
                bit_err += ham * 4u + arith;
                if (bit_err > max_keep) {
                    passed = false;
                    break;
                }
            }
        }
        if (dry) {
            break;
        }
        if (!passed) {
            continue;
        }
        // Wave 96 Zero-Register-Bloat Stage-2 Confirmation:
        // Stage 2 (16..64 vecs) runs FIRST on `vec_mismatches == 0` with ZERO extra inner loops (restoring full
        // Apple AGX occupancy & 18-25M+/s!), while `out_reg < n_in` promotes 0-op retarget wins straight to Tier 0!
        uint eff_words = (out_reg < n_in) ? 0u : n_insts;
        if (vec_mismatches == 0u) {
            if (n_insts > target_words) {
                continue;
            }
            if (n_vecs > fast_vecs) {
                #pragma clang loop unroll(disable)
                for (uint v = fast_vecs; v < n_vecs; ++v) {
                    if (!so_pay(f, n_in + n_insts + 1u)) {
                        dry = true;
                        break;
                    }
                    #pragma clang loop unroll(disable)
                    for (uint i = 0u; i < n_in; ++i) {
                        regs[i] = vecs.inputs[v][i].lo & mask;
                    }
                    #pragma clang loop unroll(disable)
                    for (uint k = 0u; k < n_insts; ++k) {
                        GpuSuperInst inst = linsts[k];
                        regs[n_in + k] = eval_scalar_super(inst, regs, 20u, vecs, bits, sm, mask);
                    }
                    if (regs[out_reg] != (vecs.expected[v].lo & mask)) {
                        passed = false;
                        break;
                    }
                }
                if (dry) {
                    break;
                }
                if (!passed) {
                    continue;
                }
            }
        }

        // 3-tier priority hit buffer (`512` slots, `10` atomic counters):
        // - Tier 0 (`[0..192)`, `hit_counts[0]`): STRICTLY SHORTER wins (`eff_words < target_words`) — NEVER crowded out!
        // - Tier 1 (`[192..320)`, `hit_counts[1]`): EQUAL-LENGTH distinct zero-error variants (`eff_words == target_words`).
        // - Tier 2 (`[320..512)`, `hit_counts[2 + (seed_idx & 7)]`): per-island stratified near-misses (24/island so all 8 PT islands evolve!).
        uint dst_slot = 512u;
        if (vec_mismatches == 0u) {
            if (eff_words < target_words) {
                if (atomic_load_explicit(&hit_counts[0], memory_order_relaxed) < 192u) {
                    uint s = atomic_fetch_add_explicit(&hit_counts[0], 1u, memory_order_relaxed);
                    if (s < 192u) {
                        dst_slot = s;
                    }
                }
            } else if (eff_words == target_words) {
                if (!so_pay(f, 1u + n_insts)) {
                    dry = true;
                    break;
                }
                if (n_insts == orig_n_insts && out_reg == orig_out_reg && stoke_eq_seed(linsts, dseed, n_insts)) {
                    continue;
                }
                if (atomic_load_explicit(&hit_counts[1], memory_order_relaxed) < 128u) {
                    uint s = atomic_fetch_add_explicit(&hit_counts[1], 1u, memory_order_relaxed);
                    if (s < 128u) {
                        dst_slot = 192u + s;
                    }
                }
            }
        } else if (n_insts <= target_words || (trial == 0u && (id & 3u) == 0u)) {
            uint cnt_idx = 2u + island_bin;
            if (atomic_load_explicit(&hit_counts[cnt_idx], memory_order_relaxed) < 24u) {
                uint s = atomic_fetch_add_explicit(&hit_counts[cnt_idx], 1u, memory_order_relaxed);
                if (s < 24u) {
                    dst_slot = 320u + island_bin * 24u + s;
                }
            }
        }
        // (Paid for whether there is room for the hit or not, so that a thread's steps do not depend on the others.)
        if (!so_pay(f, 1u + n_insts)) {
            dry = true;
            break;
        }
        if (dst_slot < 512u) {
            out_hits[dst_slot].seed_idx = seed_idx;
            out_hits[dst_slot].bit_err = bit_err;
            out_hits[dst_slot].vec_mismatches = vec_mismatches;
            out_hits[dst_slot].approx_words = eff_words;
            out_hits[dst_slot].cand.header = (n_insts & 0xFFu) | ((out_reg & 0xFFu) << 8);
            // Which thread and trial it came from: the host sorts by it.
            out_hits[dst_slot].cand.pad = id * 8u + trial;
            #pragma clang loop unroll(disable)
            for (uint k = 0u; k < n_insts; ++k) {
                out_hits[dst_slot].cand.insts[k] = linsts[k];
            }
        }
    }
    if (dry) {
        atomic_fetch_add_explicit(&fuel[1], 1u, memory_order_relaxed);
    }
}
