#include <metal_stdlib>
using namespace metal;

// Bitset dataflow (slot liveness, concorde-exotic `flow`) on the GPU, two ways:
//
// - `fl_rr`: one thread per (function, bit word): round-robin passes over the blocks in reverse order, as the CPU
//   solves it (`flow::solve_rr`), each fact word an independent problem. Loops: passes (at most `pass_cap`, clamped
//   to FL_PASS_CAP), blocks (the function's count, clamped to FL_NB_CAP), successors (the block's, clamped to
//   FL_DEG_CAP). A thread that runs out of passes writes FL_FUEL.
// - `fl_sg8`: one simdgroup per function of at most 8 blocks and 64 facts, on the simdgroup matrix units: the
//   successor matrix S (8 x 8) times the live-in tiles (8 x 8, eight of them for 64 facts) in fp16 0/1 values, then
//   out = min(S in, 1), in = max(use, out * !def), for `rounds` synchronous rounds (clamped to FL_ROUNDS_CAP); the
//   twin is `flow::solve_jacobi`. Every loop has a constant trip count or a clamped one.

constant uint FL_PASS_CAP = 64;
constant uint FL_NB_CAP = 4096;
constant uint FL_DEG_CAP = 64;
constant uint FL_ROUNDS_CAP = 16;
constant uint FL_FUEL = 0xFFFFFFFFu;

struct FlFunc {
    uint b0;
    uint nb;
    uint w;
    uint word0;
};

struct RrP {
    uint n;
    uint pass_cap;
};

kernel void fl_rr(device const FlFunc* funcs [[buffer(0)]], device const uint* item_f [[buffer(1)]],
                  device const uint* item_k [[buffer(2)]], device const uint* succ_lo [[buffer(3)]],
                  device const uint* succ [[buffer(4)]], device const ulong* uses [[buffer(5)]],
                  device const ulong* defs [[buffer(6)]], device ulong* live [[buffer(7)]],
                  device uint* status [[buffer(8)]], constant RrP& p [[buffer(9)]],
                  uint tid [[thread_position_in_grid]]) {
    if (tid >= p.n) {
        return;
    }
    FlFunc f = funcs[item_f[tid]];
    uint w = f.w;
    uint base = f.word0 + item_k[tid];
    uint nb = min(f.nb, FL_NB_CAP);
    for (uint i = 0; i < nb; i++) {
        live[base + i * w] = uses[base + i * w];
    }
    uint cap = min(p.pass_cap, FL_PASS_CAP);
    uint passes = 0;
    bool changed = true;
    for (uint ps = 0; ps < cap && changed; ps++) {
        changed = false;
        for (uint ii = 0; ii < nb; ii++) {
            uint i = nb - 1 - ii;
            uint g = f.b0 + i;
            uint s0 = succ_lo[g];
            uint deg = min(succ_lo[g + 1] - s0, FL_DEG_CAP);
            ulong o = 0;
            for (uint e = 0; e < deg; e++) {
                o |= live[base + succ[s0 + e] * w];
            }
            uint at = base + i * w;
            ulong v = uses[at] | (o & ~defs[at]);
            if (v != live[at]) {
                live[at] = v;
                changed = true;
            }
        }
        passes++;
    }
    status[tid] = changed ? FL_FUEL : passes;
}

struct Sg8P {
    uint n;
    uint rounds;
};

constant uint SG8_PER_TG = 4;

kernel void fl_sg8(device const FlFunc* funcs [[buffer(0)]], device const uint* item_f [[buffer(1)]],
                   device const uint* succ_lo [[buffer(2)]], device const uint* succ [[buffer(3)]],
                   device const ulong* uses [[buffer(4)]], device const ulong* defs [[buffer(5)]],
                   device ulong* live [[buffer(6)]], constant Sg8P& p [[buffer(7)]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half tS[SG8_PER_TG][64];
    threadgroup half tU[SG8_PER_TG][512];
    threadgroup half tK[SG8_PER_TG][512];
    uint item = tg * SG8_PER_TG + sg;
    if (item >= p.n) {
        return;
    }
    FlFunc f = funcs[item_f[item]];
    uint nb = min(f.nb, 8u);
    // S: row i holds block i's successors (liveness flows from successors to the block).
    for (uint t = 0; t < 2; t++) {
        uint e = lane * 2 + t;
        uint i = e / 8, j = e % 8;
        half v = 0.0h;
        if (i < nb) {
            uint g = f.b0 + i;
            uint s0 = succ_lo[g];
            uint deg = min(succ_lo[g + 1] - s0, 8u);
            for (uint k = 0; k < deg; k++) {
                if (succ[s0 + k] == j) {
                    v = 1.0h;
                }
            }
        }
        tS[sg][e] = v;
    }
    // use and !def as 0/1 tiles, 8 blocks x 64 facts, row-major.
    for (uint t = 0; t < 16; t++) {
        uint e = lane * 16 + t;
        uint i = e / 64, b = e % 64;
        ulong u = i < nb ? uses[f.word0 + i] : 0ul;
        ulong d = i < nb ? defs[f.word0 + i] : ~0ul;
        tU[sg][e] = (u >> b) & 1ul ? 1.0h : 0.0h;
        tK[sg][e] = (d >> b) & 1ul ? 0.0h : 1.0h;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 S;
    simdgroup_load(S, &tS[sg][0], 8);
    simdgroup_half8x8 U[8], K[8], In[8];
    for (uint t = 0; t < 8; t++) {
        simdgroup_load(U[t], &tU[sg][8 * t], 64);
        simdgroup_load(K[t], &tK[sg][8 * t], 64);
        In[t] = U[t];
    }
    uint rounds = min(p.rounds, FL_ROUNDS_CAP);
    const simdgroup_half8x8 One = make_filled_simdgroup_matrix<half, 8, 8>(1.0h);
    const auto U1 = One.thread_elements();
    const simdgroup_half8x8 Tiny = make_filled_simdgroup_matrix<half, 8, 8>(0x1p-14h);
    const auto Eps = Tiny.thread_elements();
    for (uint r = 0; r < rounds; r++) {
        simdgroup_half8x8 O[8];
        for (uint t = 0; t < 8; t++) {
            simdgroup_multiply(O[t], S, In[t]);
        }
        for (uint t = 0; t < 8; t++) {
            thread auto& o = O[t].thread_elements();
            thread auto& u = U[t].thread_elements();
            thread auto& k = K[t].thread_elements();
            thread auto& x = In[t].thread_elements();
            // The storage is the abstract whole matrix (`vec<half, 64>`), lane-distributed by the compiler; metal's
            // min and max have no overload for it, so with 0/1 values: c = o / (o + 2^-14) is exactly 0 for a count
            // of 0 and 1 for a count of 1..8 (o + 2^-14 rounds to o), and in = u + c k (1 - u) = max(u, c k).
            x = u + (o / (o + Eps)) * k * (U1 - u);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0; t < 8; t++) {
        simdgroup_store(In[t], &tU[sg][8 * t], 64);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < nb) {
        ulong bits = 0;
        for (uint b = 0; b < 64; b++) {
            if (tU[sg][lane * 64 + b] > 0.5h) {
                bits |= 1ul << b;
            }
        }
        live[f.word0 + lane] = bits;
    }
}
