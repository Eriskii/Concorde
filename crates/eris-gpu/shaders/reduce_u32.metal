// u32 reductions (sum, max, min): 256 threads x 16 strided items = 4096 items per threadgroup, one output per group.
// Level k writes one partial per group; the host (or planner) repeats until a single group remains.

#include <metal_stdlib>
using namespace metal;

#define RED_TG 256u
#define RED_ITEMS 16u
#define RED_TILE (RED_TG * RED_ITEMS)

inline uint red_add(uint a, uint b) { return a + b; }
inline uint red_max(uint a, uint b) { return max(a, b); }
inline uint red_min(uint a, uint b) { return min(a, b); }

#define DEFINE_REDUCE(NAME, IDENT, OP, SIMD_OP)                                                         \
kernel void NAME(                                                                                       \
    device const uint* in_data [[buffer(0)]],                                                           \
    device uint*       out     [[buffer(1)]],                                                           \
    constant uint&     n       [[buffer(2)]],                                                           \
    uint lid      [[thread_index_in_threadgroup]],                                                      \
    uint tg_id    [[threadgroup_position_in_grid]],                                                     \
    uint lane     [[thread_index_in_simdgroup]],                                                        \
    uint sg_id    [[simdgroup_index_in_threadgroup]],                                                   \
    uint sg_count [[simdgroups_per_threadgroup]]                                                        \
) {                                                                                                     \
    threadgroup uint part[32];                                                                          \
    uint acc = (IDENT);                                                                                 \
    uint base = tg_id * RED_TILE + lid;                                                                 \
    for (uint k = 0; k < RED_ITEMS; k++) {                                                              \
        uint i = base + k * RED_TG;                                                                     \
        if (i < n) acc = OP(acc, in_data[i]);                                                           \
    }                                                                                                   \
    acc = SIMD_OP(acc);                                                                                 \
    if (lane == 0) part[sg_id] = acc;                                                                   \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                    \
    if (sg_id == 0) {                                                                                   \
        uint x = (lane < sg_count) ? part[lane] : (IDENT);                                              \
        x = SIMD_OP(x);                                                                                 \
        if (lane == 0) out[tg_id] = x;                                                                  \
    }                                                                                                   \
}

DEFINE_REDUCE(reduce_sum_u32, 0u, red_add, simd_sum)
DEFINE_REDUCE(reduce_max_u32, 0u, red_max, simd_max)
DEFINE_REDUCE(reduce_min_u32, 0xFFFFFFFFu, red_min, simd_min)
