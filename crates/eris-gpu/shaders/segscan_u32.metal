// Segmented exclusive/inclusive u32 prefix sum with head flags. 1024 items per threadgroup (256 threads x 4).
//
// Block kernel: scans each block as if it were alone (carry-in 0) and emits the block aggregate
//   (any head in block?, sum from the last head, inclusive, to the end of the block) plus the block-local index
//   of the first head. The aggregates are scanned recursively (inclusive) by the same kernel; the result for
//   block b - 1 is the carry-in of block b, added by `segscan_u32_add_carry` to the items before block b's first head.

#include <metal_stdlib>
using namespace metal;

#define SEG_BLOCK_ITEMS 1024u
#define SEG_NO_HEAD 0xFFFFFFFFu

// Segmented scan over the 32 lanes of a SIMD group of (head flag `has`, value `w`).
//   carry: sum of w from the last head lane strictly before this lane (inclusive of it) up to lane - 1, or the sum
//          of all earlier lanes if there is no earlier head;  seen: some earlier lane has a head.
//   tail/any: for the whole group, sum from its last head lane (inclusive) to the end, or the total if no head;
//          whether any lane has a head.
inline void simd_seg_scan(bool has, uint w, uint lane, thread uint& carry, thread bool& seen, thread uint& tail,
                          thread bool& any_head) {
    uint heads = uint(static_cast<ulong>(simd_ballot(has)));
    uint pw = simd_prefix_exclusive_sum(w);
    uint total = simd_sum(w);
    uint before = heads & ((1u << lane) - 1u);
    seen = before != 0u;
    uint s = seen ? (31u - clz(before)) : 0u;
    uint ps = simd_shuffle(pw, ushort(s));
    carry = seen ? (pw - ps) : pw;
    any_head = heads != 0u;
    uint last = any_head ? (31u - clz(heads)) : 0u;
    uint plast = simd_shuffle(pw, ushort(last));
    tail = any_head ? (total - plast) : total;
}

kernel void segscan_u32_blocks(
    device const uint* values      [[buffer(0)]],
    device const uint* flags       [[buffer(1)]],
    device uint*       out         [[buffer(2)]],
    device uint*       block_sums  [[buffer(3)]],
    device uint*       block_flags [[buffer(4)]],
    device uint*       block_first [[buffer(5)]],
    constant uint&     n           [[buffer(6)]],
    constant uint&     inclusive   [[buffer(7)]],
    uint lid      [[thread_index_in_threadgroup]],
    uint tg_id    [[threadgroup_position_in_grid]],
    uint lane     [[thread_index_in_simdgroup]],
    uint sg_id    [[simdgroup_index_in_threadgroup]],
    uint sg_count [[simdgroups_per_threadgroup]]
) {
    threadgroup uint sg_tail[32];
    threadgroup uint sg_any[32];
    threadgroup uint sg_first[32];
    threadgroup uint sg_carry[32];

    uint base = tg_id * SEG_BLOCK_ITEMS + lid * 4;
    uint v[4];
    uint ex[4];
    uint r = 0;
    bool has = false;
    uint first_k = 4;
    for (uint k = 0; k < 4; k++) {
        uint i = base + k;
        bool in_range = i < n;
        v[k] = in_range ? values[i] : 0u;
        if (in_range && flags[i] != 0u) {
            r = 0;
            if (!has) first_k = k;
            has = true;
        }
        ex[k] = r;
        r += v[k];
    }

    uint carry, tail;
    bool seen, any_head;
    simd_seg_scan(has, r, lane, carry, seen, tail, any_head);
    uint sg_min = simd_min(has ? (lid * 4 + first_k) : SEG_NO_HEAD);
    if (lane == 0) {
        sg_tail[sg_id] = tail;
        sg_any[sg_id] = any_head ? 1u : 0u;
        sg_first[sg_id] = sg_min;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        bool in_sg = lane < sg_count;
        uint c2, tail2;
        bool seen2, any2;
        simd_seg_scan(in_sg && sg_any[lane] != 0u, in_sg ? sg_tail[lane] : 0u, lane, c2, seen2, tail2, any2);
        uint fmin = simd_min(in_sg ? sg_first[lane] : SEG_NO_HEAD);
        if (in_sg) sg_carry[lane] = c2;
        if (lane == 0) {
            block_sums[tg_id] = tail2;
            block_flags[tg_id] = any2 ? 1u : 0u;
            block_first[tg_id] = fmin;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = seen ? carry : (carry + sg_carry[sg_id]);
    for (uint k = 0; k < 4; k++) {
        if (base + k < n) {
            out[base + k] = ex[k] + (k < first_k ? c : 0u) + (inclusive != 0u ? v[k] : 0u);
        }
    }
}

// Adds the carry-in of each block (inclusive result of the previous block) to the items before its first head.
kernel void segscan_u32_add_carry(
    device uint*       out         [[buffer(0)]],
    device const uint* carry_incl  [[buffer(1)]],
    device const uint* block_first [[buffer(2)]],
    constant uint&     n           [[buffer(3)]],
    uint lid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    if (tg_id == 0) return;
    uint c = carry_incl[tg_id - 1];
    if (c == 0u) return;
    uint first = block_first[tg_id];
    uint base = tg_id * SEG_BLOCK_ITEMS + lid * 4;
    for (uint k = 0; k < 4; k++) {
        if (lid * 4 + k < first && base + k < n) out[base + k] += c;
    }
}
