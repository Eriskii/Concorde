// Stable LSD radix sort passes over (key, u32 value) pairs. The library prelude defines `radix_key_t` and
// `RADIX_K(name)`, which names the kernel for the key type.
//
// A tile is 4096 consecutive items, owned by one threadgroup of 8 SIMD groups. SIMD group g owns the contiguous
// 512 items [g * 512, (g + 1) * 512) of the tile and walks them 32 at a time, so the order (SIMD group, round,
// lane) equals the original item order. That makes every rank below the stable rank.
// Per round, lanes find their peers (lanes with the same digit) with ballots, the peer rank comes from popcount, and
// the SIMD group's running per-digit counts live in threadgroup memory, so no threadgroup barrier is needed
// inside the loop.
//
// Histogram layout is digit-major: hist[digit * num_tiles + tile]. Its exclusive scan (done by the host with the
// shared scan) is the global output offset of the first item of (digit, tile), which keeps the pass stable.

#define RADIX_TG 256u
#define RADIX_SGS 8u
#define RADIX_ITEMS 16u
#define RADIX_SG_SPAN (32u * RADIX_ITEMS)
#define RADIX_TILE (RADIX_SGS * RADIX_SG_SPAN)
#define RADIX_BINS 256u

// Lanes of the SIMD group whose digit equals `d` (bit i set = lane i).
inline uint radix_peers(uint d, uint bits) {
    uint m = 0xFFFFFFFFu;
    for (uint b = 0; b < bits; b++) {
        bool bit = ((d >> b) & 1u) != 0u;
        uint bal = uint(static_cast<ulong>(simd_ballot(bit)));
        m &= bit ? bal : ~bal;
    }
    return m;
}

inline uint radix_digit(radix_key_t key, uint shift, uint bits) {
    return uint((key >> shift) & radix_key_t((1u << bits) - 1u));
}

inline uint radix_valid_mask(bool valid) {
    return uint(static_cast<ulong>(simd_ballot(valid)));
}

// Per-tile digit counts -> hist[digit * num_tiles + tile].
kernel void RADIX_K(radix_hist)(
    device const radix_key_t* keys [[buffer(0)]],
    device uint*              hist [[buffer(1)]],
    constant uint&            n    [[buffer(2)]],
    constant uint2&           pass_info [[buffer(3)]],   // x = shift, y = digit bits (<= 8)
    uint lid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint cnt[RADIX_SGS * RADIX_BINS];
    for (uint s = 0; s < RADIX_SGS; s++) cnt[s * RADIX_BINS + lid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint shift = pass_info.x;
    uint bits = pass_info.y;
    uint sg_base = tg_id * RADIX_TILE + sg_id * RADIX_SG_SPAN;
    for (uint k = 0; k < RADIX_ITEMS; k++) {
        uint i = sg_base + k * 32u + lane;
        bool valid = i < n;
        uint d = valid ? radix_digit(keys[i], shift, bits) : 0u;
        uint peers = radix_peers(d, bits) & radix_valid_mask(valid);
        if (valid && lane == ctz(peers)) cnt[sg_id * RADIX_BINS + d] += popcount(peers);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < (1u << bits)) {
        uint num_tiles = (n + RADIX_TILE - 1u) / RADIX_TILE;
        uint total = 0u;
        for (uint s = 0; s < RADIX_SGS; s++) total += cnt[s * RADIX_BINS + lid];
        hist[lid * num_tiles + tg_id] = total;
    }
}

// Moves every item of the tile to offsets[digit * num_tiles + tile] + (rank among same-digit items of the tile).
kernel void RADIX_K(radix_scatter)(
    device const radix_key_t* keys_in  [[buffer(0)]],
    device const uint*        vals_in  [[buffer(1)]],
    device radix_key_t*       keys_out [[buffer(2)]],
    device uint*              vals_out [[buffer(3)]],
    device const uint*        offsets  [[buffer(4)]],
    constant uint&            n        [[buffer(5)]],
    constant uint2&           pass_info [[buffer(6)]],   // x = shift, y = digit bits (<= 8)
    uint lid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint cnt[RADIX_SGS * RADIX_BINS];
    threadgroup uint gbase[RADIX_BINS];
#if RADIX_STAGED
    threadgroup uint dstart_tg[RADIX_BINS];
    threadgroup uint sgt[RADIX_SGS];
    threadgroup uint stage[RADIX_TILE];
    threadgroup uchar stage_d[RADIX_TILE];
#endif
    for (uint s = 0; s < RADIX_SGS; s++) cnt[s * RADIX_BINS + lid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint shift = pass_info.x;
    uint bits = pass_info.y;
    uint sg_base = tg_id * RADIX_TILE + sg_id * RADIX_SG_SPAN;
    uint lower = (1u << lane) - 1u;

    radix_key_t key[RADIX_ITEMS];
    uint val[RADIX_ITEMS];
    uint rnk[RADIX_ITEMS];
    #pragma unroll
    for (uint k = 0; k < RADIX_ITEMS; k++) {
        uint i = sg_base + k * 32u + lane;
        bool valid = i < n;
        key[k] = valid ? keys_in[i] : radix_key_t(0);
        val[k] = valid ? vals_in[i] : 0u;
        uint d = radix_digit(key[k], shift, bits);
        uint peers = radix_peers(d, bits) & radix_valid_mask(valid);
        uint base = cnt[sg_id * RADIX_BINS + d];
        rnk[k] = (base + popcount(peers & lower)) | (d << 16);   // rank < 512, digit < 256
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (valid && lane == ctz(peers)) cnt[sg_id * RADIX_BINS + d] = base + popcount(peers);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#if RADIX_STAGED
    // Staged write-out (u32 keys): sort the tile in threadgroup memory first, so that consecutive threads write
    // consecutive output positions (each digit run of the tile is contiguous in the output).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint num_tiles = (n + RADIX_TILE - 1u) / RADIX_TILE;
    uint tot = 0u;
    if (lid < (1u << bits)) {
        uint run = 0u;
        for (uint s = 0; s < RADIX_SGS; s++) {
            uint c = cnt[s * RADIX_BINS + lid];
            cnt[s * RADIX_BINS + lid] = run;
            run += c;
        }
        tot = run;
    }
    uint pre = simd_prefix_exclusive_sum(tot);
    uint sg_tot = simd_sum(tot);
    if (lane == 0) sgt[sg_id] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint s = 0; s < sg_id; s++) sg_off += sgt[s];
    if (lid < (1u << bits)) {
        uint dstart = pre + sg_off;                 // first tile position of this digit
        dstart_tg[lid] = dstart;
        gbase[lid] = offsets[lid * num_tiles + tg_id] - dstart;   // global position = gbase[digit] + tile position
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint k = 0; k < RADIX_ITEMS; k++) {
        uint i = sg_base + k * 32u + lane;
        if (i < n) {
            uint d = rnk[k] >> 16;
            uint t = dstart_tg[d] + cnt[sg_id * RADIX_BINS + d] + (rnk[k] & 0xFFFFu);
            rnk[k] = t;
            stage[t] = key[k];
            stage_d[t] = uchar(d);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint m = min(RADIX_TILE, n - tg_id * RADIX_TILE);
    for (uint s = lid; s < m; s += RADIX_TG) keys_out[gbase[stage_d[s]] + s] = stage[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint k = 0; k < RADIX_ITEMS; k++) {
        if (sg_base + k * 32u + lane < n) stage[rnk[k]] = val[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = lid; s < m; s += RADIX_TG) vals_out[gbase[stage_d[s]] + s] = stage[s];
#else
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < (1u << bits)) {
        uint num_tiles = (n + RADIX_TILE - 1u) / RADIX_TILE;
        uint run = 0u;
        for (uint s = 0; s < RADIX_SGS; s++) {
            uint c = cnt[s * RADIX_BINS + lid];
            cnt[s * RADIX_BINS + lid] = run;
            run += c;
        }
        gbase[lid] = offsets[lid * num_tiles + tg_id];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint k = 0; k < RADIX_ITEMS; k++) {
        uint i = sg_base + k * 32u + lane;
        if (i < n) {
            uint d = rnk[k] >> 16;
            uint pos = gbase[d] + cnt[sg_id * RADIX_BINS + d] + (rnk[k] & 0xFFFFu);
            keys_out[pos] = key[k];
            vals_out[pos] = val[k];
        }
    }
#endif
}
