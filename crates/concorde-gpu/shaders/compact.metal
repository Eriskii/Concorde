// Stream compaction kernels. `offsets` is the exclusive scan of the 0/1 `flags`.

// indices[offsets[i]] = i for every i with flags[i] != 0.
kernel void ops_compact_indices(
    device const uint* flags   [[buffer(0)]],
    device const uint* offsets [[buffer(1)]],
    device uint*       indices [[buffer(2)]],
    constant uint&     n       [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n && flags[gid] != 0u) indices[offsets[gid]] = gid;
}

// dst[offsets[i]] = src[i] for every i with flags[i] != 0.
kernel void ops_scatter_kept_u32(
    device const uint* flags   [[buffer(0)]],
    device const uint* offsets [[buffer(1)]],
    device const uint* src     [[buffer(2)]],
    device uint*       dst     [[buffer(3)]],
    constant uint&     n       [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n && flags[gid] != 0u) dst[offsets[gid]] = src[gid];
}
