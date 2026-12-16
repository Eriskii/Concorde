// Elementwise u32 kernels and the dispatch planner. One thread per element, 256 threads per group.
// `n` is a `constant uint&` bound either with setBytes (host length) or with a GPU-written count buffer.

#include <metal_stdlib>
using namespace metal;

// Writes, for each level l < levels, indirect grid { groups, 1, 1 } at args[128 * l] and derived count
// groups * mult at args[128 * l + 64] (both 256-byte aligned for MTLGPUFamilyMac2 constant buffer bindings), where
// groups = ceil(m / per_group), m = n for level 0 and m = groups of level l - 1 afterwards.
// `n` is clamped to the capacity the host sized the buffers for (`p.w`): a count written past it on the GPU can never
// size a grid beyond the buffers, or beyond the time the caller planned for (docs/GPU-SAFETY.md).
kernel void ops_plan_chain(
    constant uint&  n    [[buffer(0)]],
    constant uint4& p    [[buffer(1)]],   // x = per_group, y = levels, z = mult, w = capacity
    device uint*    args [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0) return;
    uint m = min(n, p.w);
    for (uint l = 0; l < p.y; l++) {
        uint g = m / p.x + ((m % p.x) != 0u ? 1u : 0u);
        uint base = l * 128u;
        args[base + 0u] = g;
        args[base + 1u] = 1u;
        args[base + 2u] = 1u;
        args[base + 64u] = g * p.z;
        m = g;
    }
}

kernel void ops_fill_u32(
    device uint*   out   [[buffer(0)]],
    constant uint& n     [[buffer(1)]],
    constant uint& value [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) out[gid] = value;
}

kernel void ops_iota_u32(
    device uint*   out   [[buffer(0)]],
    constant uint& n     [[buffer(1)]],
    constant uint& start [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) out[gid] = start + gid;
}

kernel void ops_copy_u32(
    device const uint* src [[buffer(0)]],
    device uint*       dst [[buffer(1)]],
    constant uint&     n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) dst[gid] = src[gid];
}

kernel void ops_copy_u64(
    device const ulong* src [[buffer(0)]],
    device ulong*       dst [[buffer(1)]],
    constant uint&      n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) dst[gid] = src[gid];
}

kernel void ops_gather_u32(
    device const uint* src [[buffer(0)]],
    device const uint* idx [[buffer(1)]],
    device uint*       dst [[buffer(2)]],
    constant uint&     n   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) dst[gid] = src[idx[gid]];
}

kernel void ops_scatter_u32(
    device const uint* src [[buffer(0)]],
    device const uint* idx [[buffer(1)]],
    device uint*       dst [[buffer(2)]],
    constant uint&     n   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) dst[idx[gid]] = src[gid];
}
