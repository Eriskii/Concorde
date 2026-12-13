#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Metal 4 tensor ops (Metal Performance Primitives' matmul2d), the route to the M5 GPU's per-core matrix units.
// C (M x N) = A (M x K) * B (K x N), all row-major in plain buffers, wrapped as inline tensors (extents innermost
// first). One threadgroup of 4 simdgroups computes a 64 x 32 tile of C; the operation loops over K itself (no loop
// here). Grid: ((N + 31) / 32, (M + 63) / 64) threadgroups of 128 threads.

struct MNK {
    uint m, n, k;
};

kernel void hw_tmm_f16(device half* a [[buffer(0)]], device half* b [[buffer(1)]], device float* c [[buffer(2)]],
                       constant MNK& d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> ta(a, dextents<int32_t, 2>(d.k, d.m));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tb(b, dextents<int32_t, 2>(d.n, d.k));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tc(c, dextents<int32_t, 2>(d.n, d.m));
    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent));
    matmul2d<desc, execution_simdgroups<4>> op;
    auto ma = ta.slice(0, tgid.y * 64);
    auto mb = tb.slice(tgid.x * 32, 0);
    auto mc = tc.slice(tgid.x * 32, tgid.y * 64);
    op.run(ma, mb, mc);
}

kernel void hw_tmm_i8(device char* a [[buffer(0)]], device char* b [[buffer(1)]], device int* c [[buffer(2)]],
                      constant MNK& d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> ta((device int8_t*)a, dextents<int32_t, 2>(d.k, d.m));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tb((device int8_t*)b, dextents<int32_t, 2>(d.n, d.k));
    tensor<device int32_t, dextents<int32_t, 2>, tensor_inline> tc((device int32_t*)c, dextents<int32_t, 2>(d.n, d.m));
    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent));
    matmul2d<desc, execution_simdgroups<4>> op;
    auto ma = ta.slice(0, tgid.y * 64);
    auto mb = tb.slice(tgid.x * 32, 0);
    auto mc = tc.slice(tgid.x * 32, tgid.y * 64);
    op.run(ma, mb, mc);
}
