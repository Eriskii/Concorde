#include <metal_stdlib>
using namespace metal;

// The GPU's arithmetic without tensor ops: plain fused multiply-adds and simdgroup matrices. Every loop runs a count
// the host sets, capped by HW_MAX_ROUNDS (fuel): no loop depends on the data.

constant uint HW_MAX_ROUNDS = 1u << 14;

// Eight independent fma chains per thread, `rounds` steps each (8 fma per step).
kernel void hw_alu_f32(device float* out [[buffer(0)]], constant uint& rounds [[buffer(1)]],
                       uint tid [[thread_position_in_grid]]) {
    float a0 = float(tid & 7) * 1e-3f, a1 = a0 + 1e-3f, a2 = a0 + 2e-3f, a3 = a0 + 3e-3f;
    float a4 = a0 + 4e-3f, a5 = a0 + 5e-3f, a6 = a0 + 6e-3f, a7 = a0 + 7e-3f;
    const float m = 0.999f, c = 1e-3f;
    uint r = min(rounds, HW_MAX_ROUNDS);
    for (uint i = 0; i < r; i++) {
        a0 = fma(a0, m, c); a1 = fma(a1, m, c); a2 = fma(a2, m, c); a3 = fma(a3, m, c);
        a4 = fma(a4, m, c); a5 = fma(a5, m, c); a6 = fma(a6, m, c); a7 = fma(a7, m, c);
    }
    out[tid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

kernel void hw_alu_f16(device half* out [[buffer(0)]], constant uint& rounds [[buffer(1)]],
                       uint tid [[thread_position_in_grid]]) {
    half2 a0 = half2(half(tid & 7) * 1e-3h), a1 = a0 + 1e-3h, a2 = a0 + 2e-3h, a3 = a0 + 3e-3h;
    half2 a4 = a0 + 4e-3h, a5 = a0 + 5e-3h, a6 = a0 + 6e-3h, a7 = a0 + 7e-3h;
    const half2 m = half2(0.999h), c = half2(1e-3h);
    uint r = min(rounds, HW_MAX_ROUNDS);
    for (uint i = 0; i < r; i++) {
        a0 = fma(a0, m, c); a1 = fma(a1, m, c); a2 = fma(a2, m, c); a3 = fma(a3, m, c);
        a4 = fma(a4, m, c); a5 = fma(a5, m, c); a6 = fma(a6, m, c); a7 = fma(a7, m, c);
    }
    half2 s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    out[tid] = s.x + s.y;
}

// Four independent 8x8x8 simdgroup multiply-accumulates per step, `rounds` steps; each simdgroup stores one 8x8 tile.
kernel void hw_sg_f16(device float* out [[buffer(0)]], constant uint& rounds [[buffer(1)]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]],
                      uint sgs [[simdgroups_per_threadgroup]]) {
    simdgroup_half8x8 a = make_filled_simdgroup_matrix<half, 8, 8>(0.01h);
    simdgroup_half8x8 b = make_filled_simdgroup_matrix<half, 8, 8>(0.02h);
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = c0, c2 = c0, c3 = c0;
    uint r = min(rounds, HW_MAX_ROUNDS);
    for (uint i = 0; i < r; i++) {
        simdgroup_multiply_accumulate(c0, a, b, c0);
        simdgroup_multiply_accumulate(c1, a, b, c1);
        simdgroup_multiply_accumulate(c2, a, b, c2);
        simdgroup_multiply_accumulate(c3, a, b, c3);
    }
    device float* o = out + (tg * sgs + sg) * 64;
    simdgroup_store(c0, o, 8);
    simdgroup_store(c1, o, 8);
    simdgroup_store(c2, o, 8);
    simdgroup_store(c3, o, 8);
}

// The boolean step after an integer or float matrix product: 1 where the count is positive.
kernel void hw_bool_i32(device const int* c [[buffer(0)]], device char* r [[buffer(1)]], constant uint& n [[buffer(2)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid < n) {
        r[tid] = c[tid] > 0 ? 1 : 0;
    }
}

kernel void hw_bool_f32(device const float* c [[buffer(0)]], device half* r [[buffer(1)]], constant uint& n [[buffer(2)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid < n) {
        r[tid] = c[tid] > 0.0f ? 1.0h : 0.0h;
    }
}
