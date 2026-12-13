#include <metal_stdlib>
using namespace metal;

// Probes of the GPU's memory paths (concorde-silicon `gpu::mem`). Every loop runs a count the host sets, clamped here
// to the cap the host's worst case was computed with: no loop depends on convergence.

constant uint CHASE_CAP = 50000;  // dependent loads per thread
constant uint READ_CAP = 4096;    // 16-byte loads per thread
constant uint GATHER_CAP = 1024;  // gathers per thread

struct ChaseP { uint steps; uint start; };

// One thread: `steps` dependent loads around a ring of indices (`ring[i]` is the next index); the last index out.
kernel void sil_chase(device const uint* ring [[buffer(0)]], device uint* out [[buffer(1)]],
                      constant ChaseP& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    uint x = p.start;
    uint n = min(p.steps, CHASE_CAP);
    for (uint i = 0; i < n; i++) {
        x = ring[x];
    }
    out[tid] = x;
}

struct ReadP { uint mask; uint per_thread; };

// Streaming reads: thread t reads 16-byte words t, t + T, t + 2T, .. (T threads), wrapped by `mask` (the working
// set is a power of two of 16-byte words); xor of the sums out.
kernel void sil_read(device const uint4* buf [[buffer(0)]], device uint* out [[buffer(1)]],
                     constant ReadP& p [[buffer(2)]], uint tid [[thread_position_in_grid]],
                     uint threads [[threads_per_grid]]) {
    uint4 acc = 0;
    uint n = min(p.per_thread, READ_CAP);
    uint j = tid;
    for (uint i = 0; i < n; i++) {
        acc += buf[j & p.mask];
        j += threads;
    }
    out[tid] = acc.x ^ acc.y ^ acc.z ^ acc.w;
}

struct GatherP { uint mask; uint iters; uint smask; uint stream; uint width_log2; };

// The random index sequence every gather kernel (and the CPU twin) uses.
static inline uint next_index(thread uint& h) {
    h = h * 1664525u + 1013904223u;
    return h ^ (h >> 15);
}

// `iters` independent random gathers from a table of `mask + 1` words through plain device loads; with `stream`,
// each step also streams one 16-byte word of `big` (contention from ordinary loads beside the gathers).
kernel void sil_gather_buf(device const uint* table [[buffer(0)]], device const uint4* big [[buffer(1)]],
                           device uint* out [[buffer(2)]], constant GatherP& p [[buffer(3)]],
                           uint tid [[thread_position_in_grid]], uint threads [[threads_per_grid]]) {
    uint h = tid * 0x9E3779B9u + 1u;
    uint acc = 0;
    uint4 s = 0;
    uint n = min(p.iters, GATHER_CAP);
    uint j = tid;
    for (uint i = 0; i < n; i++) {
        acc += table[next_index(h) & p.mask];
        if (p.stream != 0) {
            s += big[j & p.smask];
            j += threads;
        }
    }
    out[tid] = acc ^ s.x ^ s.y ^ s.z ^ s.w;
}

// The same through the texture units: the table as a texture buffer (a 1D view of the same buffer, no copy).
kernel void sil_gather_tbuf(texture_buffer<uint, access::read> table [[texture(0)]],
                            device const uint4* big [[buffer(1)]], device uint* out [[buffer(2)]],
                            constant GatherP& p [[buffer(3)]], uint tid [[thread_position_in_grid]],
                            uint threads [[threads_per_grid]]) {
    uint h = tid * 0x9E3779B9u + 1u;
    uint acc = 0;
    uint4 s = 0;
    uint n = min(p.iters, GATHER_CAP);
    uint j = tid;
    for (uint i = 0; i < n; i++) {
        acc += table.read(next_index(h) & p.mask).x;
        if (p.stream != 0) {
            s += big[j & p.smask];
            j += threads;
        }
    }
    out[tid] = acc ^ s.x ^ s.y ^ s.z ^ s.w;
}

// The same with the table as a 2D texture (row-major view, `1 << width_log2` texels a row).
kernel void sil_gather_tex2d(texture2d<uint, access::read> table [[texture(0)]],
                             device const uint4* big [[buffer(1)]], device uint* out [[buffer(2)]],
                             constant GatherP& p [[buffer(3)]], uint tid [[thread_position_in_grid]],
                             uint threads [[threads_per_grid]]) {
    uint h = tid * 0x9E3779B9u + 1u;
    uint acc = 0;
    uint4 s = 0;
    uint n = min(p.iters, GATHER_CAP);
    uint j = tid;
    uint wm = (1u << p.width_log2) - 1u;
    for (uint i = 0; i < n; i++) {
        uint k = next_index(h) & p.mask;
        acc += table.read(uint2(k & wm, k >> p.width_log2)).x;
        if (p.stream != 0) {
            s += big[j & p.smask];
            j += threads;
        }
    }
    out[tid] = acc ^ s.x ^ s.y ^ s.z ^ s.w;
}

struct CopyP { uint n4; uint per_thread; uint value; };

// Compute copies and fills to compare the blit engine with: thread t moves 16-byte words t, t + T, .. below `n4`.
kernel void sil_copy4(device const uint4* src [[buffer(0)]], device uint4* dst [[buffer(1)]],
                      constant CopyP& p [[buffer(2)]], uint tid [[thread_position_in_grid]],
                      uint threads [[threads_per_grid]]) {
    uint n = min(p.per_thread, READ_CAP);
    uint j = tid;
    for (uint i = 0; i < n; i++) {
        if (j < p.n4) {
            dst[j] = src[j];
        }
        j += threads;
    }
}

kernel void sil_fill4(device uint4* dst [[buffer(0)]], constant CopyP& p [[buffer(1)]],
                      uint tid [[thread_position_in_grid]], uint threads [[threads_per_grid]]) {
    uint n = min(p.per_thread, READ_CAP);
    uint j = tid;
    for (uint i = 0; i < n; i++) {
        if (j < p.n4) {
            dst[j] = uint4(p.value);
        }
        j += threads;
    }
}
