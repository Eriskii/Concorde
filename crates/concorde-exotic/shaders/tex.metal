#include <metal_stdlib>
using namespace metal;

// Streaming reads of a column of u32 words laid out as a W x H grid, from a plain buffer or a texture (R32Uint, private,
// compressed or not), to measure what lossless texture compression does to a bandwidth-bound pass (concorde-exotic
// `tex`). Thread (x, y) folds the K words (x, y K + i), i < K, into acc = acc * 31 + v and writes acc at y W + x. The
// only loop runs K (host-set, clamped to TX_K_CAP) steps. The twin is `tex::fold_twin`.

constant uint TX_K_CAP = 256;

struct TxP {
    uint w;
    uint h;
    uint k;
};

kernel void tx_read_buf(device const uint* b [[buffer(0)]], device uint* out [[buffer(1)]], constant TxP& p [[buffer(2)]],
                        uint2 g [[thread_position_in_grid]]) {
    uint rows = p.h / max(p.k, 1u);
    if (g.x >= p.w || g.y >= rows) {
        return;
    }
    uint k = min(p.k, TX_K_CAP);
    uint acc = 0;
    for (uint i = 0; i < k; i++) {
        acc = acc * 31u + b[(g.y * k + i) * p.w + g.x];
    }
    out[g.y * p.w + g.x] = acc;
}

kernel void tx_read_tex(texture2d<uint, access::read> t [[texture(0)]], device uint* out [[buffer(0)]],
                        constant TxP& p [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
    uint rows = p.h / max(p.k, 1u);
    if (g.x >= p.w || g.y >= rows) {
        return;
    }
    uint k = min(p.k, TX_K_CAP);
    uint acc = 0;
    for (uint i = 0; i < k; i++) {
        acc = acc * 31u + t.read(uint2(g.x, g.y * k + i)).x;
    }
    out[g.y * p.w + g.x] = acc;
}

// The producer writing the texture itself (a compute kernel, no blit): thread (x, y) stores word y W + x.
kernel void tx_write_tex(device const uint* b [[buffer(0)]], texture2d<uint, access::write> t [[texture(0)]],
                         constant TxP& p [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.w || g.y >= p.h) {
        return;
    }
    t.write(uint4(b[g.y * p.w + g.x], 0, 0, 0), g);
}

// The same fold over the column narrowed to bytes (a u8 column of the same W x H values).
kernel void tx_read_buf8(device const uchar* b [[buffer(0)]], device uint* out [[buffer(1)]],
                         constant TxP& p [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    uint rows = p.h / max(p.k, 1u);
    if (g.x >= p.w || g.y >= rows) {
        return;
    }
    uint k = min(p.k, TX_K_CAP);
    uint acc = 0;
    for (uint i = 0; i < k; i++) {
        acc = acc * 31u + uint(b[(g.y * k + i) * p.w + g.x]);
    }
    out[g.y * p.w + g.x] = acc;
}
