#include <metal_stdlib>
using namespace metal;

// The smallest useful kernel: thread 0 stores `v` in `word` as its last (and only) act.
kernel void mk_tiny(device atomic_uint* word [[buffer(0)]], constant uint& v [[buffer(1)]],
                    uint tid [[thread_position_in_grid]]) {
    if (tid == 0) {
        atomic_store_explicit(word, v, memory_order_relaxed);
    }
}
