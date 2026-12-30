#include <metal_stdlib>
using namespace metal;

// Matches `reach_bfs::BfsParams` (`#[repr(C)]`, 16 bytes, `uint4`-aligned).
struct BfsParams {
    uint n_nodes;
    uint frontier_len;
    uint next_level;
    uint max_degree_iters;
};

// Rule-0 bounded level-synchronous CSR BFS frontier expansion (`gpucc` D0 yoink).
//
// Each thread processes one node `u = cur_frontier[tid]`, scanning `edges[row_offsets[u]..row_offsets[u + 1]]`.
// Read-first skip on `visited[v]` avoids atomic contention on hot targets (`core::panicking::panic`, allocator
// hooks); `atomic_exchange_explicit(&visited[v], 1u)` elects a single winning thread per newly-discovered node
// to record `dist[v] = next_level` and append `v` into `next_frontier`.
kernel void reach_bfs_expand(
    device const uint* row_offsets      [[buffer(0)]],
    device const uint* edges            [[buffer(1)]],
    device const uint* cur_frontier     [[buffer(2)]],
    device uint*       next_frontier    [[buffer(3)]],
    device atomic_uint* visited         [[buffer(4)]],
    device uint*       dist             [[buffer(5)]],
    device atomic_uint* counters        [[buffer(6)]],
    constant BfsParams& p               [[buffer(7)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.frontier_len) {
        return;
    }
    uint u = cur_frontier[tid];
    if (u >= p.n_nodes) {
        return;
    }
    uint lo = row_offsets[u];
    uint hi = row_offsets[u + 1u];
    uint deg = hi - lo;
    if (deg > p.max_degree_iters) {
        atomic_store_explicit(&counters[1], 1u, memory_order_relaxed);
        return;
    }
    for (uint i = 0u; i < deg; i++) {
        uint v = edges[lo + i];
        if (v >= p.n_nodes) {
            continue;
        }
        if (atomic_load_explicit(&visited[v], memory_order_relaxed) != 0u) {
            continue;
        }
        if (atomic_exchange_explicit(&visited[v], 1u, memory_order_relaxed) == 0u) {
            dist[v] = p.next_level;
            uint slot = atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed);
            if (slot < p.n_nodes) {
                next_frontier[slot] = v;
            } else {
                atomic_store_explicit(&counters[1], 1u, memory_order_relaxed);
            }
        }
    }
}
