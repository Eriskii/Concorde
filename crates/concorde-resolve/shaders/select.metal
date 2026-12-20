// Stage 1: one pass over the arena selects the nodes the resolver works on: item-level nodes (`inode`) and path
// nodes (`pnode`), both in arena order, without any arena-sized temporary. Two kernels over blocks of 1024 nodes:
// `res_sel_count` counts per block, the host scans the counts, `res_sel_emit` recomputes the classes and writes the
// nodes at block offset + rank inside the block. Both reach a threadgroup barrier, so a thread whose command buffer's
// pool is empty does not return early: it selects nothing.

#define SEL_PER_THREAD 4u
#define SEL_BLOCK (TG * SEL_PER_THREAD)

struct SelParams { uint has_dead; uint items_cap; uint paths_cap; uint wide; };

__attribute__((always_inline)) inline uint2 sel_class(
    device const uint* head, device const uint* parent, device const uint* dead, uint i, uint has_dead,
    thread RFuel& ovf
) {
    uint h = head[i];
    bool item = is_item_node(h);
    bool path = is_path_node(h);
    if ((item || path) && !node_alive(dead, parent, i, has_dead, ovf)) return uint2(0u, 0u);
    return uint2(item ? 1u : 0u, path ? 1u : 0u);
}

kernel void res_sel_count(
    device const uint* head      [[buffer(0)]],
    device const uint* parent    [[buffer(1)]],
    device const uint* dead      [[buffer(2)]],
    device uint*       bc_items  [[buffer(3)]],
    device uint*       bc_paths  [[buffer(4)]],
    constant SelParams& p        [[buffer(5)]],
    device atomic_uint* pool     [[buffer(6)]],
    constant uint&     n_nodes   [[buffer(29)]],
    uint blk  [[threadgroup_position_in_grid]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint2 sg_sum[8];
    uint a = 0, b = 0;
    uint base = blk * SEL_BLOCK + lid * SEL_PER_THREAD;
    bool alive = fuel_alive(pool);
    RFuel ovf = rfuel(pool, p.wide != 0u ? RES_WIDE_SEL : RES_CAP_SEL);   // `res_sel_emit` makes the same walks
    for (uint j = 0; j < SEL_PER_THREAD; j++) {
        uint i = base + j;
        if (i < n_nodes && alive) {
            uint2 c = sel_class(head, parent, dead, i, p.has_dead, ovf);
            a += c.x;
            b += c.y;
        }
    }
    a = simd_sum(a);
    b = simd_sum(b);
    if (lane == 0u) sg_sum[sg] = uint2(a, b);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        uint2 t = uint2(0u, 0u);
        for (uint s = 0; s < 8u; s++) t += sg_sum[s];
        bc_items[blk] = t.x;
        bc_paths[blk] = t.y;
    }
}

kernel void res_sel_emit(
    device const uint* head      [[buffer(0)]],
    device const uint* parent    [[buffer(1)]],
    device const uint* dead      [[buffer(2)]],
    device const uint* off_items [[buffer(3)]],
    device const uint* off_paths [[buffer(4)]],
    device uint*       inode     [[buffer(5)]],
    device uint*       pnode     [[buffer(6)]],
    constant SelParams& p        [[buffer(7)]],
    device atomic_uint* status   [[buffer(8)]],
    device atomic_uint* pool     [[buffer(9)]],
    constant uint&     n_nodes   [[buffer(29)]],
    uint blk  [[threadgroup_position_in_grid]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint2 sg_tot[8];
    uint base = blk * SEL_BLOCK + lid * SEL_PER_THREAD;
    uint2 cls[SEL_PER_THREAD];
    uint a = 0, b = 0;
    bool alive = fuel_alive(pool);
    RFuel ovf = rfuel(pool, p.wide != 0u ? RES_WIDE_SEL : RES_CAP_SEL);
    for (uint j = 0; j < SEL_PER_THREAD; j++) {
        uint i = base + j;
        cls[j] = (i < n_nodes && alive) ? sel_class(head, parent, dead, i, p.has_dead, ovf) : uint2(0u, 0u);
        a += cls[j].x;
        b += cls[j].y;
    }
    if ((ovf.bits & OVF_FUEL) != 0u) atomic_fetch_add_explicit(&status[ST_FUEL], 1u, memory_order_relaxed);
    // Exclusive prefix over the threads of the block.
    uint pa = simd_prefix_exclusive_sum(a);
    uint pb = simd_prefix_exclusive_sum(b);
    if (lane == 31u) sg_tot[sg] = uint2(pa + a, pb + b);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 add = uint2(0u, 0u);
    for (uint s = 0; s < sg; s++) add += sg_tot[s];
    uint ia = off_items[blk] + add.x + pa;
    uint ib = off_paths[blk] + add.y + pb;
    for (uint j = 0; j < SEL_PER_THREAD; j++) {
        uint i = base + j;
        if (cls[j].x != 0u) {
            if (ia < p.items_cap) inode[ia] = i; else atomic_fetch_or_explicit(&status[ST_OVERFLOW], 1u, memory_order_relaxed);
            ia++;
        }
        if (cls[j].y != 0u) {
            if (ib < p.paths_cap) pnode[ib] = i; else atomic_fetch_or_explicit(&status[ST_OVERFLOW], 2u, memory_order_relaxed);
            ib++;
        }
    }
}
