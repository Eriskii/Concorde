// Control kernels: dispatch planning and count slots.


// counts[slot] -> indirect dispatch records args[4 * slot ..] = { ceil(count / 256), 1, 1, count },
// and mirrors each slot to 256-byte-aligned counts_aligned[slot * SLOT_STRIDE].
// Slot BLOCKS counts threadgroups already: { count, 1, 1, count }.
kernel void res_plan(
    device const uint* counts         [[buffer(0)]],
    device uint*       args           [[buffer(1)]],
    constant uint&     n_slots        [[buffer(2)]],
    device uint*       counts_aligned [[buffer(3)]],
    uint s [[thread_position_in_grid]]
) {
    if (s >= n_slots) return;
    uint c = counts[s];
    counts_aligned[s * SLOT_STRIDE] = c;
    uint groups = (s == 1u) ? c : (c + TG - 1u) / TG;
    args[4u * s + 0u] = groups;
    args[4u * s + 1u] = 1u;
    args[4u * s + 2u] = 1u;
    args[4u * s + 3u] = c;
}

// Copies up to four 1-element totals into count slots (plus a constant each). slots = (s0, s1, s2, s3), NONE = unused.
kernel void res_collect(
    device uint*       counts         [[buffer(0)]],
    device const uint* t0             [[buffer(1)]],
    device const uint* t1             [[buffer(2)]],
    device const uint* t2             [[buffer(3)]],
    device const uint* t3             [[buffer(4)]],
    constant uint4&    slots          [[buffer(5)]],
    constant uint4&    adds           [[buffer(6)]],
    device uint*       counts_aligned [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= 4u) return;
    uint s = slots[i];
    if (s == NONE) return;
    uint v = (i == 0u) ? t0[0] : (i == 1u) ? t1[0] : (i == 2u) ? t2[0] : t3[0];
    uint total = v + adds[i];
    counts[s] = total;
    counts_aligned[s * SLOT_STRIDE] = total;
}

// counts[BLOCKS] = ceil(counts[NODES] / 1024); optionally takes the node count from a user's count buffer first.
kernel void res_init(
    device uint*       counts         [[buffer(0)]],
    device const uint* src            [[buffer(1)]],
    constant uint&     use_src        [[buffer(2)]],
    device uint*       counts_aligned [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    if (use_src != 0u) counts[0] = src[0];
    uint nodes = counts[0];
    uint blocks = (nodes + 1023u) / 1024u;
    counts[1] = blocks;
    counts_aligned[SLOT_NODES * SLOT_STRIDE] = nodes;
    counts_aligned[SLOT_BLOCKS * SLOT_STRIDE] = blocks;
}

// Arms the pool of the next command buffer (`to` = `value`) if this one's (`from`) is still alive: in a buffer committed
// right after one whose thread ran out of fuel every loop ends at its first step too, instead of running on partial
// tables.
kernel void res_arm(
    device atomic_uint* from  [[buffer(0)]],
    device atomic_uint* to    [[buffer(1)]],
    constant uint&      value [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    if (atomic_load_explicit(from, memory_order_relaxed) != 0u) atomic_store_explicit(to, value, memory_order_relaxed);
}
