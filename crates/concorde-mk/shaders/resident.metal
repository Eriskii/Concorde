// Co-residency (docs/MEGAKERNEL.md, probe 5): how many threadgroups of a dispatch run at the same time. A prelude
// defines TG_WORDS (threadgroup memory per group, in words; 0 for none) and V (the kernel name's suffix).
//
// Thread 0 of every group takes an arrival number (`ctr[0]`), then either spins a fixed number of steps reading how
// many groups have arrived and left (`ctr[0] - ctr[1]`: the groups alive), or (`wait_all`) waits until every group of
// the dispatch arrived, as a grid barrier would, but with fuel: a group that runs out leaves with status 2. Every
// group leaves by adding to `ctr[1]`. No group ever waits for another without fuel.

#define CAT2(a, b) a##_##b
#define CAT(a, b) CAT2(a, b)

struct ResParams {
    uint spin;     // steps of the plain spin
    uint groups;   // groups in the dispatch
    uint wait_all; // 1: wait for every group to arrive (fuel `spin`) instead of spinning
    uint pad;
};

kernel void CAT(mk_resident, V)(device atomic_uint* ctr [[buffer(0)]], device uint* out [[buffer(1)]],
                                constant ResParams& p [[buffer(2)]], uint gid [[threadgroup_position_in_grid]],
                                uint lid [[thread_position_in_threadgroup]],
                                uint tgsize [[threads_per_threadgroup]]) {
#if TG_WORDS > 0
    threadgroup uint scratch[TG_WORDS];
    for (uint i = lid; i < TG_WORDS; i += tgsize) {
        scratch[i] = i ^ gid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    if (lid == 0) {
        uint me = atomic_fetch_add_explicit(&ctr[0], 1u, memory_order_relaxed);
        uint gone = atomic_load_explicit(&ctr[1], memory_order_relaxed);
        uint most = me + 1 - gone;
        uint i = 0, status = 0;
        float x = float(gid);
        if (p.wait_all != 0) {
            status = 2;
            for (; i < p.spin; i++) {
                if (atomic_load_explicit(&ctr[0], memory_order_relaxed) >= p.groups) {
                    status = 1;
                    break;
                }
            }
        } else {
            for (; i < p.spin; i++) {
                uint a = atomic_load_explicit(&ctr[0], memory_order_relaxed);
                uint d = atomic_load_explicit(&ctr[1], memory_order_relaxed);
                most = max(most, a - d);
                for (uint k = 0; k < 16; k++) {
                    x = fma(x, 1.0000001f, 0.5f);
                }
            }
        }
        atomic_fetch_add_explicit(&ctr[1], 1u, memory_order_relaxed);
        out[4 * gid + 0] = me;
        out[4 * gid + 1] = gone;
        out[4 * gid + 2] = most;
        out[4 * gid + 3] = status | (i << 2);
#if TG_WORDS > 0
        if (p.pad == 0xFFFFFFFFu) {
            out[4 * gid + 3] = scratch[gid % TG_WORDS] + as_type<uint>(x);
        }
#else
        if (p.pad == 0xFFFFFFFFu) {
            out[4 * gid + 3] = as_type<uint>(x);
        }
#endif
    }
    // Every thread stays until thread 0 is done, so the whole group (and its memory) is resident all along.
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
