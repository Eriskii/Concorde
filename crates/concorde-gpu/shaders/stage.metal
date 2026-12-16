// The stage interpreter's gate (`concorde_gpu::stage`, docs/MEGAKERNEL.md "The stage interpreter"). A lease is one
// command buffer of slots; slot s hosts op `at.x` of the program and is a one-thread `vm_gate` followed (for a run op)
// by the op's kernel, dispatched indirectly from `args[128 * s ..]`. The gate runs the op only if the program counter
// is at it: it writes the op's thread groups and its clamped item count (`args[128 * s + 64]`, 256-byte aligned for
// `MTLGPUFamilyMac2` `constant uint&` bindings), or zero groups, and moves the program counter. A loop op enters its
// body while its word is non-zero and fewer than `max` iterations ran, else jumps past the body. No loop here: every
// gate is a few loads and stores.
//
// `stage.rs` has the gate's CPU twin (`Program::gate`).

#include <metal_stdlib>
using namespace metal;

#define VM_RUN_HOST 0u  // run over `count` items
#define VM_RUN_WORD 1u  // run over words[count] items (a count the GPU computed)
#define VM_LOOP 2u      // repeat the next `body` ops while words[word] != 0, at most `max` times
#define VM_RUN_SPLIT 3u // co-processed run: GPU runs 0..m (64-word aligned), CPU runs m..n concurrently

#define VM_PC 0u     // the next op to run
#define VM_ITER 1u   // iterations of the current loop entered
#define VM_RAN 2u    // run ops executed (all leases)
#define VM_CAPPED 3u // run ops whose count was over its cap (clamped)
#define VM_MAXED 4u  // loops left because they reached `max`

struct VmOp {
    uint kind, tg, count, cap;  // run: threads per group, count (items or word index), largest item count
    uint next, body, word, max; // run: next op; loop: body len, cond word, max; split: next, cpu_pct, is_word, 0
};

kernel void vm_gate(device const VmOp* ops [[buffer(0)]], device uint* st [[buffer(1)]],
                    device const uint* words [[buffer(2)]], device uint* args [[buffer(3)]],
                    constant uint2& at [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) {
        return;
    }
    uint j = at.x, s = at.y, groups = 0u, n = 0u;
    if (st[VM_PC] == j) {
        VmOp o = ops[j];
        if (o.kind == VM_LOOP) {
            bool more = words[o.word] != 0u;
            if (more && st[VM_ITER] < o.max) {
                st[VM_ITER] += 1u;
                st[VM_PC] = j + 1u;
            } else {
                st[VM_MAXED] += more ? 1u : 0u;
                st[VM_ITER] = 0u;
                st[VM_PC] = j + 1u + o.body;
            }
        } else {
            uint c = (o.kind == VM_RUN_HOST || (o.kind == VM_RUN_SPLIT && o.word == 0u)) ? o.count : words[o.count];
            st[VM_CAPPED] += c > o.cap ? 1u : 0u;
            n = min(c, o.cap);
            if (o.kind == VM_RUN_SPLIT) {
                uint pct = min(o.body, 100u);
                if (pct == 100u) {
                    n = 0u;
                } else if (pct > 0u) {
                    uint raw_gpu = uint((ulong(n) * ulong(100u - pct)) / 100ul);
                    n = min(raw_gpu & ~63u, n);
                }
            }
            groups = (n + o.tg - 1u) / o.tg;
            st[VM_RAN] += 1u;
            st[VM_PC] = o.next;
        }
    }
    uint base = 128u * s;
    args[base] = groups;
    args[base + 1u] = 1u;
    args[base + 2u] = 1u;
    args[base + 64u] = n;
}

// Test kernels (tests/stage.rs; their CPU twins are there). Each thread touches its own item.

// x[i] = x[i] + y[i] + 1.
kernel void vm_t_add(device uint* x [[buffer(0)]], device const uint* y [[buffer(1)]], constant uint& n [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n) {
        x[i] = x[i] + y[i] + 1u;
    }
}

// x[i] = x[i] > 0 ? x[i] - 1 : 0, and words[1] counts the items still above 0.
kernel void vm_t_dec(device uint* x [[buffer(0)]], device atomic_uint* words [[buffer(1)]],
                     constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) {
        uint v = x[i] > 0u ? x[i] - 1u : 0u;
        x[i] = v;
        if (v != 0u) {
            atomic_fetch_add_explicit(&words[1], 1u, memory_order_relaxed);
        }
    }
}

// words[1] = 0 (one thread).
kernel void vm_t_zero(device uint* words [[buffer(0)]], constant uint& n [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    if (i == 0u && n > 0u) {
        words[1] = 0u;
    }
}
