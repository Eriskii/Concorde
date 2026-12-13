// One lease of the hybrid runtime (`hybrid.rs`, docs/MEGAKERNEL.md "The hybrid runtime"): the cores claim the GPU
// queue's entries lo..hi in order from `head` (which the CPU sets to lo before the commit), skip the entries already
// done in an earlier lease, wait (with fuel) for the GPU entries they read, run them and set their done flags. The
// CPU's entries were done before the commit (the CPU picks `hi` so), and their words are visible because the command
// buffer started after the CPU wrote them. A lease ends on its fuel or when the claims pass `hi`; the CPU relaunches.

#include <metal_stdlib>
using namespace metal;

#define NONE 0xFFFFFFFFu
#define SKIP 0xFFFFFFFEu
#define OP_ADD 1u
#define OP_MIX 2u
#define ST_DONE 1u
#define ST_FUEL 2u
#define ST_BAD 3u

// `vm.rs`'s `Ins`: wc0 / wc1 are GPU queue entries to wait for (NONE: none).
struct Ins {
    uint op, a, b, dst;
    uint imm, sig, wc0, wv0;
    uint wc1, wv1, pad0, pad1;
};

struct HyParams {
    uint lo, hi; // the entries this lease may claim
    uint fuel;   // steps per core
    uint words;  // size of mem
};

kernel void mk_hy(device const Ins* q [[buffer(0)]], coherent(device) device uint* mem [[buffer(1)]],
                  coherent(device) device atomic_uint* done [[buffer(2)]], device atomic_uint* head [[buffer(3)]],
                  device uint* status [[buffer(4)]], constant HyParams& p [[buffer(5)]],
                  uint core [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
    threadgroup uint sh_pc;
    uint fuel = p.fuel, ran = 0, stop = 0;
    // At most hi - lo claims per core, each charging a step.
    for (uint step = p.lo; step < p.hi; step++) {
        if (lid == 0) {
            uint pc = NONE;
            if (fuel == 0) {
                stop = ST_FUEL;
            } else {
                fuel--;
                uint k = atomic_fetch_add_explicit(head, 1u, memory_order_relaxed);
                pc = k < p.hi ? k : NONE;
            }
            if (pc != NONE && atomic_load_explicit(&done[pc], memory_order_relaxed) != 0) {
                pc = SKIP;
            }
            if (pc != NONE && pc != SKIP) {
                Ins ins = q[pc];
                bool ok = (ins.op == OP_ADD || ins.op == OP_MIX) && ins.a < p.words && ins.b < p.words &&
                          ins.dst < p.words && (ins.wc0 == NONE || ins.wc0 < pc) && (ins.wc1 == NONE || ins.wc1 < pc);
                if (!ok) {
                    stop = ST_BAD;
                    pc = NONE;
                }
                for (uint w = 0; w < 2 && pc != NONE; w++) {
                    uint c = w == 0 ? ins.wc0 : ins.wc1;
                    if (c == NONE) {
                        continue;
                    }
                    bool ready = atomic_load_explicit(&done[c], memory_order_relaxed) != 0;
                    while (!ready && fuel > 0) {
                        fuel--;
                        ready = atomic_load_explicit(&done[c], memory_order_relaxed) != 0;
                    }
                    if (!ready) {
                        stop = ST_FUEL;
                        pc = NONE;
                    }
                }
            }
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            sh_pc = pc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pc = sh_pc;
        if (pc == NONE) {
            break;
        }
        if (pc != SKIP && lid == 0) {
            Ins ins = q[pc];
            uint x = mem[ins.a], y = mem[ins.b];
            mem[ins.dst] = ins.op == OP_ADD ? x + y + ins.imm : (x * 2654435761u ^ y) + ins.imm;
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_store_explicit(&done[pc], 1u, memory_order_relaxed);
            ran++;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) {
        status[2 * core] = stop == 0 ? ST_DONE : stop;
        status[2 * core + 1] = ran;
    }
}
