// A tiny VM (docs/MEGAKERNEL.md, probe 6): one threadgroup per core runs instructions until its stream ends or its
// fuel is spent. `vm.rs` is its CPU twin; `tests/vm.rs` checks they agree.
//
// Two ways to get instructions:
// - MODE_STREAMS: core c runs prog[starts[c] .. starts[c] + lens[c]] in order (a schedule made ahead of time);
// - MODE_QUEUE: every core claims the next instruction of one queue (prog[0 .. lens[0]]) with an atomic counter.
//
// Before an instruction runs, thread 0 waits (with fuel) until ctr[wc0] >= wv0 and ctr[wc1] >= wv1; after it, a
// device fence and ctr[sig] += 1. Program data lives in `mem`, coherent(device): a word another core wrote before
// signaling is visible here once its counter is.

#include <metal_stdlib>
using namespace metal;

// The memory-model pieces, which a measurement library may define away (`vm.rs`, `Flavor`).
#ifndef VM_FENCE
#define VM_FENCE() atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)
#endif
#ifndef VM_COH
#define VM_COH coherent(device)
#endif

#define NONE 0xFFFFFFFFu
#define OP_NOP 0u
#define OP_ADD 1u  // mem[dst] = mem[a] + mem[b] + imm
#define OP_MIX 2u  // mem[dst] = (mem[a] * 2654435761 ^ mem[b]) + imm
#define OP_VSUM 3u // mem[dst] = mem[a] + ... + mem[a + b - 1] + imm, by the whole group (b <= VSUM_MAX)
#define VSUM_MAX 4096u

#define MODE_STREAMS 0u
#define MODE_QUEUE 1u

// Status words, one per core: what stopped it and how far it got.
#define ST_DONE 1u
#define ST_FUEL 2u
#define ST_BAD 3u

// The queue's head (MODE_QUEUE) is ctr[ctrs], past the program's counters.

struct Ins {
    uint op, a, b, dst;
    uint imm, sig, wc0, wv0;
    uint wc1, wv1, pad0, pad1;
};

struct VmParams {
    uint mode;
    uint fuel;  // steps per core: one per instruction, one per wait poll, VSUM_MAX / threads per VSUM
    uint words; // size of mem
    uint ctrs;  // counters (the head is ctr[ctrs])
};

static inline uint vm_op(uint op, uint x, uint y, uint imm) {
    return op == OP_ADD ? x + y + imm : (x * 2654435761u ^ y) + imm;
}

static inline bool vm_valid(Ins ins, constant VmParams& p) {
    bool data = ins.op == OP_NOP ||
                (ins.dst < p.words && (ins.op == OP_VSUM ? (ins.b <= VSUM_MAX && ins.a <= p.words - ins.b)
                                                         : (ins.op <= OP_MIX && ins.a < p.words && ins.b < p.words)));
    return data && (ins.sig == NONE || ins.sig < p.ctrs) && (ins.wc0 == NONE || ins.wc0 < p.ctrs) &&
           (ins.wc1 == NONE || ins.wc1 < p.ctrs);
}

// Threads per group: at most 256 (the host checks).
kernel void mk_vm(device const Ins* prog [[buffer(0)]], device const uint* starts [[buffer(1)]],
                  device const uint* lens [[buffer(2)]], VM_COH device uint* mem [[buffer(3)]],
                  VM_COH device atomic_uint* ctr [[buffer(4)]], device uint* status [[buffer(5)]],
                  constant VmParams& p [[buffer(6)]], uint core [[threadgroup_position_in_grid]],
                  uint lid [[thread_position_in_threadgroup]], uint tgsize [[threads_per_threadgroup]]) {
    threadgroup uint sh_pc;
    threadgroup uint partial[256];
    uint fuel = p.fuel, done = 0, stop = 0; // thread 0's
    uint n = p.mode == MODE_STREAMS ? lens[core] : lens[0];
    uint base = p.mode == MODE_STREAMS ? starts[core] : 0;
    // At most `n` instructions, each charging at least one step of fuel.
    for (uint step = 0; step < n; step++) {
        if (lid == 0) {
            uint pc = NONE;
            if (fuel == 0) {
                stop = ST_FUEL;
            } else if (p.mode == MODE_STREAMS) {
                pc = base + step;
            } else {
                uint k = atomic_fetch_add_explicit(&ctr[p.ctrs], 1u, memory_order_relaxed);
                pc = k < n ? k : NONE;
            }
            if (pc != NONE) {
                Ins ins = prog[pc];
                if (!vm_valid(ins, p)) {
                    stop = ST_BAD;
                    pc = NONE;
                }
                // The waits, with fuel: an answer that never comes stops the core, it never hangs it.
                for (uint w = 0; w < 2 && pc != NONE; w++) {
                    uint c = w == 0 ? ins.wc0 : ins.wc1, v = w == 0 ? ins.wv0 : ins.wv1;
                    if (c == NONE) {
                        continue;
                    }
                    bool ready = atomic_load_explicit(&ctr[c], memory_order_relaxed) >= v;
                    while (!ready && fuel > 0) {
                        fuel--;
                        ready = atomic_load_explicit(&ctr[c], memory_order_relaxed) >= v;
                    }
                    if (!ready) {
                        stop = ST_FUEL;
                        pc = NONE;
                    }
                }
            }
            VM_FENCE();
            sh_pc = pc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pc = sh_pc;
        if (pc == NONE) {
            break;
        }
        Ins ins = prog[pc];
        if (ins.op == OP_VSUM) {
            uint s = 0;
            for (uint i = lid; i < ins.b; i += tgsize) {
                s += mem[ins.a + i];
            }
            partial[lid] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lid == 0) {
                uint t = ins.imm;
                for (uint i = 0; i < tgsize; i++) {
                    t += partial[i];
                }
                mem[ins.dst] = t;
            }
        } else if (lid == 0 && ins.op != OP_NOP) {
            mem[ins.dst] = vm_op(ins.op, mem[ins.a], mem[ins.b], ins.imm);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (lid == 0) {
            VM_FENCE();
            if (ins.sig != NONE) {
                atomic_fetch_add_explicit(&ctr[ins.sig], 1u, memory_order_relaxed);
            }
            done++;
            uint cost = ins.op == OP_VSUM ? 2 + ins.b / tgsize : 1;
            fuel = fuel > cost ? fuel - cost : 0;
        }
    }
    if (lid == 0) {
        status[2 * core] = stop == 0 ? ST_DONE : stop;
        status[2 * core + 1] = done;
    }
}

// One instruction per dispatch, for the comparison with separate dispatches: thread 0 runs prog[k].
kernel void mk_vm_one(device const Ins* prog [[buffer(0)]], device uint* mem [[buffer(1)]],
                      constant uint& k [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid == 0) {
        Ins ins = prog[k];
        mem[ins.dst] = vm_op(ins.op, mem[ins.a], mem[ins.b], ins.imm);
    }
}
