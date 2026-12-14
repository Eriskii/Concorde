#include <metal_stdlib>
using namespace metal;

// The borrow checker's bitset dataflow (concorde-borrowck `gpu.rs`; twin `flow::solve_word`): one thread per
// (problem, fact word), round-robin passes over the problem's blocks (in order for a forward problem, in reverse for a
// backward one), `out = gen | (OR over the adjacent blocks' out & ~kill)`, starting from `out = gen`, until a pass
// changes nothing. Loops: the blocks (the problem's count, clamped to BK_NB_CAP), the adjacency of a block (clamped to
// BK_DEG_CAP), the passes (`min(pass_cap, blocks + 2)`, clamped to BK_PASS_CAP). A thread that runs out of passes
// writes BK_FUEL as its status (the host solves that problem on the CPU).

constant uint BK_NB_CAP = 256;
constant uint BK_DEG_CAP = 64;
constant uint BK_PASS_CAP = 64;
constant uint BK_FUEL = 0xFFFFFFFFu;

struct BkProb {
    uint b0;
    uint nb;
    uint w;
    uint word0;
    uint backward;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct BkP {
    uint n;
    uint pass_cap;
};

kernel void bk_rr(device const BkProb* probs [[buffer(0)]], device const uint* items [[buffer(1)]],
                  device const uint* adj_off [[buffer(2)]], device const uint* adj [[buffer(3)]],
                  device const ulong* gen [[buffer(4)]], device const ulong* kill [[buffer(5)]],
                  device ulong* out [[buffer(6)]], device uint* status [[buffer(7)]], constant BkP& p [[buffer(8)]],
                  uint tid [[thread_position_in_grid]]) {
    if (tid >= p.n) {
        return;
    }
    uint item = items[tid];
    BkProb f = probs[item >> 8];
    uint w = f.w;
    uint base = f.word0 + (item & 0xFFu);
    uint nb = min(f.nb, BK_NB_CAP);
    for (uint i = 0; i < nb; i++) {
        out[base + i * w] = gen[base + i * w];
    }
    uint cap = min(min(p.pass_cap, nb + 2), BK_PASS_CAP);
    uint passes = 0;
    bool changed = true;
    for (uint ps = 0; ps < cap && changed; ps++) {
        changed = false;
        for (uint ii = 0; ii < nb; ii++) {
            uint i = f.backward != 0 ? nb - 1 - ii : ii;
            uint g = f.b0 + i;
            uint e0 = adj_off[g];
            uint deg = min(adj_off[g + 1] - e0, BK_DEG_CAP);
            ulong x = 0;
            for (uint e = 0; e < deg; e++) {
                x |= out[base + adj[e0 + e] * w];
            }
            uint at = base + i * w;
            ulong o = gen[at] | (x & ~kill[at]);
            if (o != out[at]) {
                out[at] = o;
                changed = true;
            }
        }
        passes++;
    }
    status[tid] = changed ? BK_FUEL : passes;
}
