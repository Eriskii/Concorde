// Executes the plan: one thread per (job, op). A mirror of `plan::write_plan`.

#define PF_CONT (1u << 24)

struct WriteP {
    uint n_jobs;
    uint op_cap;
    uint pad0;
    uint pad1;
};

kernel void exp_write(device uchar* kind [[buffer(0)]], device uchar* flags [[buffer(1)]], device uint* lo [[buffer(2)]],
                      device uint* hi [[buffer(3)]], device uint* aux [[buffer(4)]], device uint* ctx [[buffer(5)]],
                      device const uint4* plan_out [[buffer(6)]], device const uint4* ops [[buffer(7)]],
                      device const uint* out_base [[buffer(8)]], constant WriteP& P [[buffer(9)]],
                      uint gid [[thread_position_in_grid]]) {
    uint k = gid % P.op_cap, j = gid / P.op_cap;
    if (j >= P.n_jobs) return;
    uint4 po = plan_out[j];
    if (po.x != PS_OK || k >= po.y) return;
    device const uint4* o = ops + ((ulong)j * P.op_cap + k) * 2;
    uint4 a = o[0], b = o[1];
    uint opc = a.x & 255u;
    uint dst = out_base[j] + b.y;
    bool cont = (a.x & PF_CONT) != 0 && k + 1 < po.y;
    if (opc == P_COPY_DEF || opc == P_COPY_ARG) {
        for (uint t = 0; t < a.z; t++) {
            uint s = a.y + t;
            uint d = dst + t;
            kind[d] = kind[s];
            uchar f = flags[s];
            if (t + 1 == a.z && !cont) f &= ~uchar(F_JOINT);
            if (t + 1 == a.z && (a.x & PF_ALONE) != 0) f |= uchar(F_ALONE);
            flags[d] = f;
            lo[d] = lo[s];
            hi[d] = hi[s];
            aux[d] = aux[s];
            ctx[d] = (opc == P_COPY_DEF) ? b.x : ctx[s];
        }
    } else {
        kind[dst] = uchar((a.x >> 8) & 255u);
        flags[dst] = uchar(((a.x >> 16) & 255u) & ~F_JOINT);
        lo[dst] = a.y;
        hi[dst] = a.z;
        aux[dst] = a.w;
        ctx[dst] = b.x;
    }
}
