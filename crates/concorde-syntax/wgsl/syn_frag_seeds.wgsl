// WGSL port of arena.metal `syn_frag_seeds`.

@group(0) @binding(0) var<storage, read> file_tok_b: array<u32>;
@group(0) @binding(1) var<storage, read> file_err_b: array<u32>;
@group(0) @binding(2) var<storage, read> entries_b: array<u32>;
@group(0) @binding(3) var<storage, read_write> uq_b: array<u32>;
@group(0) @binding(4) var<storage, read_write> ctl: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> lvl_b: array<u32>;
@group(0) @binding(6) var<storage, read> nf_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

@compute @workgroup_size(64)
fn syn_frag_seeds(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    let n_files = nf_buf[wgpu_off[6] >> 2u];
    if (f < n_files) {
        let ft = file_tok_b[(wgpu_off[0] >> 2u) + f];
        let ferr = file_err_b[(wgpu_off[1] >> 2u) + f];
        var hi = ft;
        if (ferr == NONE) { hi = file_tok_b[(wgpu_off[0] >> 2u) + f + 1u]; }
        let u = (wgpu_off[3] >> 2u) + f * 4u;
        uq_b[u] = ft;
        uq_b[u + 1u] = hi;
        uq_b[u + 2u] = NONE;
        uq_b[u + 3u] = entries_b[(wgpu_off[2] >> 2u) + f];
    }
    if (f == 0u) {
        let co = wgpu_off[4] >> 2u;
        atomicStore(&ctl[co + CTL_QTAIL], n_files);
        atomicStore(&ctl[co + CTL_OVERFLOW], 0u);
        lvl_b[(wgpu_off[5] >> 2u)] = 0u;
    }
}
