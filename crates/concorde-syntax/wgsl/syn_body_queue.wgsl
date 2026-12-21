// WGSL port of arena.metal `syn_body_queue`.

@group(0) @binding(0) var<storage, read> units_b: array<u32>;
@group(0) @binding(1) var<storage, read> sel_b: array<u32>;
@group(0) @binding(2) var<storage, read_write> uq_b: array<u32>;
@group(0) @binding(3) var<storage, read_write> ctl: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> lvl_b: array<u32>;
@group(0) @binding(5) var<storage, read> p_b: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

@compute @workgroup_size(64)
fn syn_body_queue(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let po = wgpu_off[5] >> 2u;
    let count = p_b[po];
    let use_sel = p_b[po + 1u];
    if (i < count) {
        var src_idx = i;
        if (use_sel != 0u) { src_idx = sel_b[(wgpu_off[1] >> 2u) + i]; }
        let src = (wgpu_off[0] >> 2u) + src_idx * 4u;
        let dst = (wgpu_off[2] >> 2u) + i * 4u;
        uq_b[dst] = units_b[src];
        uq_b[dst + 1u] = units_b[src + 1u];
        uq_b[dst + 2u] = units_b[src + 2u];
        uq_b[dst + 3u] = units_b[src + 3u];
    }
    if (i == 0u) {
        let co = wgpu_off[3] >> 2u;
        atomicStore(&ctl[co + CTL_QTAIL], count);
        atomicStore(&ctl[co + CTL_OVERFLOW], 0u);
        atomicStore(&ctl[co + CTL_FUEL], 0u);
        lvl_b[(wgpu_off[4] >> 2u)] = 0u;
    }
}
