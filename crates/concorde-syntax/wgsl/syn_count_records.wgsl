// WGSL port of arena.metal `syn_count_records`.

@group(0) @binding(0) var<storage, read> p_head_b: array<u32>;
@group(0) @binding(1) var<storage, read> p_tok_b: array<u32>;
@group(0) @binding(2) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> ctl: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> p_b: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

@compute @workgroup_size(256)
fn syn_count_records(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    let po = wgpu_off[4] >> 2u;
    let pool_cap = p_b[po];
    let first_rec = p_b[po + 1u];
    let co = wgpu_off[3] >> 2u;
    let used = min(atomicLoad(&ctl[co + CTL_CHUNK]) * CHUNK, pool_cap);
    if (r >= used || r < first_rec) { return; }
    if (p_head_b[(wgpu_off[0] >> 2u) + r] == 0u) { return; }
    let tok = p_tok_b[(wgpu_off[1] >> 2u) + r];
    atomicAdd(&counts[(wgpu_off[2] >> 2u) + tok], 1u);
}
