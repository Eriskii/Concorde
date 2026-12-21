// WGSL port of arena.metal `syn_arena_plan`.

@group(0) @binding(0) var<storage, read_write> ctl: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> args_b: array<u32>;
@group(0) @binding(2) var<storage, read> pcap_b: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

@compute @workgroup_size(1)
fn syn_arena_plan(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) { return; }
    let pool_cap = pcap_b[wgpu_off[2] >> 2u];
    let co = wgpu_off[0] >> 2u;
    let used = min(atomicLoad(&ctl[co + CTL_CHUNK]) * CHUNK, pool_cap);
    let ao = wgpu_off[1] >> 2u;
    args_b[ao] = (used + 255u) / 256u;
    args_b[ao + 1u] = 1u;
    args_b[ao + 2u] = 1u;
}
