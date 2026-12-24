// WGSL port of arena.metal `syn_parse_plan`.

@group(0) @binding(0) var<storage, read_write> lvl_b: array<u32>;
@group(0) @binding(1) var<storage, read_write> ctl: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> args_b: array<u32>;
@group(0) @binding(3) var<storage, read> p_b: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

@compute @workgroup_size(1)
fn syn_parse_plan(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) { return; }
    let po = wgpu_off[3] >> 2u;
    let level = p_b[po];
    let unit_cap = p_b[po + 1u];
    let co = wgpu_off[1] >> 2u;
    let end = min(atomicLoad(&ctl[co + CTL_QTAIL]), unit_cap);
    let lvl_max = atomicExchange(&ctl[co + CTL_LVLMAX], 0u);
    atomicAdd(&ctl[co + CTL_PATH], min(lvl_max, PATH_MAX));
    let lo = wgpu_off[0] >> 2u;
    let start = lvl_b[lo + level];
    lvl_b[lo + level + 1u] = end;
    let ao = wgpu_off[2] >> 2u;
    args_b[ao + 3u * level] = (end - start + PARSE_TG - 1u) / PARSE_TG;
    args_b[ao + 3u * level + 1u] = 1u;
    args_b[ao + 3u * level + 2u] = 1u;
}
