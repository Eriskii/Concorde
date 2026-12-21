// WGSL port of arena.metal `syn_fuel_arm`.

@group(0) @binding(0) var<storage, read_write> ctl: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read> p_b: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

@compute @workgroup_size(1)
fn syn_fuel_arm(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) { return; }
    let po = wgpu_off[1] >> 2u;
    let new_pool = p_b[po];
    let budget = p_b[po + 1u];
    let slot = p_b[po + 2u];
    let co = wgpu_off[0] >> 2u;
    let path = atomicLoad(&ctl[co + CTL_PATH]);
    let open = atomicLoad(&ctl[co + CTL_LVLMAX]);
    let cur_pool = atomicLoad(&ctl[co + CTL_POOL]);
    if (slot < CTL_SLOTS) {
        atomicStore(&ctl[co + CTL_USED0 + 2u * slot], min(path, PATH_MAX) + min(open, PATH_MAX));
        atomicStore(&ctl[co + CTL_USED0 + 2u * slot + 1u], cur_pool);
    }
    if (cur_pool != 0u) {
        atomicStore(&ctl[co + CTL_POOL], new_pool);
    }
    atomicStore(&ctl[co + CTL_PATH], PATH_MAX - min(budget, PATH_MAX));
    atomicStore(&ctl[co + CTL_LVLMAX], 0u);
}
