// WGSL port of cg_add_u32 in shaders/cg_link.metal.

@group(0) @binding(0) var<storage, read_write> buf: array<u32>;
@group(0) @binding(1) var<storage, read> params: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

fn param(i: u32) -> u32 { return params[(wgpu_off[1] >> 2u) + i]; }

@compute @workgroup_size(256)
fn cg_add_u32(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = param(1u) + gid3.x;
    if (gid >= param(0u)) { return; }
    let i = (wgpu_off[0] >> 2u) + gid;
    buf[i] = buf[i] + param(2u);
}
