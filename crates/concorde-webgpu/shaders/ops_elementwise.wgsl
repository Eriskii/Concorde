// WGSL ports of the elementwise kernels in concorde-gpu/shaders/ops.metal.
// One entry point per module with its own binding layout (WGSL binding indices are module-global).

@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@group(0) @binding(1) var<storage, read> n: array<u32>;
@group(0) @binding(2) var<storage, read> arg: array<u32>;

@compute @workgroup_size(256)
fn ops_fill_u32(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < n[0]) {
        out[gid.x] = arg[0];
    }
}

@compute @workgroup_size(256)
fn ops_iota_u32(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < n[0]) {
        out[gid.x] = arg[0] + gid.x;
    }
}
