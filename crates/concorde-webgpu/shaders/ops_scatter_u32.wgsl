@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<storage, read> n: array<u32>;

@compute @workgroup_size(256)
fn ops_scatter_u32(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < n[0]) {
        dst[indices[gid.x]] = src[gid.x];
    }
}
