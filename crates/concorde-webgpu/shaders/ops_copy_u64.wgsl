// WGSL has no 64-bit integers; a u64 storage element is two u32 lanes (same bytes, stride 8).

@group(0) @binding(0) var<storage, read> src: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> n: array<u32>;

@compute @workgroup_size(256)
fn ops_copy_u64(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < n[0]) {
        dst[gid.x] = src[gid.x];
    }
}
