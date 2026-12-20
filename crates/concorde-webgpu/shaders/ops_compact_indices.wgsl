@group(0) @binding(0) var<storage, read> flags: array<u32>;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read_write> indices: array<u32>;
@group(0) @binding(3) var<storage, read> n: array<u32>;

@compute @workgroup_size(256)
fn ops_compact_indices(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < n[0] && flags[gid.x] != 0u) {
        indices[offsets[gid.x]] = gid.x;
    }
}
