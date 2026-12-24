// WGSL port of cg_image_copy in shaders/cg_link.metal.

@group(0) @binding(0) var<storage, read> blob: array<u32>;
@group(0) @binding(1) var<storage, read> regions: array<u32>;
@group(0) @binding(2) var<storage, read> L_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> file: array<u32>;
@group(0) @binding(4) var<storage, read> dims_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

fn region_at(i: u32) -> u32 { return regions[(wgpu_off[1] >> 2u) + i]; }
fn dims_at(i: u32) -> u32 { return dims_buf[(wgpu_off[4] >> 2u) + i]; }
fn l_u64(idx: u32) -> U64 {
    let b = (wgpu_off[2] >> 2u) + 2u * idx;
    return U64(L_buf[b], L_buf[b + 1u]);
}

@compute @workgroup_size(256)
fn cg_image_copy(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = dims_at(2u) + gid3.x;
    if (gid >= dims_at(0u)) { return; }
    let byte = gid * 4u;
    let n_regions = dims_at(1u);
    for (var r = 0u; r < n_regions; r = r + 1u) {
        let gx = region_at(4u * r);
        let gy = region_at(4u * r + 1u);
        let gz = region_at(4u * r + 2u);
        let gw = region_at(4u * r + 3u);
        if (byte >= gx && byte < gx + gy) {
            let dest = u64_add(u64_add(l_u64(gz), u64_from32(gw)), u64_from32(byte - gx));
            let wi = u64_shr(dest, 2u).lo;
            file[(wgpu_off[3] >> 2u) + wi] = blob[(wgpu_off[0] >> 2u) + gid];
            return;
        }
    }
}
