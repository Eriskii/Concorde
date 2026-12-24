// WGSL port of arena.metal `syn_body_flags`.

@group(0) @binding(0) var<storage, read> head_b: array<u32>;
@group(0) @binding(1) var<storage, read> size_b: array<u32>;
@group(0) @binding(2) var<storage, read_write> flags_b: array<u32>;
@group(0) @binding(3) var<storage, read> n_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

@compute @workgroup_size(256)
fn syn_body_flags(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = n_buf[wgpu_off[3] >> 2u];
    if (i >= n) { return; }
    let kind = head_b[(wgpu_off[0] >> 2u) + i] & 0xFFFFu;
    var f = 0u;
    if (kind >= BODY_KIND_FIRST && kind <= BODY_KIND_LAST && size_b[(wgpu_off[1] >> 2u) + i] == 1u) {
        f = 1u;
    }
    flags_b[(wgpu_off[2] >> 2u) + i] = f;
}
