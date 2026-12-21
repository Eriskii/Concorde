// WGSL port of arena.metal `syn_body_units`.

@group(0) @binding(0) var<storage, read> sel_b: array<u32>;
@group(0) @binding(1) var<storage, read> head_b: array<u32>;
@group(0) @binding(2) var<storage, read> tok_lo_b: array<u32>;
@group(0) @binding(3) var<storage, read> tok_hi_b: array<u32>;
@group(0) @binding(4) var<storage, read> rec_b: array<u32>;
@group(0) @binding(5) var<storage, read> count_b: array<u32>;
@group(0) @binding(6) var<storage, read_write> units_b: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

@compute @workgroup_size(256)
fn syn_body_units(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let count = count_b[wgpu_off[5] >> 2u];
    if (i >= count) { return; }
    let node = sel_b[(wgpu_off[0] >> 2u) + i];
    let kind = head_b[(wgpu_off[1] >> 2u) + node] & 0xFFFFu;
    let u = (wgpu_off[6] >> 2u) + i * 4u;
    units_b[u] = tok_lo_b[(wgpu_off[2] >> 2u) + node];
    units_b[u + 1u] = tok_hi_b[(wgpu_off[3] >> 2u) + node];
    units_b[u + 2u] = rec_b[(wgpu_off[4] >> 2u) + node];
    units_b[u + 3u] = ENTRY_BODY_BASE + (kind - BODY_KIND_FIRST);
}
