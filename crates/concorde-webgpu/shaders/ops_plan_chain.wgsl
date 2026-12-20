// WGSL port of concorde-gpu/shaders/ops.metal `ops_plan_chain`.
//
// The Metal kernel writes indirect grids and derived counts into one 256-byte-strided buffer. WebGPU rejects a
// buffer bound as both INDIRECT and STORAGE in the same dispatch, so grids and counts live in two buffers.

@group(0) @binding(0) var<storage, read> n: array<u32>;
@group(0) @binding(1) var<storage, read> p: array<u32>; // x = per_group, y = levels, z = mult, w = capacity
@group(0) @binding(2) var<storage, read_write> grids: array<u32>;
@group(0) @binding(3) var<storage, read_write> counts: array<u32>;

@compute @workgroup_size(1)
fn ops_plan_chain(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    let per_group = p[0];
    let levels = p[1];
    let mult = p[2];
    let capacity = p[3];
    var m = min(n[0], capacity);
    for (var l = 0u; l < levels; l = l + 1u) {
        let g = m / per_group + select(0u, 1u, (m % per_group) != 0u);
        let base = l * 128u;
        grids[base + 0u] = g;
        grids[base + 1u] = 1u;
        grids[base + 2u] = 1u;
        counts[base + 0u] = g;
        counts[base + 64u] = g * mult;
        m = g;
    }
}
