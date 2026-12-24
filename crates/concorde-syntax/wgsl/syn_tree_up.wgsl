// WGSL port of tokens.metal `syn_tree_up`. The host binds the whole `mins` array at binding 0 and passes
// [in_offset, out_offset, len] (element offsets) in binding 1, avoiding aliasing of one buffer in two slots.
// The 32-lane signed minimum is reduced in workgroup memory like `syn_tree_leaf`.

@group(0) @binding(0) var<storage, read_write> mins_b: array<u32>;
@group(0) @binding(1) var<storage, read> p_b: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

var<workgroup> red: array<i32, 256>;

@compute @workgroup_size(256)
fn syn_tree_up(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let po = wgpu_off[1] >> 2u;
    let in_off = p_b[po];
    let out_off = p_b[po + 1u];
    let len = p_b[po + 2u];
    let j = gid.x;
    let live = j < len;
    var v: i32 = 2147483647;
    if (live) {
        v = bitcast<i32>(mins_b[(wgpu_off[0] >> 2u) + in_off + j]);
    }
    red[lid] = v;
    workgroupBarrier();
    let lane = lid & 31u;
    var span = 1u;
    loop {
        if (span >= 32u) { break; }
        let a = red[lid];
        var r = a;
        if (lane + span < 32u) {
            let b = red[lid + span];
            if (b < r) { r = b; }
        }
        workgroupBarrier();
        red[lid] = r;
        workgroupBarrier();
        span = span * 2u;
    }
    if (live && (j & 31u) == 0u) {
        mins_b[(wgpu_off[0] >> 2u) + out_off + (j >> 5u)] = bitcast<u32>(red[lid]);
    }
}
