// WGSL port of tokens.metal `syn_tree_leaf`. WGSL has no simd_min: each 32-lane group of the 256-thread
// workgroup reduces its signed minimum in workgroup memory (inactive lanes contribute INT_MAX, matching
// Metal's inactive-lane behavior for simd_min after the early return).

@group(0) @binding(0) var<storage, read> cls_b: array<u32>;
@group(0) @binding(1) var<storage, read_write> dep_b: array<u32>;
@group(0) @binding(2) var<storage, read_write> mins_b: array<u32>;
@group(0) @binding(3) var<storage, read_write> tmatch_b: array<u32>;
@group(0) @binding(4) var<storage, read> n_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

var<workgroup> red: array<i32, 256>;

fn cls_byte(i: u32) -> u32 {
    let b = wgpu_off[0] + i;
    return (cls_b[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
}

@compute @workgroup_size(256)
fn syn_tree_leaf(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let i = gid.x;
    let n = n_buf[wgpu_off[4] >> 2u];
    let live = i < n;
    var v: i32 = 2147483647;
    if (live) {
        let c = cls_byte(i);
        if (c == C_LPAREN || c == C_LBRACK || c == C_LBRACE) {
            v = bitcast<i32>(dep_b[(wgpu_off[1] >> 2u) + i]) + 1;
        } else if (c == C_RPAREN || c == C_RBRACK || c == C_RBRACE) {
            v = bitcast<i32>(dep_b[(wgpu_off[1] >> 2u) + i]) - 1;
        }
        dep_b[(wgpu_off[1] >> 2u) + i] = bitcast<u32>(v);
        tmatch_b[(wgpu_off[3] >> 2u) + i] = NONE;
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
    if (live && (i & 31u) == 0u) {
        mins_b[(wgpu_off[2] >> 2u) + (i >> 5u)] = bitcast<u32>(red[lid]);
    }
}
