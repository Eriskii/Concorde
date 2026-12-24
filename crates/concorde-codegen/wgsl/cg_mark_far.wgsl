// WGSL port of the `cg_mark_far` kernel in shaders/cg_link.metal.

@group(0) @binding(0) var<storage, read> ops: array<u32>;
@group(0) @binding(1) var<storage, read> op_off: array<u32>;
@group(0) @binding(2) var<storage, read> func_first: array<u32>;
@group(0) @binding(3) var<storage, read> op_live: array<u32>;
@group(0) @binding(4) var<storage, read_write> far_bits: array<u32>;
@group(0) @binding(5) var<storage, read> dims_buf: array<u32>;
@group(0) @binding(6) var<storage, read> base_wid_buf: array<u32>;

@compute @workgroup_size(256)
fn cg_mark_far(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let wid = base_wid_buf[0] + gid3.x;
    let base = wid << 5u;
    let n_ops = dims_buf[0];
    let n_funcs = dims_buf[1];
    let safe_reach = dims_buf[2];
    let strip = (dims_buf[3] & 1u) != 0u;
    if (base >= n_ops) { return; }
    var live_w = 0xFFFFFFFFu;
    if (strip) { live_w = op_live[wid]; }
    var mask = 0u;
    let end = min(base + 32u, n_ops);
    for (var gid = base; gid < end; gid = gid + 1u) {
        let bit = gid & 31u;
        if (((live_w >> bit) & 1u) == 0u) { continue; }
        let word0 = ops[gid * 4u];
        let code = word0 & 0xFFu;
        let ty = (word0 >> 8u) & 0xFFu;
        let sub = (word0 >> 16u) & 7u;
        let callee = ops[gid * 4u + 2u];
        let near_call = (code == OP_CALL && sub == 0u)
            || (code == OP_TAILCALL && ty == 3u && (sub == 0u || sub == 2u || sub >= 4u));
        if (near_call && callee < n_funcs) {
            let callee_op = func_first[callee];
            if (callee_op < n_ops) {
                let a = op_off[gid];
                let b = op_off[callee_op];
                var dist = a - b;
                if (b >= a) { dist = b - a; }
                if (dist >= safe_reach) {
                    mask = mask | (1u << bit);
                }
            }
        }
    }
    far_bits[wid] = mask;
}
