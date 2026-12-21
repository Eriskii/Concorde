// WGSL port of tokens.metal `syn_tree_delta`.

@group(0) @binding(0) var<storage, read> cls_b: array<u32>;
@group(0) @binding(1) var<storage, read_write> dep_b: array<u32>;
@group(0) @binding(2) var<storage, read> n_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

fn cls_byte(i: u32) -> u32 {
    let b = wgpu_off[0] + i;
    return (cls_b[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
}

@compute @workgroup_size(256)
fn syn_tree_delta(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = n_buf[wgpu_off[2] >> 2u];
    if (i > n) { return; }
    var d = 0u;
    if (i < n) {
        let c = cls_byte(i);
        if (c == C_LPAREN || c == C_LBRACK || c == C_LBRACE) { d = 1u; }
        else if (c == C_RPAREN || c == C_RBRACK || c == C_RBRACE) { d = 0xFFFFFFFFu; }
    }
    dep_b[(wgpu_off[1] >> 2u) + i] = d;
}
