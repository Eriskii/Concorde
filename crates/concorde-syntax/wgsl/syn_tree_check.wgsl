// WGSL port of tokens.metal `syn_tree_check`.

@group(0) @binding(0) var<storage, read> cls_b: array<u32>;
@group(0) @binding(1) var<storage, read> tmatch_b: array<u32>;
@group(0) @binding(2) var<storage, read> file_tok_b: array<u32>;
@group(0) @binding(3) var<storage, read_write> file_err: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> n_buf: array<u32>;
@group(0) @binding(5) var<storage, read> nf_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

fn cls_byte(i: u32) -> u32 {
    let b = wgpu_off[0] + i;
    return (cls_b[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
}

@compute @workgroup_size(256)
fn syn_tree_check(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = n_buf[wgpu_off[4] >> 2u];
    if (i >= n) { return; }
    let c = cls_byte(i);
    var bad = false;
    if (c == C_LPAREN || c == C_LBRACK || c == C_LBRACE) {
        let m = tmatch_b[(wgpu_off[1] >> 2u) + i];
        if (m == NONE) { bad = true; } else { bad = cls_byte(m) != c + 1u; }
    } else if (c == C_RPAREN || c == C_RBRACK || c == C_RBRACE) {
        bad = tmatch_b[(wgpu_off[1] >> 2u) + i] == NONE;
    }
    if (!bad) { return; }
    let n_files = nf_buf[wgpu_off[5] >> 2u];
    var a = 0u;
    var b = n_files;
    loop {
        if (b - a <= 1u) { break; }
        let mid = (a + b) >> 1u;
        if (file_tok_b[(wgpu_off[2] >> 2u) + mid] <= i) { a = mid; } else { b = mid; }
    }
    atomicMin(&file_err[(wgpu_off[3] >> 2u) + a], i);
}
