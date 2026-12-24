// WGSL port of tokens.metal `syn_tree_match`.

@group(0) @binding(0) var<storage, read> v0_b: array<u32>;
@group(0) @binding(1) var<storage, read> mins_b: array<u32>;
@group(0) @binding(2) var<storage, read> cls_b: array<u32>;
@group(0) @binding(3) var<storage, read_write> tmatch_b: array<u32>;
@group(0) @binding(4) var<storage, read> p_b: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

fn cls_byte(i: u32) -> u32 {
    let b = wgpu_off[2] + i;
    return (cls_b[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
}

fn param(k: u32) -> u32 {
    return p_b[(wgpu_off[4] >> 2u) + k];
}

fn level_val(l: u32, k: u32) -> i32 {
    if (l == 0u) {
        return bitcast<i32>(v0_b[(wgpu_off[0] >> 2u) + k]);
    }
    return bitcast<i32>(mins_b[(wgpu_off[1] >> 2u) + param(2u + l) + k]);
}

@compute @workgroup_size(256)
fn syn_tree_match(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = param(0u);
    if (i >= n) { return; }
    let c = cls_byte(i);
    if (c != C_LPAREN && c != C_LBRACK && c != C_LBRACE) { return; }
    let d = bitcast<i32>(v0_b[(wgpu_off[0] >> 2u) + i]);
    var found = NONE;
    let bend = min((i | 31u) + 1u, n);
    var j = i + 1u;
    loop {
        if (j >= bend) { break; }
        if (bitcast<i32>(v0_b[(wgpu_off[0] >> 2u) + j]) < d) { found = j; break; }
        j = j + 1u;
    }
    if (found == NONE) {
        var idx = i >> 5u;
        let levels = param(1u);
        var l = 1u;
        loop {
            if (l >= levels || found != NONE) { break; }
            var k = idx + 1u;
            let gend = min((idx | 31u) + 1u, param(10u + l));
            loop {
                if (k >= gend) { break; }
                if (bitcast<i32>(mins_b[(wgpu_off[1] >> 2u) + param(2u + l) + k]) < d) {
                    var kk = k;
                    var lv = l;
                    loop {
                        if (lv == 0u) { break; }
                        let base = kk << 5u;
                        var lim = n;
                        if (lv - 1u != 0u) { lim = param(10u + (lv - 1u)); }
                        var cc = 0u;
                        loop {
                            if (cc >= 32u || base + cc >= lim) { break; }
                            if (level_val(lv - 1u, base + cc) < d) { kk = base + cc; break; }
                            cc = cc + 1u;
                        }
                        lv = lv - 1u;
                    }
                    found = kk;
                    break;
                }
                k = k + 1u;
            }
            idx = idx >> 5u;
            l = l + 1u;
        }
    }
    if (found != NONE) {
        tmatch_b[(wgpu_off[3] >> 2u) + i] = found;
        tmatch_b[(wgpu_off[3] >> 2u) + found] = i;
    }
}
