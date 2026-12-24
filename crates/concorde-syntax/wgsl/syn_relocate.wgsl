// WGSL port of arena.metal `syn_relocate`.

@group(0) @binding(0) var<storage, read> p_head_b: array<u32>;
@group(0) @binding(1) var<storage, read> p_pref_b: array<u32>;
@group(0) @binding(2) var<storage, read> p_tok_b: array<u32>;
@group(0) @binding(3) var<storage, read> p_thi_b: array<u32>;
@group(0) @binding(4) var<storage, read> p_pay_b: array<u32>;
@group(0) @binding(5) var<storage, read_write> p_at_b: array<u32>;
@group(0) @binding(6) var<storage, read> S_b: array<u32>;
@group(0) @binding(7) var<storage, read_write> o_head_b: array<u32>;
@group(0) @binding(8) var<storage, read_write> o_par_b: array<u32>;
@group(0) @binding(9) var<storage, read_write> o_size_b: array<u32>;
@group(0) @binding(10) var<storage, read_write> o_lo_b: array<u32>;
@group(0) @binding(11) var<storage, read_write> o_hi_b: array<u32>;
@group(0) @binding(12) var<storage, read_write> o_pay_b: array<u32>;
@group(0) @binding(13) var<storage, read_write> o_rec_b: array<u32>;
@group(0) @binding(14) var<storage, read_write> ctl: array<atomic<u32>>;
@group(0) @binding(15) var<storage, read> caps_b: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

@compute @workgroup_size(256)
fn syn_relocate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    let ca = wgpu_off[15] >> 2u;
    let pool_cap = caps_b[ca];
    let nodes_cap = caps_b[ca + 1u];
    let co = wgpu_off[14] >> 2u;
    let used = min(atomicLoad(&ctl[co + CTL_CHUNK]) * CHUNK, pool_cap);
    if (r >= used) { return; }
    let head = p_head_b[(wgpu_off[0] >> 2u) + r];
    if (head == 0u) { return; }
    let at = p_at_b[(wgpu_off[5] >> 2u) + r];
    if (at >= nodes_cap) { return; }
    let hi = p_thi_b[(wgpu_off[3] >> 2u) + r];
    o_head_b[(wgpu_off[7] >> 2u) + at] = head;
    o_lo_b[(wgpu_off[10] >> 2u) + at] = p_tok_b[(wgpu_off[2] >> 2u) + r];
    o_hi_b[(wgpu_off[11] >> 2u) + at] = hi;
    o_pay_b[(wgpu_off[12] >> 2u) + at] = p_pay_b[(wgpu_off[4] >> 2u) + r];
    o_rec_b[(wgpu_off[13] >> 2u) + at] = r;
    o_size_b[(wgpu_off[9] >> 2u) + at] = S_b[(wgpu_off[6] >> 2u) + hi] - at;
    let pr = p_pref_b[(wgpu_off[1] >> 2u) + r];
    if (pr == NONE) {
        o_par_b[(wgpu_off[8] >> 2u) + at] = NONE;
    } else {
        o_par_b[(wgpu_off[8] >> 2u) + at] = p_at_b[(wgpu_off[5] >> 2u) + pr];
    }
}
