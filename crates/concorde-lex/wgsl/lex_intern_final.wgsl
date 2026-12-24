// Write final symbol ids into token aux. Port of lex_intern_final in shaders/intern.metal.

@group(0) @binding(0) var<storage, read> t_kind_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> t_aux_buf: array<u32>;
@group(0) @binding(2) var<storage, read> tok_slot_buf: array<u32>;
@group(0) @binding(3) var<storage, read> tab_id_buf: array<u32>;
@group(0) @binding(4) var<storage, read> n_tokens_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

fn kind_byte(i: u32) -> u32 {
    let at = wgpu_off[0u] + i;
    return (t_kind_buf[at >> 2u] >> ((at & 3u) * 8u)) & 0xFFu;
}

fn name_lo(i: u32) -> u32 {
    let k = kind_byte(i);
    let a = t_aux_buf[(wgpu_off[1u] >> 2u) + i];
    if (k == TK_IDENT || k == TK_LIFETIME) {
        return a;
    }
    if (k >= TK_LIT_INT) {
        if (k <= TK_LIT_RAW_C_STR) {
            if (a != NO_SYM) {
                return a;
            }
        }
    }
    return NONE_NAME;
}

@compute @workgroup_size(256)
fn lex_intern_final(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = gid3.x;
    let n = n_tokens_buf[wgpu_off[4u] >> 2u];
    if (gid >= n) {
        return;
    }
    if (name_lo(gid) == NONE_NAME) {
        return;
    }
    let slot = tok_slot_buf[(wgpu_off[2u] >> 2u) + gid];
    var v = NO_SYM;
    if (slot != EMPTY) {
        v = tab_id_buf[(wgpu_off[3u] >> 2u) + slot];
    }
    t_aux_buf[(wgpu_off[1u] >> 2u) + gid] = v;
}
