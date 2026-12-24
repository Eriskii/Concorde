// Count first-occurrence symbols per token range. Port of lex_rank_count in shaders/intern.metal.

@group(0) @binding(0) var<storage, read> t_kind_buf: array<u32>;
@group(0) @binding(1) var<storage, read> t_aux_buf: array<u32>;
@group(0) @binding(2) var<storage, read> tok_slot_buf: array<u32>;
@group(0) @binding(3) var<storage, read> tab_first_buf: array<u32>;
@group(0) @binding(4) var<storage, read> tab_id_buf: array<u32>;
@group(0) @binding(5) var<storage, read> n_tokens_buf: array<u32>;
@group(0) @binding(6) var<storage, read_write> range_cnt_buf: array<u32>;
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

fn is_new_symbol(i: u32) -> bool {
    if (name_lo(i) == NONE_NAME) {
        return false;
    }
    let slot = tok_slot_buf[(wgpu_off[2u] >> 2u) + i];
    if (slot == EMPTY) {
        return false;
    }
    if (tab_first_buf[(wgpu_off[3u] >> 2u) + slot] != i) {
        return false;
    }
    if (tab_id_buf[(wgpu_off[4u] >> 2u) + slot] != EMPTY) {
        return false;
    }
    return true;
}

@compute @workgroup_size(256)
fn lex_rank_count(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let r = gid3.x;
    let n = n_tokens_buf[wgpu_off[5u] >> 2u];
    let lo = r * RANGE;
    if (lo >= n) {
        return;
    }
    let hi = min(lo + RANGE, n);
    var cnt = 0u;
    var i = lo;
    while (i < hi) {
        if (is_new_symbol(i)) {
            cnt = cnt + 1u;
        }
        i = i + 1u;
    }
    range_cnt_buf[(wgpu_off[6u] >> 2u) + r] = cnt;
}
