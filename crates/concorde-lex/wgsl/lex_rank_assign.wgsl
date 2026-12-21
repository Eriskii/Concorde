// Assign ids to first-occurrence symbols per token range. Port of lex_rank_assign in shaders/intern.metal.

@group(0) @binding(0) var<storage, read> t_kind_buf: array<u32>;
@group(0) @binding(1) var<storage, read> t_hi_buf: array<u32>;
@group(0) @binding(2) var<storage, read> t_aux_buf: array<u32>;
@group(0) @binding(3) var<storage, read> tok_slot_buf: array<u32>;
@group(0) @binding(4) var<storage, read> tab_first_buf: array<u32>;
@group(0) @binding(5) var<storage, read_write> tab_id_buf: array<u32>;
@group(0) @binding(6) var<storage, read> n_tokens_buf: array<u32>;
@group(0) @binding(7) var<storage, read> range_cnt_buf: array<u32>;
@group(0) @binding(8) var<storage, read_write> sym_lo_buf: array<u32>;
@group(0) @binding(9) var<storage, read_write> sym_hi_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

fn kind_byte(i: u32) -> u32 {
    let at = wgpu_off[0u] + i;
    return (t_kind_buf[at >> 2u] >> ((at & 3u) * 8u)) & 0xFFu;
}

fn name_lo(i: u32) -> u32 {
    let k = kind_byte(i);
    let a = t_aux_buf[(wgpu_off[2u] >> 2u) + i];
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
fn lex_rank_assign(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let r = gid3.x;
    let n = n_tokens_buf[wgpu_off[6u] >> 2u];
    let lo = r * RANGE;
    if (lo >= n) {
        return;
    }
    let hi = min(lo + RANGE, n);
    var rank = range_cnt_buf[(wgpu_off[7u] >> 2u) + r];
    var i = lo;
    let tokb = wgpu_off[3u] >> 2u;
    let firstb = wgpu_off[4u] >> 2u;
    let idb = wgpu_off[5u] >> 2u;
    let hib = wgpu_off[1u] >> 2u;
    let slob = wgpu_off[8u] >> 2u;
    let shib = wgpu_off[9u] >> 2u;
    while (i < hi) {
        let nl = name_lo(i);
        if (nl != NONE_NAME) {
            let slot = tok_slot_buf[tokb + i];
            if (slot != EMPTY) {
                if (tab_first_buf[firstb + slot] == i) {
                    var id = tab_id_buf[idb + slot];
                    if (id == EMPTY) {
                        id = SYM_FIRST_DYNAMIC + rank;
                        rank = rank + 1u;
                        tab_id_buf[idb + slot] = id;
                    }
                    sym_lo_buf[slob + id] = nl;
                    sym_hi_buf[shib + id] = t_hi_buf[hib + i];
                }
            }
        }
        i = i + 1u;
    }
}
