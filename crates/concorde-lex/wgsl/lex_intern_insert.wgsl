// Intern token names into the symbol table. Port of lex_intern_insert in shaders/intern.metal.

@group(0) @binding(0) var<storage, read> src_buf: array<u32>;
@group(0) @binding(1) var<storage, read> pre_text_buf: array<u32>;
@group(0) @binding(2) var<storage, read> pre_off_buf: array<u32>;
@group(0) @binding(3) var<storage, read> t_kind_buf: array<u32>;
@group(0) @binding(4) var<storage, read> t_hi_buf: array<u32>;
@group(0) @binding(5) var<storage, read> t_aux_buf: array<u32>;
@group(0) @binding(6) var<storage, read> n_tokens_buf: array<u32>;
@group(0) @binding(7) var<storage, read_write> tab_ref_buf: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> tab_first_buf: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> tok_slot_buf: array<u32>;
@group(0) @binding(10) var<storage, read_write> status_buf: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read> cap_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

struct RefEq {
    ok: bool,
    budget: u32,
}

fn src_byte(i: u32) -> u32 {
    let at = wgpu_off[0u] + i;
    return (src_buf[at >> 2u] >> ((at & 3u) * 8u)) & 0xFFu;
}

fn pre_byte(i: u32) -> u32 {
    let at = wgpu_off[1u] + i;
    return (pre_text_buf[at >> 2u] >> ((at & 3u) * 8u)) & 0xFFu;
}

fn kind_byte(i: u32) -> u32 {
    let at = wgpu_off[3u] + i;
    return (t_kind_buf[at >> 2u] >> ((at & 3u) * 8u)) & 0xFFu;
}

fn name_lo(i: u32) -> u32 {
    let k = kind_byte(i);
    let a = t_aux_buf[(wgpu_off[5u] >> 2u) + i];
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

fn hash_src(lo: u32, n: u32) -> u32 {
    var h = 2166136261u;
    var i = 0u;
    while (i < n) {
        h = (h ^ src_byte(lo + i)) * 16777619u;
        i = i + 1u;
    }
    h = h ^ (h >> 15u);
    h = h * 0x2c1b3c6du;
    h = h ^ (h >> 12u);
    return h;
}

fn ref_equals_general(r: u32, p_lo: u32, n: u32, budget_in: u32) -> RefEq {
    var qlo = 0u;
    var m = 0u;
    var is_pre = false;
    if ((r & PRE) != 0u) {
        is_pre = true;
        let id = r & 0x7FFFFFFFu;
        let po = wgpu_off[2u] >> 2u;
        qlo = pre_off_buf[po + id];
        m = pre_off_buf[po + id + 1u] - qlo;
    } else {
        qlo = t_aux_buf[(wgpu_off[5u] >> 2u) + r];
        m = t_hi_buf[(wgpu_off[4u] >> 2u) + r] - qlo;
    }
    if (m != n) {
        return RefEq(false, budget_in);
    }
    if (n > budget_in) {
        return RefEq(false, 0u);
    }
    let budget = budget_in - n;
    var i = 0u;
    while (i < n) {
        if (is_pre) {
            if (pre_byte(qlo + i) != src_byte(p_lo + i)) {
                return RefEq(false, budget);
            }
        } else {
            if (src_byte(qlo + i) != src_byte(p_lo + i)) {
                return RefEq(false, budget);
            }
        }
        i = i + 1u;
    }
    return RefEq(true, budget);
}

fn table_slot_general(mask: u32, p_lo: u32, n: u32, my_ref: u32) -> u32 {
    var slot = hash_src(p_lo, n) & mask;
    let max_probes = min(mask + 1u, MAX_PROBES);
    var budget = MAX_INTERN_BYTES;
    let tb = wgpu_off[7u] >> 2u;
    var probes = 0u;
    while (probes < max_probes) {
        var cur = atomicLoad(&tab_ref_buf[tb + slot]);
        var same = false;
        if (cur == EMPTY) {
            let res = atomicCompareExchangeWeak(&tab_ref_buf[tb + slot], EMPTY, my_ref);
            if (res.exchanged) {
                return slot | 0x80000000u;
            }
            if (res.old_value == EMPTY) {
                same = true;
            } else {
                cur = res.old_value;
            }
        }
        if (!same) {
            let eq = ref_equals_general(cur, p_lo, n, budget);
            budget = eq.budget;
            if (eq.ok) {
                return slot;
            }
            if (budget == 0u) {
                return EMPTY;
            }
            slot = (slot + 1u) & mask;
        }
        probes = probes + 1u;
    }
    return EMPTY;
}

@compute @workgroup_size(256)
fn lex_intern_insert(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = gid3.x;
    let n = n_tokens_buf[wgpu_off[6u] >> 2u];
    if (gid >= n) {
        return;
    }
    let sb = wgpu_off[10u] >> 2u;
    let tokb = wgpu_off[9u] >> 2u;
    if ((atomicLoad(&status_buf[sb]) & LEX_STATUS_FUEL) != 0u) {
        tok_slot_buf[tokb + gid] = EMPTY;
        return;
    }
    let lo = name_lo(gid);
    if (lo == NONE_NAME) {
        return;
    }
    let len = t_hi_buf[(wgpu_off[4u] >> 2u) + gid] - lo;
    if (len > MAX_INTERN_BYTES) {
        atomicOr(&status_buf[sb], LEX_STATUS_FUEL);
        tok_slot_buf[tokb + gid] = EMPTY;
        return;
    }
    let cap = cap_buf[wgpu_off[11u] >> 2u];
    let r = table_slot_general(cap - 1u, lo, len, gid);
    if (r == EMPTY) {
        atomicOr(&status_buf[sb], 1u);
        tok_slot_buf[tokb + gid] = EMPTY;
        return;
    }
    if ((r & 0x80000000u) != 0u) {
        let claimed = atomicAdd(&status_buf[sb + 2u], 1u) + 1u;
        if (claimed > (cap >> 2u) * 3u) {
            atomicOr(&status_buf[sb], 1u);
        }
    }
    let slot = r & 0x7FFFFFFFu;
    tok_slot_buf[tokb + gid] = slot;
    atomicMin(&tab_first_buf[(wgpu_off[8u] >> 2u) + slot], gid);
}
