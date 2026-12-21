// Pre-seeded symbols. Port of lex_preseed in shaders/intern.metal.

@group(0) @binding(0) var<storage, read> src_buf: array<u32>;
@group(0) @binding(1) var<storage, read> pre_text_buf: array<u32>;
@group(0) @binding(2) var<storage, read> pre_off_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> tab_ref_buf: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> tab_id_buf: array<u32>;
@group(0) @binding(5) var<storage, read_write> sym_lo_buf: array<u32>;
@group(0) @binding(6) var<storage, read_write> sym_hi_buf: array<u32>;
@group(0) @binding(7) var<storage, read_write> status_buf: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> cap_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

struct RefEq {
    ok: bool,
    budget: u32,
}

fn pre_byte(i: u32) -> u32 {
    let at = wgpu_off[1u] + i;
    return (pre_text_buf[at >> 2u] >> ((at & 3u) * 8u)) & 0xFFu;
}

fn hash_pre(lo: u32, n: u32) -> u32 {
    var h = 2166136261u;
    var i = 0u;
    while (i < n) {
        h = (h ^ pre_byte(lo + i)) * 16777619u;
        i = i + 1u;
    }
    h = h ^ (h >> 15u);
    h = h * 0x2c1b3c6du;
    h = h ^ (h >> 12u);
    return h;
}

fn ref_equals_pre(r: u32, p_lo: u32, n: u32, budget_in: u32) -> RefEq {
    // The table holds only EMPTY or PRE entries while pre-seeding.
    let id = r & 0x7FFFFFFFu;
    let po = wgpu_off[2u] >> 2u;
    let qlo = pre_off_buf[po + id];
    let m = pre_off_buf[po + id + 1u] - qlo;
    if (m != n) {
        return RefEq(false, budget_in);
    }
    if (n > budget_in) {
        return RefEq(false, 0u);
    }
    let budget = budget_in - n;
    var i = 0u;
    while (i < n) {
        if (pre_byte(qlo + i) != pre_byte(p_lo + i)) {
            return RefEq(false, budget);
        }
        i = i + 1u;
    }
    return RefEq(true, budget);
}

fn table_slot_pre(mask: u32, p_lo: u32, n: u32, my_ref: u32) -> u32 {
    var slot = hash_pre(p_lo, n) & mask;
    let max_probes = min(mask + 1u, MAX_PROBES);
    var budget = MAX_INTERN_BYTES;
    let tb = wgpu_off[3u] >> 2u;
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
            let eq = ref_equals_pre(cur, p_lo, n, budget);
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

@compute @workgroup_size(64)
fn lex_preseed(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = gid3.x;
    if (gid >= SYM_FIRST_DYNAMIC) {
        return;
    }
    // Binding 0 is part of the Metal kernel signature (src); touch it so WebGPU auto-layout keeps it, without
    // changing any value (x ^ x == 0).
    let src_touch = src_buf[wgpu_off[0u] >> 2u];
    let zero = src_touch ^ src_touch;
    let po = wgpu_off[2u] >> 2u;
    let n = pre_off_buf[po + gid + 1u] - pre_off_buf[po + gid];
    let cap = cap_buf[wgpu_off[8u] >> 2u];
    let r = table_slot_pre(cap - 1u, pre_off_buf[po + gid], n, PRE | gid);
    if (r == EMPTY) {
        atomicOr(&status_buf[wgpu_off[7u] >> 2u], 1u);
    } else {
        tab_id_buf[(wgpu_off[4u] >> 2u) + (r & 0x7FFFFFFFu)] = gid;
    }
    sym_lo_buf[(wgpu_off[5u] >> 2u) + gid] = EMPTY ^ zero;
    sym_hi_buf[(wgpu_off[6u] >> 2u) + gid] = EMPTY ^ zero;
}
