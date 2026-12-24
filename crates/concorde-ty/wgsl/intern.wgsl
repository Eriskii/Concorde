// Type and list interner kernels (port of shaders/intern.metal).

//=== h:mix
fn mix1(h: u32, v: u32) -> u32 {
    var x = h ^ v;
    x = x * 0x9E3779B1u;
    x = x ^ (x >> 15u);
    x = x * 0x85EBCA77u;
    x = x ^ (x >> 13u);
    return x;
}

fn hash_ty(r: vec4<u32>) -> u32 {
    var h = mix1(0x1234567u, r.x);
    h = mix1(h, r.y);
    h = mix1(h, r.z);
    return h;
}

//=== h:hash_list
fn hash_list(off: u32, n: u32, fu: ptr<function, TyFuel>) -> u32 {
    var h = mix1(0x7654321u, n);
    var k = 0u;
    var f = 0u;
    loop {
        if (!(k < n)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_LIST_HASH, FB_LIST_HASH)) {
            break;
        }
        h = mix1(h, ld_g_lsc(off + k));
        k = k + 1u;
    }
    return h;
}

//=== h:commit_ctl
fn commit_ctl(idx: u32, cap: u32, bit: u32, add: u32) {
    var next = ld_g_ctl(idx) + add;
    if (next > cap) {
        st_g_ctl(2u, ld_g_ctl(2u) | bit);
        next = cap;
    }
    st_g_ctl(idx, next);
}

//=== h:ty_owns
fn ty_owns(idx: u32) -> u32 {
    let s = ld_g_rslot(idx);
    if (s != EMPTY_REF && (ld_g_tab(s) & NEWBIT) != 0u && ld_g_tmin(s) == idx) {
        return 1u;
    }
    return 0u;
}

//=== h:ls_size_one
fn ls_size_one(idx: u32) -> u32 {
    if (ty_owns(idx) != 0u) {
        return ld2_g_lreq(idx).y + 1u;
    }
    return 0u;
}

//=== h:ls_resolve_id
fn ls_resolve_id(i: u32) -> u32 {
    let len = ld2_g_lreq(i).y;
    let s = ld_g_rslot(i);
    if (len == NO_REQ) {
        return 0u;
    }
    if (len == 0u) {
        return EMPTY_LIST;
    }
    if (s == EMPTY_REF) {
        return 0u;
    }
    return ld_g_tab(s);
}

//=== h:scan_block4
var<workgroup> scan_s: array<u32, 256>;

fn wg_scan_u32(lid: u32, x: u32) -> vec2<u32> {
    scan_s[lid] = x;
    workgroupBarrier();
    var offset = 1u;
    loop {
        if (offset >= 256u) {
            break;
        }
        var v = scan_s[lid];
        if (lid >= offset) {
            v = v + scan_s[lid - offset];
        }
        workgroupBarrier();
        scan_s[lid] = v;
        workgroupBarrier();
        offset = offset * 2u;
    }
    let inclusive = scan_s[lid];
    let total = scan_s[255u];
    return vec2<u32>(inclusive - x, total);
}

fn scan_block4(v: vec4<u32>, base: u32, n: u32, tg_id: u32, lid: u32) {
    let t_sum = v.x + v.y + v.z + v.w;
    let sc = wg_scan_u32(lid, t_sum);
    let off = sc.x;
    if (lid == 0u) {
        if (n <= 1024u) {
            st_g_total(0u, sc.y);
        } else {
            st_g_block_sums(tg_id, sc.y);
        }
    }
    if (base < n) {
        st_g_offs(base, off);
    }
    if (base + 1u < n) {
        st_g_offs(base + 1u, off + v.x);
    }
    if (base + 2u < n) {
        st_g_offs(base + 2u, off + v.x + v.y);
    }
    if (base + 3u < n) {
        st_g_offs(base + 3u, off + v.x + v.y + v.z);
    }
}

//=== ty_tab_init
@group(0) @binding(0) var<storage, read_write> g_ty_tab: array<u32>;
@group(0) @binding(1) var<storage, read_write> g_ty_min: array<u32>;
@group(0) @binding(2) var<storage, read_write> g_l_tab: array<u32>;
@group(0) @binding(3) var<storage, read_write> g_l_min: array<u32>;
@group(0) @binding(4) var<storage, read> g_p: array<u32>;

@compute @workgroup_size(256)
fn ty_tab_init(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let ty_mask = ld_g_p(0);
    let l_mask = ld_g_p(2);
    let mask = max(ty_mask, l_mask);
    let stride = nw.x * 256u;
    var i = gid.x;
    loop {
        if (!(i <= mask)) {
            break;
        }
        if (i <= ty_mask) {
            st_g_ty_tab(i, EMPTY_REF);
            st_g_ty_min(i, EMPTY_REF);
        }
        if (i <= l_mask) {
            st_g_l_tab(i, EMPTY_REF);
            st_g_l_min(i, EMPTY_REF);
        }
        i = i + stride;
    }
}

//=== ty_seed
@group(0) @binding(0) var<storage, read> g_seeds: array<u32>;  // vec4
@group(0) @binding(1) var<storage, read_write> g_tab: array<u32>;
@group(0) @binding(2) var<storage, read_write> g_ents: array<u32>;  // vec4
@group(0) @binding(3) var<storage, read_write> g_ctl: array<u32>;
@group(0) @binding(4) var<storage, read> g_p: array<u32>;
@group(0) @binding(5) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(1)
fn ty_seed(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    let base = ld_g_ctl(0u);
    let n = ld_g_n(0u);
    let mask = ld_g_p(0);
    if (base + n > ld_g_p(1)) {
        st_g_ctl(2u, ld_g_ctl(2u) | 1u);
        return;
    }
    var k = 0u;
    loop {
        if (!(k < n)) {
            break;
        }
        let r = ld4_g_seeds(k);
        let id = base + k;
        st4_g_ents(id, r);
        var slot = hash_ty(r) & mask;
        var pr = 0u;
        loop {
            if (!(pr < 128u)) {
                break;
            }
            if (ld_g_tab(slot) == EMPTY_REF) {
                st_g_tab(slot, id);
                break;
            }
            slot = (slot + 1u) & mask;
            pr = pr + 1u;
        }
        k = k + 1u;
    }
    st_g_ctl(0u, base + n);
}

//=== ty_insert
@group(0) @binding(0) var<storage, read> g_req: array<u32>;  // vec4
@group(0) @binding(1) var<storage, read_write> g_rslot: array<u32>;
@group(0) @binding(2) var<storage, read_write> g_tab: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> g_tmin: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> g_ents: array<u32>;  // vec4
@group(0) @binding(5) var<storage, read> g_p: array<u32>;
@group(0) @binding(6) var<storage, read_write> g_ctl: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> g_n: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ty_insert(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ld_g_n(0)) {
        return;
    }
    let r = ld4_g_req(i);
    st_g_rslot(i, EMPTY_REF);
    if (r.x == 0u) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ty_insert, TY_CAP_ty_insert);
    let mask = ld_g_p(0);
    var s = hash_ty(r) & mask;
    var probe = 0u;
    var f = 0u;
    loop {
        if (!(probe <= mask)) {
            break;
        }
        if (!fuel_step(&fu, &f, FS_TY_PROBE, FB_TY_PROBE)) {
            break;
        }
        var cur = ald_g_tab(s);
        if (cur == EMPTY_REF) {
            let cmp = acas_g_tab(s, EMPTY_REF, NEWBIT | i);
            if (cmp.y != 0u) {
                cur = NEWBIT | i;
            } else if (cmp.x == EMPTY_REF) {
                continue;
            } else {
                cur = cmp.x;
            }
        }
        var c: vec4<u32>;
        if ((cur & NEWBIT) != 0u) {
            c = ld4_g_req(cur & ~NEWBIT);
        } else {
            c = ld4_g_ents(cur);
        }
        if (c.x == r.x && c.y == r.y && c.z == r.z) {
            st_g_rslot(i, s);
            if ((cur & NEWBIT) != 0u) {
                if (i < ald_g_tmin(s)) {
                    amin_g_tmin(s, i);
                }
            }
            return;
        }
        s = (s + 1u) & mask;
        probe = probe + 1u;
    }
    aor_g_ctl(2u, 4u);
}

//=== ty_flag
@group(0) @binding(0) var<storage, read> g_rslot: array<u32>;
@group(0) @binding(1) var<storage, read> g_tab: array<u32>;
@group(0) @binding(2) var<storage, read> g_tmin: array<u32>;
@group(0) @binding(3) var<storage, read_write> g_flags: array<u32>;
@group(0) @binding(4) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_flag(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < ld_g_n(0)) {
        st_g_flags(i, ty_owns(i));
    }
}

//=== ty_flag_scan
@group(0) @binding(0) var<storage, read> g_rslot: array<u32>;
@group(0) @binding(1) var<storage, read> g_tab: array<u32>;
@group(0) @binding(2) var<storage, read> g_tmin: array<u32>;
@group(0) @binding(3) var<storage, read_write> g_flags: array<u32>;
@group(0) @binding(4) var<storage, read_write> g_offs: array<u32>;
@group(0) @binding(5) var<storage, read_write> g_block_sums: array<u32>;
@group(0) @binding(6) var<storage, read_write> g_total: array<u32>;
@group(0) @binding(7) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_flag_scan(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let n = ld_g_n(0);
    let base = wg.x * 1024u + lid * 4u;
    var f0 = 0u;
    var f1 = 0u;
    var f2 = 0u;
    var f3 = 0u;
    if (base < n) {
        f0 = ty_owns(base);
        st_g_flags(base, f0);
    }
    if (base + 1u < n) {
        f1 = ty_owns(base + 1u);
        st_g_flags(base + 1u, f1);
    }
    if (base + 2u < n) {
        f2 = ty_owns(base + 2u);
        st_g_flags(base + 2u, f2);
    }
    if (base + 3u < n) {
        f3 = ty_owns(base + 3u);
        st_g_flags(base + 3u, f3);
    }
    scan_block4(vec4<u32>(f0, f1, f2, f3), base, n, wg.x, lid);
}

//=== ty_assign
@group(0) @binding(0) var<storage, read> g_req: array<u32>;  // vec4
@group(0) @binding(1) var<storage, read> g_rslot: array<u32>;
@group(0) @binding(2) var<storage, read> g_flags: array<u32>;
@group(0) @binding(3) var<storage, read> g_offs: array<u32>;
@group(0) @binding(4) var<storage, read_write> g_tab: array<u32>;
@group(0) @binding(5) var<storage, read_write> g_ents: array<u32>;  // vec4
@group(0) @binding(6) var<storage, read> g_ctl: array<u32>;
@group(0) @binding(7) var<storage, read> g_p: array<u32>;
@group(0) @binding(8) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_assign(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ld_g_n(0) || ld_g_flags(i) == 0u) {
        return;
    }
    let id = ld_g_ctl(0u) + ld_g_offs(i);
    if (id >= ld_g_p(1)) {
        return;
    }
    st4_g_ents(id, ld4_g_req(i));
    st_g_tab(ld_g_rslot(i), id);
}

//=== ty_resolve
@group(0) @binding(0) var<storage, read> g_rslot: array<u32>;
@group(0) @binding(1) var<storage, read> g_tab: array<u32>;
@group(0) @binding(2) var<storage, read_write> g_res: array<u32>;
@group(0) @binding(3) var<storage, read> g_n: array<u32>;
@group(0) @binding(4) var<storage, read_write> g_ctl: array<u32>;
@group(0) @binding(5) var<storage, read> g_total: array<u32>;
@group(0) @binding(6) var<storage, read> g_p: array<u32>;

@compute @workgroup_size(256)
fn ty_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ld_g_n(0)) {
        return;
    }
    if (i == 0u) {
        commit_ctl(0u, ld_g_p(1), 1u, ld_g_total(0));
    }
    let s = ld_g_rslot(i);
    if (s == EMPTY_REF) {
        st_g_res(i, 0u);
    } else {
        st_g_res(i, ld_g_tab(s));
    }
}

//=== ty_resolve_finish
@group(0) @binding(0) var<storage, read> g_rslot: array<u32>;
@group(0) @binding(1) var<storage, read> g_tab: array<u32>;
@group(0) @binding(2) var<storage, read> g_tmode: array<u32>;
@group(0) @binding(3) var<storage, read> g_lres: array<u32>;
@group(0) @binding(4) var<storage, read_write> g_out: array<u32>;
@group(0) @binding(5) var<storage, read> g_treq: array<u32>;  // vec4
@group(0) @binding(6) var<storage, read> g_active: array<u32>;
@group(0) @binding(7) var<storage, read_write> g_still: array<u32>;
@group(0) @binding(8) var<storage, read_write> g_ctl: array<u32>;
@group(0) @binding(9) var<storage, read> g_total: array<u32>;
@group(0) @binding(10) var<storage, read> g_p: array<u32>;
@group(0) @binding(11) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_resolve_finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= ld_g_n(0)) {
        return;
    }
    if (slot == 0u) {
        commit_ctl(0u, ld_g_p(1), 1u, ld_g_total(0));
    }
    let m = ld_g_tmode(slot);
    let w = ld_g_active(slot);
    var still = 0u;
    if (m == 0u && ld_g_out(w) == UNSET) {
        still = 1u;
    }
    st_g_still(slot, still);
    if (m == 0u) {
        return;
    }
    if (m == 6u) {
        st_g_out(w, ld4_g_treq(slot).y);
    } else if (m <= 3u) {
        let s = ld_g_rslot(slot);
        if (s == EMPTY_REF) {
            st_g_out(w, 0u);
        } else {
            st_g_out(w, ld_g_tab(s));
        }
    } else if (m == 4u) {
        st_g_out(w, CONST_TAG | ld_g_lres(slot));
    } else {
        st_g_out(w, ld_g_lres(slot));
    }
}

//=== ls_insert
@group(0) @binding(0) var<storage, read> g_lsc: array<u32>;
@group(0) @binding(1) var<storage, read> g_lreq: array<u32>;  // vec2
@group(0) @binding(2) var<storage, read_write> g_rslot: array<u32>;
@group(0) @binding(3) var<storage, read_write> g_tab: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> g_tmin: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> g_pool: array<u32>;
@group(0) @binding(6) var<storage, read> g_p: array<u32>;
@group(0) @binding(7) var<storage, read_write> g_ctl: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> g_n: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ls_insert(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ld_g_n(0)) {
        return;
    }
    let r = ld2_g_lreq(i);
    st_g_rslot(i, EMPTY_REF);
    if (r.y == NO_REQ || r.y == 0u) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ls_insert, TY_CAP_ls_insert);
    let mask = ld_g_p(2);
    let mine = r.x;
    var s = hash_list(mine, r.y, &fu) & mask;
    var probe = 0u;
    var f = 0u;
    loop {
        if (!(probe <= mask)) {
            break;
        }
        if (!fuel_step(&fu, &f, FS_LS_PROBE, FB_LS_PROBE)) {
            break;
        }
        var cur = ald_g_tab(s);
        if (cur == EMPTY_REF) {
            let cmp = acas_g_tab(s, EMPTY_REF, NEWBIT | i);
            if (cmp.y != 0u) {
                cur = NEWBIT | i;
            } else if (cmp.x == EMPTY_REF) {
                continue;
            } else {
                cur = cmp.x;
            }
        }
        var other_off = 0u;
        var m = 0u;
        var pending = false;
        if ((cur & NEWBIT) != 0u) {
            pending = true;
            let q = ld2_g_lreq(cur & ~NEWBIT);
            other_off = q.x;
            m = q.y;
        } else {
            other_off = cur;
            m = ld_g_pool(cur - 1u);
        }
        var same = m == r.y;
        var k = 0u;
        var fk = 0u;
        loop {
            if (!(same && k < m)) {
                break;
            }
            if (!fuel_step(&fu, &fk, FS_LIST_CMP, FB_LIST_CMP)) {
                break;
            }
            var other_word = ld_g_pool(other_off + k);
            if (pending) {
                other_word = ld_g_lsc(other_off + k);
            }
            same = other_word == ld_g_lsc(mine + k);
            k = k + 1u;
        }
        if (same) {
            st_g_rslot(i, s);
            if ((cur & NEWBIT) != 0u) {
                if (i < ald_g_tmin(s)) {
                    amin_g_tmin(s, i);
                }
            }
            return;
        }
        s = (s + 1u) & mask;
        probe = probe + 1u;
    }
    aor_g_ctl(2u, 4u);
}

//=== ls_flag
@group(0) @binding(0) var<storage, read> g_lreq: array<u32>;  // vec2
@group(0) @binding(1) var<storage, read> g_rslot: array<u32>;
@group(0) @binding(2) var<storage, read> g_tab: array<u32>;
@group(0) @binding(3) var<storage, read> g_tmin: array<u32>;
@group(0) @binding(4) var<storage, read_write> g_size: array<u32>;
@group(0) @binding(5) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ls_flag(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < ld_g_n(0)) {
        st_g_size(i, ls_size_one(i));
    }
}

//=== ls_flag_scan
@group(0) @binding(0) var<storage, read> g_lreq: array<u32>;  // vec2
@group(0) @binding(1) var<storage, read> g_rslot: array<u32>;
@group(0) @binding(2) var<storage, read> g_tab: array<u32>;
@group(0) @binding(3) var<storage, read> g_tmin: array<u32>;
@group(0) @binding(4) var<storage, read_write> g_size: array<u32>;
@group(0) @binding(5) var<storage, read_write> g_offs: array<u32>;
@group(0) @binding(6) var<storage, read_write> g_block_sums: array<u32>;
@group(0) @binding(7) var<storage, read_write> g_total: array<u32>;
@group(0) @binding(8) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ls_flag_scan(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let n = ld_g_n(0);
    let base = wg.x * 1024u + lid * 4u;
    var f0 = 0u;
    var f1 = 0u;
    var f2 = 0u;
    var f3 = 0u;
    if (base < n) {
        f0 = ls_size_one(base);
        st_g_size(base, f0);
    }
    if (base + 1u < n) {
        f1 = ls_size_one(base + 1u);
        st_g_size(base + 1u, f1);
    }
    if (base + 2u < n) {
        f2 = ls_size_one(base + 2u);
        st_g_size(base + 2u, f2);
    }
    if (base + 3u < n) {
        f3 = ls_size_one(base + 3u);
        st_g_size(base + 3u, f3);
    }
    scan_block4(vec4<u32>(f0, f1, f2, f3), base, n, wg.x, lid);
}

//=== ls_assign
@group(0) @binding(0) var<storage, read> g_lsc: array<u32>;
@group(0) @binding(1) var<storage, read> g_lreq: array<u32>;  // vec2
@group(0) @binding(2) var<storage, read> g_rslot: array<u32>;
@group(0) @binding(3) var<storage, read> g_size: array<u32>;
@group(0) @binding(4) var<storage, read> g_offs: array<u32>;
@group(0) @binding(5) var<storage, read_write> g_tab: array<u32>;
@group(0) @binding(6) var<storage, read_write> g_pool: array<u32>;
@group(0) @binding(7) var<storage, read_write> g_ctl: array<u32>;
@group(0) @binding(8) var<storage, read> g_p: array<u32>;
@group(0) @binding(9) var<storage, read> g_n: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ls_assign(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ld_g_n(0) || ld_g_size(i) == 0u) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ls_assign, TY_CAP_ls_assign);
    let at = ld_g_ctl(1u) + ld_g_offs(i);
    let len = ld_g_size(i) - 1u;
    if (at + len + 1u > ld_g_p(4)) {
        return;
    }
    st_g_pool(at, len);
    let src_off = ld2_g_lreq(i).x;
    var k = 0u;
    var f = 0u;
    loop {
        if (!(k < len)) {
            break;
        }
        if (!fuel_step(&fu, &f, FS_LIST_COPY, FB_LIST_COPY)) {
            break;
        }
        st_g_pool(at + 1u + k, ld_g_lsc(src_off + k));
        k = k + 1u;
    }
    st_g_tab(ld_g_rslot(i), at + 1u);
}

//=== ls_resolve
@group(0) @binding(0) var<storage, read> g_lreq: array<u32>;  // vec2
@group(0) @binding(1) var<storage, read> g_rslot: array<u32>;
@group(0) @binding(2) var<storage, read> g_tab: array<u32>;
@group(0) @binding(3) var<storage, read_write> g_res: array<u32>;
@group(0) @binding(4) var<storage, read> g_n: array<u32>;
@group(0) @binding(5) var<storage, read_write> g_ctl: array<u32>;
@group(0) @binding(6) var<storage, read> g_total: array<u32>;
@group(0) @binding(7) var<storage, read> g_p: array<u32>;

@compute @workgroup_size(256)
fn ls_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ld_g_n(0)) {
        return;
    }
    if (i == 0u) {
        commit_ctl(1u, ld_g_p(4), 2u, ld_g_total(0));
    }
    st_g_res(i, ls_resolve_id(i));
}

//=== ls_resolve_step_b
@group(0) @binding(0) var<storage, read> g_lreq: array<u32>;  // vec2
@group(0) @binding(1) var<storage, read> g_rslot: array<u32>;
@group(0) @binding(2) var<storage, read> g_tab: array<u32>;
@group(0) @binding(3) var<storage, read_write> g_res: array<u32>;
@group(0) @binding(4) var<storage, read> g_tmode: array<u32>;
@group(0) @binding(5) var<storage, read_write> g_treq: array<u32>;  // vec4
@group(0) @binding(6) var<storage, read_write> g_ctl: array<u32>;
@group(0) @binding(7) var<storage, read> g_total: array<u32>;
@group(0) @binding(8) var<storage, read> g_p: array<u32>;
@group(0) @binding(9) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ls_resolve_step_b(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ld_g_n(0)) {
        return;
    }
    if (i == 0u) {
        commit_ctl(1u, ld_g_p(4), 2u, ld_g_total(0));
    }
    let id = ls_resolve_id(i);
    st_g_res(i, id);
    let m = ld_g_tmode(i);
    if (m == 2u) {
        let t = ld4_g_treq(i);
        st4_g_treq(i, vec4<u32>(t.x, id, t.z, t.w));
    } else if (m == 3u) {
        let t = ld4_g_treq(i);
        st4_g_treq(i, vec4<u32>(t.x, t.y, id, t.w));
    }
}
