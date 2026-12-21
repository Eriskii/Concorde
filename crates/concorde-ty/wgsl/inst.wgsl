// Instance kernels (port of shaders/inst.metal).

//=== h:inst
struct InstDefaults {
    ok: bool,
    wl: u32,
    we: u32,
}

struct InstTemplate {
    ok: bool,
    wl: u32,
    sz: u32,
    kk: u32,
    root: u32,
    ext: bool,
}

// First static W node at or after `lo_in` whose arena node is at or after `key` (the end of a subtree).
fn inst_w_end(lo_in: u32, n_static: u32, key: u32, fu: ptr<function, TyFuel>) -> u32 {
    var lo = lo_in;
    var hi = n_static;
    var f = 0u;
    loop {
        if (!(lo < hi)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_INST_BIN, FB_INST_BIN)) {
            break;
        }
        let mid = (lo + hi) >> 1u;
        if (ld_g_wlist(mid) < key) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn inst_kids(wl: u32, end: u32, n_static: u32, static_kids: u32) -> u32 {
    var hi = static_kids;
    if (end < n_static) {
        hi = ld_g_koff(end);
    }
    return hi - ld_g_koff(wl);
}

fn inst_defaults(dn: u32, an: u32, n_static: u32, fu: ptr<function, TyFuel>) -> InstDefaults {
    var res = InstDefaults(false, 0u, 0u);
    let g = find_child(dn, K_GENERICS, fu);
    if (g == NONE) {
        return res;
    }
    var ch = g + 1u;
    let end = g + ld_g_size(g);
    var rank = 0u;
    var dflt = NONE;
    var f = 0u;
    loop {
        if (!(ch < end)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_INST_PARAMS, FB_INST_PARAMS)) {
            break;
        }
        let k = kind_of(ld_g_head(ch));
        if (k == K_TYPE_PARAM || k == K_CONST_PARAM) {
            if (rank == an) {
                if ((flags_of(ld_g_head(ch)) & A_F_HAS_DEFAULT) != 0u) {
                    dflt = last_child(ch, fu);
                }
                break;
            }
            rank = rank + 1u;
        }
        ch = ch + ld_g_size(ch);
    }
    if (dflt == NONE || ld_g_wpos(dflt) == NONE) {
        return res;
    }
    let wl = ld_g_wpos(dflt);
    let we = inst_w_end(wl, n_static, end, fu);
    var mention = false;
    f = 0u;
    var x = wl;
    loop {
        if (!(x < we)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_INST_SCAN, FB_INST_SCAN)) {
            break;
        }
        let r = ld4_g_wrec(x);
        if (r.w == OP_ARRAY_LEN || r.w == OP_CONST_ARG) {
            let lk = ld4_g_wleaf(x).x;
            if (lk == 2u) {
                mention = true;
            } else if (lk != 1u && lk != 4u && lk != 5u) {
                return res;
            }
            x = x + 1u;
            continue;
        }
        if (r.w == OP_PATH) {
            let p = ld_g_ppos(r.x);
            if (p != NONE) {
                let re = ld_g_pres(p);
                if (res_class(re) == RC_SELF_TY_PARAM) {
                    let up = ld_g_parent(r.x);
                    if (up == NONE || kind_of(ld_g_head(up)) != K_TYPE_PARAM) {
                        mention = true;
                    }
                } else if (res_class(re) == RC_DEF) {
                    let kind = ld4_g_d0(res_payload(re)).y & 0xFFu;
                    if (kind == DK_TY_PARAM || kind == DK_CONST_PARAM) {
                        mention = true;
                    }
                }
            }
        }
        x = x + 1u;
    }
    if (mention) {
        return InstDefaults(true, wl, we);
    }
    return res;
}

fn inst_template(w: u32, n_static: u32, static_kids: u32, fu: ptr<function, TyFuel>) -> InstTemplate {
    var t = InstTemplate(false, 0u, 0u, 0u, NONE, false);
    let r = ld4_g_wrec(w);
    let info = ld4_g_winfo(w);
    let bound = r.w == OP_BOUND || r.w == OP_TRAITREF;
    if (!bound && r.w != OP_PATH) {
        return t;
    }
    let is_alias = !bound && info.z == 7u;
    if (!is_alias) {
        if (info.z != 0u) {
            return t;
        }
        if (!bound && (info.x >> 28u) != 0u) {
            return t;
        }
    }
    let p = ld_g_ppos(r.x);
    if (p == NONE || res_class(ld_g_pres(p)) != RC_DEF) {
        return t;
    }
    let d = ld4_g_d0(res_payload(ld_g_pres(p)));
    let dn = d.x;
    let kind = d.y & 0xFFu;
    var an = info.x;
    if (bound) {
        an = info.y;
    }
    if (is_alias) {
        var ch = dn + 1u;
        let end = dn + ld_g_size(dn);
        var body = NONE;
        var f = 0u;
        loop {
            if (!(ch < end)) {
                break;
            }
            if (!fuel_step(fu, &f, FS_INST_BODY, FB_INST_BODY)) {
                break;
            }
            if (is_ty_kind(kind_of(ld_g_head(ch)))) {
                body = ch;
            }
            ch = ch + ld_g_size(ch);
        }
        if (body == NONE || ld_g_wpos(body) == NONE) {
            return t;
        }
        let bw = ld_g_wpos(body);
        let be = inst_w_end(bw, n_static, body + ld_g_size(body), fu);
        let def = inst_defaults(dn, an, n_static, fu);
        var wl = bw;
        if (def.ok) {
            wl = def.wl;
        }
        t.ok = true;
        t.wl = wl;
        t.sz = be - wl;
        t.kk = inst_kids(wl, be, n_static, static_kids);
        t.root = bw;
        t.ext = wl != bw;
        return t;
    }
    if (!bound && kind != DK_STRUCT && kind != DK_UNION && kind != DK_ENUM) {
        return t;
    }
    let def = inst_defaults(dn, an, n_static, fu);
    if (!def.ok) {
        return t;
    }
    t.ok = true;
    t.wl = def.wl;
    t.sz = def.we - def.wl;
    t.kk = inst_kids(def.wl, def.we, n_static, static_kids);
    t.root = NONE;
    t.ext = true;
    return t;
}

//=== ty_inst_plan
@group(0) @binding(0) var<storage, read> g_cw: array<u32>;
@group(0) @binding(1) var<storage, read> g_stp: array<u32>;  // vec4
@group(0) @binding(2) var<storage, read_write> g_inst_cnt: array<u32>;
@group(0) @binding(3) var<storage, read_write> g_args: array<u32>;

@compute @workgroup_size(256)
fn ty_inst_plan(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    let base = ld4_g_stp(0).z;
    let cur = ld_g_cw(0);
    var c = 0u;
    if (cur > base) {
        c = cur - base;
    }
    st_g_inst_cnt(0u, c);
    let tg1024 = (c + 1023u) / 1024u;
    let multi = c > 1024u;
    st_g_args(0u, (c + 255u) / 256u);
    st_g_args(1u, 1u);
    st_g_args(2u, 1u);
    st_g_args(3u, c);
    st_g_args(4u, tg1024);
    st_g_args(5u, 1u);
    st_g_args(6u, 1u);
    st_g_args(7u, 0u);
    if (multi) {
        st_g_args(8u, 1u);
    } else {
        st_g_args(8u, 0u);
    }
    st_g_args(9u, 1u);
    st_g_args(10u, 1u);
    st_g_args(11u, 0u);
    if (multi) {
        st_g_args(12u, tg1024);
    } else {
        st_g_args(12u, 0u);
    }
    st_g_args(13u, 1u);
    st_g_args(14u, 1u);
    st_g_args(15u, 0u);
    st_g_args(64u, tg1024);
}

//=== ty_inst_size
@group(0) @binding(0) var<storage, read> g_head: array<u32>;
@group(0) @binding(1) var<storage, read> g_size: array<u32>;
@group(0) @binding(2) var<storage, read> g_wpos: array<u32>;
@group(0) @binding(3) var<storage, read> g_ppos: array<u32>;
@group(0) @binding(4) var<storage, read> g_pres: array<u32>;
@group(0) @binding(5) var<storage, read> g_d0: array<u32>;  // vec4
@group(0) @binding(6) var<storage, read> g_wlist: array<u32>;
@group(0) @binding(7) var<storage, read> g_koff: array<u32>;
@group(0) @binding(8) var<storage, read> g_wrec: array<u32>;  // vec4
@group(0) @binding(9) var<storage, read> g_winfo: array<u32>;  // vec4
@group(0) @binding(10) var<storage, read> g_stp: array<u32>;  // vec4
@group(0) @binding(11) var<storage, read_write> g_isz: array<u32>;
@group(0) @binding(12) var<storage, read_write> g_ik: array<u32>;
@group(0) @binding(13) var<storage, read> g_cw: array<u32>;
@group(0) @binding(14) var<storage, read> g_cnt: array<u32>;
@group(0) @binding(17) var<storage, read> g_wleaf: array<u32>;  // vec4
@group(0) @binding(25) var<storage, read> g_parent: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ty_inst_size(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= ld_g_cnt(0)) {
        return;
    }
    let st = ld4_g_stp(0);
    let w = st.z + idx;
    if (w >= ld_g_cw(0)) {
        st_g_isz(idx, 0u);
        st_g_ik(idx, 0u);
        return;
    }
    var fu = ty_fuel_begin(TY_K_ty_inst_size, TY_CAP_ty_inst_size);
    let t = inst_template(w, st.x, st.y, &fu);
    if (t.ok) {
        st_g_isz(idx, t.sz);
        st_g_ik(idx, t.kk);
    } else {
        st_g_isz(idx, 0u);
        st_g_ik(idx, 0u);
    }
}

//=== ty_inst_copy
@group(0) @binding(0) var<storage, read> g_head: array<u32>;
@group(0) @binding(1) var<storage, read> g_size: array<u32>;
@group(0) @binding(2) var<storage, read> g_wpos: array<u32>;
@group(0) @binding(3) var<storage, read> g_ppos: array<u32>;
@group(0) @binding(4) var<storage, read> g_pres: array<u32>;
@group(0) @binding(5) var<storage, read> g_d0: array<u32>;  // vec4
@group(0) @binding(6) var<storage, read> g_wlist: array<u32>;
@group(0) @binding(7) var<storage, read> g_koff: array<u32>;
@group(0) @binding(8) var<storage, read_write> g_wrec: array<u32>;  // vec4
@group(0) @binding(9) var<storage, read_write> g_winfo: array<u32>;  // vec4
@group(0) @binding(10) var<storage, read> g_stp: array<u32>;  // vec4
@group(0) @binding(11) var<storage, read> g_ioff_s: array<u32>;
@group(0) @binding(12) var<storage, read> g_ioff_k: array<u32>;
@group(0) @binding(13) var<storage, read> g_cw: array<u32>;
@group(0) @binding(14) var<storage, read> g_ck: array<u32>;
@group(0) @binding(17) var<storage, read_write> g_wleaf: array<u32>;  // vec4
@group(0) @binding(18) var<storage, read_write> g_wkids: array<u32>;
@group(0) @binding(19) var<storage, read_write> g_wenv: array<u32>;
@group(0) @binding(20) var<storage, read_write> g_winst: array<u32>;  // vec2
@group(0) @binding(21) var<storage, read> g_isz: array<u32>;
@group(0) @binding(22) var<storage, read> g_caps: array<u32>;
@group(0) @binding(23) var<storage, read_write> g_status: array<atomic<u32>>;
@group(0) @binding(24) var<storage, read_write> g_wkaux: array<u32>;
@group(0) @binding(25) var<storage, read> g_parent: array<u32>;
@group(0) @binding(26) var<storage, read> g_cnt: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ty_inst_copy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= ld_g_cnt(0) || ld_g_isz(idx) == 0u) {
        return;
    }
    let st = ld4_g_stp(0);
    let w = st.z + idx;
    if (w >= ld_g_cw(0)) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ty_inst_copy, TY_CAP_ty_inst_copy);
    let t = inst_template(w, st.x, st.y, &fu);
    if (!t.ok) {
        return;
    }
    let base = ld_g_cw(0) + ld_g_ioff_s(idx);
    let kb = ld_g_ck(0) + ld_g_ioff_k(idx);
    if (base + t.sz > ld_g_caps(0) || kb + t.kk > ld_g_caps(1)) {
        aor_g_status(0u, 512u);
        return;
    }
    let kid_rel0 = ld4_g_wrec(t.wl).y;
    var j = 0u;
    var fj = 0u;
    loop {
        if (!(j < t.sz)) {
            break;
        }
        if (!fuel_step(&fu, &fj, FS_INST_COPY, FB_INST_COPY)) {
            break;
        }
        let tn = t.wl + j;
        let nw = base + j;
        let r = ld4_g_wrec(tn);
        let k0 = kb + (r.y - kid_rel0);
        st4_g_wrec(nw, vec4<u32>(r.x, k0, r.z, r.w));
        st4_g_winfo(nw, ld4_g_winfo(tn));
        st4_g_wleaf(nw, ld4_g_wleaf(tn));
        st_g_wenv(nw, w + 1u);
        st2_g_winst(nw, vec2<u32>(NONE, NONE));
        var i = 0u;
        var fi = 0u;
        loop {
            if (!(i < r.z)) {
                break;
            }
            if (!fuel_step(&fu, &fi, FS_INST_KIDS, FB_INST_KIDS)) {
                break;
            }
            let delta_i = bitcast<i32>(ld_g_wkids(r.y + i));
            let target_i = bitcast<i32>(tn) + delta_i;
            let inside = target_i >= bitcast<i32>(t.wl) && target_i < bitcast<i32>(t.wl + t.sz);
            var newd = 0u;
            if (inside) {
                newd = bitcast<u32>(delta_i);
            } else {
                newd = bitcast<u32>(target_i - bitcast<i32>(nw));
            }
            st_g_wkids(k0 + i, newd);
            st_g_wkaux(k0 + i, ld_g_wkaux(r.y + i));
            i = i + 1u;
        }
        j = j + 1u;
    }
    var root_val = NONE;
    if (t.root != NONE) {
        root_val = base + (t.root - t.wl);
    }
    var ext_val = NONE;
    if (t.ext) {
        ext_val = base - t.wl;
    }
    st2_g_winst(w, vec2<u32>(root_val, ext_val));
}

//=== ty_inst_init
@group(0) @binding(0) var<storage, read> g_cw: array<u32>;
@group(0) @binding(1) var<storage, read> g_ck: array<u32>;
@group(0) @binding(2) var<storage, read_write> g_stp: array<u32>;  // vec4

@compute @workgroup_size(256)
fn ty_inst_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x == 0u) {
        st4_g_stp(0u, vec4<u32>(ld_g_cw(0), ld_g_ck(0), 0u, 0u));
    }
}

//=== ty_inst_commit
@group(0) @binding(0) var<storage, read_write> g_cw: array<u32>;
@group(0) @binding(1) var<storage, read_write> g_ck: array<u32>;
@group(0) @binding(2) var<storage, read_write> g_stp: array<u32>;  // vec4
@group(0) @binding(3) var<storage, read> g_ts: array<u32>;
@group(0) @binding(4) var<storage, read> g_tk: array<u32>;
@group(0) @binding(5) var<storage, read> g_caps: array<u32>;

@compute @workgroup_size(256)
fn ty_inst_commit(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    var st = ld4_g_stp(0);
    st.z = ld_g_cw(0);
    st4_g_stp(0u, st);
    let nw = ld_g_cw(0) + ld_g_ts(0);
    let nk = ld_g_ck(0) + ld_g_tk(0);
    if (nw <= ld_g_caps(0) && nk <= ld_g_caps(1)) {
        st_g_cw(0u, nw);
        st_g_ck(0u, nk);
    }
}
