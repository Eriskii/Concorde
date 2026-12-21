// Generics kernels (port of shaders/generics.metal).

//=== h:generics:push_params
fn push_params(owner: u32, at: u32, room: u32, count_in: u32, fu: ptr<function, TyFuel>) -> u32 {
    var count = count_in;
    let g = find_child(owner, K_GENERICS, fu);
    if (g == NONE) {
        return count;
    }
    var c = g + 1u;
    let end = g + ld_g_size(g);
    var f = 0u;
    loop {
        if (!(c < end)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_PUSH_PARAMS, FB_PUSH_PARAMS)) {
            break;
        }
        let ck = kind_of(ld_g_head(c));
        if (ck == K_TYPE_PARAM || ck == K_CONST_PARAM) {
            if (count < room) {
                st_g_lsc(at + count, ld_g_pout(c));
            }
            count = count + 1u;
        }
        c = c + ld_g_size(c);
    }
    return count;
}

//=== ty_param_req
@group(0) @binding(0) var<storage, read> g_plist: array<u32>;
@group(0) @binding(1) var<storage, read> g_head: array<u32>;
@group(0) @binding(2) var<storage, read> g_payload: array<u32>;
@group(0) @binding(3) var<storage, read> g_pidx: array<u32>;
@group(0) @binding(4) var<storage, read_write> g_treq: array<u32>;  // vec4
@group(0) @binding(5) var<storage, read_write> g_lreq: array<u32>;  // vec2
@group(0) @binding(6) var<storage, read_write> g_lsc: array<u32>;
@group(0) @binding(7) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_param_req(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q = gid.x;
    if (q >= ld_g_n(0)) {
        return;
    }
    let node = ld_g_plist(q);
    if (kind_of(ld_g_head(node)) == K_TYPE_PARAM) {
        st4_g_treq(q, vec4<u32>(TK_PARAM, ld_g_pidx(node), ld_g_payload(node), TF_HAS_PARAM));
        st2_g_lreq(q, vec2<u32>(0u, NO_REQ));
    } else {
        st4_g_treq(q, vec4<u32>(0u, 0u, 0u, 0u));
        let base = q * 4u;
        st_g_lsc(base, CK_PARAM);
        st_g_lsc(base + 1u, ld_g_pidx(node));
        st_g_lsc(base + 2u, ld_g_payload(node));
        st_g_lsc(base + 3u, 0u);
        st2_g_lreq(q, vec2<u32>(base, 4u));
    }
}

//=== ty_param_fin
@group(0) @binding(0) var<storage, read> g_plist: array<u32>;
@group(0) @binding(1) var<storage, read> g_head: array<u32>;
@group(0) @binding(2) var<storage, read> g_tres: array<u32>;
@group(0) @binding(3) var<storage, read> g_lres: array<u32>;
@group(0) @binding(4) var<storage, read_write> g_pout: array<u32>;
@group(0) @binding(5) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_param_fin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q = gid.x;
    if (q >= ld_g_n(0)) {
        return;
    }
    let node = ld_g_plist(q);
    if (kind_of(ld_g_head(node)) == K_TYPE_PARAM) {
        st_g_pout(node, ld_g_tres(q));
    } else {
        st_g_pout(node, CONST_TAG | ld_g_lres(q));
    }
}

//=== ty_ident_len
@group(0) @binding(0) var<storage, read> g_olist: array<u32>;
@group(0) @binding(1) var<storage, read> g_ginfo: array<u32>;  // vec4
@group(0) @binding(2) var<storage, read_write> g_len: array<u32>;
@group(0) @binding(3) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_ident_len(@builtin(global_invocation_id) gid: vec3<u32>) {
    let o = gid.x;
    if (o >= ld_g_n(0)) {
        return;
    }
    st_g_len(o, ld4_g_ginfo(ld_g_olist(o)).z);
}

//=== ty_ident_req
@group(0) @binding(0) var<storage, read> g_olist: array<u32>;
@group(0) @binding(1) var<storage, read> g_head: array<u32>;
@group(0) @binding(2) var<storage, read> g_parent: array<u32>;
@group(0) @binding(3) var<storage, read> g_size: array<u32>;
@group(0) @binding(4) var<storage, read> g_pout: array<u32>;
@group(0) @binding(5) var<storage, read> g_ginfo: array<u32>;  // vec4
@group(0) @binding(6) var<storage, read_write> g_lreq: array<u32>;  // vec2
@group(0) @binding(7) var<storage, read_write> g_lsc: array<u32>;
@group(0) @binding(8) var<storage, read_write> g_status: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read> g_n: array<u32>;
@group(0) @binding(10) var<storage, read> g_off: array<u32>;
@group(0) @binding(11) var<storage, read> g_cap: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ty_ident_req(@builtin(global_invocation_id) gid: vec3<u32>) {
    let o = gid.x;
    if (o >= ld_g_n(0)) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ty_ident_req, TY_CAP_ty_ident_req);
    let node = ld_g_olist(o);
    let at = ld_g_off(o);
    let gi = ld4_g_ginfo(node);
    let cap = ld_g_cap(0);
    var room = 0u;
    if (at < cap) {
        room = min(gi.z, cap - at);
    }
    var count = 0u;
    if (gi.y != NONE) {
        if (kind_of(ld_g_head(gi.y)) == K_TRAIT) {
            if (count < room) {
                st_g_lsc(at + count, TY_SELF_PARAM);
            }
            count = count + 1u;
        }
        count = push_params(gi.y, at, room, count, &fu);
    }
    if (kind_of(ld_g_head(node)) == K_TRAIT) {
        if (count < room) {
            st_g_lsc(at + count, TY_SELF_PARAM);
        }
        count = count + 1u;
    }
    count = push_params(node, at, room, count, &fu);
    var f = 0u;
    loop {
        if (!(count < gi.z)) {
            break;
        }
        if (!fuel_step(&fu, &f, FS_IDENT_PAD, FB_IDENT_PAD)) {
            break;
        }
        if (count < room) {
            st_g_lsc(at + count, TY_ERROR);
        }
        count = count + 1u;
    }
    if (count > room) {
        aor_g_status(0u, 1u);
        count = room;
    }
    var at0 = 0u;
    if (room != 0u) {
        at0 = at;
    }
    st2_g_lreq(o, vec2<u32>(at0, count));
}

//=== ty_ident_fin
@group(0) @binding(0) var<storage, read> g_olist: array<u32>;
@group(0) @binding(1) var<storage, read> g_lres: array<u32>;
@group(0) @binding(2) var<storage, read_write> g_gident: array<u32>;
@group(0) @binding(3) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_ident_fin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let o = gid.x;
    if (o >= ld_g_n(0)) {
        return;
    }
    st_g_gident(ld_g_olist(o), ld_g_lres(o));
}
