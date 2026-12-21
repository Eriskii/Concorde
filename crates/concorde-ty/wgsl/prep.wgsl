// Preparation kernels (port of shaders/prep.metal).

//=== h:prep:w_op
fn w_op(n: u32, fu: ptr<function, TyFuel>) -> u32 {
    let h = ld_g_head(n);
    let k = kind_of(h);
    if (k == K_TY_PATH) {
        let p = ld_g_parent(n);
        if (p != NONE && kind_of(ld_g_head(p)) == K_IMPL && (flags_of(ld_g_head(p)) & A_F_TRAIT) != 0u) {
            var c = p + 1u;
            let end = p + ld_g_size(p);
            var f = 0u;
            loop {
                if (!(c < end && !is_ty_kind(kind_of(ld_g_head(c))))) {
                    break;
                }
                if (!fuel_step(fu, &f, FS_TRAIT_PATH, FB_TRAIT_PATH)) {
                    break;
                }
                c = c + ld_g_size(c);
            }
            if (c == n) {
                return OP_TRAITREF;
            }
        }
        return OP_PATH;
    }
    if (k == K_TY_REF) {
        return OP_REF;
    }
    if (k == K_TY_PTR) {
        return OP_PTR;
    }
    if (k == K_TY_SLICE) {
        return OP_SLICE;
    }
    if (k == K_TY_TUPLE) {
        return OP_TUPLE;
    }
    if (k == K_TY_ARRAY) {
        return OP_ARRAY;
    }
    if (k == K_TY_PAREN) {
        return OP_PAREN;
    }
    if (k == K_TY_FN) {
        return OP_FN_PTR;
    }
    if (k == K_TY_NEVER) {
        return OP_NEVER;
    }
    if (k == K_TY_INFER) {
        return OP_INFER;
    }
    if (k == K_TY_DYN) {
        return OP_DYN;
    }
    if (k == K_TY_MACRO) {
        if (ld_g_size(n) > 1u && is_ty_kind(kind_of(ld_g_head(n + 1u)))) {
            return OP_PAREN;
        }
        return OP_UNSUPPORTED;
    }
    if (k == K_TY_IMPL || k == K_TY_TYPEOF) {
        return OP_UNSUPPORTED;
    }
    if (k == K_ARRAY_LEN) {
        return OP_ARRAY_LEN;
    }
    if (k == K_CONST_ARG) {
        return OP_CONST_ARG;
    }
    if (k == K_PARAMS) {
        return OP_SIG;
    }
    if (k == K_SELF_PARAM) {
        return OP_SELF_PARAM;
    }
    if (k == K_TRAIT_BOUND) {
        return OP_BOUND;
    }
    if (k == K_PATH_SEG) {
        if ((flags_of(h) & A_F_PAREN_ARGS) != 0u) {
            return OP_PAREN_SEG;
        }
        return 0u;
    }
    if (k == K_TYPE_ALIAS) {
        let il = ld_g_parent(n);
        var tr = NONE;
        if (il != NONE && kind_of(ld_g_head(il)) == K_ITEM_LIST) {
            tr = ld_g_parent(il);
        }
        if (tr != NONE && kind_of(ld_g_head(tr)) == K_TRAIT) {
            return OP_ASSOC_SELF;
        }
        return 0u;
    }
    return 0u;
}

//=== h:prep:pack
fn unpack4(m0: u32, m1: u32, m2: u32, m3: u32) -> vec4<u32> {
    let a = (m0 & 1u) + (m1 & 1u) + (m2 & 1u) + (m3 & 1u);
    let b = ((m0 >> 1u) & 1u) + ((m1 >> 1u) & 1u) + ((m2 >> 1u) & 1u) + ((m3 >> 1u) & 1u);
    let c = ((m0 >> 2u) & 1u) + ((m1 >> 2u) & 1u) + ((m2 >> 2u) & 1u) + ((m3 >> 2u) & 1u);
    let d = ((m0 >> 3u) & 1u) + ((m1 >> 3u) & 1u) + ((m2 >> 3u) & 1u) + ((m3 >> 3u) & 1u);
    return vec4<u32>(a, b, c, d);
}

//=== h:pack_scan
var<workgroup> pack_scan: array<vec4<u32>, 256>;

struct Scan4 {
    exc: vec4<u32>,
    total: vec4<u32>,
}

fn wg_scan4(lid: u32, x: vec4<u32>) -> Scan4 {
    pack_scan[lid] = x;
    workgroupBarrier();
    var offset = 1u;
    loop {
        if (offset >= 256u) {
            break;
        }
        var v = pack_scan[lid];
        if (lid >= offset) {
            v = v + pack_scan[lid - offset];
        }
        workgroupBarrier();
        pack_scan[lid] = v;
        workgroupBarrier();
        offset = offset * 2u;
    }
    let inclusive = pack_scan[lid];
    let total = pack_scan[255u];
    return Scan4(inclusive - x, total);
}

//=== ty_fill_nodes
@group(0) @binding(0) var<storage, read_write> g_wpos: array<u32>;
@group(0) @binding(1) var<storage, read_write> g_ppos: array<u32>;
@group(0) @binding(2) var<storage, read_write> g_dof: array<u32>;
@group(0) @binding(3) var<storage, read_write> g_lang_tok: array<u32>;
@group(0) @binding(4) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_fill_nodes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ld_g_n(0)) {
        return;
    }
    st_g_wpos(i, NONE);
    st_g_ppos(i, NONE);
    st_g_dof(i, NONE);
    st_g_lang_tok(i, NONE);
}

//=== ty_classify
@group(0) @binding(0) var<storage, read> g_head: array<u32>;
@group(0) @binding(1) var<storage, read> g_parent: array<u32>;
@group(0) @binding(2) var<storage, read> g_size: array<u32>;
@group(0) @binding(3) var<storage, read> g_dead: array<u32>;
@group(0) @binding(4) var<storage, read_write> g_mask: array<u32>;
@group(0) @binding(5) var<storage, read> g_p: array<u32>;
@group(0) @binding(6) var<storage, read> g_base: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ty_classify(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = ld_g_base(0) + gid.x;
    let has_dead = ld_g_p(0);
    if (i >= ld_g_p(1)) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ty_classify, TY_CAP_ty_classify);
    let h = ld_g_head(i);
    let k = kind_of(h);
    var maybe = is_ty_kind(k) || k == K_ARRAY_LEN || k == K_CONST_ARG || k == K_PARAMS || k == K_SELF_PARAM ||
        k == K_TYPE_PARAM || k == K_CONST_PARAM || is_owner_kind(k) || k == K_TRAIT_BOUND;
    if (k == K_PATH_SEG && (flags_of(h) & A_F_PAREN_ARGS) != 0u) {
        maybe = true;
    }
    let alive = maybe && node_alive(i, has_dead, &fu);
    var wop = 0u;
    if (alive) {
        wop = w_op(i, &fu);
    }
    var psrc = false;
    if (alive) {
        if (k == K_TRAIT_BOUND) {
            let pk = kind_of(ld_g_head(ld_g_parent(i)));
            psrc = pk == K_TYPE_PARAM || pk == K_WHERE_TYPE || pk == K_TRAIT || pk == K_TYPE_ALIAS;
        } else if (k == K_TYPE_PARAM || k == K_CONST_PARAM || k == K_TRAIT) {
            psrc = true;
        } else if (k == K_TYPE_ALIAS) {
            psrc = wop == OP_ASSOC_SELF;
        }
    }
    var m = 0u;
    if (wop != 0u) {
        m = m | 1u;
    }
    if (alive && (k == K_TYPE_PARAM || k == K_CONST_PARAM)) {
        m = m | 2u;
    }
    if (alive && is_owner_kind(k)) {
        m = m | 4u;
    }
    if (psrc) {
        m = m | 8u;
    }
    st_g_mask(i, m);
}

//=== ty_pack4_blocks
@group(0) @binding(0) var<storage, read> g_mask: array<u32>;
@group(0) @binding(1) var<storage, read_write> g_block_tot: array<u32>;  // vec4
@group(0) @binding(2) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_pack4_blocks(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let n = ld_g_n(0);
    let base = wg.x * 1024u + lid * 4u;
    var m0 = 0u;
    var m1 = 0u;
    var m2 = 0u;
    var m3 = 0u;
    if (base < n) {
        m0 = ld_g_mask(base);
    }
    if (base + 1u < n) {
        m1 = ld_g_mask(base + 1u);
    }
    if (base + 2u < n) {
        m2 = ld_g_mask(base + 2u);
    }
    if (base + 3u < n) {
        m3 = ld_g_mask(base + 3u);
    }
    let t = unpack4(m0, m1, m2, m3);
    let total = wg_scan4(lid, t).total;
    if (lid == 0u) {
        st4_g_block_tot(wg.x, total);
    }
}

//=== ty_pack4_scan
@group(0) @binding(0) var<storage, read_write> g_data: array<u32>;  // vec4
@group(0) @binding(2) var<storage, read_write> g_block_sums: array<u32>;  // vec4
@group(0) @binding(3) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_pack4_scan(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let n = ld_g_n(0);
    let base = wg.x * 1024u + lid * 4u;
    var v0 = vec4<u32>(0u, 0u, 0u, 0u);
    var v1 = vec4<u32>(0u, 0u, 0u, 0u);
    var v2 = vec4<u32>(0u, 0u, 0u, 0u);
    var v3 = vec4<u32>(0u, 0u, 0u, 0u);
    if (base < n) {
        v0 = ld4_g_data(base);
    }
    if (base + 1u < n) {
        v1 = ld4_g_data(base + 1u);
    }
    if (base + 2u < n) {
        v2 = ld4_g_data(base + 2u);
    }
    if (base + 3u < n) {
        v3 = ld4_g_data(base + 3u);
    }
    let s = wg_scan4(lid, v0 + v1 + v2 + v3);
    let off = s.exc;
    if (lid == 0u) {
        st4_g_block_sums(wg.x, s.total);
    }
    if (base < n) {
        st4_g_data(base, off);
    }
    if (base + 1u < n) {
        st4_g_data(base + 1u, off + v0);
    }
    if (base + 2u < n) {
        st4_g_data(base + 2u, off + v0 + v1);
    }
    if (base + 3u < n) {
        st4_g_data(base + 3u, off + v0 + v1 + v2);
    }
}

//=== ty_pack4_add
@group(0) @binding(0) var<storage, read_write> g_data: array<u32>;  // vec4
@group(0) @binding(1) var<storage, read> g_block_offs: array<u32>;  // vec4
@group(0) @binding(2) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_pack4_add(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let n = ld_g_n(0);
    let add = ld4_g_block_offs(wg.x);
    let base = wg.x * 1024u + lid * 4u;
    var k = 0u;
    loop {
        if (!(k < 4u)) {
            break;
        }
        if (base + k < n) {
            st4_g_data(base + k, ld4_g_data(base + k) + add);
        }
        k = k + 1u;
    }
}

//=== ty_pack4_scatter
@group(0) @binding(0) var<storage, read> g_mask: array<u32>;
@group(0) @binding(1) var<storage, read> g_block_offs: array<u32>;  // vec4
@group(0) @binding(2) var<storage, read_write> g_wlist: array<u32>;
@group(0) @binding(3) var<storage, read_write> g_plist: array<u32>;
@group(0) @binding(4) var<storage, read_write> g_olist: array<u32>;
@group(0) @binding(5) var<storage, read_write> g_slist: array<u32>;
@group(0) @binding(6) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_pack4_scatter(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let n = ld_g_n(0);
    let base = wg.x * 1024u + lid * 4u;
    var m0 = 0u;
    var m1 = 0u;
    var m2 = 0u;
    var m3 = 0u;
    if (base < n) {
        m0 = ld_g_mask(base);
    }
    if (base + 1u < n) {
        m1 = ld_g_mask(base + 1u);
    }
    if (base + 2u < n) {
        m2 = ld_g_mask(base + 2u);
    }
    if (base + 3u < n) {
        m3 = ld_g_mask(base + 3u);
    }
    let t = unpack4(m0, m1, m2, m3);
    let off = ld4_g_block_offs(wg.x) + wg_scan4(lid, t).exc;
    var ox = off.x;
    var op = off.y;
    var oo = off.z;
    var os = off.w;
    var ms: array<u32, 4>;
    ms[0] = m0;
    ms[1] = m1;
    ms[2] = m2;
    ms[3] = m3;
    var k = 0u;
    loop {
        if (!(k < 4u)) {
            break;
        }
        let m = ms[k];
        if (m != 0u) {
            let idx = base + k;
            if ((m & 1u) != 0u) {
                st_g_wlist(ox, idx);
                ox = ox + 1u;
            }
            if ((m & 2u) != 0u) {
                st_g_plist(op, idx);
                op = op + 1u;
            }
            if ((m & 4u) != 0u) {
                st_g_olist(oo, idx);
                oo = oo + 1u;
            }
            if ((m & 8u) != 0u) {
                st_g_slist(os, idx);
                os = os + 1u;
            }
        }
        k = k + 1u;
    }
}

//=== ty_wscatter
@group(0) @binding(0) var<storage, read> g_wlist: array<u32>;
@group(0) @binding(1) var<storage, read> g_head: array<u32>;
@group(0) @binding(2) var<storage, read> g_parent: array<u32>;
@group(0) @binding(3) var<storage, read> g_size: array<u32>;
@group(0) @binding(4) var<storage, read_write> g_wpos: array<u32>;
@group(0) @binding(5) var<storage, read_write> g_wrec: array<u32>;  // vec4
@group(0) @binding(6) var<storage, read> g_n: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ty_wscatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = gid.x;
    if (w >= ld_g_n(0)) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ty_wscatter, TY_CAP_ty_wscatter);
    let node = ld_g_wlist(w);
    st_g_wpos(node, w);
    st4_g_wrec(w, vec4<u32>(node, 0u, 0u, w_op(node, &fu)));
}

//=== ty_pathmap
@group(0) @binding(0) var<storage, read> g_pnode: array<u32>;
@group(0) @binding(1) var<storage, read_write> g_ppos: array<u32>;
@group(0) @binding(2) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_pathmap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= ld_g_n(0)) {
        return;
    }
    st_g_ppos(ld_g_pnode(p), p);
}

//=== ty_gen_owners
@group(0) @binding(0) var<storage, read> g_olist: array<u32>;
@group(0) @binding(1) var<storage, read> g_head: array<u32>;
@group(0) @binding(2) var<storage, read> g_parent: array<u32>;
@group(0) @binding(3) var<storage, read> g_size: array<u32>;
@group(0) @binding(4) var<storage, read_write> g_ginfo: array<u32>;  // vec4
@group(0) @binding(5) var<storage, read> g_n: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ty_gen_owners(@builtin(global_invocation_id) gid: vec3<u32>) {
    let o = gid.x;
    if (o >= ld_g_n(0)) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ty_gen_owners, TY_CAP_ty_gen_owners);
    let i = ld_g_olist(o);
    let k = kind_of(ld_g_head(i));
    let own = own_count(i, &fu);
    let po = parent_owner(i);
    var total = own;
    if (po != NONE) {
        total = total + own_count(po, &fu);
    }
    var flags = 0u;
    if (k == K_TRAIT) {
        flags = 1u;
    }
    st4_g_ginfo(i, vec4<u32>(own, po, total, flags));
}

//=== ty_gen_params
@group(0) @binding(0) var<storage, read> g_plist: array<u32>;
@group(0) @binding(1) var<storage, read> g_head: array<u32>;
@group(0) @binding(2) var<storage, read> g_parent: array<u32>;
@group(0) @binding(3) var<storage, read> g_size: array<u32>;
@group(0) @binding(4) var<storage, read> g_ginfo: array<u32>;  // vec4
@group(0) @binding(5) var<storage, read_write> g_pidx: array<u32>;
@group(0) @binding(6) var<storage, read> g_n: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ty_gen_params(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q = gid.x;
    if (q >= ld_g_n(0)) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ty_gen_params, TY_CAP_ty_gen_params);
    let i = ld_g_plist(q);
    st_g_pidx(i, NONE);
    let g = ld_g_parent(i);
    var owner = NONE;
    if (g != NONE) {
        owner = ld_g_parent(g);
    }
    if (owner != NONE && kind_of(ld_g_head(g)) == K_GENERICS && is_owner_kind(kind_of(ld_g_head(owner)))) {
        var rank = 0u;
        var c = g + 1u;
        var f = 0u;
        loop {
            if (!(c < i)) {
                break;
            }
            if (!fuel_step(&fu, &f, FS_GEN_RANK, FB_GEN_RANK)) {
                break;
            }
            let ck = kind_of(ld_g_head(c));
            if (ck == K_TYPE_PARAM || ck == K_CONST_PARAM) {
                rank = rank + 1u;
            }
            c = c + ld_g_size(c);
        }
        let po = parent_owner(owner);
        var base = 0u;
        if (po != NONE) {
            base = ld4_g_ginfo(po).x;
        }
        var self_extra = 0u;
        if (kind_of(ld_g_head(owner)) == K_TRAIT) {
            self_extra = 1u;
        }
        st_g_pidx(i, base + self_extra + rank);
    }
}

//=== ty_clamp
@group(0) @binding(0) var<storage, read> g_totals: array<u32>;  // vec4
@group(0) @binding(1) var<storage, read_write> g_cw: array<u32>;
@group(0) @binding(2) var<storage, read_write> g_cp: array<u32>;
@group(0) @binding(3) var<storage, read_write> g_co: array<u32>;
@group(0) @binding(4) var<storage, read_write> g_cs: array<u32>;
@group(0) @binding(5) var<storage, read_write> g_status: array<u32>;
@group(0) @binding(6) var<storage, read> g_lim: array<u32>;

@compute @workgroup_size(256)
fn ty_clamp(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    var t = ld4_g_totals(0);
    var st = ld_g_status(0);
    let lx = ld_g_lim(0);
    let ly = ld_g_lim(1);
    let lz = ld_g_lim(2);
    let lw = ld_g_lim(3);
    if (t.x > lx) {
        t.x = lx;
        st = st | 4u;
    }
    if (t.y > ly) {
        t.y = ly;
        st = st | 8u;
    }
    if (t.z > lz) {
        t.z = lz;
        st = st | 16u;
    }
    if (t.w > lw) {
        t.w = lw;
        st = st | 64u;
    }
    st_g_cw(0u, t.x);
    st_g_cp(0u, t.y);
    st_g_co(0u, t.z);
    st_g_cs(0u, t.w);
    st_g_status(0u, st);
}

//=== ty_clamp_kids
@group(0) @binding(0) var<storage, read_write> g_ck: array<u32>;
@group(0) @binding(1) var<storage, read_write> g_status: array<u32>;
@group(0) @binding(2) var<storage, read> g_lim: array<u32>;

@compute @workgroup_size(256)
fn ty_clamp_kids(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    let lim = ld_g_lim(0);
    if (ld_g_ck(0) > lim) {
        st_g_ck(0u, lim);
        st_g_status(0u, ld_g_status(0) | 32u);
    }
}

//=== ty_defmap
@group(0) @binding(0) var<storage, read> g_d0: array<u32>;  // vec4
@group(0) @binding(1) var<storage, read_write> g_dof: array<u32>;
@group(0) @binding(2) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_defmap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if (d >= ld_g_n(0)) {
        return;
    }
    st_g_dof(ld4_g_d0(d).x, d);
}
