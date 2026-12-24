// Impl index kernels (port of shaders/index.metal).

//=== h:index
fn simp_of(ty: u32) -> u32 {
    if (ty == 0u || ty == UNSET || (ty & CONST_TAG) != 0u) {
        return SIMP_BLANKET;
    }
    let e = ld4_g_ents(ty);
    let k = e.x;
    if (k == TK_BOOL) {
        return 1u << 24u;
    }
    if (k == TK_CHAR) {
        return 2u << 24u;
    }
    if (k == TK_STR) {
        return 3u << 24u;
    }
    if (k == TK_NEVER) {
        return 4u << 24u;
    }
    if (k == TK_INT) {
        return (5u << 24u) | e.y;
    }
    if (k == TK_UINT) {
        return (6u << 24u) | e.y;
    }
    if (k == TK_FLOAT) {
        return (7u << 24u) | e.y;
    }
    if (k == TK_TUPLE) {
        return (8u << 24u) | ld_g_pool(e.y - 1u);
    }
    if (k == TK_ARRAY) {
        return 9u << 24u;
    }
    if (k == TK_SLICE) {
        return 10u << 24u;
    }
    if (k == TK_PTR_CONST) {
        return 11u << 24u;
    }
    if (k == TK_PTR_MUT) {
        return (11u << 24u) | 1u;
    }
    if (k == TK_REF) {
        return 12u << 24u;
    }
    if (k == TK_REF_MUT) {
        return (12u << 24u) | 1u;
    }
    if (k == TK_FN_PTR) {
        return (13u << 24u) | (ld_g_pool(e.y - 1u) - 2u);
    }
    if (k == TK_ADT) {
        return (14u << 24u) | (e.y & 0xFFFFFFu);
    }
    if (k == TK_FOREIGN) {
        return (15u << 24u) | (e.y & 0xFFFFFFu);
    }
    if (k == TK_DYN) {
        return (16u << 24u) | (ld_g_pool(e.y) & 0xFFFFFFu);
    }
    if (k == TK_FN_DEF) {
        return (17u << 24u) | (e.y & 0xFFFFFFu);
    }
    if (k == TK_CLOSURE) {
        return (18u << 24u) | (e.y & 0xFFFFFFu);
    }
    return SIMP_BLANKET;
}

// Is the header (trait ref list) `pat` at least as general as `tgt`? Params of `pat` bind consistently to subtrees of
// `tgt`; everything else must be identical.
fn header_ge(pat: u32, tgt: u32, fu: ptr<function, TyFuel>) -> bool {
    if (pat == 0u || tgt == 0u || ld_g_pool(pat - 1u) != ld_g_pool(tgt - 1u)) {
        return false;
    }
    var binds: array<u32, 16>;
    var bi = 0u;
    loop {
        if (!(bi < 16u)) {
            break;
        }
        binds[bi] = UNSET;
        bi = bi + 1u;
    }
    var sp: array<u32, 64>;
    var st: array<u32, 64>;
    var top = 0u;
    let len = ld_g_pool(pat - 1u);
    if (len > 64u) {
        return false;
    }
    var k = 0u;
    loop {
        if (!(k < len)) {
            break;
        }
        sp[top] = ld_g_pool(pat + k);
        st[top] = ld_g_pool(tgt + k);
        top = top + 1u;
        k = k + 1u;
    }
    var f = 0u;
    loop {
        if (!(top > 0u)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_MATCH, FB_MATCH)) {
            break;
        }
        top = top - 1u;
        let p = sp[top];
        let t = st[top];
        if (p == t) {
            continue;
        }
        if (((p ^ t) & CONST_TAG) != 0u) {
            return false;
        }
        if ((p & CONST_TAG) != 0u) {
            let pc = p & ~CONST_TAG;
            var bad = false;
            if (pc == 0u) {
                bad = true;
            } else if (ld_g_pool(pc - 1u) < 2u || ld_g_pool(pc) != CK_PARAM) {
                bad = true;
            }
            if (bad) {
                return false;
            }
            let idx = ld_g_pool(pc + 1u);
            if (idx >= 16u) {
                return false;
            }
            if (binds[idx] == UNSET) {
                binds[idx] = t;
            } else if (binds[idx] != t) {
                return false;
            }
            continue;
        }
        let pe = ld4_g_ents(p);
        let te = ld4_g_ents(t);
        if (pe.x == TK_PARAM) {
            if (pe.y >= 16u) {
                return false;
            }
            if (binds[pe.y] == UNSET) {
                binds[pe.y] = t;
            } else if (binds[pe.y] != t) {
                return false;
            }
            continue;
        }
        if ((pe.w & TF_HAS_PARAM) == 0u) {
            return false;
        }
        if (pe.x != te.x) {
            return false;
        }
        if (pe.x == TK_SLICE || pe.x == TK_PTR_CONST || pe.x == TK_PTR_MUT || pe.x == TK_REF ||
            pe.x == TK_REF_MUT) {
            if (top >= 64u) {
                return false;
            }
            sp[top] = pe.y;
            st[top] = te.y;
            top = top + 1u;
        } else if (pe.x == TK_ARRAY) {
            if (top + 2u > 64u) {
                return false;
            }
            sp[top] = pe.y;
            st[top] = te.y;
            top = top + 1u;
            sp[top] = CONST_TAG | pe.z;
            st[top] = CONST_TAG | te.z;
            top = top + 1u;
        } else if (pe.x == TK_TUPLE || pe.x == TK_FN_PTR || pe.x == TK_ADT || pe.x == TK_ALIAS_PROJ) {
            var pl = pe.z;
            if (pe.x == TK_TUPLE || pe.x == TK_FN_PTR) {
                pl = pe.y;
            }
            var tl = te.z;
            if (te.x == TK_TUPLE || te.x == TK_FN_PTR) {
                tl = te.y;
            }
            if ((pe.x == TK_ADT || pe.x == TK_ALIAS_PROJ) && pe.y != te.y) {
                return false;
            }
            let m = ld_g_pool(pl - 1u);
            var start = 0u;
            if (pe.x == TK_FN_PTR) {
                start = 1u;
            }
            if (m != ld_g_pool(tl - 1u) || m < start) {
                return false;
            }
            if (pe.x == TK_FN_PTR && (pe.z != te.z || ld_g_pool(pl) != ld_g_pool(tl))) {
                return false;
            }
            if (top + (m - start) > 64u) {
                return false;
            }
            var kk = start;
            loop {
                if (!(kk < m)) {
                    break;
                }
                sp[top] = ld_g_pool(pl + kk);
                st[top] = ld_g_pool(tl + kk);
                top = top + 1u;
                kk = kk + 1u;
            }
        } else {
            return false;
        }
    }
    return top == 0u;
}

//=== ix_flag
@group(0) @binding(0) var<storage, read> g_olist: array<u32>;
@group(0) @binding(1) var<storage, read> g_head: array<u32>;
@group(0) @binding(2) var<storage, read_write> g_flag: array<u32>;
@group(0) @binding(3) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ix_flag(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ld_g_n(0)) {
        return;
    }
    var flag = 0u;
    if (kind_of(ld_g_head(ld_g_olist(i))) == K_IMPL) {
        flag = 1u;
    }
    st_g_flag(i, flag);
}

//=== ix_rec
@group(0) @binding(0) var<storage, read> g_ilist: array<u32>;
@group(0) @binding(1) var<storage, read> g_head: array<u32>;
@group(0) @binding(2) var<storage, read> g_size: array<u32>;
@group(0) @binding(3) var<storage, read> g_wpos: array<u32>;
@group(0) @binding(4) var<storage, read> g_out: array<u32>;
@group(0) @binding(5) var<storage, read> g_ppos: array<u32>;
@group(0) @binding(6) var<storage, read> g_pres: array<u32>;
@group(0) @binding(7) var<storage, read> g_ents: array<u32>;  // vec4
@group(0) @binding(8) var<storage, read> g_pool: array<u32>;
@group(0) @binding(9) var<storage, read> g_abits: array<u32>;
@group(0) @binding(10) var<storage, read> g_dof: array<u32>;
@group(0) @binding(11) var<storage, read_write> g_irec0: array<u32>;  // vec4
@group(0) @binding(12) var<storage, read_write> g_irec1: array<u32>;  // vec4
@group(0) @binding(13) var<storage, read_write> g_tflag: array<u32>;
@group(0) @binding(14) var<storage, read_write> g_hflag: array<u32>;
@group(0) @binding(15) var<storage, read_write> g_trait_special: array<atomic<u32>>;
@group(0) @binding(16) var<storage, read> g_n: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ix_rec(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ld_g_n(0)) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ix_rec, TY_CAP_ix_rec);
    let node = ld_g_ilist(i);
    let fl = flags_of(ld_g_head(node));
    let is_trait = (fl & A_F_TRAIT) != 0u;
    var tys: array<u32, 2>;
    tys[0] = NONE;
    tys[1] = NONE;
    var nt = 0u;
    var c = node + 1u;
    let end = node + ld_g_size(node);
    var f = 0u;
    var items_default = 0u;
    loop {
        if (!(c < end)) {
            break;
        }
        if (!fuel_step(&fu, &f, FS_IMPL_KIDS, FB_IMPL_KIDS)) {
            break;
        }
        let ck = kind_of(ld_g_head(c));
        if (is_ty_kind(ck) && nt < 2u) {
            tys[nt] = c;
            nt = nt + 1u;
        }
        if (ck == K_ITEM_LIST) {
            var x = c + 1u;
            let xend = c + ld_g_size(c);
            var fx = 0u;
            loop {
                if (!(x < xend)) {
                    break;
                }
                if (!fuel_step(&fu, &fx, FS_IMPL_ITEMS, FB_IMPL_ITEMS)) {
                    break;
                }
                if ((flags_of(ld_g_head(x)) & A_F_DEFAULT) != 0u) {
                    items_default = 1u;
                }
                x = x + ld_g_size(x);
            }
        }
        c = c + ld_g_size(c);
    }
    var self_idx = 0u;
    if (is_trait) {
        self_idx = 1u;
    }
    let self_node = tys[self_idx];
    var w = NONE;
    if (self_node != NONE) {
        w = ld_g_wpos(self_node);
    }
    var self_ty = 0u;
    if (w != NONE) {
        self_ty = ld_g_out(w);
    }
    var trait_def = NONE;
    var tref = 0u;
    if (is_trait && tys[0] != NONE) {
        let p = ld_g_ppos(tys[0]);
        if (p != NONE && res_class(ld_g_pres(p)) == RC_DEF) {
            trait_def = res_payload(ld_g_pres(p));
        }
        let tw = ld_g_wpos(tys[0]);
        if (tw != NONE) {
            tref = ld_g_out(tw);
        }
    }
    var flags = 0u;
    if ((fl & A_F_NEG) != 0u || (ld_g_abits(node) & (1u << 7u)) != 0u) {
        flags = flags | IF_NEG;
    }
    if ((fl & A_F_DEFAULT) != 0u) {
        flags = flags | IF_DEFAULT_IMPL;
    }
    if (items_default != 0u) {
        flags = flags | IF_DEFAULT_ITEMS;
    }
    if ((fl & A_F_UNSAFE) != 0u) {
        flags = flags | IF_UNSAFE;
    }
    if ((fl & A_F_CONST) != 0u) {
        flags = flags | IF_CONST;
    }
    if (is_trait) {
        flags = flags | IF_TRAIT;
    }
    if (self_ty == 0u || self_ty == UNSET) {
        flags = flags | IF_ERROR;
    } else if ((ld4_g_ents(self_ty).w & TF_HAS_ERROR) != 0u) {
        flags = flags | IF_ERROR;
    }
    let simp = simp_of(self_ty);
    st4_g_irec0(i, vec4<u32>(ld_g_dof(node), trait_def, self_ty, flags));
    st4_g_irec1(i, vec4<u32>(simp, tref, node, 0u));
    var tf = 0u;
    var hf = 1u;
    if (is_trait) {
        tf = 1u;
        hf = 0u;
    }
    st_g_tflag(i, tf);
    st_g_hflag(i, hf);
    if (is_trait && trait_def != NONE && (items_default != 0u || (fl & A_F_DEFAULT) != 0u)) {
        ast_g_trait_special(trait_def, 1u);
    }
}

//=== ix_tkeys
@group(0) @binding(0) var<storage, read> g_tlist: array<u32>;
@group(0) @binding(1) var<storage, read> g_irec0: array<u32>;  // vec4
@group(0) @binding(2) var<storage, read> g_irec1: array<u32>;  // vec4
@group(0) @binding(3) var<storage, read_write> g_tkeys: array<u32>;  // vec2 (u64: low, high)
@group(0) @binding(4) var<storage, read_write> g_tvals: array<u32>;
@group(0) @binding(5) var<storage, read> g_n: array<u32>;
@group(0) @binding(6) var<storage, read> g_ndefs: array<u32>;

@compute @workgroup_size(256)
fn ix_tkeys(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= ld_g_n(0)) {
        return;
    }
    let i = ld_g_tlist(j);
    let tr = ld4_g_irec0(i).y;
    var hi = ld_g_ndefs(0);
    if (tr != NONE) {
        hi = tr;
    }
    st2_g_tkeys(j, vec2<u32>(ld4_g_irec1(i).x, hi));
    st_g_tvals(j, i);
}

//=== ix_hkeys
@group(0) @binding(0) var<storage, read> g_hlist: array<u32>;
@group(0) @binding(1) var<storage, read> g_irec1: array<u32>;  // vec4
@group(0) @binding(2) var<storage, read_write> g_hkeys: array<u32>;
@group(0) @binding(3) var<storage, read_write> g_hvals: array<u32>;
@group(0) @binding(4) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ix_hkeys(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= ld_g_n(0)) {
        return;
    }
    let i = ld_g_hlist(j);
    st_g_hkeys(j, ld4_g_irec1(i).x);
    st_g_hvals(j, i);
}

//=== ix_tbound
@group(0) @binding(0) var<storage, read> g_tkeys: array<u32>;  // vec2 (u64)
@group(0) @binding(1) var<storage, read_write> g_trait_lo: array<u32>;
@group(0) @binding(2) var<storage, read_write> g_trait_bl: array<u32>;
@group(0) @binding(3) var<storage, read_write> g_trait_hi: array<u32>;
@group(0) @binding(4) var<storage, read_write> g_segflag: array<u32>;
@group(0) @binding(5) var<storage, read> g_n: array<u32>;
@group(0) @binding(6) var<storage, read> g_ndefs: array<u32>;

@compute @workgroup_size(256)
fn ix_tbound(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    let n = ld_g_n(0);
    if (j >= n) {
        return;
    }
    let k = ld2_g_tkeys(j);
    let tr = k.y;
    let sp = k.x;
    var first = false;
    if (j == 0u) {
        first = true;
    } else {
        first = ld2_g_tkeys(j - 1u).y != tr;
    }
    var last = false;
    if (j + 1u == n) {
        last = true;
    } else {
        last = ld2_g_tkeys(j + 1u).y != tr;
    }
    var sf = 1u;
    if (j != 0u) {
        let kp = ld2_g_tkeys(j - 1u);
        if (kp.x == k.x && kp.y == k.y) {
            sf = 0u;
        }
    }
    st_g_segflag(j, sf);
    if (tr >= ld_g_ndefs(0)) {
        return;
    }
    if (first) {
        st_g_trait_lo(tr, j);
    }
    if (last) {
        st_g_trait_hi(tr, j + 1u);
    }
    if (sp == SIMP_BLANKET) {
        if (first) {
            st_g_trait_bl(tr, j);
        } else if (ld2_g_tkeys(j - 1u).x != SIMP_BLANKET) {
            st_g_trait_bl(tr, j);
        }
    }
}

//=== ix_hbound
@group(0) @binding(0) var<storage, read> g_hkeys: array<u32>;
@group(0) @binding(1) var<storage, read_write> g_segflag: array<u32>;
@group(0) @binding(2) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ix_hbound(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= ld_g_n(0)) {
        return;
    }
    var sf = 1u;
    if (j != 0u && ld_g_hkeys(j - 1u) == ld_g_hkeys(j)) {
        sf = 0u;
    }
    st_g_segflag(j, sf);
}

//=== ix_spec
@group(0) @binding(0) var<storage, read> g_tkeys: array<u32>;  // vec2 (u64)
@group(0) @binding(1) var<storage, read> g_tvals: array<u32>;
@group(0) @binding(2) var<storage, read> g_irec0: array<u32>;  // vec4
@group(0) @binding(3) var<storage, read> g_irec1: array<u32>;  // vec4
@group(0) @binding(4) var<storage, read> g_trait_lo: array<u32>;
@group(0) @binding(5) var<storage, read> g_trait_hi: array<u32>;
@group(0) @binding(6) var<storage, read> g_trait_special: array<u32>;
@group(0) @binding(7) var<storage, read> g_ents: array<u32>;  // vec4
@group(0) @binding(8) var<storage, read> g_pool: array<u32>;
@group(0) @binding(9) var<storage, read_write> g_spec_parent: array<u32>;
@group(0) @binding(10) var<storage, read> g_n: array<u32>;
@group(0) @binding(11) var<storage, read> g_ndefs: array<u32>;
@group(0) @binding(12) var<storage, read> g_trait_bl: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ix_spec(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= ld_g_n(0)) {
        return;
    }
    let i = ld_g_tvals(j);
    st_g_spec_parent(i, NONE);
    let kj = ld2_g_tkeys(j);
    let tr = kj.y;
    if (tr >= ld_g_ndefs(0) || ld_g_trait_special(tr) == 0u) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ix_spec, TY_CAP_ix_spec);
    let lo = ld_g_trait_lo(tr);
    let hi = ld_g_trait_hi(tr);
    let bl = ld_g_trait_bl(tr);
    let sp_i = kj.x;
    let tref_i = ld4_g_irec1(i).y;
    var best = NONE;
    var seg_lo = j;
    var seg_hi = j + 1u;
    if (sp_i == SIMP_BLANKET) {
        if (bl != NONE) {
            seg_lo = bl;
        } else {
            seg_lo = hi;
        }
        seg_hi = hi;
    } else {
        var f_l = 0u;
        loop {
            if (!(seg_lo > lo && ld2_g_tkeys(seg_lo - 1u).x == sp_i)) {
                break;
            }
            if (!fuel_step(&fu, &f_l, FS_SPEC_IMPLS, FB_SPEC_IMPLS)) {
                break;
            }
            seg_lo = seg_lo - 1u;
        }
        var f_r = 0u;
        loop {
            if (!(seg_hi < hi && ld2_g_tkeys(seg_hi).x == sp_i)) {
                break;
            }
            if (!fuel_step(&fu, &f_r, FS_SPEC_IMPLS, FB_SPEC_IMPLS)) {
                break;
            }
            seg_hi = seg_hi + 1u;
        }
    }
    var f = 0u;
    var pass_i = 0u;
    loop {
        if (!(pass_i < 2u)) {
            break;
        }
        var r_lo = seg_lo;
        var r_hi = seg_hi;
        if (pass_i != 0u) {
            if (sp_i != SIMP_BLANKET && bl != NONE) {
                r_lo = bl;
            } else {
                r_lo = hi;
            }
            r_hi = hi;
        }
        var a = r_lo;
        loop {
            if (!(a < r_hi)) {
                break;
            }
            if (!fuel_step(&fu, &f, FS_SPEC_IMPLS, FB_SPEC_IMPLS)) {
                break;
            }
            let x = ld_g_tvals(a);
            if (x != i && (ld4_g_irec0(x).w & IF_NEG) == 0u) {
                let tref_x = ld4_g_irec1(x).y;
                if (header_ge(tref_x, tref_i, &fu)) {
                    let strict = !header_ge(tref_i, tref_x, &fu);
                    var take = true;
                    if (!strict) {
                        let xf = ld4_g_irec0(x).w & (IF_DEFAULT_ITEMS | IF_DEFAULT_IMPL);
                        let if_ = ld4_g_irec0(i).w & (IF_DEFAULT_ITEMS | IF_DEFAULT_IMPL);
                        if (xf == 0u || if_ != 0u) {
                            take = false;
                        }
                    }
                    if (take) {
                        if (best == NONE) {
                            best = x;
                        } else {
                            let tref_b = ld4_g_irec1(best).y;
                            if (header_ge(tref_b, tref_x, &fu) && !header_ge(tref_x, tref_b, &fu)) {
                                best = x;
                            }
                        }
                    }
                }
            }
            a = a + 1u;
        }
        pass_i = pass_i + 1u;
    }
    st_g_spec_parent(i, best);
}
