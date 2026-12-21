// Predicate kernels (port of shaders/preds.metal).

//=== h:preds
struct Rows {
    at: u32,
    n: u32,
    emit: u32,
    cap: u32,
    wide: u32,
}

fn put_row(
    r: ptr<function, Rows>, owner: u32, kind: u32, tags: u32, flags: u32, a: u32, b: u32, src: u32
) {
    let i = (*r).at + (*r).n;
    if ((*r).emit != 0u) {
        if (i < (*r).cap) {
            st4_g_r0(i, vec4<u32>(owner, kind | (tags << 8u) | (flags << 16u), a, b));
            st4_g_r1(i, vec4<u32>(src, 0u, 0u, 0u));
            st2_g_lreq(i, vec2<u32>(0u, NO_REQ));
            st4_g_treq(i, vec4<u32>(0u, 0u, 0u, 0u));
        }
    }
    (*r).n = (*r).n + 1u;
}

fn w_out(node: u32) -> u32 {
    var w = NONE;
    if (node != NONE) {
        w = ld_g_wpos(node);
    }
    if (w == NONE) {
        return 0u;
    }
    return ld_g_out(w);
}

fn is_sizedness_lang(t: u32) -> bool {
    return t != NONE && (t == ld_g_lang(0) || t == ld_g_lang(1) || t == ld_g_lang(2));
}

// 0 = no sizedness bound, 1 = only `?Sized`, 2 = an explicit `Sized` / `MetaSized` / `PointeeSized` bound.
fn sizedness_of_bounds(
    first_bound_parent: u32, where_owner: u32, pdef_node: u32, fu: ptr<function, TyFuel>
) -> u32 {
    var relaxed = false;
    var explicit_ = false;
    if (first_bound_parent != NONE) {
        var ch = first_bound_parent + 1u;
        let end = first_bound_parent + ld_g_size(first_bound_parent);
        var f = 0u;
        loop {
            if (!(ch < end)) {
                break;
            }
            if (!fuel_step(fu, &f, FS_SZ_BOUNDS, FB_SZ_BOUNDS)) {
                break;
            }
            if (kind_of(ld_g_head(ch)) == K_TRAIT_BOUND) {
                let t = bound_trait(ch);
                if (is_sizedness_lang(t)) {
                    if ((flags_of(ld_g_head(ch)) & A_F_MAYBE) != 0u) {
                        relaxed = true;
                    } else {
                        explicit_ = true;
                    }
                }
            }
            ch = ch + ld_g_size(ch);
        }
    }
    var wc = NONE;
    if (where_owner != NONE) {
        wc = find_child(where_owner, K_WHERE, fu);
    }
    if (wc != NONE && pdef_node != NONE) {
        var w = wc + 1u;
        let wend = wc + ld_g_size(wc);
        var fw = 0u;
        loop {
            if (!(w < wend)) {
                break;
            }
            if (!fuel_step(fu, &fw, FS_SZ_WHERE, FB_SZ_WHERE)) {
                break;
            }
            if (kind_of(ld_g_head(w)) == K_WHERE_TYPE) {
                var bt = NONE;
                var x = w + 1u;
                let xend = w + ld_g_size(w);
                var fx = 0u;
                loop {
                    if (!(x < xend && bt == NONE)) {
                        break;
                    }
                    if (!fuel_step(fu, &fx, FS_SZ_WHERE_TY, FB_SZ_WHERE_TY)) {
                        break;
                    }
                    if (is_ty_kind(kind_of(ld_g_head(x)))) {
                        bt = x;
                    }
                    x = x + ld_g_size(x);
                }
                var p = NONE;
                if (bt != NONE) {
                    p = ld_g_ppos(bt);
                }
                var mine = false;
                if (p != NONE && (ld_g_pflags(p) & PF_REST_MASK) == 0u) {
                    let rv = ld_g_pres(p);
                    if (res_class(rv) == RC_DEF && ld4_g_d0(res_payload(rv)).x == pdef_node) {
                        mine = true;
                    }
                }
                if (mine) {
                    x = w + 1u;
                    fx = 0u;
                    loop {
                        if (!(x < xend)) {
                            break;
                        }
                        if (!fuel_step(fu, &fx, FS_SZ_WHERE_BOUND, FB_SZ_WHERE_BOUND)) {
                            break;
                        }
                        if (kind_of(ld_g_head(x)) == K_TRAIT_BOUND) {
                            let t = bound_trait(x);
                            if (is_sizedness_lang(t)) {
                                if ((flags_of(ld_g_head(x)) & A_F_MAYBE) != 0u) {
                                    relaxed = true;
                                } else {
                                    explicit_ = true;
                                }
                            }
                        }
                        x = x + ld_g_size(x);
                    }
                }
            }
            w = w + ld_g_size(w);
        }
    }
    if (explicit_) {
        return 2u;
    }
    if (relaxed) {
        return 1u;
    }
    return 0u;
}

fn trait_self_sizedness(trait_node: u32, fu: ptr<function, TyFuel>) -> u32 {
    var relaxed = false;
    var explicit_ = false;
    var it = super_iter(trait_node);
    var f = 0u;
    loop {
        if (!fuel_step(fu, &f, FS_SUPERS, FB_SUPERS)) {
            break;
        }
        let b = next_super_bound(&it, fu);
        if (b == NONE) {
            break;
        }
        let t = bound_trait(b);
        if (is_sizedness_lang(t)) {
            if ((flags_of(ld_g_head(b)) & A_F_MAYBE) != 0u) {
                relaxed = true;
            } else {
                explicit_ = true;
            }
        }
    }
    if (explicit_) {
        return 2u;
    }
    if (relaxed) {
        return 1u;
    }
    return 0u;
}

fn put_implicit_sized(
    r: ptr<function, Rows>, owner: u32, tags: u32, lang_def: u32, src: u32, self_ty: u32
) {
    put_row(r, owner, PK_TRAIT, tags, 0u, 0u, lang_def, src);
    if ((*r).emit != 0u) {
        let i = (*r).at + (*r).n - 1u;
        if (i < (*r).cap) {
            st_g_lsc(i * LK, self_ty);
            st2_g_lreq(i, vec2<u32>(i * LK, 1u));
        }
    }
}

// The projection `<.. as Trait>::name`: the list `[Self, args..]` of the trait that owns `name`, from the bound's own
// trait ref `bound_list` and the supertrait hops.
fn put_projection(
    r: ptr<function, Rows>, owner: u32, tags: u32, bound_node: u32, tdef: u32, bound_list: u32, name: u32,
    term: u32, fu: ptr<function, TyFuel>
) {
    let ar = find_assoc(tdef, name, ld_g_sbc(0), fu);
    let item = ar.item;
    let nh = ar.nh;
    let i = (*r).at + (*r).n;
    var hl: array<u32, 3>;
    hl[0] = 0u;
    hl[1] = 0u;
    hl[2] = 0u;
    var n0 = 0u;
    var nfin = 0u;
    var bad = item == NONE || bound_list == 0u || bound_list == UNSET;
    if (!bad) {
        n0 = ld_g_pool(bound_list - 1u);
        nfin = n0;
        var hop = 0u;
        loop {
            if (!(hop < nh && !bad)) {
                break;
            }
            var hnode = NONE;
            if (hop == 0u) {
                hnode = ar.h0;
            } else if (hop == 1u) {
                hnode = ar.h1;
            } else {
                hnode = ar.h2;
            }
            let l = w_out(hnode);
            if (l == 0u || l == UNSET) {
                bad = true;
                break;
            }
            hl[hop] = l;
            nfin = ld_g_pool(l - 1u);
            hop = hop + 1u;
        }
        if (!bad && nfin > LK) {
            (*r).wide = 1u;
            bad = true;
        }
    }
    var err_ab = 0u;
    if (bad) {
        err_ab = TY_ERR0 + ERR_ASSOC_SHORTHAND;
    }
    put_row(r, owner, PK_PROJ, tags, 0u, err_ab, term, bound_node);
    if ((*r).emit != 0u && !bad && i < (*r).cap) {
        var af = 0u;
        var k = 0u;
        var f = 0u;
        loop {
            if (!(k < nfin)) {
                break;
            }
            if (!fuel_step(fu, &f, FS_PRED_PROJ_ARGS, FB_PRED_PROJ_ARGS)) {
                break;
            }
            var idx = k;
            var v = NONE;
            var h = nh;
            loop {
                if (!(h > 0u)) {
                    break;
                }
                if (idx == 0u) {
                    h = h - 1u;
                    continue;
                }
                var nb = n0;
                if (h != 1u) {
                    nb = ld_g_pool(hl[h - 2u] - 1u);
                }
                let a = ld_g_pool(hl[h - 1u] + idx);
                let p = hop_param(a);
                if (p == NONE) {
                    v = hop_other(a);
                    break;
                }
                if (p >= nb) {
                    v = TY_ERROR;
                    break;
                }
                idx = p;
                h = h - 1u;
            }
            if (v == NONE) {
                v = ld_g_pool(bound_list + idx);
            }
            st_g_lsc(i * LK + k, v);
            af = af | elem_flags(v);
            k = k + 1u;
        }
        st2_g_lreq(i, vec2<u32>(i * LK, nfin));
        st4_g_treq(i, vec4<u32>(TK_ALIAS_PROJ, item, 0u, af | TF_HAS_PROJ));
    }
}

// Rows of one source node.
fn pred_rows(s: u32, r: ptr<function, Rows>, fu: ptr<function, TyFuel>) {
    let k = kind_of(ld_g_head(s));
    if (k == K_TRAIT_BOUND) {
        let par = ld_g_parent(s);
        let pk = kind_of(ld_g_head(par));
        var owner = NONE;
        var tags = 1u;
        if (pk == K_TYPE_PARAM) {
            owner = ld_g_parent(ld_g_parent(par));
        } else if (pk == K_WHERE_TYPE) {
            owner = ld_g_parent(ld_g_parent(par));
            if (kind_of(ld_g_head(owner)) == K_TRAIT) {
                var bt = NONE;
                var x = par + 1u;
                let xend = par + ld_g_size(par);
                var f = 0u;
                loop {
                    if (!(x < xend && bt == NONE)) {
                        break;
                    }
                    if (!fuel_step(fu, &f, FS_PRED_WHERE_SELF, FB_PRED_WHERE_SELF)) {
                        break;
                    }
                    if (is_ty_kind(kind_of(ld_g_head(x)))) {
                        bt = x;
                    }
                    x = x + ld_g_size(x);
                }
                var pp = NONE;
                if (bt != NONE) {
                    pp = ld_g_ppos(bt);
                }
                if (pp != NONE && res_class(ld_g_pres(pp)) == RC_SELF_TY_PARAM) {
                    tags = 3u;
                }
            }
        } else if (pk == K_TRAIT) {
            owner = par;
            tags = 3u;
        } else if (pk == K_TYPE_ALIAS) {
            owner = par;
            tags = 4u;
        } else {
            return;
        }
        let tdef = bound_trait(s);
        if (tdef == NONE) {
            return;
        }
        let fl = flags_of(ld_g_head(s));
        if ((fl & A_F_MAYBE) != 0u || tdef == ld_g_lang(2)) {
            return;
        }
        let list = w_out(s);
        var fneg = 0u;
        if ((fl & A_F_BOUND_NEG) != 0u) {
            fneg = 1u;
        }
        put_row(r, owner, PK_TRAIT, tags, fneg, list, tdef, s);
        let seg = last_child(s, fu);
        if (seg == NONE || kind_of(ld_g_head(seg)) != K_PATH_SEG) {
            return;
        }
        if ((flags_of(ld_g_head(seg)) & A_F_PAREN_ARGS) != 0u) {
            var ret = NONE;
            if ((flags_of(ld_g_head(seg)) & A_F_HAS_RET) != 0u) {
                ret = last_child(seg, fu);
            }
            var term = TY_UNIT;
            if (ret != NONE) {
                term = w_out(ret);
            }
            put_projection(r, owner, tags, s, tdef, list, ld_g_wk(SYM_OUTPUT), term, fu);
            return;
        }
        var a = seg + 1u;
        let aend = seg + ld_g_size(seg);
        var fa = 0u;
        loop {
            if (!(a < aend)) {
                break;
            }
            if (!fuel_step(fu, &fa, FS_PRED_ARGS, FB_PRED_ARGS)) {
                break;
            }
            if (kind_of(ld_g_head(a)) == K_ASSOC_BINDING && (flags_of(ld_g_head(a)) & A_F_ASSOC_BOUND) == 0u) {
                var term = TY_ERROR;
                var x = a + 1u;
                let xend = a + ld_g_size(a);
                var fx = 0u;
                loop {
                    if (!(x < xend)) {
                        break;
                    }
                    if (!fuel_step(fu, &fx, FS_PRED_TERM, FB_PRED_TERM)) {
                        break;
                    }
                    let xk = kind_of(ld_g_head(x));
                    if (is_ty_kind(xk) || xk == K_CONST_ARG) {
                        term = w_out(x);
                        break;
                    }
                    x = x + ld_g_size(x);
                }
                put_projection(r, owner, tags, s, tdef, list, ld_g_payload(a), term, fu);
            }
            a = a + ld_g_size(a);
        }
        return;
    }
    if (k == K_TYPE_PARAM || k == K_CONST_PARAM) {
        let g = ld_g_parent(s);
        var owner = NONE;
        if (g != NONE) {
            owner = ld_g_parent(g);
        }
        if (owner == NONE || !is_owner_kind(kind_of(ld_g_head(owner)))) {
            return;
        }
        if (k == K_CONST_PARAM) {
            var ty = NONE;
            var x = s + 1u;
            let xend = s + ld_g_size(s);
            var f = 0u;
            loop {
                if (!(x < xend && ty == NONE)) {
                    break;
                }
                if (!fuel_step(fu, &f, FS_PRED_CONST_TY, FB_PRED_CONST_TY)) {
                    break;
                }
                if (is_ty_kind(kind_of(ld_g_head(x)))) {
                    ty = x;
                }
                x = x + ld_g_size(x);
            }
            put_row(r, owner, PK_CONST, 1u, 0u, ld_g_pout(s), w_out(ty), s);
            return;
        }
        let sz = sizedness_of_bounds(s, owner, s, fu);
        if (sz != 2u) {
            var li = 0u;
            if (sz == 1u) {
                li = 1u;
            }
            put_implicit_sized(r, owner, 1u, ld_g_lang(li), s, ld_g_pout(s));
        }
        return;
    }
    if (k == K_TRAIT) {
        if (trait_self_sizedness(s, fu) != 2u) {
            put_implicit_sized(r, s, 3u, ld_g_lang(1), s, TY_SELF_PARAM);
        }
        return;
    }
    if (k == K_TYPE_ALIAS) {
        let sz = sizedness_of_bounds(s, NONE, NONE, fu);
        if (sz != 2u) {
            var li = 0u;
            if (sz == 1u) {
                li = 1u;
            }
            put_implicit_sized(r, s, 4u, ld_g_lang(li), s, w_out(s));
        }
    }
}

//=== ty_pred_count
@group(0) @binding(0) var<storage, read> g_head: array<u32>;
@group(0) @binding(1) var<storage, read> g_parent: array<u32>;
@group(0) @binding(2) var<storage, read> g_size: array<u32>;
@group(0) @binding(3) var<storage, read> g_payload: array<u32>;
@group(0) @binding(4) var<storage, read> g_wpos: array<u32>;
@group(0) @binding(5) var<storage, read> g_ppos: array<u32>;
@group(0) @binding(6) var<storage, read> g_pres: array<u32>;
@group(0) @binding(7) var<storage, read> g_pflags: array<u32>;
@group(0) @binding(8) var<storage, read> g_ekey: array<u32>;  // vec2
@group(0) @binding(9) var<storage, read> g_eval: array<u32>;
@group(0) @binding(10) var<storage, read> g_seg: array<u32>;  // vec2
@group(0) @binding(11) var<storage, read> g_d1: array<u32>;  // vec4
@group(0) @binding(12) var<storage, read> g_d0: array<u32>;  // vec4
@group(0) @binding(13) var<storage, read> g_sbc: array<u32>;
@group(0) @binding(14) var<storage, read> g_out: array<u32>;
@group(0) @binding(15) var<storage, read> g_pool: array<u32>;
@group(0) @binding(16) var<storage, read> g_ents: array<u32>;  // vec4
@group(0) @binding(17) var<storage, read> g_wk: array<u32>;
@group(0) @binding(18) var<storage, read> g_lang: array<u32>;
@group(0) @binding(19) var<storage, read> g_pout: array<u32>;
@group(0) @binding(20) var<storage, read_write> g_r0: array<u32>;  // vec4 (dummy in count)
@group(0) @binding(21) var<storage, read_write> g_r1: array<u32>;  // vec4 (dummy in count)
@group(0) @binding(22) var<storage, read> g_slist: array<u32>;
@group(0) @binding(23) var<storage, read_write> g_poff: array<u32>;
@group(0) @binding(24) var<storage, read> g_n: array<u32>;
@group(0) @binding(25) var<storage, read_write> g_status: array<atomic<u32>>;
@group(0) @binding(26) var<storage, read_write> g_lreq: array<u32>;  // vec2 (dummy in count)
@group(0) @binding(27) var<storage, read_write> g_lsc: array<u32>;  // (dummy in count)
@group(0) @binding(28) var<storage, read_write> g_treq: array<u32>;  // vec4 (dummy in count)
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ty_pred_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q = gid.x;
    if (q >= ld_g_n(0)) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ty_pred_count, TY_CAP_ty_pred_count);
    var rows = Rows(0u, 0u, 0u, 0u, 0u);
    pred_rows(ld_g_slist(q), &rows, &fu);
    st_g_poff(q, rows.n);
    if (rows.wide != 0u) {
        aor_g_status(0u, 4096u);
    }
}

//=== ty_pred_emit
@group(0) @binding(0) var<storage, read> g_head: array<u32>;
@group(0) @binding(1) var<storage, read> g_parent: array<u32>;
@group(0) @binding(2) var<storage, read> g_size: array<u32>;
@group(0) @binding(3) var<storage, read> g_payload: array<u32>;
@group(0) @binding(4) var<storage, read> g_wpos: array<u32>;
@group(0) @binding(5) var<storage, read> g_ppos: array<u32>;
@group(0) @binding(6) var<storage, read> g_pres: array<u32>;
@group(0) @binding(7) var<storage, read> g_pflags: array<u32>;
@group(0) @binding(8) var<storage, read> g_ekey: array<u32>;  // vec2
@group(0) @binding(9) var<storage, read> g_eval: array<u32>;
@group(0) @binding(10) var<storage, read> g_seg: array<u32>;  // vec2
@group(0) @binding(11) var<storage, read> g_d1: array<u32>;  // vec4
@group(0) @binding(12) var<storage, read> g_d0: array<u32>;  // vec4
@group(0) @binding(13) var<storage, read> g_sbc: array<u32>;
@group(0) @binding(14) var<storage, read> g_out: array<u32>;
@group(0) @binding(15) var<storage, read> g_pool: array<u32>;
@group(0) @binding(16) var<storage, read> g_ents: array<u32>;  // vec4
@group(0) @binding(17) var<storage, read> g_wk: array<u32>;
@group(0) @binding(18) var<storage, read> g_lang: array<u32>;
@group(0) @binding(19) var<storage, read> g_pout: array<u32>;
@group(0) @binding(20) var<storage, read> g_gident: array<u32>;
@group(0) @binding(21) var<storage, read> g_dof: array<u32>;
@group(0) @binding(22) var<storage, read> g_slist: array<u32>;
@group(0) @binding(23) var<storage, read> g_poff: array<u32>;
@group(0) @binding(24) var<storage, read_write> g_r0: array<u32>;  // vec4
@group(0) @binding(25) var<storage, read_write> g_r1: array<u32>;  // vec4
@group(0) @binding(26) var<storage, read_write> g_lreq: array<u32>;  // vec2
@group(0) @binding(27) var<storage, read_write> g_lsc: array<u32>;
@group(0) @binding(28) var<storage, read_write> g_treq: array<u32>;  // vec4
@group(0) @binding(29) var<storage, read> g_n: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ty_pred_emit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q = gid.x;
    let n = ld_g_n(0);
    if (q >= n) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ty_pred_emit, TY_CAP_ty_pred_emit);
    var rows = Rows(ld_g_poff(q), 0u, 1u, ld_g_sbc(1), 0u);
    pred_rows(ld_g_slist(q), &rows, &fu);
}

//=== ty_pred_patch
@group(0) @binding(0) var<storage, read> g_r0: array<u32>;  // vec4
@group(0) @binding(1) var<storage, read> g_lres: array<u32>;
@group(0) @binding(2) var<storage, read_write> g_treq: array<u32>;  // vec4
@group(0) @binding(3) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_pred_patch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ld_g_n(0)) {
        return;
    }
    let t = ld4_g_treq(i);
    if ((ld4_g_r0(i).y & 0xFFu) == PK_PROJ && t.x != 0u) {
        st4_g_treq(i, vec4<u32>(t.x, t.y, ld_g_lres(i), t.w));
    }
}

//=== ty_pred_fin
@group(0) @binding(0) var<storage, read_write> g_r0: array<u32>;  // vec4
@group(0) @binding(1) var<storage, read> g_tres: array<u32>;
@group(0) @binding(2) var<storage, read> g_lres: array<u32>;
@group(0) @binding(3) var<storage, read> g_lreq: array<u32>;  // vec2
@group(0) @binding(4) var<storage, read> g_n: array<u32>;

@compute @workgroup_size(256)
fn ty_pred_fin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ld_g_n(0)) {
        return;
    }
    let kind = ld4_g_r0(i).y & 0xFFu;
    if (kind == PK_PROJ && ld_g_tres(i) != 0u) {
        let t = ld4_g_r0(i);
        st4_g_r0(i, vec4<u32>(t.x, t.y, ld_g_tres(i), t.w));
    } else if (kind == PK_TRAIT) {
        let t = ld4_g_r0(i);
        if (t.z == 0u && ld2_g_lreq(i).y == 1u) {
            st4_g_r0(i, vec4<u32>(t.x, t.y, ld_g_lres(i), t.w));
        }
    }
}

//=== ty_lang_find
@group(0) @binding(0) var<storage, read> g_d0: array<u32>;  // vec4
@group(0) @binding(1) var<storage, read> g_lang_tok: array<u32>;
@group(0) @binding(2) var<storage, read> g_tlo_b: array<u32>;
@group(0) @binding(3) var<storage, read> g_thi_b: array<u32>;
@group(0) @binding(4) var<storage, read> g_src: array<u32>;
@group(0) @binding(5) var<storage, read> g_dof: array<u32>;
@group(0) @binding(6) var<storage, read_write> g_lang: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> g_n_defs: array<u32>;
@group(0) @binding(8) var<storage, read> g_n_nodes: array<u32>;

@compute @workgroup_size(256)
fn ty_lang_find(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if (d >= ld_g_n_defs(0)) {
        return;
    }
    let node = ld4_g_d0(d).x;
    if (node >= ld_g_n_nodes(0) || ld_g_dof(node) != d) {
        return;
    }
    let t = ld_g_lang_tok(node);
    if (t == NONE) {
        return;
    }
    let lo = ld_g_tlo_b(t) + 1u;
    let len = ld_g_thi_b(t) - ld_g_tlo_b(t) - 2u;
    var k = 0u;
    loop {
        if (!(k < N_LANG_FIND)) {
            break;
        }
        let a = LANG_OFF[k];
        let b = LANG_OFF[k + 1u];
        if (b - a == len) {
            var same = true;
            var j = 0u;
            loop {
                if (!(j < len && same)) {
                    break;
                }
                if (ldb_g_src(lo + j) != LANG_TEXT[a + j]) {
                    same = false;
                }
                j = j + 1u;
            }
            if (same) {
                ast_g_lang(k, d);
            }
        }
        k = k + 1u;
    }
}
