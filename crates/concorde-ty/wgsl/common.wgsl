// Shared helpers mirrored from shaders/common.metal and shaders/assoc.metal.

//=== h:util
fn kind_of(h: u32) -> u32 {
    return h & 0xFFFFu;
}

fn flags_of(h: u32) -> u32 {
    return h >> 16u;
}

fn is_ty_kind(k: u32) -> bool {
    return k >= K_TY_PATH && k <= K_TY_TYPEOF;
}

fn res_class(r: u32) -> u32 {
    return r >> RES_SHIFT;
}

fn res_payload(r: u32) -> u32 {
    return r & RES_MASK;
}

fn is_owner_kind(k: u32) -> bool {
    return k == K_STRUCT || k == K_UNION || k == K_ENUM || k == K_TRAIT || k == K_IMPL || k == K_TYPE_ALIAS ||
        k == K_FN || k == K_CONST;
}

// Primitive type id of PRIM_NAMES[i]: i8..isize (0..5), u8..usize (6..11), f16..f128 (12..15), bool, char, str.
fn prim_ty(i: u32) -> u32 {
    if (i < 6u) {
        return TY_INT0 + i;
    }
    if (i < 12u) {
        return TY_UINT0 + (i - 6u);
    }
    if (i < 16u) {
        return TY_FLOAT0 + (i - 12u);
    }
    if (i == 16u) {
        return TY_BOOL;
    }
    if (i == 17u) {
        return TY_CHAR;
    }
    return TY_STR;
}

//=== h:tree
// find_child / last_child / own_count / enclosing_owner / parent_owner; needs g_head, g_size, g_parent (where used)
// and g_fu (fuel helpers).

fn find_child(n: u32, kind: u32, fu: ptr<function, TyFuel>) -> u32 {
    var c = n + 1u;
    let end = n + ld_g_size(n);
    var f = 0u;
    loop {
        if (!(c < end)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_FIND_CHILD, FB_FIND_CHILD)) {
            break;
        }
        if (kind_of(ld_g_head(c)) == kind) {
            return c;
        }
        c = c + ld_g_size(c);
    }
    return NONE;
}

fn last_child(n: u32, fu: ptr<function, TyFuel>) -> u32 {
    var c = n + 1u;
    let end = n + ld_g_size(n);
    var last = NONE;
    var f = 0u;
    loop {
        if (!(c < end)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_LAST_CHILD, FB_LAST_CHILD)) {
            break;
        }
        last = c;
        c = c + ld_g_size(c);
    }
    return last;
}

fn parent_owner(n: u32) -> u32 {
    let p = ld_g_parent(n);
    if (p == NONE || kind_of(ld_g_head(p)) != K_ITEM_LIST) {
        return NONE;
    }
    let q = ld_g_parent(p);
    if (q == NONE) {
        return NONE;
    }
    let k = kind_of(ld_g_head(q));
    if (k == K_TRAIT || k == K_IMPL) {
        return q;
    }
    return NONE;
}

fn own_count(n: u32, fu: ptr<function, TyFuel>) -> u32 {
    let k = kind_of(ld_g_head(n));
    var cnt = 0u;
    if (k == K_TRAIT) {
        cnt = 1u;
    }
    let g = find_child(n, K_GENERICS, fu);
    if (g != NONE) {
        var c = g + 1u;
        let end = g + ld_g_size(g);
        var f = 0u;
        loop {
            if (!(c < end)) {
                break;
            }
            if (!fuel_step(fu, &f, FS_OWN_GENERICS, FB_OWN_GENERICS)) {
                break;
            }
            let ck = kind_of(ld_g_head(c));
            if (ck == K_TYPE_PARAM || ck == K_CONST_PARAM) {
                cnt = cnt + 1u;
            }
            c = c + ld_g_size(c);
        }
    }
    if (k == K_FN) {
        let pr = find_child(n, K_PARAMS, fu);
        if (pr != NONE) {
            var i = pr + 1u;
            let end = pr + ld_g_size(pr);
            var f = 0u;
            loop {
                if (!(i < end)) {
                    break;
                }
                if (!fuel_step(fu, &f, FS_OWN_PARAMS, FB_OWN_PARAMS)) {
                    break;
                }
                if (kind_of(ld_g_head(i)) == K_TY_IMPL) {
                    cnt = cnt + 1u;
                }
                i = i + 1u;
            }
        }
    }
    return cnt;
}

fn enclosing_owner(n: u32, fu: ptr<function, TyFuel>) -> u32 {
    var cur = n;
    var f = 0u;
    loop {
        if (cur == NONE) {
            break;
        }
        if (!fuel_step(fu, &f, FS_OWNER_UP, FB_OWNER_UP)) {
            break;
        }
        let k = kind_of(ld_g_head(cur));
        if (is_owner_kind(k)) {
            return cur;
        }
        if (k == K_FILE || k == K_MOD) {
            return NONE;
        }
        cur = ld_g_parent(cur);
    }
    return NONE;
}

//=== h:alive
fn node_alive(i: u32, has_dead: u32, fu: ptr<function, TyFuel>) -> bool {
    if (has_dead == 0u) {
        return true;
    }
    var n = i;
    var f = 0u;
    loop {
        if (!fuel_step(fu, &f, FS_ALIVE, FB_ALIVE)) {
            break;
        }
        if (ld_g_dead(n) & 1u) != 0u {
            return false;
        }
        let p = ld_g_parent(n);
        if (p == NONE) {
            return true;
        }
        n = p;
    }
    return false;
}

//=== h:elem
// Type/list element flags and shorthand hop helpers (assoc.metal). Needs g_ents (vec4), g_pool, g_d0 (vec4), g_ginfo.

fn elem_flags(e: u32) -> u32 {
    if (e == UNSET) {
        return 0u;
    }
    if ((e & CONST_TAG) != 0u) {
        let c = e & ~CONST_TAG;
        let ck = ld_g_pool(c);
        if (ck == CK_PARAM) {
            return TF_HAS_PARAM;
        }
        if (ck == CK_UNEVAL) {
            return TF_HAS_PARAM;
        }
        if (ck == CK_ERROR) {
            if (ld_g_pool(c + 1u) != 0u) {
                return TF_HAS_ERROR | TF_HAS_UNSUPPORTED;
            }
            return TF_HAS_ERROR;
        }
        return 0u;
    }
    return ld4_g_ents(e).w;
}

fn hop_param(e: u32) -> u32 {
    if ((e & CONST_TAG) != 0u) {
        let c = e & ~CONST_TAG;
        if (ld_g_pool(c) == CK_PARAM) {
            return ld_g_pool(c + 1u);
        }
        return NONE;
    }
    let t = ld4_g_ents(e);
    if (t.x == TK_PARAM) {
        return t.y;
    }
    return NONE;
}

fn hop_other(e: u32) -> u32 {
    if ((e & CONST_TAG) == 0u && (ld4_g_ents(e).w & TF_HAS_PARAM) != 0u) {
        return TY_ERR0 + ERR_ASSOC_SHORTHAND;
    }
    return e;
}

//=== h:shorthand_pad
fn shorthand_pad(info: vec4<u32>, nk: u32) -> u32 {
    if ((info.x >> 28u) == 0u || info.z != 0u || info.y == NONE) {
        return 0u;
    }
    let tr = ld4_g_d0(info.y).w;
    if (tr == NONE) {
        return 0u;
    }
    let tr_def = ld4_g_d0(tr).x;
    let need = ld4_g_ginfo(tr_def).x + ((info.x >> 16u) & 0xFFFu);
    if (need > nk + ROW_SLACK) {
        return need - nk - ROW_SLACK;
    }
    return 0u;
}

//=== h:assoc
// Associated item lookup helpers (assoc.metal). Needs head, parent, size, ppos, pres, pflags, d0, d1, ekey, eval, seg,
// and g_fu (plus h:util, h:tree, h:fuel).

struct SuperIter {
    c: u32,
    end: u32,
    w: u32,
    wend: u32,
    x: u32,
    xend: u32,
}

struct AssocRes {
    item: u32,
    h0: u32,
    h1: u32,
    h2: u32,
    nh: u32,
}

struct ParamBoundRes {
    bound: u32,
    item: u32,
    h0: u32,
    h1: u32,
    h2: u32,
    nh: u32,
}

fn lookup_assoc_ty(tdef: u32, name: u32, sb: u32, fu: ptr<function, TyFuel>) -> u32 {
    let c = ld4_g_d1(tdef).y;
    if (c == NONE) {
        return NONE;
    }
    let shift = sb + 2u;
    var k_lo = name;
    var k_hi = 0u;
    if (shift < 32u) {
        k_lo = k_lo | (c << shift);
        k_hi = c >> (32u - shift);
    } else if (shift < 64u) {
        k_hi = c << (shift - 32u);
    }
    if (NS_TYPE != 0u) {
        if (sb < 32u) {
            k_lo = k_lo | (NS_TYPE << sb);
        } else if (sb < 64u) {
            k_hi = k_hi | (NS_TYPE << (sb - 32u));
        }
    }
    let sg = ld2_g_seg(c);
    var lo = sg.x;
    var hi = sg.y;
    var f = 0u;
    loop {
        if (!(lo < hi)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_ASSOC_BIN, FB_ASSOC_BIN)) {
            break;
        }
        let mid = (lo + hi) >> 1u;
        let e = ld2_g_ekey(mid);
        if (e.y < k_hi || (e.y == k_hi && e.x < k_lo)) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo >= sg.y) {
        return NONE;
    }
    let e = ld2_g_ekey(lo);
    if (e.x != k_lo || e.y != k_hi) {
        return NONE;
    }
    let r = ld_g_eval(lo);
    if (res_class(r) != RC_DEF) {
        return NONE;
    }
    let d = res_payload(r);
    if ((ld4_g_d0(d).y & 0xFFu) == DK_ASSOC_TY) {
        return d;
    }
    return NONE;
}

fn bound_trait(b: u32) -> u32 {
    let p = ld_g_ppos(b);
    if (p == NONE || (ld_g_pflags(p) & PF_REST_MASK) != 0u) {
        return NONE;
    }
    let r = ld_g_pres(p);
    if (res_class(r) != RC_DEF) {
        return NONE;
    }
    let d = res_payload(r);
    let k = ld4_g_d0(d).y & 0xFFu;
    if (k == DK_TRAIT || k == DK_TRAIT_ALIAS) {
        return d;
    }
    return NONE;
}

fn super_iter(trait_node: u32) -> SuperIter {
    return SuperIter(trait_node + 1u, trait_node + ld_g_size(trait_node), 0u, 0u, 0u, 0u);
}

fn next_super_bound(it: ptr<function, SuperIter>, fu: ptr<function, TyFuel>) -> u32 {
    var fc = 0u;
    loop {
        if (!fuel_step(fu, &fc, FS_SUPER_KIDS, FB_SUPER_KIDS)) {
            return NONE;
        }
        if ((*it).x < (*it).xend) {
            var fx = 0u;
            loop {
                if (!((*it).x < (*it).xend)) {
                    break;
                }
                if (!fuel_step(fu, &fx, FS_SUPER_WHERE_BOUND, FB_SUPER_WHERE_BOUND)) {
                    break;
                }
                let cur = (*it).x;
                (*it).x = (*it).x + ld_g_size(cur);
                if (kind_of(ld_g_head(cur)) == K_TRAIT_BOUND) {
                    return cur;
                }
            }
            if ((*it).x < (*it).xend) {
                return NONE;
            }
        }
        if ((*it).w < (*it).wend) {
            var fw = 0u;
            loop {
                if (!((*it).w < (*it).wend)) {
                    break;
                }
                if (!fuel_step(fu, &fw, FS_SUPER_WHERE, FB_SUPER_WHERE)) {
                    break;
                }
                let cur_w = (*it).w;
                let w_end = cur_w + ld_g_size(cur_w);
                (*it).w = w_end;
                if (kind_of(ld_g_head(cur_w)) == K_WHERE_TYPE) {
                    var bt = NONE;
                    var y = cur_w + 1u;
                    var fy = 0u;
                    loop {
                        if (!(y < w_end && bt == NONE)) {
                            break;
                        }
                        if (!fuel_step(fu, &fy, FS_SUPER_WHERE_TY, FB_SUPER_WHERE_TY)) {
                            break;
                        }
                        if (is_ty_kind(kind_of(ld_g_head(y)))) {
                            bt = y;
                        }
                        y = y + ld_g_size(y);
                    }
                    if (bt == NONE && y < w_end) {
                        return NONE;
                    }
                    var p = NONE;
                    if (bt != NONE) {
                        p = ld_g_ppos(bt);
                    }
                    if (p != NONE && res_class(ld_g_pres(p)) == RC_SELF_TY_PARAM) {
                        (*it).x = cur_w + 1u;
                        (*it).xend = w_end;
                        break;
                    }
                }
            }
            if ((*it).x < (*it).xend) {
                continue;
            }
            if ((*it).w < (*it).wend) {
                return NONE;
            }
        }
        if ((*it).c >= (*it).end) {
            return NONE;
        }
        let cur_c = (*it).c;
        let c_end = cur_c + ld_g_size(cur_c);
        (*it).c = c_end;
        let ck = kind_of(ld_g_head(cur_c));
        if (ck == K_TRAIT_BOUND) {
            return cur_c;
        }
        if (ck == K_WHERE) {
            (*it).w = cur_c + 1u;
            (*it).wend = c_end;
        }
    }
    return NONE;
}

fn find_assoc(t0: u32, name: u32, sb: u32, fu: ptr<function, TyFuel>) -> AssocRes {
    var r = AssocRes(NONE, 0u, 0u, 0u, 0u);
    let a0 = lookup_assoc_ty(t0, name, sb, fu);
    if (a0 != NONE) {
        r.item = a0;
        return r;
    }
    var hops: array<u32, 3>;
    var its: array<SuperIter, 3>;
    var depth = 0u;
    its[0] = super_iter(ld4_g_d0(t0).x);
    var f = 0u;
    loop {
        if (!fuel_step(fu, &f, FS_ASSOC_SEARCH, FB_ASSOC_SEARCH)) {
            break;
        }
        var cur = its[depth];
        let b = next_super_bound(&cur, fu);
        its[depth] = cur;
        if (b == NONE) {
            if (depth == 0u) {
                return r;
            }
            depth = depth - 1u;
            continue;
        }
        let t1 = bound_trait(b);
        if (t1 == NONE) {
            continue;
        }
        hops[depth] = b;
        let a = lookup_assoc_ty(t1, name, sb, fu);
        if (a != NONE) {
            r.item = a;
            r.h0 = hops[0];
            r.h1 = hops[1];
            r.h2 = hops[2];
            r.nh = depth + 1u;
            return r;
        }
        if (depth < 2u) {
            depth = depth + 1u;
            its[depth] = super_iter(ld4_g_d0(t1).x);
        }
    }
    return r;
}

fn find_param_bound(
    at_node: u32, target_cls: u32, target_id: u32, name: u32, sb: u32, fu: ptr<function, TyFuel>
) -> ParamBoundRes {
    var r = ParamBoundRes(NONE, NONE, 0u, 0u, 0u, 0u);
    if (target_cls == RC_DEF) {
        var c = target_id + 1u;
        let end = target_id + ld_g_size(target_id);
        var f = 0u;
        loop {
            if (!(c < end)) {
                break;
            }
            if (!fuel_step(fu, &f, FS_PB_KIDS, FB_PB_KIDS)) {
                break;
            }
            if (kind_of(ld_g_head(c)) == K_TRAIT_BOUND) {
                let tr = bound_trait(c);
                if (tr != NONE) {
                    let ar = find_assoc(tr, name, sb, fu);
                    if (ar.item != NONE) {
                        r.bound = c;
                        r.item = ar.item;
                        r.h0 = ar.h0;
                        r.h1 = ar.h1;
                        r.h2 = ar.h2;
                        r.nh = ar.nh;
                        return r;
                    }
                }
            }
            c = c + ld_g_size(c);
        }
    }
    var owner = enclosing_owner(at_node, fu);
    var level = 0u;
    loop {
        if (!(level < 2u && owner != NONE)) {
            break;
        }
        let wc = find_child(owner, K_WHERE, fu);
        if (wc != NONE) {
            var w = wc + 1u;
            let wend = wc + ld_g_size(wc);
            var fw = 0u;
            loop {
                if (!(w < wend)) {
                    break;
                }
                if (!fuel_step(fu, &fw, FS_PB_WHERE, FB_PB_WHERE)) {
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
                        if (!fuel_step(fu, &fx, FS_PB_WHERE_TY, FB_PB_WHERE_TY)) {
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
                    var match_ = false;
                    if (p != NONE && (ld_g_pflags(p) & PF_REST_MASK) == 0u) {
                        let rv = ld_g_pres(p);
                        if (target_cls == RC_DEF) {
                            match_ = res_class(rv) == RC_DEF && ld4_g_d0(res_payload(rv)).x == target_id;
                        } else if (target_cls == RC_SELF_TY_PARAM) {
                            match_ = res_class(rv) == RC_SELF_TY_PARAM;
                        } else if (target_cls == RC_SELF_TY_ALIAS) {
                            match_ = res_class(rv) == RC_SELF_TY_ALIAS && res_payload(rv) == target_id;
                        }
                    }
                    if (match_) {
                        x = w + 1u;
                        fx = 0u;
                        loop {
                            if (!(x < xend)) {
                                break;
                            }
                            if (!fuel_step(fu, &fx, FS_PB_WHERE_BOUND, FB_PB_WHERE_BOUND)) {
                                break;
                            }
                            if (kind_of(ld_g_head(x)) == K_TRAIT_BOUND) {
                                let tr = bound_trait(x);
                                if (tr != NONE) {
                                    let ar = find_assoc(tr, name, sb, fu);
                                    if (ar.item != NONE) {
                                        r.bound = x;
                                        r.item = ar.item;
                                        r.h0 = ar.h0;
                                        r.h1 = ar.h1;
                                        r.h2 = ar.h2;
                                        r.nh = ar.nh;
                                        return r;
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
        owner = parent_owner(owner);
        level = level + 1u;
    }
    return r;
}
