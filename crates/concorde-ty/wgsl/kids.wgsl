// Kid enumeration kernels (port of shaders/kids.metal and the kid helpers of assoc.metal).

//=== h:kids
struct KidCtx {
    sym_output: u32,
    sb: u32,
}

struct Kids {
    at: u32,
    n: u32,
    emit: u32,
    cap: u32,
}

fn kid_w(node: u32) -> u32 {
    if (node == NONE) {
        return NONE;
    }
    return ld_g_wpos(node);
}

fn push_kid_aux(k: ptr<function, Kids>, w: u32, kw: u32, aux: u32) {
    if ((*k).emit != 0u && (*k).at + (*k).n < (*k).cap) {
        let at = (*k).at + (*k).n;
        st_g_wkids(at, kw - w);
        st_g_wkaux(at, aux);
    }
    (*k).n = (*k).n + 1u;
}

fn push_kid(k: ptr<function, Kids>, w: u32, kw: u32) {
    push_kid_aux(k, w, kw, 0u);
}

// The i-th explicit type/const parameter of an owner.
fn param_node(owner: u32, i: u32, fu: ptr<function, TyFuel>) -> u32 {
    let g = find_child(owner, K_GENERICS, fu);
    if (g == NONE) {
        return NONE;
    }
    var c = g + 1u;
    let end = g + ld_g_size(g);
    var r = 0u;
    var f = 0u;
    loop {
        if (!(c < end)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_PARAM_NODE, FB_PARAM_NODE)) {
            break;
        }
        let ck = kind_of(ld_g_head(c));
        if (ck == K_TYPE_PARAM || ck == K_CONST_PARAM) {
            if (r == i) {
                return c;
            }
            r = r + 1u;
        }
        c = c + ld_g_size(c);
    }
    return NONE;
}

// The default type or const of a parameter node, or NONE.
fn default_node(param: u32, fu: ptr<function, TyFuel>) -> u32 {
    if ((flags_of(ld_g_head(param)) & A_F_HAS_DEFAULT) == 0u) {
        return NONE;
    }
    return last_child(param, fu);
}

// The self type node of an impl: the type child after the trait path (or the first one for inherent impls).
fn impl_self_node(impl_: u32, fu: ptr<function, TyFuel>) -> u32 {
    var c = impl_ + 1u;
    let end = impl_ + ld_g_size(impl_);
    var want = 0u;
    if ((flags_of(ld_g_head(impl_)) & A_F_TRAIT) != 0u) {
        want = 1u;
    }
    var nty = 0u;
    var f = 0u;
    loop {
        if (!(c < end)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_IMPL_SELF, FB_IMPL_SELF)) {
            break;
        }
        if (is_ty_kind(kind_of(ld_g_head(c)))) {
            if (nty == want) {
                return c;
            }
            nty = nty + 1u;
        }
        c = c + ld_g_size(c);
    }
    return NONE;
}

// Pushes the W kids among the generic arguments of path segment `seg`; returns how many.
fn push_seg_args(c: KidCtx, k: ptr<function, Kids>, w: u32, seg: u32, fu: ptr<function, TyFuel>) -> u32 {
    var cnt = 0u;
    var f = 0u;
    var a = seg + 1u;
    let aend = seg + ld_g_size(seg);
    loop {
        if (!(a < aend)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_SEG_ARGS, FB_SEG_ARGS)) {
            break;
        }
        let ak = kind_of(ld_g_head(a));
        let kw = kid_w(a);
        if (kw != NONE && (is_ty_kind(ak) || ak == K_CONST_ARG)) {
            push_kid(k, w, kw);
            cnt = cnt + 1u;
        }
        a = a + ld_g_size(a);
    }
    return cnt;
}

// Pushes the default of each missing explicit parameter of trait/adt item `dn` (own count `own`), parameters `an..`.
fn push_defaults(
    c: KidCtx, k: ptr<function, Kids>, w: u32, dn: u32, own: u32, an: u32, fu: ptr<function, TyFuel>
) -> bool {
    var i = an;
    var f = 0u;
    loop {
        if (!(i < own)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_DEFAULTS, FB_DEFAULTS)) {
            break;
        }
        let pn = param_node(dn, i, fu);
        var dflt = NONE;
        if (pn != NONE) {
            dflt = default_node(pn, fu);
        }
        let kw = kid_w(dflt);
        if (kw == NONE) {
            return false;
        }
        push_kid(k, w, kw);
        i = i + 1u;
    }
    return true;
}

// The n-th PATH_SEG child at or after `first`.
fn nth_seg(c: KidCtx, first: u32, end: u32, n: u32, fu: ptr<function, TyFuel>) -> u32 {
    var s = first;
    var j = 0u;
    var f = 0u;
    loop {
        if (!(j < n && s < end)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_NTH_SEG, FB_NTH_SEG)) {
            break;
        }
        s = s + ld_g_size(s);
        j = j + 1u;
    }
    if (s < end) {
        return s;
    }
    return NONE;
}

// Pushes the associated-type binding kids of trait segment `seg` (paren `Fn(..) -> R` sugar or `<.., Item = T>`).
fn push_trait_bindings(
    c: KidCtx, k: ptr<function, Kids>, w: u32, seg: u32, td: u32, fu: ptr<function, TyFuel>
) {
    if ((flags_of(ld_g_head(seg)) & A_F_PAREN_ARGS) != 0u) {
        let ar = find_assoc(td, c.sym_output, c.sb, fu);
        let item = ar.item;
        var ret = NONE;
        if ((flags_of(ld_g_head(seg)) & A_F_HAS_RET) != 0u) {
            ret = last_child(seg, fu);
        }
        if (item != NONE) {
            if (ret != NONE && kid_w(ret) != NONE) {
                push_kid_aux(k, w, kid_w(ret), (2u << 28u) | item);
            } else if (kid_w(seg) != NONE) {
                push_kid_aux(k, w, kid_w(seg), (3u << 28u) | item);
            }
        }
        return;
    }
    var a = seg + 1u;
    let aend = seg + ld_g_size(seg);
    var fa = 0u;
    loop {
        if (!(a < aend)) {
            break;
        }
        if (!fuel_step(fu, &fa, FS_DYN_ARGS, FB_DYN_ARGS)) {
            break;
        }
        if (kind_of(ld_g_head(a)) == K_ASSOC_BINDING && (flags_of(ld_g_head(a)) & A_F_ASSOC_BOUND) == 0u) {
            let ar = find_assoc(td, ld_g_payload(a), c.sb, fu);
            let item = ar.item;
            var x = a + 1u;
            let xend = a + ld_g_size(a);
            var term = NONE;
            var fx = 0u;
            loop {
                if (!(x < xend && term == NONE)) {
                    break;
                }
                if (!fuel_step(fu, &fx, FS_DYN_TERM, FB_DYN_TERM)) {
                    break;
                }
                let xk = kind_of(ld_g_head(x));
                if (is_ty_kind(xk) || xk == K_CONST_ARG) {
                    term = x;
                }
                x = x + ld_g_size(x);
            }
            if (item != NONE && kid_w(term) != NONE) {
                push_kid_aux(k, w, kid_w(term), (2u << 28u) | item);
            }
        }
        a = a + ld_g_size(a);
    }
}

// A type path naming a trait `td` (last segment `seg`): a trait object without `dyn` (editions 2015 and 2018).
fn bare_trait_kids(
    c: KidCtx, w: u32, seg: u32, td: u32, k: ptr<function, Kids>, fu: ptr<function, TyFuel>
) -> vec4<u32> {
    var info = vec4<u32>(0u, 0u, 8u, 0u);
    if (seg == NONE || kind_of(ld_g_head(seg)) != K_PATH_SEG) {
        info.z = 3u;
        return info;
    }
    if ((flags_of(ld_g_head(seg)) & A_F_PAREN_ARGS) != 0u) {
        let kw = kid_w(seg);
        if (kw == NONE) {
            info.z = 3u;
            return info;
        }
        push_kid(k, w, kw);
        info.y = 1u;
    } else {
        let tn = ld4_g_d0(td).x;
        let own = ld4_g_ginfo(tn).x - 1u;
        let an = push_seg_args(c, k, w, seg, fu);
        if (an > own) {
            info.z = 1u;
            return info;
        }
        if (!push_defaults(c, k, w, tn, own, an, fu)) {
            info.z = 1u;
            return info;
        }
        info.y = own;
    }
    push_trait_bindings(c, k, w, seg, td, fu);
    return info;
}

fn path_kids(c: KidCtx, w: u32, node: u32, k: ptr<function, Kids>, fu: ptr<function, TyFuel>) -> vec4<u32> {
    var info = vec4<u32>(0u, 0u, 0u, 0u);
    let h = ld_g_head(node);
    let end = node + ld_g_size(node);
    let p = ld_g_ppos(node);
    if (p == NONE) {
        info.z = 3u;
        return info;
    }
    var res = ld_g_pres(p);
    let rest = ld_g_pflags(p) & PF_REST_MASK;
    var ch = node + 1u;
    let qself = (flags_of(h) & A_F_QSELF) != 0u;
    var qnode = NONE;
    var qkid = NONE;
    if (qself && ch < end) {
        qnode = ch;
        qkid = kid_w(ch);
        ch = ch + ld_g_size(ch);
    }
    var nseg = 0u;
    var s = ch;
    var f = 0u;
    loop {
        if (!(s < end)) {
            break;
        }
        if (!fuel_step(fu, &f, FS_NSEG, FB_NSEG)) {
            break;
        }
        nseg = nseg + 1u;
        s = s + ld_g_size(s);
    }
    var cls = res_class(res);
    var pay = res_payload(res);
    if (!qself && rest == 0u) {
        let seg = nth_seg(c, ch, end, nseg - 1u, fu);
        if (cls == RC_DEF && (ld4_g_d0(pay).y & 0xFFu) == DK_TRAIT) {
            return bare_trait_kids(c, w, seg, pay, k, fu);
        }
        if (seg != NONE) {
            info.x = push_seg_args(c, k, w, seg, fu);
        }
        if (cls == RC_SELF_TY_ALIAS) {
            let di = ld4_g_d0(pay);
            if ((di.y & 0xFFu) == DK_IMPL) {
                let kw = kid_w(impl_self_node(di.x, fu));
                if (kw == NONE) {
                    info.z = 1u;
                } else {
                    push_kid(k, w, kw);
                }
            }
        } else if (cls == RC_DEF) {
            let di = ld4_g_d0(pay);
            let dk = di.y & 0xFFu;
            let dn = di.x;
            if (dk == DK_STRUCT || dk == DK_UNION || dk == DK_ENUM) {
                let own = ld4_g_ginfo(dn).x;
                if (!push_defaults(c, k, w, dn, own, info.x, fu)) {
                    info.z = 1u;
                }
            } else if (dk == DK_TY_ALIAS) {
                let own = ld4_g_ginfo(dn).x;
                if (own != 0u) {
                    info.z = 7u;
                    if (info.x > own) {
                        info.z = 1u;
                    } else if (!push_defaults(c, k, w, dn, own, info.x, fu)) {
                        info.z = 1u;
                    }
                } else {
                    var ch2 = dn + 1u;
                    let e2 = dn + ld_g_size(dn);
                    var body = NONE;
                    var f2 = 0u;
                    loop {
                        if (!(ch2 < e2)) {
                            break;
                        }
                        if (!fuel_step(fu, &f2, FS_ALIAS_BODY, FB_ALIAS_BODY)) {
                            break;
                        }
                        if (is_ty_kind(kind_of(ld_g_head(ch2)))) {
                            body = ch2;
                        }
                        ch2 = ch2 + ld_g_size(ch2);
                    }
                    let kw = kid_w(body);
                    if (kw == NONE) {
                        info.z = 4u;
                    } else {
                        push_kid(k, w, kw);
                    }
                }
            }
        }
        return info;
    }
    // Type-relative and qualified paths: find the associated item and the bounds that lead to it.
    var hops: array<u32, 3>;
    var nh = 0u;
    var item = NONE;
    var mode = 0u;
    var an_t = 0u;
    var an_g = 0u;
    let name_seg = nth_seg(c, ch, end, nseg - 1u, fu);
    var name = NONE;
    if (name_seg != NONE) {
        name = ld_g_payload(name_seg);
    }
    var tdef = NONE;
    let uqself = qself && ld_g_payload(node) == 0u;
    if (uqself) {
        var qinner = qnode;
        var up = 0u;
        loop {
            if (!(up < 8u && qinner != NONE && kind_of(ld_g_head(qinner)) == K_TY_PAREN)) {
                break;
            }
            var c2 = qinner + 1u;
            let e2 = qinner + ld_g_size(qinner);
            var next = NONE;
            var f2 = 0u;
            loop {
                if (!(c2 < e2 && next == NONE)) {
                    break;
                }
                if (!fuel_step(fu, &f2, FS_KIDS_TY, FB_KIDS_TY)) {
                    break;
                }
                if (is_ty_kind(kind_of(ld_g_head(c2)))) {
                    next = c2;
                }
                c2 = c2 + ld_g_size(c2);
            }
            qinner = next;
            up = up + 1u;
        }
        if (qinner != NONE && kind_of(ld_g_head(qinner)) == K_TY_PATH &&
            (flags_of(ld_g_head(qinner)) & A_F_QSELF) == 0u) {
            let qp = ld_g_ppos(qinner);
            if (qp != NONE && (ld_g_pflags(qp) & PF_REST_MASK) == 0u) {
                res = ld_g_pres(qp);
                cls = res_class(res);
                pay = res_payload(res);
            }
        }
    }
    if (qself && !uqself) {
        if (qkid == NONE) {
            info.z = 3u;
            return info;
        }
        let ntrait = ld_g_payload(node);
        var nsel = 0u;
        if (ntrait != 0u) {
            nsel = ntrait - 1u;
        }
        let tseg = nth_seg(c, ch, end, nsel, fu);
        if (cls != RC_DEF || tseg == NONE) {
            info.z = 5u;
            return info;
        }
        push_kid(k, w, qkid);
        an_t = push_seg_args(c, k, w, tseg, fu);
        let di = ld4_g_d0(pay);
        let dk = di.y & 0xFFu;
        if (dk == DK_ASSOC_TY && rest == 0u) {
            item = pay;
            tdef = ld4_g_d0(pay).w;
            mode = 1u;
        } else if (dk == DK_TRAIT && rest == 1u) {
            tdef = pay;
            mode = 2u;
        } else {
            info.z = 5u;
            return info;
        }
        let tn = ld4_g_d0(tdef).x;
        let own_t = ld4_g_ginfo(tn).x - 1u;
        if (!push_defaults(c, k, w, tn, own_t, an_t, fu)) {
            info.z = 1u;
            return info;
        }
        if (mode == 2u) {
            let ar = find_assoc(tdef, name, c.sb, fu);
            if (ar.item == NONE) {
                info.z = 6u;
                return info;
            }
            item = ar.item;
            nh = ar.nh;
            if (nh > 0u) {
                hops[0] = ar.h0;
            }
            if (nh > 1u) {
                hops[1] = ar.h1;
            }
            if (nh > 2u) {
                hops[2] = ar.h2;
            }
            var i = 0u;
            loop {
                if (!(i < nh)) {
                    break;
                }
                push_kid(k, w, kid_w(hops[i]));
                i = i + 1u;
            }
        }
    } else {
        if (rest != 1u || (!uqself && nseg < 2u) || (uqself && nseg != 1u)) {
            info.z = 5u;
            return info;
        }
        var pb_cls = NONE;
        var pb_target = NONE;
        if (cls == RC_DEF && (ld4_g_d0(pay).y & 0xFFu) == DK_TY_PARAM) {
            pb_cls = RC_DEF;
            pb_target = ld4_g_d0(pay).x;
        } else if (cls == RC_SELF_TY_PARAM) {
            let ar = find_assoc(pay, name, c.sb, fu);
            if (ar.item != NONE) {
                item = ar.item;
                nh = ar.nh;
                if (nh > 0u) {
                    hops[0] = ar.h0;
                }
                if (nh > 1u) {
                    hops[1] = ar.h1;
                }
                if (nh > 2u) {
                    hops[2] = ar.h2;
                }
                mode = 4u;
                tdef = pay;
            } else {
                pb_cls = RC_SELF_TY_PARAM;
            }
        } else if (cls == RC_SELF_TY_ALIAS && (ld4_g_d0(pay).y & 0xFFu) == DK_IMPL) {
            let impl_ = ld4_g_d0(pay).x;
            if ((flags_of(ld_g_head(impl_)) & A_F_TRAIT) != 0u) {
                var tp = impl_ + 1u;
                let iend = impl_ + ld_g_size(impl_);
                var ft = 0u;
                loop {
                    if (!(tp < iend && !is_ty_kind(kind_of(ld_g_head(tp))))) {
                        break;
                    }
                    if (!fuel_step(fu, &ft, FS_IMPL_TRAIT, FB_IMPL_TRAIT)) {
                        break;
                    }
                    tp = tp + ld_g_size(tp);
                }
                var td = NONE;
                var kw = NONE;
                if (tp < iend) {
                    td = bound_trait(tp);
                    kw = kid_w(tp);
                }
                if (td != NONE && kw != NONE) {
                    let ar = find_assoc(td, name, c.sb, fu);
                    if (ar.item != NONE) {
                        item = ar.item;
                        nh = ar.nh;
                        if (nh > 0u) {
                            hops[0] = ar.h0;
                        }
                        if (nh > 1u) {
                            hops[1] = ar.h1;
                        }
                        if (nh > 2u) {
                            hops[2] = ar.h2;
                        }
                        mode = 5u;
                        push_kid(k, w, kw);
                    }
                }
            }
            if (item == NONE) {
                pb_cls = RC_SELF_TY_ALIAS;
                pb_target = pay;
            }
        } else {
            info.z = 5u;
            return info;
        }
        if (pb_cls != NONE) {
            let pb = find_param_bound(node, pb_cls, pb_target, name, c.sb, fu);
            let bw = kid_w(pb.bound);
            if (pb.bound == NONE || bw == NONE) {
                info.z = 6u;
                return info;
            }
            item = pb.item;
            nh = pb.nh;
            if (nh > 0u) {
                hops[0] = pb.h0;
            }
            if (nh > 1u) {
                hops[1] = pb.h1;
            }
            if (nh > 2u) {
                hops[2] = pb.h2;
            }
            mode = 3u;
            push_kid(k, w, bw);
        }
        var i = 0u;
        loop {
            if (!(i < nh)) {
                break;
            }
            push_kid(k, w, kid_w(hops[i]));
            i = i + 1u;
        }
    }
    if (name_seg != NONE) {
        an_g = push_seg_args(c, k, w, name_seg, fu);
    }
    info.x = an_t | (nh << 8u) | (an_g << 16u) | (mode << 28u);
    info.y = item;
    info.w = tdef;
    return info;
}

// Enumerates the kids of W node `w` (arena node `node`, op `op`).
fn enum_kids(
    c: KidCtx, w: u32, node: u32, op: u32, k: ptr<function, Kids>, fu: ptr<function, TyFuel>
) -> vec4<u32> {
    var info = vec4<u32>(0u, 0u, 0u, 0u);
    let h = ld_g_head(node);
    let end = node + ld_g_size(node);
    if (op == OP_PAREN || op == OP_REF || op == OP_PTR || op == OP_SLICE || op == OP_TUPLE || op == OP_FN_PTR) {
        var ch = node + 1u;
        var f = 0u;
        loop {
            if (!(ch < end)) {
                break;
            }
            if (!fuel_step(fu, &f, FS_KIDS_TY, FB_KIDS_TY)) {
                break;
            }
            let kw = kid_w(ch);
            if (kw != NONE && is_ty_kind(kind_of(ld_g_head(ch)))) {
                push_kid(k, w, kw);
            }
            ch = ch + ld_g_size(ch);
        }
        return info;
    }
    if (op == OP_PAREN_SEG) {
        var last = NONE;
        if (((h >> 16u) & A_F_HAS_RET) != 0u) {
            last = last_child(node, fu);
        }
        var ch = node + 1u;
        var f = 0u;
        loop {
            if (!(ch < end)) {
                break;
            }
            if (!fuel_step(fu, &f, FS_KIDS_PAREN_SEG, FB_KIDS_PAREN_SEG)) {
                break;
            }
            let kw = kid_w(ch);
            if (ch != last && kw != NONE && is_ty_kind(kind_of(ld_g_head(ch)))) {
                push_kid(k, w, kw);
            }
            ch = ch + ld_g_size(ch);
        }
        return info;
    }
    if (op == OP_ARRAY) {
        var ch = node + 1u;
        var f = 0u;
        loop {
            if (!(ch < end)) {
                break;
            }
            if (!fuel_step(fu, &f, FS_KIDS_ARRAY, FB_KIDS_ARRAY)) {
                break;
            }
            let ck = kind_of(ld_g_head(ch));
            let kw = kid_w(ch);
            if (kw != NONE && (is_ty_kind(ck) || ck == K_ARRAY_LEN)) {
                push_kid(k, w, kw);
            }
            ch = ch + ld_g_size(ch);
        }
        return info;
    }
    if (op == OP_PATH) {
        return path_kids(c, w, node, k, fu);
    }
    if (op == OP_DYN) {
        var ch = node + 1u;
        var f = 0u;
        loop {
            if (!(ch < end)) {
                break;
            }
            if (!fuel_step(fu, &f, FS_DYN_BOUNDS, FB_DYN_BOUNDS)) {
                break;
            }
            if (kind_of(ld_g_head(ch)) == K_TRAIT_BOUND) {
                let td = bound_trait(ch);
                let kw = kid_w(ch);
                if (td != NONE && kw != NONE) {
                    var au_bit = 0u;
                    let td_node = ld4_g_d0(td).x;
                    if ((flags_of(ld_g_head(td_node)) & A_F_AUTO) != 0u) {
                        au_bit = 1u << 27u;
                    }
                    push_kid_aux(k, w, kw, (1u << 28u) | au_bit | td);
                }
            }
            ch = ch + ld_g_size(ch);
        }
        ch = node + 1u;
        f = 0u;
        loop {
            if (!(ch < end)) {
                break;
            }
            if (!fuel_step(fu, &f, FS_DYN_BINDINGS, FB_DYN_BINDINGS)) {
                break;
            }
            var td = NONE;
            if (kind_of(ld_g_head(ch)) == K_TRAIT_BOUND) {
                td = bound_trait(ch);
            }
            var seg = NONE;
            if (td != NONE) {
                seg = last_child(ch, fu);
            }
            if (seg != NONE && kind_of(ld_g_head(seg)) == K_PATH_SEG) {
                push_trait_bindings(c, k, w, seg, td, fu);
            }
            ch = ch + ld_g_size(ch);
        }
        return info;
    }
    if (op == OP_TRAITREF || op == OP_BOUND) {
        let p = ld_g_ppos(node);
        var tdef = NONE;
        if (op == OP_BOUND) {
            tdef = bound_trait(node);
        } else if (p != NONE && res_class(ld_g_pres(p)) == RC_DEF) {
            tdef = res_payload(ld_g_pres(p));
        }
        if (tdef == NONE) {
            info.z = 3u;
            return info;
        }
        let par = ld_g_parent(node);
        var pk = 0u;
        if (par != NONE) {
            pk = kind_of(ld_g_head(par));
        }
        var self_kid = NONE;
        if (op == OP_TRAITREF) {
            if (par != NONE) {
                self_kid = kid_w(impl_self_node(par, fu));
            }
            info.w = 0u;
        } else if (pk == K_TYPE_PARAM) {
            info.w = 1u;
        } else if (pk == K_TRAIT) {
            info.w = 2u;
        } else if (pk == K_WHERE_TYPE) {
            var x = par + 1u;
            let xend = par + ld_g_size(par);
            var f = 0u;
            loop {
                if (!(x < xend && !is_ty_kind(kind_of(ld_g_head(x))))) {
                    break;
                }
                if (!fuel_step(fu, &f, FS_BOUND_SELF, FB_BOUND_SELF)) {
                    break;
                }
                x = x + ld_g_size(x);
            }
            var xn = NONE;
            if (x < xend) {
                xn = x;
            }
            self_kid = kid_w(xn);
        } else if (pk == K_TYPE_ALIAS || pk == K_TY_IMPL) {
            self_kid = kid_w(par);
        } else {
            info.w = 4u;
        }
        if (info.w == 0u) {
            if (self_kid == NONE) {
                info.z = 3u;
                return info;
            }
            push_kid(k, w, self_kid);
        }
        info.x = (*k).n;
        let seg = last_child(node, fu);
        if (seg == NONE || kind_of(ld_g_head(seg)) != K_PATH_SEG) {
            info.z = 3u;
            return info;
        }
        if ((flags_of(ld_g_head(seg)) & A_F_PAREN_ARGS) != 0u) {
            let kw = kid_w(seg);
            if (kw == NONE) {
                info.z = 3u;
                return info;
            }
            push_kid(k, w, kw);
            info.y = 1u;
        } else {
            info.y = push_seg_args(c, k, w, seg, fu);
        }
        let tn = ld4_g_d0(tdef).x;
        let own = ld4_g_ginfo(tn).x - 1u;
        if (!push_defaults(c, k, w, tn, own, info.y, fu)) {
            info.z = 1u;
        }
        return info;
    }
    if (op == OP_SELF_PARAM) {
        if ((flags_of(h) & A_F_TYPED) != 0u) {
            var ch = node + 1u;
            var f = 0u;
            loop {
                if (!(ch < end)) {
                    break;
                }
                if (!fuel_step(fu, &f, FS_SELF_TYPED, FB_SELF_TYPED)) {
                    break;
                }
                let kw = kid_w(ch);
                if (kw != NONE && is_ty_kind(kind_of(ld_g_head(ch)))) {
                    push_kid(k, w, kw);
                }
                ch = ch + ld_g_size(ch);
            }
        } else {
            var fn_ = ld_g_parent(node);
            if (fn_ != NONE) {
                fn_ = ld_g_parent(fn_);
            }
            var il = NONE;
            if (fn_ != NONE) {
                il = ld_g_parent(fn_);
            }
            var own = NONE;
            if (il != NONE) {
                own = ld_g_parent(il);
            }
            if (own != NONE && kind_of(ld_g_head(own)) == K_IMPL) {
                let kw = kid_w(impl_self_node(own, fu));
                if (kw == NONE) {
                    info.z = 1u;
                } else {
                    push_kid(k, w, kw);
                }
            } else {
                info.y = 1u;
            }
        }
        return info;
    }
    if (op == OP_SIG) {
        var ch = node + 1u;
        var fp = 0u;
        loop {
            if (!(ch < end)) {
                break;
            }
            if (!fuel_step(fu, &fp, FS_SIG_PARAMS, FB_SIG_PARAMS)) {
                break;
            }
            let ck = kind_of(ld_g_head(ch));
            if (ck == K_SELF_PARAM) {
                let kw = kid_w(ch);
                if (kw != NONE) {
                    push_kid(k, w, kw);
                    info.x = info.x + 1u;
                }
            } else if (ck == K_PARAM) {
                if ((flags_of(ld_g_head(ch)) & A_F_VARIADIC) == 0u) {
                    let kw = kid_w(last_child(ch, fu));
                    if (kw != NONE) {
                        push_kid(k, w, kw);
                        info.x = info.x + 1u;
                    } else {
                        info.z = 1u;
                    }
                }
            }
            ch = ch + ld_g_size(ch);
        }
        let f = ld_g_parent(node);
        if (f != NONE && kind_of(ld_g_head(f)) == K_FN && (flags_of(ld_g_head(f)) & A_F_HAS_RET) != 0u) {
            let fend = f + ld_g_size(f);
            var rc = node + ld_g_size(node);
            var rt = NONE;
            var fr = 0u;
            loop {
                if (!(rc < fend)) {
                    break;
                }
                if (!fuel_step(fu, &fr, FS_SIG_RET, FB_SIG_RET)) {
                    break;
                }
                if (is_ty_kind(kind_of(ld_g_head(rc)))) {
                    rt = rc;
                    break;
                }
                rc = rc + ld_g_size(rc);
            }
            let kw = kid_w(rt);
            if (kw != NONE) {
                push_kid(k, w, kw);
                info.y = 1u;
            } else {
                info.z = 1u;
            }
        }
        return info;
    }
    return info;
}

//=== ty_kids_count
@group(0) @binding(0) var<storage, read> g_head: array<u32>;
@group(0) @binding(1) var<storage, read> g_parent: array<u32>;
@group(0) @binding(2) var<storage, read> g_size: array<u32>;
@group(0) @binding(3) var<storage, read> g_payload: array<u32>;
@group(0) @binding(4) var<storage, read> g_wpos: array<u32>;
@group(0) @binding(5) var<storage, read> g_ppos: array<u32>;
@group(0) @binding(6) var<storage, read> g_pres: array<u32>;
@group(0) @binding(7) var<storage, read> g_pflags: array<u32>;
@group(0) @binding(8) var<storage, read> g_ginfo: array<u32>;  // vec4
@group(0) @binding(9) var<storage, read> g_ekey: array<u32>;  // vec2
@group(0) @binding(10) var<storage, read> g_eval: array<u32>;
@group(0) @binding(11) var<storage, read> g_seg: array<u32>;  // vec2
@group(0) @binding(12) var<storage, read> g_d1: array<u32>;  // vec4
@group(0) @binding(13) var<storage, read> g_d0: array<u32>;  // vec4
@group(0) @binding(14) var<storage, read> g_sb: array<u32>;
@group(0) @binding(15) var<storage, read_write> g_wrec: array<u32>;  // vec4
@group(0) @binding(16) var<storage, read_write> g_winfo: array<u32>;  // vec4
@group(0) @binding(17) var<storage, read_write> g_kcount: array<u32>;
@group(0) @binding(18) var<storage, read> g_n: array<u32>;
@group(0) @binding(19) var<storage, read_write> g_wkaux: array<u32>;
@group(0) @binding(20) var<storage, read_write> g_wkids: array<u32>;
@group(0) @binding(21) var<storage, read> g_sym_output: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ty_kids_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = gid.x;
    if (w >= ld_g_n(0)) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ty_kids_count, TY_CAP_ty_kids_count);
    let c = KidCtx(ld_g_sym_output(0), ld_g_sb(0));
    let r = ld4_g_wrec(w);
    var k = Kids(0u, 0u, 0u, 0u);
    let info = enum_kids(c, w, r.x, r.w, &k, &fu);
    st4_g_winfo(w, info);
    st4_g_wrec(w, vec4<u32>(r.x, r.y, k.n, r.w));
    var pad = 0u;
    if (r.w == OP_PATH) {
        pad = shorthand_pad(info, k.n);
    }
    st_g_kcount(w, k.n + pad);
}

//=== ty_kids_emit
@group(0) @binding(0) var<storage, read> g_head: array<u32>;
@group(0) @binding(1) var<storage, read> g_parent: array<u32>;
@group(0) @binding(2) var<storage, read> g_size: array<u32>;
@group(0) @binding(3) var<storage, read> g_payload: array<u32>;
@group(0) @binding(4) var<storage, read> g_wpos: array<u32>;
@group(0) @binding(5) var<storage, read> g_ppos: array<u32>;
@group(0) @binding(6) var<storage, read> g_pres: array<u32>;
@group(0) @binding(7) var<storage, read> g_pflags: array<u32>;
@group(0) @binding(8) var<storage, read> g_ginfo: array<u32>;  // vec4
@group(0) @binding(9) var<storage, read> g_ekey: array<u32>;  // vec2
@group(0) @binding(10) var<storage, read> g_eval: array<u32>;
@group(0) @binding(11) var<storage, read> g_seg: array<u32>;  // vec2
@group(0) @binding(12) var<storage, read> g_d1: array<u32>;  // vec4
@group(0) @binding(13) var<storage, read> g_d0: array<u32>;  // vec4
@group(0) @binding(14) var<storage, read> g_sb: array<u32>;
@group(0) @binding(15) var<storage, read_write> g_wrec: array<u32>;  // vec4
@group(0) @binding(16) var<storage, read> g_koff: array<u32>;
@group(0) @binding(17) var<storage, read_write> g_wkids: array<u32>;
@group(0) @binding(18) var<storage, read> g_n: array<u32>;
@group(0) @binding(19) var<storage, read> g_kcap: array<u32>;
@group(0) @binding(20) var<storage, read_write> g_wkaux: array<u32>;
@group(0) @binding(21) var<storage, read> g_sym_output: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ty_kids_emit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = gid.x;
    if (w >= ld_g_n(0)) {
        return;
    }
    let r = ld4_g_wrec(w);
    let k0 = ld_g_koff(w);
    st4_g_wrec(w, vec4<u32>(r.x, k0, r.z, r.w));
    if (r.z == 0u) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ty_kids_emit, TY_CAP_ty_kids_emit);
    let c = KidCtx(ld_g_sym_output(0), ld_g_sb(0));
    var k = Kids(k0, 0u, 1u, ld_g_kcap(0));
    let _info = enum_kids(c, w, r.x, r.w, &k, &fu);
}
