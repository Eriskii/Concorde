// Path resolution helpers over the lookup tables and the d0/d1 bindings.
fn generics_lookup(n_defs: u32, def: u32, ns: u32, name: u32, ovf: ptr<function, RFuel>) -> u32 {
    let g = find_child(ld4_d0(def).x, K_GENERICS, ovf);
    if (g == NONE) { return 0u; }
    let end = g + ld_size(g);
    var f = 0u;
    for (var c = g + 1u; c < end; c = c + ld_size(c)) {
        f = f + 1u;
        if (!rtake(ovf, f > FUEL_KIDS)) { break; }
        let k = kind_of(ld_head(c));
        if (((k == K_TYPE_PARAM && ns == NS_TYPE) || (k == K_CONST_PARAM && ns == NS_VALUE))
            && ld_payload(c) == name) {
            let d = def_of_node0(n_defs, c, ovf);
            if (d != NONE) { return res_make(RC_DEF, d); }
        }
    }
    return 0u;
}

fn has_generics(dk: u32) -> bool {
    if (dk == DK_FN || dk == DK_ASSOC_FN || dk == DK_STRUCT || dk == DK_UNION || dk == DK_ENUM
        || dk == DK_TRAIT || dk == DK_TRAIT_ALIAS || dk == DK_TY_ALIAS || dk == DK_ASSOC_TY
        || dk == DK_IMPL || dk == DK_CONST || dk == DK_ASSOC_CONST) {
        return true;
    }
    return false;
}

fn self_res(d: u32, ovf: ptr<function, RFuel>) -> u32 {
    var x = d;
    var f = 0u;
    while (x != NONE) {
        f = f + 1u;
        if (!rtake(ovf, f > FUEL_DEFS)) { return 0u; }
        let k = def_kind_of(ld4_d0(x).y);
        if (k == DK_MOD) { return 0u; }
        if (k == DK_IMPL || k == DK_STRUCT || k == DK_ENUM || k == DK_UNION) {
            return res_make(RC_SELF_TY_ALIAS, x);
        }
        if (k == DK_TRAIT || k == DK_TRAIT_ALIAS) { return res_make(RC_SELF_TY_PARAM, x); }
        x = ld4_d0(x).w;
    }
    return 0u;
}

fn first_named(n_defs: u32, d: u32, m: u32, cr: u32, w: u32, ns0: u32, ns_last: u32, n: u32,
               flags: ptr<function, u32>, ovf: ptr<function, RFuel>) -> u32 {
    let none3 = vec3<u32>(NONE, NONE, NONE);
    var res = 0u;
    var x = d;
    var f = 0u;
    while (res == 0u && x != NONE) {
        f = f + 1u;
        if (!rtake(ovf, f > FUEL_DEFS)) { break; }
        let k = def_kind_of(ld4_d0(x).y);
        if (k == DK_MOD) { break; }
        if (has_generics(k)) {
            let second = n == 1u && ns_last == NS_TYPE;
            for (var t = 0u; t < 2u && res == 0u; t = t + 1u) {
                if (t == 1u && !second) { break; }
                var nsg = ns0;
                if (t == 1u) { nsg = NS_VALUE; }
                res = generics_lookup(n_defs, x, nsg, w, ovf);
            }
        }
        x = ld4_d0(x).w;
    }
    if (res == 0u) {
        for (var t = 0u; t < 2u; t = t + 1u) {
            if (t == 1u && !(res == 0u && n == 1u && ns_last == NS_TYPE)) { break; }
            var ns_try = ns0;
            if (t == 1u) { ns_try = NS_VALUE; }
            let r = lex_lookup(m, cr, ns_try, w, NONE, none3, ovf);
            if (r.status == LK_FOUND) {
                res = r.res;
                if (t == 0u && (r.flags & 1u) != 0u) { *flags = *flags | PF_AMBIGUOUS; }
            }
        }
    }
    return res;
}

fn resolve_tail(sw: ptr<function, array<u32, 16>>, n: u32, i0: u32, res0: u32, cur0: u32,
                m: u32, ns_last: u32, flags: u32, ovf: ptr<function, RFuel>) -> PathOut {
    var o: PathOut;
    o.res = 0u;
    o.rest = 0u;
    o.flags = flags;
    var res = res0;
    var cur = cur0;
    var i = i0;
    let none3 = vec3<u32>(NONE, NONE, NONE);
    if (cur == NONE && res_class(res) == RC_DEF) { cur = ld4_d1(res_payload(res)).y; }
    while (i < n) {
        if (cur == NONE) { o.rest = n - i; break; }
        let wi = (*sw)[i];
        if (wi >= SEG_SPECIAL) {
            res = res_make(RC_ERR, 0u);
            o.flags = o.flags | PF_UNRESOLVED;
            o.rest = n - i;
            break;
        }
        let ns_i = select(NS_TYPE, ns_last, i + 1u == n);
        let r = look_in(cur, ns_i, wi, NONE, none3, m, ovf);
        if (r.status != LK_FOUND) {
            if (ld4_cinfo(cur).z == DK_ENUM) { o.rest = n - i; break; }
            res = res_make(RC_ERR, 0u);
            o.flags = o.flags | PF_UNRESOLVED;
            o.rest = n - i;
            break;
        }
        if (!vis_accessible(r.vis, m, ovf)) { o.flags = o.flags | PF_PRIVATE; }
        if ((r.flags & 1u) != 0u) { o.flags = o.flags | PF_AMBIGUOUS; }
        res = r.res;
        if (res_class(res) == RC_DEF) { cur = ld4_d1(res_payload(res)).y; } else { cur = NONE; }
        i = i + 1u;
    }
    var to_mod = false;
    if (o.rest == 0u && res_class(res) == RC_DEF) {
        if (def_kind_of(ld4_d0(res_payload(res)).y) == DK_MOD) { to_mod = true; }
    }
    let failed = (o.flags & PF_UNRESOLVED) != 0u;
    let sw0 = (*sw)[0];
    if (sw0 < SEG_SPECIAL && ((to_mod && ns_last == NS_TYPE) || (failed && (ns_last == NS_TYPE || n > 1u)))) {
        let pr = prim_of(sw0);
        if (pr != 0u) {
            res = pr;
            o.rest = n - 1u;
            o.flags = o.flags & (0xFFFFFFFFu ^ PF_UNRESOLVED);
        }
    }
    o.res = res;
    return o;
}

fn resolve_segs_core(n_defs: u32, d: u32, m: u32, cr: u32, sw: ptr<function, array<u32, 16>>,
                n: u32, ns_last: u32, ed_idx: u32, ovf: ptr<function, RFuel>) -> PathOut {
    var o: PathOut;
    o.res = 0u;
    o.rest = 0u;
    o.flags = 0u;
    if (n == 0u) {
        o.res = res_make(RC_ERR, 0u);
        o.flags = PF_UNRESOLVED;
        return o;
    }
    var i = 0u;
    var res = 0u;
    var cur = NONE;
    let w = (*sw)[0];
    if (w == SEG_SELF_TY) {
        res = self_res(d, ovf);
        if (n == 1u && ns_last == NS_VALUE && res_class(res) == RC_SELF_TY_ALIAS) {
            res = res_make(RC_SELF_CTOR, res_payload(res));
        }
        i = 1u;
    } else if (w == SEG_ROOT) {
        if (n < 2u) {
            o.res = res_make(RC_ERR, 0u);
            o.flags = PF_UNRESOLVED;
            o.rest = n;
            return o;
        }
        var c2 = cr;
        if (ed_idx != 0u) { c2 = ext_find(cr, (*sw)[1], ovf); }
        if (c2 == NONE || (*sw)[1] >= SEG_SPECIAL) {
            o.res = res_make(RC_ERR, 0u);
            o.flags = PF_UNRESOLVED;
            o.rest = n - 1u;
            return o;
        }
        if (ed_idx == 0u) {
            i = 1u;
            res = res_make(RC_DEF, ld_croot_def(c2));
            cur = ld_croot(c2);
        } else {
            i = 2u;
            res = res_make(RC_DEF, ld_croot_def(c2));
            cur = ld_croot(c2);
        }
    } else if (w == SEG_CRATE || (w & 0xFF000000u) == SEG_DOLLAR) {
        var k = cr;
        if (w != SEG_CRATE) { k = w & 0xFFFFFFu; }
        res = res_make(RC_DEF, ld_croot_def(k));
        cur = ld_croot(k);
        i = 1u;
    } else if (w == SEG_SELF_MOD || w == SEG_SUPER) {
        cur = m;
        var k = 0u;
        while (k < n && ((*sw)[k] == SEG_SELF_MOD || (*sw)[k] == SEG_SUPER)) {
            if ((*sw)[k] == SEG_SUPER) {
                let p = ld4_cinfo(cur).y;
                if (p == NONE) {
                    o.res = res_make(RC_ERR, 0u);
                    o.flags = PF_UNRESOLVED;
                    o.rest = n - k;
                    return o;
                }
                cur = p;
            }
            k = k + 1u;
        }
        i = k;
        res = res_make(RC_DEF, ld4_cinfo(cur).x);
    } else {
        if (w >= SEG_SPECIAL) {
            o.res = res_make(RC_ERR, 0u);
            o.flags = PF_UNRESOLVED;
            o.rest = n;
            return o;
        }
        let ns0 = select(NS_TYPE, ns_last, n == 1u);
        var fl = o.flags;
        res = first_named(n_defs, d, m, cr, w, ns0, ns_last, n, &fl, ovf);
        o.flags = fl;
        if (res == 0u) {
            o.res = res_make(RC_ERR, 0u);
            o.flags = o.flags | PF_UNRESOLVED;
            o.rest = n;
            return o;
        }
        i = 1u;
    }
    if (res == 0u) {
        o.res = res_make(RC_ERR, 0u);
        o.flags = o.flags | PF_UNRESOLVED;
        o.rest = n - i;
        return o;
    }
    return resolve_tail(sw, n, i, res, cur, m, ns_last, o.flags, ovf);
}

fn resolve_segs(n_defs: u32, d: u32, m: u32, cr: u32, sw: ptr<function, array<u32, 16>>,
                n: u32, ns_last: u32, ed_idx: u32, ovf: ptr<function, RFuel>) -> PathOut {
    return resolve_segs_core(n_defs, d, m, cr, sw, n, ns_last, ed_idx, ovf);
}

fn qself_finish(o0: PathOut, sw: ptr<function, array<u32, 16>>, n: u32, nt: u32,
                ns_last: u32, m: u32, ovf: ptr<function, RFuel>) -> PathOut {
    var o = o0;
    o.rest = o.rest + (n - nt);
    if (o.rest == 1u && res_class(o.res) == RC_DEF) {
        let tc = ld4_d1(res_payload(o.res)).y;
        if (tc != NONE && ld4_cinfo(tc).z == DK_TRAIT && nt < n && (*sw)[nt] < SEG_SPECIAL) {
            let r = look_in(tc, ns_last, (*sw)[nt], NONE, vec3<u32>(NONE, NONE, NONE), m, ovf);
            if (r.status == LK_FOUND) {
                o.res = r.res;
                o.rest = 0u;
            }
        }
    }
    o.flags = o.flags | PF_QSELF;
    return o;
}

fn resolve_qself_mode(n_defs: u32, d: u32, m: u32, cr: u32, sw: ptr<function, array<u32, 16>>,
                      n: u32, nt: u32, ns_last: u32, ed_idx: u32, qself_flag: u32,
                      ovf: ptr<function, RFuel>) -> PathOut {
    var o: PathOut;
    o.res = 0u;
    o.rest = n;
    o.flags = 0u;
    if (qself_flag != 0u && !(nt != 0u && nt <= n)) {
        o.flags = PF_QSELF;
        return o;
    }
    var cn = n;
    var cns = ns_last;
    if (qself_flag != 0u) {
        cn = nt;
        cns = NS_TYPE;
    }
    let tp = resolve_segs_core(n_defs, d, m, cr, sw, cn, cns, ed_idx, ovf);
    if (qself_flag == 0u) { return tp; }
    return qself_finish(tp, sw, n, nt, ns_last, m, ovf);
}

fn resolve_qself(n_defs: u32, d: u32, m: u32, cr: u32, sw: ptr<function, array<u32, 16>>,
                 n: u32, nt: u32, ns_last: u32, ed_idx: u32, ovf: ptr<function, RFuel>) -> PathOut {
    return resolve_qself_mode(n_defs, d, m, cr, sw, n, nt, ns_last, ed_idx, 1u, ovf);
}
