// The scope lookups of the body resolver (`scope.metal`).
const BS_TYPE: u32 = 1u;
const BS_VAL: u32 = 2u;
const BS_EXT: u32 = 4u;
const BS_USE_EXPL: u32 = 8u;
const BS_USE_GLOB: u32 = 16u;
const BS_ALL: u32 = 31u;

fn is_type_item(k: u32) -> bool {
    return k == K_STRUCT || k == K_UNION || k == K_ENUM || k == K_TRAIT || k == K_TYPE_ALIAS || k == K_MOD;
}

fn foreign_item(eb: u32, name: u32, ns: u32, n_defs: u32, ovf: ptr<function, RFuel>) -> u32 {
    let end = eb + ld_size(eb);
    var f = 0u;
    for (var l = eb + 1u; l < end; l = l + ld_size(l)) {
        f = f + 1u;
        if (!rtake(ovf, f > FUEL_KIDS)) { break; }
        if (kind_of(ld_head(l)) != K_ITEM_LIST) { continue; }
        let lend = l + ld_size(l);
        var fi = 0u;
        for (var c = l + 1u; c < lend; c = c + ld_size(c)) {
            fi = fi + 1u;
            if (!rtake(ovf, fi > FUEL_KIDS)) { break; }
            let k = kind_of(ld_head(c));
            var ok = false;
            if (ns == NS_VALUE) { ok = k == K_FN || k == K_STATIC; }
            else { ok = ns == NS_TYPE && k == K_TYPE_ALIAS; }
            if (ok && ld_payload(c) == name) {
                let d = def_of_node0(n_defs, c, ovf);
                if (d != NONE) { return res_make(RC_DEF, d); }
            }
        }
    }
    return 0u;
}

fn block_item(blk: u32, name: u32, ns: u32, n_defs: u32, ovf: ptr<function, RFuel>) -> u32 {
    let end = blk + ld_size(blk);
    var f = 0u;
    for (var c = blk + 1u; c < end; c = c + ld_size(c)) {
        f = f + 1u;
        if (!rtake(ovf, f > FUEL_KIDS)) { break; }
        let h = ld_head(c);
        if (kind_of(h) == K_EXTERN_BLOCK) {
            let r = foreign_item(c, name, ns, n_defs, ovf);
            if (r != 0u) { return r; }
            continue;
        }
        if (ld_payload(c) != name) { continue; }
        let k = kind_of(h);
        var ok = false;
        if (ns == NS_TYPE) { ok = is_type_item(k); }
        else if (ns == NS_VALUE) {
            ok = (k == K_FN || k == K_CONST || k == K_STATIC)
                || ((k == K_STRUCT) && (flags_of(h) & A_F_NAMED) == 0u);
        }
        if (ok) {
            let d = def_of_node0(n_defs, c, ovf);
            if (d != NONE) { return res_make(RC_DEF, d); }
        }
    }
    return 0u;
}

fn block_extern_crate(blk: u32, name: u32, cr: u32, ovf: ptr<function, RFuel>) -> u32 {
    let end = blk + ld_size(blk);
    var f = 0u;
    var r = 0u;
    var outs = false;
    for (var c = blk + 1u; c < end && !outs; c = c + ld_size(c)) {
        f = f + 1u;
        if (!rtake(ovf, f > FUEL_KIDS)) { break; }
        if (kind_of(ld_head(c)) != K_EXTERN_CRATE) { continue; }
        var own = ld_payload(c);
        let end2 = c + ld_size(c);
        for (var g = c + 1u; g < end2; g = g + ld_size(g)) {
            f = f + 1u;
            if (!rtake(ovf, f > FUEL_KIDS)) {
                outs = true;
                break;
            }
            if (kind_of(ld_head(g)) == K_NAME) { own = ld_payload(g); }
        }
        if (outs) { break; }
        if (own != name) { continue; }
        let src = ld_payload(c);
        var tgt = NONE;
        if (src == SYM_SELF_LOWER) { tgt = cr; } else { tgt = ext_find(cr, src, ovf); }
        if (tgt != NONE) { r = res_make(RC_DEF, ld_croot_def(tgt)); }
        break;
    }
    return r;
}

fn block_scope_mask(blk: u32, ovf: ptr<function, RFuel>) -> u32 {
    let end = blk + ld_size(blk);
    var f = 0u;
    var mask = 0u;
    for (var c = blk + 1u; c < end; c = c + ld_size(c)) {
        f = f + 1u;
        if (!rtake(ovf, f > FUEL_KIDS)) {
            mask = BS_ALL;
            break;
        }
        let h = ld_head(c);
        let k = kind_of(h);
        if (k == K_EXTERN_BLOCK) {
            mask = mask | BS_TYPE | BS_VAL;
        } else if (k == K_EXTERN_CRATE) {
            mask = mask | BS_EXT;
        } else if (k == K_USE) {
            if ((mask & (BS_USE_EXPL | BS_USE_GLOB)) != (BS_USE_EXPL | BS_USE_GLOB)) {
                let uend = c + ld_size(c);
                var fi = 0u;
                for (var lf = c + 1u; lf < uend; lf = lf + 1u) {
                    fi = fi + 1u;
                    if (!rtake(ovf, fi > FUEL_KIDS)) {
                        mask = mask | BS_USE_EXPL | BS_USE_GLOB;
                        break;
                    }
                    let lh = ld_head(lf);
                    if (kind_of(lh) != K_USE_TREE) { continue; }
                    let fl = flags_of(lh);
                    if ((fl & A_F_GROUP) != 0u) { continue; }
                    if ((fl & A_F_GLOB) != 0u) { mask = mask | BS_USE_GLOB; }
                    else { mask = mask | BS_USE_EXPL; }
                    if ((mask & (BS_USE_EXPL | BS_USE_GLOB)) == (BS_USE_EXPL | BS_USE_GLOB)) { break; }
                }
            }
        } else {
            if (is_type_item(k)) { mask = mask | BS_TYPE; }
            if (k == K_FN || k == K_CONST || k == K_STATIC
                || (k == K_STRUCT && (flags_of(h) & A_F_NAMED) == 0u)) {
                mask = mask | BS_VAL;
            }
        }
        if (mask == BS_ALL) { break; }
    }
    return mask;
}

fn use_words(lf: u32, cr: u32, sw: ptr<function, array<u32, 16>>, ovf: ptr<function, RFuel>) -> u32 {
    var chain: array<u32, 16>;
    var use_node = 0u;
    let depth = tree_chain(lf, &chain, &use_node);
    for (var q = 0u; q < PATH_MAX_SEGS; q = q + 1u) { (*sw)[q] = 0u; }
    var cnt = 0u;
    let top = chain[depth - 1u];
    if ((flags_of(ld_head(top)) & A_F_GLOBAL) != 0u) {
        (*sw)[cnt] = SEG_ROOT;
        cnt = cnt + 1u;
    }
    let hy = p_has_hyg();
    for (var ci = depth; ci > 0u; ci = ci - 1u) {
        let tn = chain[ci - 1u];
        let nsg = tree_segs(tn, ovf);
        var s = tn + 1u;
        var q = 0u;
        while (q < nsg && cnt < PATH_MAX_SEGS) {
            (*sw)[cnt] = seg_word(cr, s, hy);
            cnt = cnt + 1u;
            q = q + 1u;
            s = s + ld_size(s);
        }
    }
    if (cnt >= 2u && (*sw)[cnt - 1u] == SEG_SELF_MOD && (flags_of(ld_head(lf)) & A_F_GLOB) == 0u) {
        cnt = cnt - 1u;
    }
    return cnt;
}

fn resolve_block_use_segs(n_defs: u32, blocks: ptr<function, array<vec2<u32>, 16>>, nb: u32, d: u32,
                           m: u32, cr: u32, sw: ptr<function, array<u32, 16>>, cnt: u32, skip_lf: u32,
                           ns_last: u32, ed: u32, ovf: ptr<function, RFuel>) -> PathOut {
    var cur: array<u32, 16>;
    for (var q = 0u; q < PATH_MAX_SEGS; q = q + 1u) { cur[q] = 0u; }
    var n = cnt;
    if (n > PATH_MAX_SEGS) { n = PATH_MAX_SEGS; }
    for (var q = 0u; q < n; q = q + 1u) { cur[q] = (*sw)[q]; }
    var cur_nb = nb;
    var skip = skip_lf;
    var expanded = false;
    for (var hop = 0u; hop < 4u; hop = hop + 1u) {
        if (n == 0u || cur[0] >= SEG_SPECIAL) { break; }
        let ns0 = select(NS_TYPE, ns_last, n == 1u);
        let need_item = select(BS_VAL, BS_TYPE, ns0 == NS_TYPE);
        var first = 0u;
        for (var q = cur_nb; q > 0u && first == 0u; q = q - 1u) {
            let blk = (*blocks)[q - 1u].x;
            let bm = (*blocks)[q - 1u].y;
            if ((bm & need_item) != 0u) { first = block_item(blk, cur[0], ns0, n_defs, ovf); }
            if (first == 0u && ns0 == NS_TYPE && (bm & BS_EXT) != 0u) {
                first = block_extern_crate(blk, cur[0], cr, ovf);
            }
        }
        if (first != 0u) {
            let p = resolve_tail(&cur, n, 1u, first, NONE, m, ns_last, 0u, ovf);
            if (!expanded || (p.res != 0u && res_class(p.res) != RC_ERR && (p.flags & PF_UNRESOLVED) == 0u)) {
                return p;
            }
            break;
        }
        var found_use = false;
        for (var q = cur_nb; q > 0u && !found_use; q = q - 1u) {
            if (((*blocks)[q - 1u].y & BS_USE_EXPL) == 0u) { continue; }
            let blk = (*blocks)[q - 1u].x;
            let end = blk + ld_size(blk);
            var fo = 0u;
            var c = blk + 1u;
            while (c < end && !found_use) {
                fo = fo + 1u;
                if (!rtake(ovf, fo > FUEL_KIDS)) { break; }
                if (kind_of(ld_head(c)) == K_USE) {
                    let uend = c + ld_size(c);
                    var fi = 0u;
                    var lf2 = c + 1u;
                    while (lf2 < uend) {
                        fi = fi + 1u;
                        if (!rtake(ovf, fi > FUEL_KIDS)) { break; }
                        if (lf2 == skip) { lf2 = lf2 + 1u; continue; }
                        let lh = ld_head(lf2);
                        if (kind_of(lh) == K_USE_TREE && (flags_of(lh) & (A_F_GROUP | A_F_GLOB)) == 0u) {
                            let alv = ld_payload(lf2);
                            if (!(alv == SYM_UNDERSCORE || (alv != NONE && alv != cur[0]))) {
                                var sw2: array<u32, 16>;
                                let cnt2 = use_words(lf2, cr, &sw2, ovf);
                                if (cnt2 != 0u) {
                                    let bound = select(sw2[cnt2 - 1u], alv, alv != NONE);
                                    if (bound == cur[0] && !(cnt2 == 1u && sw2[0] == cur[0])
                                        && cnt2 + n - 1u <= PATH_MAX_SEGS) {
                                        let shift = cnt2 - 1u;
                                        for (var j = n; j > 1u; j = j - 1u) {
                                            cur[j - 1u + shift] = cur[j - 1u];
                                        }
                                        for (var j = 0u; j < cnt2; j = j + 1u) { cur[j] = sw2[j]; }
                                        n = cnt2 + n - 1u;
                                        cur_nb = q;
                                        skip = lf2;
                                        expanded = true;
                                        found_use = true;
                                    }
                                }
                            }
                        }
                        lf2 = lf2 + 1u;
                    }
                }
                c = c + ld_size(c);
            }
        }
        if (!found_use) { break; }
    }
    var p: PathOut;
    var chosen: array<u32, 16>;
    for (var attempt = 0u; attempt < 2u; attempt = attempt + 1u) {
        var cn = n;
        if (attempt == 0u) {
            for (var q = 0u; q < PATH_MAX_SEGS; q = q + 1u) { chosen[q] = cur[q]; }
        } else {
            if (!(expanded && (p.res == 0u || res_class(p.res) == RC_ERR
                               || (p.flags & PF_UNRESOLVED) != 0u))) { break; }
            for (var q = 0u; q < PATH_MAX_SEGS; q = q + 1u) { chosen[q] = (*sw)[q]; }
            cn = cnt;
        }
        p = resolve_segs(n_defs, d, m, cr, &chosen, cn, ns_last, ed, ovf);
        if (attempt == 1u || !expanded) { break; }
    }
    return p;
}

fn use_leaf_res(n_defs: u32, lf: u32, blocks: ptr<function, array<vec2<u32>, 16>>, nb: u32, d: u32,
                m: u32, cr: u32, ed: u32, ovf: ptr<function, RFuel>) -> PathOut {
    var sw: array<u32, 16>;
    let cnt = use_words(lf, cr, &sw, ovf);
    if (cnt == 0u) {
        var p0: PathOut;
        p0.res = 0u;
        p0.rest = 0u;
        p0.flags = PF_UNRESOLVED;
        return p0;
    }
    var p: PathOut;
    for (var t = 0u; t < 2u; t = t + 1u) {
        if (t == 1u && ((flags_of(ld_head(lf)) & A_F_GLOB) != 0u
                        || (p.res != 0u && res_class(p.res) != RC_ERR))) { break; }
        var nsl = NS_TYPE;
        if (t == 1u) { nsl = NS_VALUE; }
        p = resolve_block_use_segs(n_defs, blocks, nb, d, m, cr, &sw, cnt, lf, nsl, ed, ovf);
    }
    return p;
}

fn block_use(n_defs: u32, blocks: ptr<function, array<vec2<u32>, 16>>, nb: u32, name: u32, ns: u32,
             glob: bool, d: u32, m: u32, cr: u32, ed: u32, ovf: ptr<function, RFuel>) -> u32 {
    if (nb == 0u) { return 0u; }
    let blk = (*blocks)[nb - 1u].x;
    var want = 0u;
    if (glob) { want = A_F_GLOB; }
    let end = blk + ld_size(blk);
    var fo = 0u;
    var c = blk + 1u;
    while (c < end) {
        fo = fo + 1u;
        if (!rtake(ovf, fo > FUEL_KIDS)) { break; }
        if (kind_of(ld_head(c)) == K_USE) {
            let uend = c + ld_size(c);
            var fi = 0u;
            var lf = c + 1u;
            while (lf < uend) {
                fi = fi + 1u;
                if (!rtake(ovf, fi > FUEL_KIDS)) { break; }
                let lh = ld_head(lf);
                if (kind_of(lh) == K_USE_TREE && (flags_of(lh) & (A_F_GROUP | A_F_GLOB)) == want) {
                    var sw: array<u32, 16>;
                    let cnt = use_words(lf, cr, &sw, ovf);
                    if (cnt != 0u) {
                        var try_it = true;
                        if (!glob) {
                            let alv = ld_payload(lf);
                            let bound = select(sw[cnt - 1u], alv, alv != NONE);
                            try_it = bound == name && alv != SYM_UNDERSCORE;
                        }
                        if (try_it) {
                            var nsl = ns;
                            if (glob) { nsl = NS_TYPE; }
                            let o = resolve_block_use_segs(n_defs, blocks, nb, d, m, cr, &sw, cnt, lf, nsl, ed, ovf);
                            if (glob) {
                                if (o.rest == 0u && res_class(o.res) == RC_DEF) {
                                    let cont = ld4_d1(res_payload(o.res)).y;
                                    if (cont != NONE) {
                                        let l = look_in(cont, ns, name, NONE, vec3<u32>(NONE, NONE, NONE), m, ovf);
                                        if (l.status == LK_FOUND && l.res != 0u && l.res != ABSENT
                                            && res_class(l.res) != RC_ERR
                                            && vis_accessible(l.vis, m, ovf)) {
                                            return l.res;
                                        }
                                    }
                                }
                            } else if (o.res != 0u && res_class(o.res) != RC_ERR) {
                                return o.res;
                            }
                        }
                    }
                }
                lf = lf + 1u;
            }
        }
        c = c + ld_size(c);
    }
    return 0u;
}

fn node_words(i: u32, k: u32, cr: u32, sw: ptr<function, array<u32, 16>>,
              wd: ptr<function, Words>, ovf: ptr<function, RFuel>) {
    for (var q = 0u; q < PATH_MAX_SEGS; q = q + 1u) { (*sw)[q] = 0u; }
    (*wd).cnt = 0u;
    (*wd).ns_last = NS_VALUE;
    (*wd).qself = 0u;
    (*wd).nt = 0u;
    (*wd).pbc = 0u;
    let fl = flags_of(ld_head(i));
    if (k == K_PAT_IDENT || k == K_PAT_FIELD || k == K_E_FIELD_INIT) {
        (*sw)[0] = ld_payload(i);
        (*wd).cnt = 1u;
        if (k == K_PAT_IDENT) { (*wd).pbc = select(0u, 1u, (fl & (A_F_PAT_REF | A_F_PAT_MUT | A_F_HAS_SUB)) == 0u); }
        return;
    }
    let global = (fl & A_F_GLOBAL) != 0u;
    if (global) {
        (*sw)[0] = SEG_ROOT;
        (*wd).cnt = 1u;
    }
    let e2 = i + ld_size(i);
    var f = 0u;
    for (var c = i + 1u; c < e2; c = c + ld_size(c)) {
        f = f + 1u;
        if (!rtake(ovf, f > FUEL_KIDS)) { break; }
        if (kind_of(ld_head(c)) == K_PATH_SEG && (*wd).cnt < PATH_MAX_SEGS) {
            (*sw)[(*wd).cnt] = seg_word(cr, c, p_has_hyg());
            (*wd).cnt = (*wd).cnt + 1u;
        }
    }
    if (((k == K_TY_PATH || k == K_E_PATH || k == K_PAT_PATH) && (fl & A_F_QSELF) != 0u)) {
        (*wd).qself = 1u;
    }
    (*wd).nt = ld_payload(i);
    if ((*wd).qself != 0u && global) { (*wd).nt = (*wd).nt + 1u; }
    if (k == K_TY_PATH || k == K_TRAIT_BOUND) { (*wd).ns_last = NS_TYPE; }
    let p = ld_parent(i);
    let pk = kind_of(ld_head(p));
    let first = p + 1u == i;
    if ((k == K_E_PATH && pk == K_E_STRUCT && first) || (k == K_PAT_PATH && pk == K_PAT_STRUCT)) {
        (*wd).ns_last = NS_TYPE;
    }
}

struct FirstF {
    res: u32,
    flags: u32,
}

fn scope_first_ool(n_defs: u32, blocks: ptr<function, array<vec2<u32>, 16>>, nb: u32, d: u32, dd: u32,
                   m: u32, cr: u32, ed: u32, w0: u32, ns0: u32, ns_last: u32, n: u32,
                   ovf: ptr<function, RFuel>) -> FirstF {
    let single_ty = n == 1u && ns_last == NS_TYPE;
    let need_item = select(BS_VAL, BS_TYPE, ns0 == NS_TYPE);
    var first = 0u;
    var fl = 0u;
    for (var r = nb; r > 0u && first == 0u; r = r - 1u) {
        let blk = (*blocks)[r - 1u].x;
        let bm = (*blocks)[r - 1u].y;
        if ((bm & need_item) != 0u) { first = block_item(blk, w0, ns0, n_defs, ovf); }
        if (first == 0u && ns0 == NS_TYPE && (bm & BS_EXT) != 0u) {
            first = block_extern_crate(blk, w0, cr, ovf);
        }
        for (var gi = 0u; gi < 2u && first == 0u; gi = gi + 1u) {
            var want_glob = false;
            var bit = BS_USE_EXPL;
            if (gi == 1u) {
                want_glob = true;
                bit = BS_USE_GLOB;
            }
            if ((bm & bit) != 0u) {
                first = block_use(n_defs, blocks, r, w0, ns0, want_glob, d, m, cr, ed, ovf);
            }
        }
    }
    if (first == 0u && single_ty) {
        for (var r = nb; r > 0u && first == 0u; r = r - 1u) {
            if (((*blocks)[r - 1u].y & BS_VAL) != 0u) {
                first = block_item((*blocks)[r - 1u].x, w0, NS_VALUE, n_defs, ovf);
            }
        }
    }
    if (first == 0u) {
        var flp = fl;
        first = first_named(n_defs, dd, m, cr, w0, ns0, ns_last, n, &flp, ovf);
        fl = flp;
    }
    return FirstF(first, fl);
}

fn scope_first(n_defs: u32, nc: ptr<function, NameCache>, blocks: ptr<function, array<vec2<u32>, 16>>,
               nb: u32, d: u32, dd: u32, m: u32, cr: u32, ed: u32, w0: u32, ns0: u32, ns_last: u32,
               n: u32, flags: ptr<function, u32>, ovf: ptr<function, RFuel>) -> u32 {
    let single_ty = n == 1u && ns_last == NS_TYPE;
    let x = ns0 | select(0u, 4u, single_ty);
    var top = NONE;
    if (nb > 0u) { top = (*blocks)[nb - 1u].x; }
    let slot = (w0 ^ (dd * 7u) ^ (top * 13u)) & (NAME_CACHE - 1u);
    let k4 = (*nc).key[slot];
    if (k4.x == w0 && k4.y == x && k4.z == dd && k4.w == top) {
        *flags = *flags | (*nc).val[slot].y;
        return (*nc).val[slot].x;
    }
    let r = scope_first_ool(n_defs, blocks, nb, d, dd, m, cr, ed, w0, ns0, ns_last, n, ovf);
    *flags = *flags | r.flags;
    (*nc).key[slot] = vec4<u32>(w0, x, dd, top);
    (*nc).val[slot] = vec2<u32>(r.res, r.flags);
    return r.res;
}

fn resolve_words(n_defs: u32, sw: ptr<function, array<u32, 16>>, wd: ptr<function, Words>,
                 first0: u32, nc: ptr<function, NameCache>,
                 blocks: ptr<function, array<vec2<u32>, 16>>, nb: u32, d: u32, dd: u32, m: u32,
                 cr: u32, ed: u32, ovf: ptr<function, RFuel>) -> PathOut {
    var o: PathOut;
    o.res = 0u;
    o.rest = 0u;
    o.flags = 0u;
    let n = (*wd).cnt;
    var w0 = NONE;
    if ((*wd).cnt > 0u) { w0 = (*sw)[0]; }
    let qself = (*wd).qself != 0u;
    var sf_go = false;
    var sf_w = w0;
    var sf_ns0 = NS_TYPE;
    var sf_nslast = (*wd).ns_last;
    var sf_n = n;
    var sf_qself = false;
    var rt_go = false;
    var rt_n = n;
    var rt_first = first0;
    var rt_ns = (*wd).ns_last;
    var rt_qself = false;
    if (!qself && (*wd).cnt > 0u && w0 < SEG_SPECIAL) {
        let ns0 = select(NS_TYPE, (*wd).ns_last, (*wd).cnt == 1u);
        if (first0 == 0u) {
            sf_go = true;
            sf_ns0 = ns0;
        } else {
            rt_go = true;
        }
    } else if (qself && nb > 0u && (*wd).nt != 0u && (*wd).nt <= n && w0 < SEG_SPECIAL) {
        sf_go = true;
        sf_ns0 = NS_TYPE;
        sf_nslast = NS_TYPE;
        sf_n = (*wd).nt;
        sf_qself = true;
    }
    if (sf_go) {
        var fl = o.flags;
        let f = scope_first(n_defs, nc, blocks, nb, d, dd, m, cr, ed, sf_w, sf_ns0, sf_nslast, sf_n,
                            &fl, ovf);
        o.flags = fl;
        if (f != 0u) {
            rt_go = true;
            rt_first = f;
            if (sf_qself) {
                rt_n = (*wd).nt;
                rt_ns = NS_TYPE;
                rt_qself = true;
            } else {
                rt_n = n;
                rt_ns = (*wd).ns_last;
                rt_qself = false;
            }
        }
    }
    if (rt_go) {
        let r = resolve_tail(sw, rt_n, 1u, rt_first, NONE, m, rt_ns, o.flags, ovf);
        if (rt_qself) { return qself_finish(r, sw, n, (*wd).nt, (*wd).ns_last, m, ovf); }
        return r;
    }
    if (qself || (*wd).cnt > 0u) {
        var qf = 0u;
        var qn = 0u;
        if (qself) {
            qf = 1u;
            qn = (*wd).nt;
        }
        return resolve_qself_mode(n_defs, dd, m, cr, sw, n, qn, (*wd).ns_last, ed, qf, ovf);
    }
    o.res = res_make(RC_ERR, 0u);
    o.flags = PF_UNRESOLVED;
    return o;
}

fn def_site(n_defs: u32, sw: ptr<function, array<u32, 16>>, wd: ptr<function, Words>, i: u32, k: u32,
            dd: u32, m: u32, n_ctx: u32, o0: PathOut, ovf: ptr<function, RFuel>) -> PathOut {
    var o = o0;
    let unres = o.res == 0u || res_class(o.res) == RC_ERR || (o.flags & PF_UNRESOLVED) != 0u;
    if (unres && p_has_hyg() != 0u && n_ctx != 0u
        && (k == K_E_PATH || k == K_TY_PATH || k == K_TRAIT_BOUND || k == K_PAT_PATH)) {
        let site = ld_ctx_crate(n_ctx + ld_tok_ctx(ld_tok_lo(i)));
        var sd = NONE;
        if (site != NONE) { sd = def_of_node0(n_defs, site, ovf); }
        var sm = NONE;
        if (sd != NONE) { sm = ld4_d1(sd).x; }
        if (sm != NONE && sm != m) {
            let scr = ld4_d1(sd).z;
            let sed = ld4_crates(scr).w & 3u;
            var qf = 0u;
            if ((*wd).qself != 0u) { qf = 1u; }
            let q = resolve_qself_mode(n_defs, dd, sm, scr, sw, (*wd).cnt, (*wd).nt, (*wd).ns_last, sed,
                                       qf, ovf);
            if (!(q.res == 0u || res_class(q.res) == RC_ERR || (q.flags & PF_UNRESOLVED) != 0u)) { o = q; }
        }
    }
    return o;
}
