// @kernel res_body_count
@compute @workgroup_size(64)
fn res_body_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = ld_np(0u);
    let pr = part_range(n, ld_np(1u), ld_np(2u));
    let tid = pr.x + gid.x;
    if (tid >= pr.y) { return; }
    var ovf = rfuel(RES_CAP_BODY_COUNT);
    let t = ld_bodies(n + tid);
    let b = ld_bodies(t);
    let end = b + ld_size(b);
    var cnt = 0u;
    var nloc = 0u;
    var f = 0u;
    var i = b + 1u;
    while (i < end) {
        f = f + 1u;
        if (!rtake(&ovf, f > FUEL_WALK)) { break; }
        let k = kind_of(ld_head(i));
        if (k == K_FN_BODY || k == K_CONST_INIT) {
            i = i + ld_size(i);
            continue;
        }
        if (gets_record(i, k)) {
            cnt = cnt + 1u;
            if (k == K_PAT_IDENT || k == K_PAT_FIELD) { nloc = nloc + 1u; }
        }
        i = i + 1u;
    }
    var up = ld_parent(b);
    var fu = 0u;
    while (up != NONE) {
        if (!( !is_def_kind(kind_of(ld_head(up))) )) { break; }
        fu = fu + 1u;
        if (!rtake(&ovf, fu > FUEL_UP)) {
            up = NONE;
            break;
        }
        up = ld_parent(up);
    }
    if (up != NONE && kind_of(ld_head(up)) == K_FN) {
        let params = find_child(up, K_PARAMS, &ovf);
        if (params != NONE) {
            let pend = params + ld_size(params);
            var fp = 0u;
            var prn = params + 1u;
            while (prn < pend) {
                fp = fp + 1u;
                if (!rtake(&ovf, fp > FUEL_KIDS)) { break; }
                if (kind_of(ld_head(prn)) == K_PARAM) {
                    let pat = param_pattern(prn, &ovf);
                    if (pat != NONE) {
                        let pe = pat + ld_size(pat);
                        var fq = 0u;
                        var pi = pat;
                        while (pi < pe) {
                            fq = fq + 1u;
                            if (!rtake(&ovf, fq > FUEL_KIDS)) { break; }
                            let kk = kind_of(ld_head(pi));
                            if (gets_record(pi, kk)) {
                                cnt = cnt + 1u;
                                if (kk == K_PAT_IDENT || kk == K_PAT_FIELD) { nloc = nloc + 1u; }
                            }
                            pi = pi + 1u;
                        }
                    }
                }
                prn = prn + ld_size(prn);
            }
        }
    }
    st_counts(t, cnt);
    st_counts(n + 1u + t, nloc);
    if ((ovf.bits & OVF_FUEL) != 0u) { ao_cstat(0u, BST_FUEL); }
}

// @kernel res_body_paths
fn add_local(loc0: u32, cap: u32, sc: ptr<function, Scope>, name: u32, node: u32, vis_from: u32,
             scope_end: u32, now: u32, ovf: ptr<function, RFuel>) -> bool {
    if ((*sc).nl >= cap) {
        var w = 0u;
        for (var r = 0u; r < (*sc).nl; r = r + 1u) {
            if (!rtake(ovf, r >= FUEL_LOCALS)) { return false; }
            let locw = ld4_locals(loc0 + r);
            if (locw.w > now) {
                st4_locals(loc0 + w, locw);
                w = w + 1u;
            }
        }
        (*sc).nl = w;
        if ((*sc).nl >= cap) { return false; }
    }
    st4_locals(loc0 + (*sc).nl, vec4<u32>(name, node, vis_from, scope_end));
    (*sc).nl = (*sc).nl + 1u;
    return true;
}

@compute @workgroup_size(32)
fn res_body_paths(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nb = p_n_bodies();
    let pr = part_range(nb, p_part(), p_parts());
    let tid = pr.x + gid.x;
    if (tid >= pr.y) { return; }
    var ovf = rfuel(rcap(RES_CAP_BODY_PATHS, RES_WIDE_BODY_PATHS));
    let out_cap = p_out_cap();
    let bi = ld_bodies(nb + tid);
    let b = ld_bodies(bi);
    let end = b + ld_size(b);
    var out = ld_boff(bi);
    let out_end = ld_boff(bi + 1u);
    let nb1 = nb + 1u;
    let loc0 = ld_boff(nb1 + bi) - ld_boff(nb1);
    let lcap = ld_boff(nb1 + bi + 1u) - ld_boff(nb1 + bi);
    let n_defs = p_n_defs();
    let hy = p_has_hyg();
    let n_ctx = p_n_ctx();
    var st = 0u;
    var up = ld_parent(b);
    var fu = 0u;
    while (up != NONE) {
        if (is_def_kind(kind_of(ld_head(up)))) { break; }
        fu = fu + 1u;
        if (!rtake(&ovf, fu > FUEL_UP)) {
            up = NONE;
            break;
        }
        up = ld_parent(up);
    }
    var d = NONE;
    if (up != NONE) { d = def_of_node0(n_defs, up, &ovf); }
    if (d == NONE) {
        var rz = out;
        while (rz < out_end) {
            if (!rtake(&ovf, false)) { break; }
            st4_bout(rz, vec4<u32>(0u, 0u, 0u, 0u));
            rz = rz + 1u;
        }
        st4_bout(out_cap + bi, vec4<u32>(st | BST_OWNER | status_of(&ovf), 0u, 0u, 0u));
        return;
    }
    var m = ld4_d1(d).x;
    let cr = ld4_d1(d).z;
    if (m == NONE) { m = ld4_d1(d).y; }
    let ed = ld4_crates(cr).w & 3u;
    var sc: Scope;
    sc.nb = 0u;
    sc.nl = 0u;
    var blks: array<vec2<u32>, 16>;
    var sw: array<u32, 16>;
    var nested_until = 0u;
    var nested_def = NONE;
    var nested_binds = true;
    var self_node = NONE;
    var nc: NameCache;
    for (var q = 0u; q < NAME_CACHE; q = q + 1u) {
        nc.key[q] = vec4<u32>(NONE, NONE, NONE, NONE);
        nc.val[q] = vec2<u32>(0u, 0u);
    }
    {
        var anc: array<vec2<u32>, 16>;
        var na = 0u;
        var q = ld_parent(up);
        var fa = 0u;
        while (q != NONE && na < BODY_BLOCKS) {
            fa = fa + 1u;
            if (!rtake(&ovf, fa > FUEL_UP)) { break; }
            if (kind_of(ld_head(q)) == K_MOD) { break; }
            if (kind_of(ld_head(q)) == K_E_BLOCK) {
                let bm = block_scope_mask(q, &ovf);
                if (bm != 0u) {
                    anc[na] = vec2<u32>(q, bm);
                    na = na + 1u;
                }
            }
            q = ld_parent(q);
        }
        if (na == BODY_BLOCKS && q != NONE) { st = st | BST_BLOCKS; }
        for (var r = na; r > 0u; r = r - 1u) {
            blks[sc.nb] = anc[r - 1u];
            sc.nb = sc.nb + 1u;
        }
    }
    if (kind_of(ld_head(up)) == K_FN) {
        let params = find_child(up, K_PARAMS, &ovf);
        if (params != NONE) {
            let pend = params + ld_size(params);
            let sp0 = params + 1u;
            if (sp0 < pend && kind_of(ld_head(sp0)) == K_SELF_PARAM) { self_node = sp0; }
            var fp = 0u;
            var prn = params + 1u;
            while (prn < pend) {
                fp = fp + 1u;
                if (!rtake(&ovf, fp > FUEL_KIDS)) { break; }
                if (kind_of(ld_head(prn)) == K_PARAM) {
                    let pat = param_pattern(prn, &ovf);
                    if (pat != NONE) {
                        let pe = pat + ld_size(pat);
                        var fq = 0u;
                        var pi = pat;
                        while (pi < pe) {
                            fq = fq + 1u;
                            if (!rtake(&ovf, fq > FUEL_KIDS)) { break; }
                            let k = kind_of(ld_head(pi));
                            if (!gets_record(pi, k)) { pi = pi + 1u; continue; }
                            var po: PathOut;
                            if (k == K_PAT_IDENT || k == K_PAT_FIELD) {
                                let nm = ld_payload(pi);
                                if (nm != NONE && nm != SYM_UNDERSCORE) {
                                    if (!add_local(loc0, lcap, &sc, nm, pi, 0u, end, 0u, &ovf)) {
                                        st = st | BST_LOCALS;
                                    }
                                    po.res = res_make(RC_LOCAL, pi);
                                    po.rest = 0u;
                                    po.flags = 0u;
                                } else {
                                    po.res = res_make(RC_ERR, 0u);
                                    po.rest = 0u;
                                    po.flags = PF_UNRESOLVED;
                                }
                            } else {
                                var wdp: Words;
                                node_words(pi, k, cr, &sw, &wdp, &ovf);
                                po = resolve_words(n_defs, &sw, &wdp, 0u, &nc, &blks, sc.nb, d, d, m, cr, ed, &ovf);
                            }
                            if (po.rest > PF_REST_MASK) { po.rest = PF_REST_MASK; }
                            if (out < out_end) {
                                st4_bout(out, vec4<u32>(pi, po.res, po.flags | po.rest, 0u));
                                out = out + 1u;
                            } else {
                                st = st | BST_OUT;
                            }
                            pi = pi + 1u;
                        }
                    }
                }
                prn = prn + ld_size(prn);
            }
        }
    }
    var fw = 0u;
    var i = b + 1u;
    while (i < end) {
        fw = fw + 1u;
        if (!rtake(&ovf, fw > FUEL_WALK)) { break; }
        let h = ld_head(i);
        let k = kind_of(h);
        let fl = flags_of(h);
        if (k == K_FN_BODY || k == K_CONST_INIT) {
            i = i + ld_size(i);
            continue;
        }
        while (sc.nb > 0u) {
            let top = blks[sc.nb - 1u];
            if (!(i >= top.x + ld_size(top.x))) { break; }
            sc.nb = sc.nb - 1u;
        }
        var fe = 0u;
        while (sc.nl > 0u) {
            let lwv = ld4_locals(loc0 + sc.nl - 1u).w;
            if (!(lwv <= i)) { break; }
            fe = fe + 1u;
            if (!rtake(&ovf, fe > FUEL_LOCALS)) { break; }
            sc.nl = sc.nl - 1u;
        }
        if (is_def_kind(k) && k != K_TYPE_PARAM && k != K_CONST_PARAM && k != K_FIELD && k != K_VARIANT
            && k != K_MACRO_RULES) {
            nested_until = max(nested_until, i + ld_size(i));
            nested_def = def_of_node0(n_defs, i, &ovf);
            if (k == K_FN) { nested_binds = (fl & A_F_HAS_BODY) != 0u; } else { nested_binds = false; }
        }
        let nested = i < nested_until;
        var dd = d;
        if (nested && nested_def != NONE) { dd = nested_def; }
        if (k == K_E_BLOCK) {
            let bm = block_scope_mask(i, &ovf);
            if (bm != 0u) {
                if (sc.nb < BODY_BLOCKS) {
                    blks[sc.nb] = vec2<u32>(i, bm);
                    sc.nb = sc.nb + 1u;
                } else {
                    st = st | BST_BLOCKS;
                }
            }
            i = i + 1u;
            continue;
        }
        if (!gets_record(i, k)) { i = i + 1u; continue; }
        if (k == K_USE_TREE) {
            var ou: PathOut;
            if (nested) {
                ou.res = res_make(RC_ERR, 0u);
                ou.rest = 0u;
                ou.flags = PF_UNRESOLVED;
            } else {
                ou = use_leaf_res(n_defs, i, &blks, sc.nb, d, m, cr, ed, &ovf);
            }
            if (ou.rest > PF_REST_MASK) { ou.rest = PF_REST_MASK; }
            if (out < out_end) {
                st4_bout(out, vec4<u32>(i, ou.res, ou.flags | ou.rest, 0u));
                out = out + 1u;
            } else {
                st = st | BST_OUT;
            }
            i = i + 1u;
            continue;
        }
        var wd: Words;
        node_words(i, k, cr, &sw, &wd, &ovf);
        let pbc = wd.pbc != 0u;
        var w0 = NONE;
        if (wd.cnt > 0u) { w0 = sw[0]; }
        var o: PathOut;
        if (k == K_E_PATH && wd.cnt == 1u && w0 == SEG_SELF_MOD && self_node != NONE && !nested) {
            o.res = res_make(RC_LOCAL, self_node);
            o.rest = 0u;
            o.flags = 0u;
        } else {
            var first = 0u;
            if (wd.qself == 0u && wd.cnt > 0u && w0 < SEG_SPECIAL) {
                let ns0 = select(NS_TYPE, wd.ns_last, wd.cnt == 1u);
                if (ns0 == NS_VALUE && !nested && !(k == K_PAT_IDENT && !pbc)) {
                    var fl_ = 0u;
                    for (var r = sc.nl; r > 0u && first == 0u; r = r - 1u) {
                        fl_ = fl_ + 1u;
                        if (!rtake(&ovf, fl_ > FUEL_LOCALS)) { break; }
                        let loc = ld4_locals(loc0 + r - 1u);
                        if (loc.x == w0 && loc.z <= i && i < loc.w
                            && same_local_ctx(loc.y, loc.z, i, hy, n_ctx)) {
                            first = res_make(RC_LOCAL, loc.y);
                        }
                    }
                }
            }
            var mmd = m;
            var nbd = sc.nb;
            if (nested && nested_def != NONE) {
                let dm = ld4_d1(nested_def).x;
                if (dm != NONE && dm != m) {
                    mmd = dm;
                    nbd = 0u;
                }
            }
            o = resolve_words(n_defs, &sw, &wd, first, &nc, &blks, nbd, d, dd, mmd, cr, ed, &ovf);
            o = def_site(n_defs, &sw, &wd, i, k, dd, mmd, n_ctx, o, &ovf);
        }
        if (k == K_PAT_IDENT || k == K_PAT_FIELD) {
            var is_const = false;
            if (res_class(o.res) == RC_DEF && o.rest == 0u && k == K_PAT_IDENT && pbc) {
                let dr = ld4_d0(res_payload(o.res));
                let dk_ = def_kind_of(dr.y);
                if ((dk_ == DK_CONST || dk_ == DK_CONST_PARAM || dk_ == DK_VARIANT || dk_ == DK_STRUCT)
                    && (dk_ == DK_CONST || dk_ == DK_CONST_PARAM || (def_attrs_of(dr.y) & DA_HAS_CTOR) != 0u)) {
                    is_const = true;
                }
            }
            let nm = ld_payload(i);
            if (!is_const && nm != SYM_UNDERSCORE && nested && nested_binds) {
                o.res = res_make(RC_LOCAL, i);
                o.rest = 0u;
                o.flags = 0u;
            }
            if (!is_const && nm != SYM_UNDERSCORE && !nested) {
                o.res = res_make(RC_LOCAL, i);
                o.rest = 0u;
                o.flags = 0u;
                var vf = 0u;
                var se = 0u;
                binding_scope(i, b, end, &vf, &se, &ovf);
                var dup = false;
                var fd = 0u;
                let ncn = name_ctx(i, hy);
                for (var r = sc.nl; r > 0u; r = r - 1u) {
                    fd = fd + 1u;
                    if (!rtake(&ovf, fd > FUEL_LOCALS)) { break; }
                    let loc2 = ld4_locals(loc0 + r - 1u);
                    if (loc2.x == nm && loc2.z == vf && loc2.w == se && name_ctx(loc2.y, hy) == ncn) {
                        dup = true;
                        o.res = res_make(RC_LOCAL, loc2.y);
                        break;
                    }
                }
                if (!dup && !add_local(loc0, lcap, &sc, nm, i, vf, se, i, &ovf)) {
                    st = st | BST_LOCALS;
                }
            }
        }
        if (o.rest > PF_REST_MASK) { o.rest = PF_REST_MASK; }
        if (out < out_end) {
            st4_bout(out, vec4<u32>(i, o.res, o.flags | o.rest, 0u));
            out = out + 1u;
        } else {
            st = st | BST_OUT;
        }
        i = i + 1u;
    }
    var rr = out;
    while (rr < out_end) {
        if (!rtake(&ovf, false)) { break; }
        st4_bout(rr, vec4<u32>(0u, 0u, 0u, 0u));
        rr = rr + 1u;
    }
    st4_bout(out_cap + bi, vec4<u32>(st | status_of(&ovf), 0u, 0u, 0u));
}

// @kernel res_body_merge
fn lower_bound_pnode(n: u32, key: u32, ovf: ptr<function, RFuel>) -> u32 {
    var lo = 0u;
    var hi = n;
    for (var f = 0u; f < BIN_STEPS && lo < hi; f = f + 1u) {
        if (!rtake(ovf, false)) { break; }
        let mid = (lo + hi) >> 1u;
        if (ld_pnode(mid) < key) { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}

@compute @workgroup_size(64)
fn res_body_merge(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = ld_base(0u) + gid.x;
    let total = ld_total(0u);
    if (r >= total) { return; }
    let rec = ld4_bout(r);
    let k = kind_of(ld_head(rec.x));
    if (k != K_TY_PATH && k != K_TRAIT_BOUND) { return; }
    if (!rf_alive()) { return; }
    var ovf = rfuel(RES_CAP_MERGE);
    let np = ld_counts(SLOT_PATHS);
    let p = lower_bound_pnode(np, rec.x, &ovf);
    if (p < np && ld_pnode(p) == rec.x && (ld_pflags(p) & PF_IN_BODY) != 0u) {
        st_pres(p, rec.y);
        st_pflags(p, rec.z);
    }
}
