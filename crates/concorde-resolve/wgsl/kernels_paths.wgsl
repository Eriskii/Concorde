// @kernel res_paths
@compute @workgroup_size(256)
fn res_paths(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pr = part_range(ld_cnt(0u), p_part(), p_parts());
    let p = pr.x + gid.x;
    if (p >= pr.y) { return; }
    var ovf = rfuel(rcap(RES_CAP_PATHS, RES_WIDE_PATHS));
    let n_defs = ld_cnt(SLOT_STRIDE);
    let node = ld_pnode(p);
    var up = ld_parent(node);
    var dn = NONE;
    var in_body = false;
    for (var f = 0u; up != NONE && !in_body; f = f + 1u) {
        if (!rtake(&ovf, f >= FUEL_UP)) {
            up = NONE;
            break;
        }
        let k = kind_of(ld_head(up));
        if (k == K_FN_BODY || k == K_CONST_INIT || k == K_ARRAY_LEN || k == K_DISCR || k == K_CONST_ARG) {
            in_body = true;
        }
        if (dn == NONE && (k == K_FILE || is_def_kind(k))) { dn = up; }
        up = ld_parent(up);
    }
    if (in_body || dn == NONE) {
        st_pres(p, 0u);
        st_pflags(p, select(PF_UNRESOLVED, PF_IN_BODY, in_body));
        if ((ovf.bits & OVF_FUEL) != 0u) { aa_tstatus(ST_FUEL, 1u); }
        return;
    }
    var d = NONE;
    if (kind_of(ld_head(dn)) != K_FILE) { d = def_of_node0(n_defs, dn, &ovf); }
    var m = 0u;
    var cr = 0u;
    if (d != NONE) {
        m = ld4_d1(d).x;
        cr = ld4_d1(d).z;
    } else {
        st_pres(p, 0u);
        st_pflags(p, PF_UNRESOLVED);
        return;
    }
    if (m == NONE) { m = ld4_d1(d).y; }
    var sw: array<u32, 16>;
    var ns_ = 0u;
    let end = node + ld_size(node);
    var fk = 0u;
    let global = (flags_of(ld_head(node)) & A_F_GLOBAL) != 0u;
    if (global) {
        sw[ns_] = SEG_ROOT;
        ns_ = ns_ + 1u;
    }
    var c = node + 1u;
    while (c < end) {
        fk = fk + 1u;
        if (!rtake(&ovf, fk > FUEL_KIDS)) { break; }
        if (kind_of(ld_head(c)) != K_PATH_SEG) {
            c = c + ld_size(c);
            continue;
        }
        if (ns_ >= PATH_MAX_SEGS) { break; }
        sw[ns_] = seg_word(cr, c, p_has_hyg());
        ns_ = ns_ + 1u;
        c = c + ld_size(c);
    }
    let hd = ld_head(node);
    let qself = kind_of(hd) == K_TY_PATH && (flags_of(hd) & A_F_QSELF) != 0u;
    let ed = ld4_crates(cr).w & 3u;
    var o: PathOut;
    if (qself) {
        let nt = ld_payload(node) + select(0u, 1u, global);
        o = resolve_qself(n_defs, d, m, cr, &sw, ns_, nt, NS_TYPE, ed, &ovf);
    } else {
        o = resolve_segs(n_defs, d, m, cr, &sw, ns_, NS_TYPE, ed, &ovf);
    }
    if (o.rest > PF_REST_MASK) { o.rest = PF_REST_MASK; }
    st_pres(p, o.res);
    st_pflags(p, o.flags | o.rest);
    if ((ovf.bits & OVF_FUEL) != 0u) { aa_tstatus(ST_FUEL, 1u); }
}

// @kernel res_query
@compute @workgroup_size(64)
fn res_query(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q = gid.x;
    if (q >= ld_n(0u)) { return; }
    var ovf = rfuel(RES_CAP_QUERY);
    let qi = ld4_qinfo(q);
    var sw: array<u32, 16>;
    let cnt = min(qi.y, PATH_MAX_SEGS);
    for (var i = 0u; i < cnt; i = i + 1u) { sw[i] = ld_qseg(qi.x + i); }
    let m = qi.z;
    let cr = ld4_cinfo(m).w;
    let ed = ld4_crates(cr).w & 3u;
    let o = resolve_segs(ld_n_defs(0u), qi.w, m, cr, &sw, cnt, ld_qns(q), ed, &ovf);
    var rest = o.rest;
    if (rest > PF_REST_MASK) { rest = PF_REST_MASK; }
    st2_qout(q, vec2<u32>(o.res, o.flags | rest));
    if ((ovf.bits & OVF_FUEL) != 0u) { aa_tstatus(ST_FUEL, 1u); }
}
