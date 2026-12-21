// Walk the module-like prefix segments of an import path.
fn walk_prefix(off: u32, plen: u32, m: u32, cr: u32, is2015: bool, ignore_gp: u32, own: vec3<u32>,
               ovf: ptr<function, RFuel>) -> Walk {
    var cur = NONE;
    var ext_only = false;
    var roots = true;
    for (var i = 0u; i < plen; i = i + 1u) {
        if (!rtake(ovf, i >= FUEL_SEGS)) { return walk_make(PW_INDET, NONE, 0u, 0u, 0u); }
        let w = ld_segw(off + i);
        if (roots) {
            if (i == 0u && w == SEG_ROOT) {
                if (is2015) { cur = ld_croot(cr); } else { ext_only = true; }
                roots = false;
                continue;
            }
            if (i == 0u && w == SEG_CRATE) { cur = ld_croot(cr); roots = false; continue; }
            if (i == 0u && (w & 0xFF000000u) == SEG_DOLLAR) { cur = ld_croot(w & 0xFFFFFFu); roots = false; continue; }
            if (i == 0u && w == SEG_SELF_MOD) { cur = m; continue; }
            if (w == SEG_SUPER && (i == 0u || cur != NONE)) {
                let base = select(m, cur, cur != NONE);
                let p = ld4_cinfo(base).y;
                if (p == NONE) { return walk_make(PW_FAIL, NONE, 0u, 0u, 0u); }
                cur = p;
                continue;
            }
        }
        roots = false;
        if (w >= SEG_SPECIAL) { return walk_make(PW_FAIL, NONE, 0u, 0u, 0u); }
        var r = look_make(LK_ABSENT, 0u, 0u, 0u);
        if (cur == NONE) {
            if (ext_only) {
                let c2 = ext_find(cr, w, ovf);
                if (c2 != NONE) { r = look_make(LK_FOUND, res_make(RC_DEF, ld_croot_def(c2)), PUBLIC, 0u); }
            } else if (is2015) {
                r = look_in(ld_croot(cr), NS_TYPE, w, ignore_gp, own, ld_croot(cr), ovf);
                if (r.status == LK_ABSENT) {
                    let c2 = ext_find(cr, w, ovf);
                    if (c2 != NONE) { r = look_make(LK_FOUND, res_make(RC_DEF, ld_croot_def(c2)), PUBLIC, 0u); }
                }
            } else {
                r = lex_lookup(m, cr, NS_TYPE, w, ignore_gp, own, ovf);
            }
        } else {
            r = look_in(cur, NS_TYPE, w, ignore_gp, own, m, ovf);
            if (r.status == LK_FOUND && !vis_accessible(r.vis, m, ovf)) {
                r = look_make(LK_ABSENT, 0u, 0u, 0u);
            }
        }
        if (r.status == LK_INDET || r.status == LK_WEAK) { return walk_make(PW_INDET, NONE, 0u, 0u, 0u); }
        if (r.status == LK_ABSENT) { return walk_make(PW_FAIL, NONE, 0u, 0u, 0u); }
        if (res_class(r.res) != RC_DEF) { return walk_make(PW_FAIL, NONE, r.res, plen - i - 1u, 0u); }
        let cc = ld4_d1(res_payload(r.res)).y;
        if (cc == NONE) { return walk_make(PW_FAIL, NONE, r.res, plen - i - 1u, 0u); }
        cur = cc;
        ext_only = false;
    }
    return walk_make(PW_OK, cur, 0u, 0u, 0u);
}
