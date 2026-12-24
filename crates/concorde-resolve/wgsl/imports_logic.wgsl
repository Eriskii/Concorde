// Import resolution helpers (shared by res_import_round and res_import_final).
fn first_seg_lookup(m: u32, cr: u32, is2015: bool, ns: u32, name: u32, ignore_gp: u32,
                    own: vec3<u32>, ovf: ptr<function, RFuel>) -> Look {
    if (is2015) {
        let root = ld_croot(cr);
        let r = look_in(root, ns, name, ignore_gp, own, root, ovf);
        if (r.status == LK_ABSENT && ns == NS_TYPE) {
            let c2 = ext_find(cr, name, ovf);
            if (c2 != NONE) { return look_make(LK_FOUND, res_make(RC_DEF, ld_croot_def(c2)), PUBLIC, 0u); }
        }
        return r;
    }
    return lex_lookup(m, cr, ns, name, ignore_gp, own, ovf);
}

fn process_import(ik: u32, lenient: bool, ovf: ptr<function, RFuel>) -> bool {
    let i0 = ld4_imp0(ik);
    let i1 = ld4_imp1(ik);
    let fl = i0.x;
    let m = i0.y;
    let name = i0.w;
    let off = i1.x;
    let nseg = i1.y;
    let ebase = i1.z;
    let cr = i1.w;
    let glob = (fl & IMP_GLOB) != 0u;
    let is2015 = (fl & IMP_EDITION_2015) != 0u;
    var lw = 0u;
    if (!glob && nseg != 0u) { lw = ld_segw(off + nseg - 1u); }
    let modpath = !glob && nseg > 0u
        && (lw == SEG_CRATE || lw == SEG_SUPER || lw == SEG_SELF_MOD || (lw & 0xFF000000u) == SEG_DOLLAR);
    var plen = nseg - 1u;
    if (nseg == 0u) { plen = 0u; }
    if (glob || modpath) { plen = nseg; }
    var gp = NONE;
    if (glob && (fl & IMP_PRELUDE) == 0u) { gp = ld_gp_of_imp(ik); }
    var own = vec3<u32>(NONE, NONE, NONE);
    if (!glob) {
        own.x = ld_epos(ebase);
        own.y = ld_epos(ebase + 1u);
        own.z = ld_epos(ebase + 2u);
    }
    (*ovf).bits = 0u;
    var w = walk_prefix(off, plen, m, cr, is2015, gp, own, ovf);
    if (((*ovf).bits & OVF_DEPTH) != 0u) { aa_status(ST_DEPTH_OVERFLOW, 1u); }
    if (((*ovf).bits & OVF_FUEL) != 0u) { aa_status(ST_FUEL, 1u); }
    (*ovf).bits = 0u;
    if (w.status == PW_INDET) {
        if (!lenient) { return false; }
        w.status = PW_FAIL;
    }
    if (glob) {
        var tgt = NONE;
        if (w.status != PW_FAIL && w.cont != NONE) { tgt = w.cont + 1u; }
        if (tgt == NONE) { aa_status(ST_UNRESOLVED, 1u); }
        if ((fl & IMP_PRELUDE) != 0u) { as_cprelude(cr, tgt); } else { as_gtarget(gp, tgt); }
        as_istate(ik, 1u);
        return true;
    }
    if (nseg == 0u) {
        as_istate(ik, 1u);
        return true;
    }
    if (w.status == PW_FAIL) {
        for (var ns = 0u; ns < 3u; ns = ns + 1u) {
            let on = own[ns];
            if (al_eval(on) == 0u) { as_eval(on, ABSENT); }
        }
        aa_status(ST_UNRESOLVED, 1u);
        as_istate(ik, 1u);
        return true;
    }
    let nm = ld_segw(off + nseg - 1u);
    var pending = false;
    var found = false;
    var changed = false;
    for (var ns = 0u; ns < 3u; ns = ns + 1u) {
        let on = own[ns];
        let cur = al_eval(on);
        if (cur != 0u) {
            if (cur != ABSENT) { found = true; }
            continue;
        }
        var r = look_make(LK_ABSENT, 0u, 0u, 0u);
        if (nm >= SEG_SPECIAL) {
            if (modpath && ns == NS_TYPE && w.cont != NONE) {
                r = look_make(LK_FOUND, res_make(RC_DEF, ld4_cinfo(w.cont).x), PUBLIC, 0u);
            } else {
                r = look_make(LK_ABSENT, 0u, 0u, 0u);
            }
        } else if (w.cont == NONE) {
            r = first_seg_lookup(m, cr, is2015, ns, nm, NONE, own, ovf);
        } else {
            r = look_in(w.cont, ns, nm, NONE, own, m, ovf);
        }
        var v = 0u;
        if (r.status == LK_FOUND) {
            if (w.cont == NONE || vis_accessible(r.vis, m, ovf)) {
                v = r.res;
            } else {
                v = ABSENT;
                aa_status(ST_PRIVATE, 1u);
            }
        } else if (r.status == LK_ABSENT || lenient) {
            v = ABSENT;
        }
        if (r.flags != 0u && v != 0u) { aa_status(ST_AMBIGUOUS, 1u); }
        if (v != 0u) {
            if (r.status == LK_FOUND && v != ABSENT) {
                as_evis(on, vis_min(r.vis, i0.z, ovf));
            }
            as_eval(on, v);
            changed = true;
            if (v != ABSENT) { found = true; }
        } else {
            pending = true;
        }
    }
    if (((*ovf).bits & OVF_FUEL) != 0u) { aa_status(ST_FUEL, 1u); }
    if (!pending) {
        if (!found) { aa_status(ST_UNRESOLVED, 1u); }
        as_istate(ik, 1u);
        changed = true;
    }
    return changed;
}
