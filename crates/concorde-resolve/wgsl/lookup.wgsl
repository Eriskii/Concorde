// Name lookup over the sorted entry table, with glob traversal and the walk over path segments.
const PW_OK: u32 = 0u;
const PW_INDET: u32 = 1u;
const PW_FAIL: u32 = 2u;

fn ext_find(krate: u32, name: u32, ovf: ptr<function, RFuel>) -> u32 {
    let r0 = ext_lookup(p_n_ext(), krate, name, ovf);
    if (r0 != NONE) { return r0; }
    let n = al_tstatus(ST_DYN_EXT);
    for (var i = 0u; i < n && i < p_dyn_cap(); i = i + 1u) {
        if (i != 0u && (i & 31u) == 0u && !rtake(ovf, false)) { break; }
        let row = ld4_dyn_ext(i);
        if (row.x == krate && row.y == name) { return row.z; }
    }
    return NONE;
}

fn find_entry(c: u32, ns: u32, name: u32, ovf: ptr<function, RFuel>) -> u32 {
    let s = ld2_seg(c);
    let key = ent_key(c, ns, name, p_sym_bits());
    var lo = s.x;
    var hi = s.y;
    for (var f = 0u; f < BIN_STEPS && lo < hi; f = f + 1u) {
        if (!rtake(ovf, false)) { break; }
        let mid = (lo + hi) >> 1u;
        if (key_lt(ld2_ekey(mid), key)) { lo = mid + 1u; } else { hi = mid; }
    }
    if (lo < s.y && key_eq(ld2_ekey(lo), key)) { return lo; }
    return NONE;
}

fn look_in(c0: u32, ns: u32, name: u32, ignore_gp: u32, own: vec3<u32>, from0: u32,
            ovf: ptr<function, RFuel>) -> Look {
    var fc: array<u32, 8>;
    var fg: array<u32, 8>;
    var fvia: array<u32, 8>;
    var ares: array<u32, 8>;
    var avis: array<u32, 8>;
    var ast: array<u32, 8>;
    var sp = 0u;
    fc[0] = c0;
    fg[0] = NONE;
    fvia[0] = NONE;
    ares[0] = 0u;
    avis[0] = 0u;
    ast[0] = 0u;
    var have = false;
    var ret = look_make(LK_ABSENT, 0u, 0u, 0u);
    var f = 0u;
    loop {
        f = f + 1u;
        if (!rtake(ovf, f > FUEL_LOOK)) { return look_make(LK_INDET, 0u, 0u, 0u); }
        let c = fc[sp];
        var fromlvl = from0;
        if (sp != 0u) { fromlvl = fc[sp - 1u]; }
        if (!have) {
            if (fg[sp] == NONE) {
                fg[sp] = ld2_gseg(c).x;
                let e = find_entry(c, ns, name, ovf);
                if (e != NONE) {
                    let key = ent_key(c, ns, name, p_sym_bits());
                    let end = ld2_seg(c).y;
                    var pend = false;
                    var anyv = look_make(LK_ABSENT, 0u, 0u, 0u);
                    var j = e;
                    while (j < end && key_eq(ld2_ekey(j), key)) {
                        f = f + 1u;
                        if (!rtake(ovf, f > FUEL_LOOK)) { return look_make(LK_INDET, 0u, 0u, 0u); }
                        if (j == own.x || j == own.y || j == own.z) { j = j + 1u; continue; }
                        let v = al_eval(j);
                        let acc = vis_accessible(al_evis(j), fromlvl, ovf);
                        if (v == 0u) {
                            if (acc) { pend = true; }
                        } else if (v != ABSENT) {
                            if (acc && !have) {
                                ret = look_make(LK_FOUND, v, al_evis(j), 0u);
                                have = true;
                            } else if (anyv.status == LK_ABSENT) {
                                anyv = look_make(LK_FOUND, v, al_evis(j), 0u);
                            }
                        }
                        j = j + 1u;
                    }
                    if (!have && pend) { return look_make(LK_INDET, 0u, 0u, 0u); }
                    if (!have && anyv.status == LK_FOUND) {
                        ret = anyv;
                        have = true;
                    }
                }
            }
            if (!have) {
                let hi = ld2_gseg(c).y;
                var pushed = false;
                while (fg[sp] < hi) {
                    f = f + 1u;
                    if (!rtake(ovf, f > FUEL_LOOK)) { return look_make(LK_INDET, 0u, 0u, 0u); }
                    let gp = fg[sp];
                    fg[sp] = gp + 1u;
                    if (gp == ignore_gp) { continue; }
                    let g = ld4_glob0(gp);
                    if (!vis_accessible(g.y, fromlvl, ovf)) { continue; }
                    let tg = al_gtarget(gp);
                    if (tg == 0u) { ast[sp] = ast[sp] | 2u; continue; }
                    if (tg == NONE) { continue; }
                    let T = tg - 1u;
                    var cyc = false;
                    for (var ii = 0u; ii <= sp; ii = ii + 1u) {
                        if (fc[ii] == T) { cyc = true; }
                    }
                    if (cyc) { continue; }
                    if (sp + 1u >= LK_DEPTH) {
                        (*ovf).bits = (*ovf).bits | OVF_DEPTH;
                        continue;
                    }
                    sp = sp + 1u;
                    fc[sp] = T;
                    fg[sp] = NONE;
                    fvia[sp] = gp;
                    ares[sp] = 0u;
                    avis[sp] = 0u;
                    ast[sp] = 0u;
                    pushed = true;
                    break;
                }
                if (pushed) { continue; }
                if ((ast[sp] & 1u) != 0u) {
                    if ((ast[sp] & 4u) != 0u) {
                        ret = look_make(LK_FOUND, ares[sp], avis[sp], 1u);
                    } else {
                        ret = look_make(LK_FOUND, ares[sp], avis[sp], 0u);
                    }
                } else if ((ast[sp] & 2u) != 0u) {
                    ret = look_make(LK_WEAK, 0u, 0u, 0u);
                } else {
                    ret = look_make(LK_ABSENT, 0u, 0u, 0u);
                }
            }
        }
        if (sp == 0u) { return ret; }
        let gp2 = fvia[sp];
        sp = sp - 1u;
        have = false;
        if (ret.status == LK_INDET) { return ret; }
        if (ret.status == LK_WEAK) {
            ast[sp] = ast[sp] | 2u;
        } else if (ret.status == LK_FOUND && vis_accessible(ret.vis, fc[sp], ovf)) {
            let v = vis_min(ret.vis, ld4_glob0(gp2).y, ovf);
            if ((ast[sp] & 1u) == 0u) {
                ast[sp] = ast[sp] | 1u;
                ares[sp] = ret.res;
                avis[sp] = v;
            } else if (ares[sp] != ret.res) {
                ast[sp] = ast[sp] | 4u;
            } else if (vis_ge(v, avis[sp], ovf)) {
                avis[sp] = v;
            }
            if ((ret.flags & 1u) != 0u) { ast[sp] = ast[sp] | 4u; }
        }
    }
    return look_make(LK_ABSENT, 0u, 0u, 0u);
}

fn prim_of(name: u32) -> u32 {
    if (name == NONE) { return 0u; }
    for (var i = 0u; i < 19u; i = i + 1u) {
        if (ld_wk(WK_PRIM0 + i) == name) { return res_make(RC_PRIM, i); }
    }
    return 0u;
}

fn lex_lookup(m: u32, cr: u32, ns: u32, name: u32, ignore_gp: u32, own: vec3<u32>,
              ovf: ptr<function, RFuel>) -> Look {
    var stage = 0u;
    var weak = false;
    var pre = 0u;
    loop {
        var cont = m;
        if (stage != 0u) { cont = pre - 1u; }
        let lr = look_in(cont, ns, name, ignore_gp, own, m, ovf);
        if (stage == 0u) {
            if (lr.status == LK_FOUND || lr.status == LK_INDET) { return lr; }
            weak = lr.status == LK_WEAK;
            if (ns == NS_TYPE) {
                let c2 = ext_find(cr, name, ovf);
                if (c2 != NONE) { return look_make(LK_FOUND, res_make(RC_DEF, ld_croot_def(c2)), PUBLIC, 0u); }
            }
            pre = al_cprelude(cr);
            if (pre == 0u) { return look_make(LK_INDET, 0u, 0u, 0u); }
            if (pre != NONE) {
                stage = 1u;
                continue;
            }
            break;
        } else {
            if (lr.status == LK_FOUND && vis_accessible(lr.vis, m, ovf)) { return lr; }
            if (lr.status == LK_INDET || lr.status == LK_WEAK) { return look_make(LK_INDET, 0u, 0u, 0u); }
            break;
        }
    }
    if (ns == NS_TYPE) {
        let pr = prim_of(name);
        if (pr != 0u) { return look_make(LK_FOUND, pr, PUBLIC, 0u); }
    }
    if (weak) { return look_make(LK_WEAK, 0u, 0u, 0u); }
    return look_make(LK_ABSENT, 0u, 0u, 0u);
}
