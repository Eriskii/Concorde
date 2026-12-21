// @kernel res_import_round
@compute @workgroup_size(256)
fn res_import_round(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pr = part_range(ld_n(0u), p_part(), p_parts());
    let ik = pr.x + gid.x;
    if (ik >= pr.y) { return; }
    if (al_istate(ik) != 0u) { return; }
    if ((ld4_imp0(ik).x & IMP_INACTIVE) != 0u) {
        as_istate(ik, 1u);
        return;
    }
    var ovf = rfuel(rcap(RES_CAP_ROUND, RES_WIDE_ROUND));
    let rnd = ld_round(0u);
    if (process_import(ik, false, &ovf)) {
        aa_status(ST_CHANGED0 + rnd, 1u);
    }
    if (al_istate(ik) == 0u) {
        aa_status(ST_PEND0 + rnd, 1u);
    }
}

// @kernel res_import_final
@compute @workgroup_size(1)
fn res_import_final(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) { return; }
    if (!rf_alive() || al_status(ST_FIN_DONE) != 0u) { return; }
    var ovf = rfuel(RES_CAP_FINAL);
    let n = ld_counts(SLOT_IMPORTS);
    var pass_idx = al_status(ST_FIN_PASS);
    var ik = al_status(ST_FIN_NEXT);
    var any = al_status(ST_FIN_ANY) != 0u;
    var done = false;
    while (pass_idx < 64u) {
        if (ik >= n) {
            if (!any) {
                done = true;
                break;
            }
            pass_idx = pass_idx + 1u;
            ik = 0u;
            any = false;
            continue;
        }
        if (ovf.g.left + ovf.g.run < RES_WIDE_ROUND) { break; }
        if (!rtake(&ovf, false)) { break; }
        if (al_istate(ik) == 0u) {
            if ((ld4_imp0(ik).x & IMP_INACTIVE) != 0u) {
                as_istate(ik, 1u);
            } else {
                let ch = process_import(ik, true, &ovf);
                if (ch) { any = true; }
            }
        }
        ik = ik + 1u;
    }
    if (pass_idx >= 64u) { done = true; }
    as_status(ST_FIN_PASS, pass_idx);
    as_status(ST_FIN_NEXT, ik);
    as_status(ST_FIN_ANY, select(0u, 1u, any));
    if (done) { as_status(ST_FIN_DONE, 1u); }
}
