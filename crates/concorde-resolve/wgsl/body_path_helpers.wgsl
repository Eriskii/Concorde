// Helpers for res_body_paths and res_head_paths.
fn name_ctx(bind: u32, hy: u32) -> u32 {
    if (hy == 0u) { return 0u; }
    let fl = flags_of(ld_head(bind));
    let nt = ld_tok_lo(bind) + select(0u, 1u, (fl & A_F_PAT_REF) != 0u)
        + select(0u, 1u, (fl & A_F_PAT_MUT) != 0u);
    return ld_tok_ctx(nt);
}

fn same_local_ctx(bind: u32, vis: u32, u: u32, hy: u32, n_ctx: u32) -> bool {
    if (hy == 0u) { return true; }
    let b = name_ctx(bind, hy);
    var c = ld_tok_ctx(ld_tok_lo(u));
    for (var s = 0u; s < LOCAL_MARKS; s = s + 1u) {
        if (c == b) { return true; }
        var p = NONE;
        if (n_ctx != 0u) { p = ld_ctx_crate(2u * n_ctx + c); }
        if (p == NONE) { return false; }
        let def = ld_ctx_crate(3u * n_ctx + c);
        if (def != NONE && vis > def) { return false; }
        c = p;
    }
    return c == b;
}

fn binding_scope(i: u32, b: u32, end: u32, vf: ptr<function, u32>, se: ptr<function, u32>,
                 ovf: ptr<function, RFuel>) {
    var owner = ld_parent(i);
    var f = 0u;
    while (owner != NONE && owner > b) {
        f = f + 1u;
        if (!rtake(ovf, f > FUEL_UP)) {
            owner = NONE;
            break;
        }
        let ok = kind_of(ld_head(owner));
        if (ok == K_STMT_LET || ok == K_ARM || ok == K_E_CLOSURE || ok == K_E_FOR || ok == K_E_LET) { break; }
        owner = ld_parent(owner);
    }
    *vf = i + 1u;
    *se = end;
    var ok = 0u;
    if (owner != NONE && owner > b) { ok = kind_of(ld_head(owner)); }
    var oend = 0u;
    if (owner != NONE) { oend = owner + ld_size(owner); }
    if (ok == K_STMT_LET) {
        *vf = oend;
        let blk = ld_parent(owner);
        *se = blk + ld_size(blk);
    } else if (ok == K_ARM || ok == K_E_CLOSURE) {
        *vf = owner + 1u;
        *se = oend;
    } else if (ok == K_E_FOR) {
        var last = owner + 1u;
        var c = owner + 1u;
        var fk = 0u;
        while (c < oend) {
            fk = fk + 1u;
            if (!rtake(ovf, fk > FUEL_KIDS)) { break; }
            last = c;
            c = c + ld_size(c);
        }
        *vf = last;
        *se = oend;
    } else if (ok == K_E_LET) {
        *vf = oend;
        var q = ld_parent(owner);
        var fu = 0u;
        while (q != NONE && q > b && kind_of(ld_head(q)) != K_E_IF && kind_of(ld_head(q)) != K_E_WHILE
               && kind_of(ld_head(q)) != K_ARM) {
            fu = fu + 1u;
            if (!rtake(ovf, fu > FUEL_UP)) {
                q = NONE;
                break;
            }
            q = ld_parent(q);
        }
        *se = *vf;
        if (q != NONE && q > b) {
            let qend = q + ld_size(q);
            var fk = 0u;
            let qk = kind_of(ld_head(q));
            if (qk == K_ARM) {
                *se = qend;
            } else if (qk == K_E_WHILE) {
                var lc = q + 1u;
                var c = q + 1u;
                while (c < qend) {
                    fk = fk + 1u;
                    if (!rtake(ovf, fk > FUEL_KIDS)) { break; }
                    lc = c;
                    c = c + ld_size(c);
                }
                *se = lc + ld_size(lc);
            } else {
                *se = qend;
                var in_cond = false;
                var c = q + 1u;
                while (c < qend) {
                    fk = fk + 1u;
                    if (!rtake(ovf, fk > FUEL_KIDS)) { break; }
                    if (c <= owner && owner < c + ld_size(c)) {
                        in_cond = true;
                        c = c + ld_size(c);
                        continue;
                    }
                    if (in_cond && kind_of(ld_head(c)) == K_E_BLOCK) {
                        *se = c + ld_size(c);
                        break;
                    }
                    c = c + ld_size(c);
                }
            }
        }
    }
}

fn status_of(ovf: ptr<function, RFuel>) -> u32 {
    var s = 0u;
    if (((*ovf).bits & OVF_DEPTH) != 0u) { s = s | BST_DEPTH; }
    if (((*ovf).bits & OVF_FUEL) != 0u) { s = s | BST_FUEL; }
    return s;
}
