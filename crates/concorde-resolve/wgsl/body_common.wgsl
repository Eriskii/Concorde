// Helpers shared by body counts and body path passes.
fn body_path_kind(k: u32) -> bool {
    return k == K_E_PATH || k == K_TY_PATH || k == K_TRAIT_BOUND || k == K_PAT_PATH || k == K_PAT_IDENT
        || k == K_E_FIELD_INIT || k == K_PAT_FIELD;
}

fn gets_record(i: u32, k: u32) -> bool {
    let fl = flags_of(ld_head(i));
    if (k == K_USE_TREE) { return (fl & A_F_GROUP) == 0u; }
    if (!body_path_kind(k)) { return false; }
    if (k == K_E_FIELD_INIT && (fl & A_F_FI_SHORTHAND) == 0u) { return false; }
    if (k == K_PAT_FIELD && (fl & A_F_SHORTHAND) == 0u) { return false; }
    return true;
}

fn param_pattern(pr: u32, ovf: ptr<function, RFuel>) -> u32 {
    let end = pr + ld_size(pr);
    var f = 0u;
    for (var c = pr + 1u; c < end; c = c + ld_size(c)) {
        f = f + 1u;
        if (!rtake(ovf, f > FUEL_KIDS)) { break; }
        let k = kind_of(ld_head(c));
        if (k >= K_PAT_WILD && k <= K_PAT_CONST) { return c; }
    }
    return NONE;
}
