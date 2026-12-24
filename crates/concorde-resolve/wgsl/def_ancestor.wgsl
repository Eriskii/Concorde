// def_ancestor helper.
fn def_ancestor(i: u32, ovf: ptr<function, RFuel>) -> u32 {
    var p = ld_parent(i);
    for (var f = 0u; p != NONE; f = f + 1u) {
        if (!rtake(ovf, f >= FUEL_UP)) { return NONE; }
        let k = kind_of(ld_head(p));
        if (k == K_FILE || is_def_kind(k)) { return p; }
        p = ld_parent(p);
    }
    return NONE;
}
