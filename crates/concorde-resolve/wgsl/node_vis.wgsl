// Visibility written on item node `node` in modv `modv`.
fn node_vis(node: u32, modv: u32, ovf: ptr<function, RFuel>) -> u32 {
    if (modv == NONE) { return PUBLIC; }
    let v = flags_of(ld_head(node)) & A_VIS_MASK;
    if (v == A_VIS_PUB) { return PUBLIC; }
    if (v == A_VIS_CRATE) { return ld_croot(ld4_cinfo(modv).w); }
    if (v == A_VIS_SELF) { return modv; }
    if (v == A_VIS_SUPER) {
        let p = ld4_cinfo(modv).y;
        return select(modv, p, p != NONE);
    }
    if (v == A_VIS_IN) {
        let vp = find_child(node, K_VIS_PATH, ovf);
        if (vp == NONE) { return modv; }
        let end = vp + ld_size(vp);
        let root = ld_croot(ld4_cinfo(modv).w);
        var nseg = 0u;
        for (var c = vp + 1u; c < end; c = c + ld_size(c)) {
            if (!rtake(ovf, nseg >= FUEL_KIDS)) { return modv; }
            nseg = nseg + 1u;
        }
        if (nseg == 0u) { return modv; }
        let s0 = ld_payload(vp + 1u);
        var S = root;
        var skip = 0u;
        if (s0 == SYM_CRATE) { S = root; skip = 1u; }
        else if (s0 == SYM_SELF_LOWER) { S = modv; skip = 1u; }
        else if (s0 == SYM_SUPER) {
            S = modv;
            for (var c = vp + 1u; c < end && ld_payload(c) == SYM_SUPER; c = c + ld_size(c)) {
                if (!rtake(ovf, skip >= FUEL_KIDS)) { return modv; }
                let p = ld4_cinfo(S).y;
                S = select(S, p, p != NONE);
                skip = skip + 1u;
            }
        }
        let k = nseg - skip;
        var m = 0u;
        var c3 = modv;
        while (c3 != NONE && c3 != S) {
            if (!rtake(ovf, m >= FUEL_CONTS)) { return modv; }
            c3 = ld4_cinfo(c3).y;
            m = m + 1u;
        }
        if (c3 != S) { return modv; }
        return ancestor_module(modv, select(0u, m - k, m >= k), ovf);
    }
    return modv;
}
