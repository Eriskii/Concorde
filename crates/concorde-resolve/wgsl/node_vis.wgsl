// Visibility written on item node `node` in modv `modv`.
// Structured single-return form: on the Intel Vulkan driver (Xe) the earlier early-return-in-loop version of this
// function returned `modv` for `pub(in ...)` items, leaving their visibility wrong.
fn node_vis(node: u32, modv: u32, ovf: ptr<function, RFuel>) -> u32 {
    var out = modv;
    if (modv == NONE) {
        out = PUBLIC;
    } else {
        let v = flags_of(ld_head(node)) & A_VIS_MASK;
        if (v == A_VIS_PUB) {
            out = PUBLIC;
        } else if (v == A_VIS_CRATE) {
            out = ld_croot(ld4_cinfo(modv).w);
        } else if (v == A_VIS_SUPER) {
            let p = ld4_cinfo(modv).y;
            out = select(modv, p, p != NONE);
        } else if (v == A_VIS_IN) {
            let vp = find_child(node, K_VIS_PATH, ovf);
            if (vp != NONE) {
                let end = vp + ld_size(vp);
                var nseg = 0u;
                var ok = true;
                var c = vp + 1u;
                while (ok && c < end) {
                    if (!rtake(ovf, nseg >= FUEL_KIDS)) {
                        ok = false;
                    } else {
                        nseg = nseg + 1u;
                        c = c + ld_size(c);
                    }
                }
                if (ok && nseg > 0u) {
                    let s0 = ld_payload(vp + 1u);
                    var S = ld_croot(ld4_cinfo(modv).w);
                    var skip = 0u;
                    if (s0 == SYM_CRATE) {
                        skip = 1u;
                    } else if (s0 == SYM_SELF_LOWER) {
                        S = modv;
                        skip = 1u;
                    } else if (s0 == SYM_SUPER) {
                        S = modv;
                        var sc = vp + 1u;
                        while (ok && sc < end && ld_payload(sc) == SYM_SUPER) {
                            if (!rtake(ovf, skip >= FUEL_KIDS)) {
                                ok = false;
                            } else {
                                let p = ld4_cinfo(S).y;
                                S = select(S, p, p != NONE);
                                skip = skip + 1u;
                                sc = sc + ld_size(sc);
                            }
                        }
                    }
                    if (ok) {
                        let k = nseg - skip;
                        var m = 0u;
                        var c3 = modv;
                        while (ok && c3 != NONE && c3 != S) {
                            if (!rtake(ovf, m >= FUEL_CONTS)) {
                                ok = false;
                            } else {
                                c3 = ld4_cinfo(c3).y;
                                m = m + 1u;
                            }
                        }
                        if (ok && c3 == S) {
                            let steps = select(0u, m - k, m >= k);
                            out = ancestor_module(modv, steps, ovf);
                        }
                    }
                }
            }
        }
    }
    return out;
}
