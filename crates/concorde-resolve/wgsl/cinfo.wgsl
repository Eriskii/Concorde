// Container info helpers over the kernel's cinfo/croot bindings.
fn is_ancestor_or_self(anc: u32, c0: u32, ovf: ptr<function, RFuel>) -> bool {
    var c = c0;
    for (var f = 0u; c != NONE; f = f + 1u) {
        if (!rtake(ovf, f >= FUEL_CONTS)) { return false; }
        if (c == anc) { return true; }
        c = ld4_cinfo(c).y;
    }
    return false;
}

fn vis_accessible(vis: u32, fromm: u32, ovf: ptr<function, RFuel>) -> bool {
    if (vis == PUBLIC) { return true; }
    return is_ancestor_or_self(vis, fromm, ovf);
}

fn vis_ge(a: u32, b: u32, ovf: ptr<function, RFuel>) -> bool {
    if (a == PUBLIC) { return true; }
    return b != PUBLIC && is_ancestor_or_self(a, b, ovf);
}

fn vis_min(a: u32, b: u32, ovf: ptr<function, RFuel>) -> u32 {
    if (vis_ge(a, b, ovf)) { return b; }
    return a;
}

fn ancestor_module(m0: u32, steps0: u32, ovf: ptr<function, RFuel>) -> u32 {
    var m = m0;
    var steps = steps0;
    while (steps > 0u && m != NONE) {
        if (!rtake(ovf, false)) { break; }
        m = ld4_cinfo(m).y;
        steps = steps - 1u;
    }
    return m;
}
