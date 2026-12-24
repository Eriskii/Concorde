// Def lookup by node over the d0 binding.
fn def_of_node0(n_defs: u32, node: u32, ovf: ptr<function, RFuel>) -> u32 {
    var lo = 0u;
    var hi = n_defs;
    for (var f = 0u; f < BIN_STEPS && lo < hi; f = f + 1u) {
        if (!rtake(ovf, false)) { break; }
        let mid = (lo + hi) >> 1u;
        if (ld4_d0(mid).x < node) { lo = mid + 1u; } else { hi = mid; }
    }
    if (lo < n_defs && ld4_d0(lo).x == node) { return lo; }
    return NONE;
}
