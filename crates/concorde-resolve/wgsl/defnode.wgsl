// Def lookup by node over the sorted dnode binding.
fn def_of_node(n_defs: u32, node: u32, ovf: ptr<function, RFuel>) -> u32 {
    var lo = 0u;
    var hi = n_defs;
    for (var f = 0u; f < BIN_STEPS && lo < hi; f = f + 1u) {
        if (!rtake(ovf, false)) { break; }
        let mid = (lo + hi) >> 1u;
        if (ld_dnode(mid) < node) { lo = mid + 1u; } else { hi = mid; }
    }
    if (lo < n_defs && ld_dnode(lo) == node) { return lo; }
    return NONE;
}
