// Crate index of node, over the crates binding.
fn crate_of_node(n_crates: u32, node: u32, ovf: ptr<function, RFuel>) -> u32 {
    var lo = 0u;
    var hi = n_crates;
    for (var f = 0u; f < BIN_STEPS && lo < hi; f = f + 1u) {
        if (!rtake(ovf, false)) { break; }
        let mid = (lo + hi) >> 1u;
        if (node >= ld4_crates(mid).z) { lo = mid + 1u; } else { hi = mid; }
    }
    let cr = ld4_crates(lo);
    if (lo < n_crates && node >= cr.y && node < cr.z) { return lo; }
    return NONE;
}
