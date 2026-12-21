// use-tree helpers.
fn tree_segs(t: u32, ovf: ptr<function, RFuel>) -> u32 {
    let end = t + ld_size(t);
    var c = t + 1u;
    var n = 0u;
    while (c < end && kind_of(ld_head(c)) == K_PATH_SEG) {
        if (!rtake(ovf, n >= FUEL_KIDS)) { break; }
        n = n + 1u;
        c = c + ld_size(c);
    }
    return n;
}

fn tree_chain(leaf: u32, chain: ptr<function, array<u32, 16>>, use_node: ptr<function, u32>) -> u32 {
    var n = 0u;
    var t = leaf;
    *use_node = NONE;
    while (n < CHAIN_MAX) {
        (*chain)[n] = t;
        n = n + 1u;
        let p = ld_parent(t);
        if (p == NONE) { break; }
        if (kind_of(ld_head(p)) == K_USE_TREE) { t = p; continue; }
        if (kind_of(ld_head(p)) == K_USE) { *use_node = p; }
        break;
    }
    return n;
}
