// Segment count of a use-tree leaf and its trailing-self drop/root flags.
fn imp_seg_count(leaf: u32, drop_self: ptr<function, u32>, root_global: ptr<function, u32>,
                 ovf: ptr<function, RFuel>) -> u32 {
    var chain: array<u32, 16>;
    var use_node = 0u;
    let depth = tree_chain(leaf, &chain, &use_node);
    var total = 0u;
    for (var i = 0u; i < depth; i = i + 1u) { total = total + tree_segs(chain[i], ovf); }
    let top = chain[depth - 1u];
    if ((flags_of(ld_head(top)) & A_F_GLOBAL) != 0u) { *root_global = 1u; } else { *root_global = 0u; }
    *drop_self = 0u;
    let nl = tree_segs(leaf, ovf);
    if (nl > 0u && total >= 2u && (flags_of(ld_head(leaf)) & A_F_GLOB) == 0u) {
        var c = leaf + 1u;
        var last = NONE;
        for (var i = 0u; i < nl; i = i + 1u) {
            if (!rtake(ovf, false)) { break; }
            last = c;
            c = c + ld_size(c);
        }
        if (last != NONE && ld_payload(last) == SYM_SELF_LOWER) { *drop_self = 1u; }
    }
    return total - (*drop_self) + (*root_global);
}
