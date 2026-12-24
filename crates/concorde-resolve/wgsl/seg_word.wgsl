// Segment word of a path segment node, from the kernel's payload/tok_lo/wk/tok_ctx/ctx_crate bindings.
fn seg_word(own_crate: u32, seg_node: u32, has_hyg: u32) -> u32 {
    let s = ld_payload(seg_node);
    if (s == SYM_CRATE) { return SEG_CRATE; }
    if (s == SYM_SELF_LOWER) { return SEG_SELF_MOD; }
    if (s == SYM_SUPER) { return SEG_SUPER; }
    if (s == SYM_SELF_UPPER) { return SEG_SELF_TY; }
    if (s == ld_wk(WK_DOLLAR_CRATE)) {
        var k = own_crate;
        if (has_hyg != 0u) {
            let cc = ld_ctx_crate(ld_tok_ctx(ld_tok_lo(seg_node)));
            if (cc != NONE) { k = cc; }
        }
        return SEG_DOLLAR | k;
    }
    return s;
}
