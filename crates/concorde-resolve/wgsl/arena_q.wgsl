// Bits of the head/size/payload bindings used by the query kernel (no parent/tok_lo).
fn find_child(i: u32, k: u32, ovf: ptr<function, RFuel>) -> u32 {
    let end = i + ld_size(i);
    var c = i + 1u;
    var seen = 0u;
    for (var f = 0u; c < end && seen < 16u; f = f + 1u) {
        if (!rtake(ovf, f >= FUEL_KIDS)) { return NONE; }
        let ck = kind_of(ld_head(c));
        if (ck == k) { return c; }
        if (ck != K_ATTR) { seen = seen + 1u; }
        c = c + ld_size(c);
    }
    return NONE;
}
