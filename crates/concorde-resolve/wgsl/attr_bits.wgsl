// attr_bits helper.
fn attr_bits(i: u32, ovf: ptr<function, RFuel>) -> u32 {
    let end = i + ld_size(i);
    var c = i + 1u;
    var bits = 0u;
    for (var f = 0u; c < end && kind_of(ld_head(c)) == K_ATTR; f = f + 1u) {
        if (!rtake(ovf, f >= FUEL_KIDS)) { break; }
        let s = ld_payload(c);
        if (s != NONE) {
            if (s == ld_wk(WK_MACRO_EXPORT)) { bits = bits | DA_MACRO_EXPORT; }
            if (s == ld_wk(WK_MACRO_USE)) { bits = bits | DA_MACRO_USE; }
            if (s == ld_wk(WK_PRELUDE_IMPORT)) { bits = bits | DA_PRELUDE_IMPORT; }
            if (s == ld_wk(WK_NON_EXHAUSTIVE)) { bits = bits | DA_NON_EXHAUSTIVE; }
            if (s == ld_wk(WK_NO_IMPLICIT_PRELUDE)) { bits = bits | DA_NO_IMPLICIT_PRELUDE; }
            if (s == ld_wk(WK_BUILTIN_MACRO)) { bits = bits | DA_BUILTIN_MACRO; }
        }
        c = c + ld_size(c);
    }
    return bits;
}
