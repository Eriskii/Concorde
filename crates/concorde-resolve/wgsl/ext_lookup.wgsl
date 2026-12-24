// 64-bit entry key helpers over the kernel's ext_key/ext_val bindings.
fn ext_lookup(n_ext: u32, krate: u32, name: u32, ovf: ptr<function, RFuel>) -> u32 {
    let key = vec2<u32>(name, krate);
    var lo = 0u;
    var hi = n_ext;
    for (var f = 0u; f < BIN_STEPS && lo < hi; f = f + 1u) {
        if (!rtake(ovf, false)) { break; }
        let mid = (lo + hi) >> 1u;
        if (key_lt(ld2_ext_key(mid), key)) { lo = mid + 1u; } else { hi = mid; }
    }
    if (lo < n_ext && key_eq(ld2_ext_key(lo), key)) { return ld_ext_val(lo); }
    return NONE;
}
