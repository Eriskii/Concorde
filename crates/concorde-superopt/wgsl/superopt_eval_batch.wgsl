// WGSL port of `superopt_eval_batch` (legacy 8-op scalar evaluator).

@group(0) @binding(2) var<storage, read_write> match_count: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> match_indices: array<u32>;
@group(0) @binding(4) var<storage, read> n_cands_buf: array<u32>;
@group(0) @binding(5) var<storage, read> max_matches_buf: array<u32>;

fn legacy_const(c: u32) -> U64 {
    let b = 8u + (c & 3u) * 2u;
    return U64(vecs_word(b), vecs_word(b + 1u));
}

fn legacy_input_lo(v: u32, i: u32) -> U64 {
    let b = 16u + (v * 4u + i) * 2u;
    return U64(vecs_word(b), vecs_word(b + 1u));
}

fn legacy_expected_lo(v: u32) -> U64 {
    let b = 528u + v * 2u;
    return U64(vecs_word(b), vecs_word(b + 1u));
}

fn legacy_reg(idx: u32, mask: U64) -> U64 {
    if (idx < 12u) { return u64_and(sregs[idx], mask); }
    return u64_zero();
}

fn eval_one_inst_legacy(inst: SuperInst, bits: u32, sm: u32, mask: U64) -> U64 {
    let op = inst.word0 & 0xFFu;
    let a = (inst.word0 >> 8u) & 0xFFu;
    let b = (inst.word0 >> 16u) & 0xFFu;
    let c = (inst.word0 >> 24u) & 0xFFu;

    let ra = legacy_reg(a, mask);
    let rb = legacy_reg(b, mask);
    let rc = legacy_reg(c, mask);
    var imm = u64_and(u64_sext_u32(inst.imm), mask);
    if (op == 46u) { imm = u64_and(legacy_const(inst.imm & 3u), mask); }

    var res = u64_zero();
    switch (op) {
        case 0u: { res = u64_zero(); }
        case 1u, 46u: { res = imm; }
        case 2u: { res = ra; }
        case 3u: { res = u64_add(ra, rb); }
        case 4u: { res = u64_sub(ra, rb); }
        case 5u: { res = u64_mul_low(ra, rb); }
        case 6u: { res = u64_and(ra, rb); }
        case 7u: { res = u64_or(ra, rb); }
        case 8u: { res = u64_xor(ra, rb); }
        case 9u: { res = u64_and(ra, u64_not(rb)); }
        case 10u: { res = u64_or(ra, u64_not(rb)); }
        case 11u: { res = u64_xor(ra, u64_not(rb)); }
        case 12u: { res = u64_shl(ra, rb.lo & sm); }
        case 13u: { res = u64_shr(ra, rb.lo & sm); }
        case 14u: { res = u64_sar(u64_sext(ra, bits), rb.lo & sm); }
        case 15u: {
            let s = rb.lo & sm;
            if (s == 0u) { res = ra; }
            else { res = u64_or(u64_shr(ra, s), u64_shl(ra, bits - s)); }
        }
        case 16u: { res = u64_sub(u64_zero(), ra); }
        case 17u: { res = u64_not(ra); }
        case 18u: {
            if (u64_eq(ra, u64_zero())) { res = u64_from32(bits); }
            else { res = u64_from32(u64_clz(ra) - (64u - bits)); }
        }
        case 19u: { res = u64_shr(u64_reverse_bits(ra), 64u - bits); }
        case 20u: { res = rev64_bytes(ra, bits); }
        case 21u: { res = u64_add(rc, u64_mul_low(ra, rb)); }
        case 22u: { res = u64_sub(rc, u64_mul_low(ra, rb)); }
        case 23u: { res = u64_select(u64_zero(), u64_one(), u64_eq(ra, rb)); }
        case 24u: { res = u64_select(u64_zero(), u64_one(), u64_ne(ra, rb)); }
        case 25u: {
            res = u64_select(u64_zero(), u64_one(), u64_slt(u64_sext(ra, bits), u64_sext(rb, bits)));
        }
        case 26u: { res = u64_select(u64_zero(), u64_one(), u64_lt(ra, rb)); }
        case 27u: {
            res = u64_select(u64_zero(), u64_one(), u64_sle(u64_sext(ra, bits), u64_sext(rb, bits)));
        }
        case 28u: { res = u64_select(u64_zero(), u64_one(), u64_le(ra, rb)); }
        case 29u: { res = u64_select(rc, rb, u64_ne(ra, u64_zero())); }
        case 30u: { res = u64_select(u64_add(rc, u64_one()), rb, u64_ne(ra, u64_zero())); }
        case 31u: { res = u64_select(u64_not(rc), rb, u64_ne(ra, u64_zero())); }
        case 32u: { res = u64_select(u64_sub(u64_zero(), rc), rb, u64_ne(ra, u64_zero())); }
        case 33u: { res = u64_add(ra, imm); }
        case 34u: { res = u64_sub(ra, imm); }
        case 35u: { res = u64_and(ra, imm); }
        case 36u: { res = u64_or(ra, imm); }
        case 37u: { res = u64_xor(ra, imm); }
        case 38u: { res = u64_shl(ra, inst.imm & sm); }
        case 39u: { res = u64_shr(ra, inst.imm & sm); }
        case 40u: { res = u64_sar(u64_sext(ra, bits), inst.imm & sm); }
        case 41u: {
            let s = inst.imm & sm;
            if (s == 0u) { res = ra; }
            else { res = u64_or(u64_shr(ra, s), u64_shl(ra, bits - s)); }
        }
        case 42u: {
            let lsb = min(b, bits - 1u);
            let fw = clamp_u32(c, 1u, bits - lsb);
            let fmask = u64_low_mask(fw);
            res = u64_and(u64_shr(ra, lsb), fmask);
        }
        case 43u: {
            let lsb = min(b, bits - 1u);
            let fw = clamp_u32(c, 1u, bits - lsb);
            let sh = 64u - fw;
            res = u64_sar(u64_shl(u64_shr(ra, lsb), sh), sh);
        }
        case 44u: { res = u64_select(u64_zero(), u64_one(), !u64_is_neg(u64_sext(ra, bits))); }
        case 45u: { res = u64_select(u64_zero(), u64_one(), u64_eq(ra, u64_zero())); }
        case 47u: { res = u64_add(ra, u64_shl(rb, c & sm)); }
        case 48u: { res = u64_add(ra, u64_shr(rb, c & sm)); }
        case 49u: { res = u64_sub(ra, u64_shl(rb, c & sm)); }
        case 50u: { res = u64_sub(ra, u64_shr(rb, c & sm)); }
        case 51u: { res = u64_and(ra, u64_shl(rb, c & sm)); }
        case 52u: { res = u64_and(ra, u64_shr(rb, c & sm)); }
        case 53u: { res = u64_or(ra, u64_shl(rb, c & sm)); }
        case 54u: { res = u64_or(ra, u64_shr(rb, c & sm)); }
        case 55u: { res = u64_xor(ra, u64_shl(rb, c & sm)); }
        case 56u: { res = u64_xor(ra, u64_shr(rb, c & sm)); }
        default: { res = u64_zero(); }
    }
    return u64_and(res, mask);
}

@compute @workgroup_size(256)
fn superopt_eval_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let n_cands = n_cands_buf[wgpu_off[4] >> 2u];
    if (tid >= n_cands) { return; }

    let cb = (wgpu_off[0] >> 2u) + tid * 18u;
    let header = cands_buf[cb];
    let n_insts = min(header & 0xFFu, 8u);
    let out_reg = min((header >> 8u) & 0xFFu, 11u);
    let n_in = min(vecs_word(2u), 4u);
    let n_vecs = min(vecs_word(1u), 64u);
    let bits = vecs_word(0u);
    let sm = bits - 1u;
    let mask = U64(vecs_word(4u), vecs_word(5u));

    for (var v: u32 = 0u; v < n_vecs; v = v + 1u) {
        for (var i: u32 = 0u; i < n_in; i = i + 1u) {
            sregs[i] = u64_and(legacy_input_lo(v, i), mask);
        }
        for (var k: u32 = 0u; k < n_insts; k = k + 1u) {
            let inst = SuperInst(
                cands_buf[cb + 2u + 2u * k],
                cands_buf[cb + 3u + 2u * k],
            );
            sregs[n_in + k] = eval_one_inst_legacy(inst, bits, sm, mask);
        }
        let got = sregs[out_reg];
        let exp = u64_and(legacy_expected_lo(v), mask);
        if (u64_ne(got, exp)) { return; }
    }

    let slot = atomicAdd(&match_count[wgpu_off[2] >> 2u], 1u);
    let max_matches = max_matches_buf[wgpu_off[5] >> 2u];
    if (slot < max_matches) {
        match_indices[(wgpu_off[3] >> 2u) + slot] = tid;
    }
}
