// WGSL port of `superopt_score_super_batch` (combined Hamming + scalar log-arithmetic distance).

@group(0) @binding(2) var<storage, read_write> out_scores: array<u32>;
@group(0) @binding(3) var<storage, read> n_cands_buf: array<u32>;

@compute @workgroup_size(256)
fn superopt_score_super_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let n_cands = n_cands_buf[wgpu_off[3] >> 2u];
    if (tid >= n_cands) { return; }

    let cb = (wgpu_off[0] >> 2u) + tid * 50u;
    let header = cands_buf[cb];
    let n_insts = min(header & 0xFFu, 24u);
    let out_reg = min((header >> 8u) & 0xFFu, 31u);
    let n_in = min(vecs_word(3u), 8u);
    let n_vecs = min(vecs_word(2u), 64u);
    let ty = vecs_word(0u);
    let mask = super_mask();

    var bit_err = 0u;
    var vec_mismatches = 0u;

    if (ty != 4u) {
        let bits = min(vecs_word(1u), 64u);
        let sm = bits - 1u;
        let max_regs = select(
            32u,
            16u,
            n_insts <= 12u && n_in + n_insts <= 16u && out_reg < 16u,
        );
        for (var v: u32 = 0u; v < n_vecs; v = v + 1u) {
            for (var i: u32 = 0u; i < n_in; i = i + 1u) {
                sregs[i] = u64_and(super_input(v, i).lo, mask);
            }
            for (var k: u32 = 0u; k < n_insts; k = k + 1u) {
                let inst = SuperInst(
                    cands_buf[cb + 2u + 2u * k],
                    cands_buf[cb + 3u + 2u * k],
                );
                sregs[n_in + k] = eval_scalar_super(inst, max_regs, bits, sm, mask);
            }
            let got_lo = sregs[out_reg];
            let exp_lo = u64_and(super_expected(v).lo, mask);
            let xor_lo = u64_xor(got_lo, exp_lo);
            if (u64_ne(xor_lo, u64_zero())) {
                vec_mismatches = vec_mismatches + 1u;
                let ham = u64_popcount(xor_lo);
                let d1 = u64_sub(got_lo, exp_lo);
                let d2 = u64_sub(exp_lo, got_lo);
                let diff = u64_select(d2, d1, u64_lt(d1, d2));
                let arith = 64u - u64_clz(diff);
                bit_err = bit_err + ham * 4u + arith;
            }
        }
    } else {
        for (var v: u32 = 0u; v < n_vecs; v = v + 1u) {
            for (var i: u32 = 0u; i < n_in; i = i + 1u) {
                vregs[i] = super_input(v, i);
            }
            for (var k: u32 = 0u; k < n_insts; k = k + 1u) {
                let inst = SuperInst(
                    cands_buf[cb + 2u + 2u * k],
                    cands_buf[cb + 3u + 2u * k],
                );
                vregs[n_in + k] = eval_super_one(inst);
            }
            let got = vregs[out_reg];
            let exp = super_expected(v);
            let xor_lo = u64_xor(got.lo, exp.lo);
            let xor_hi = u64_xor(got.hi, exp.hi);
            if (u64_ne(xor_lo, u64_zero()) || u64_ne(xor_hi, u64_zero())) {
                vec_mismatches = vec_mismatches + 1u;
                let ham = u64_popcount(xor_lo) + u64_popcount(xor_hi);
                bit_err = bit_err + ham * 4u;
            }
        }
    }

    let wb = (wgpu_off[2] >> 2u) + tid * 2u;
    out_scores[wb] = bit_err;
    out_scores[wb + 1u] = vec_mismatches;
}
