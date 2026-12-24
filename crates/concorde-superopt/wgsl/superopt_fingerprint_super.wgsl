// WGSL port of `superopt_fingerprint_super` (128-bit Observational-Equivalence semantic fingerprints).

@group(0) @binding(2) var<storage, read_write> out_fps: array<u32>;
@group(0) @binding(3) var<storage, read> n_cands_buf: array<u32>;

@compute @workgroup_size(256)
fn superopt_fingerprint_super(@builtin(global_invocation_id) gid: vec3<u32>) {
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

    var h0 = u64_xor(U64(0x7F4A7C15u, 0x9E3779B9u), U64(n_vecs, 0u));
    var h1 = u64_xor(
        U64(0x27D4EB4Fu, 0xC2B2AE3Du),
        u64_mul_low(U64(n_vecs, 0u), U64(0x7F4A7C15u, 0x9E3779B9u)),
    );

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
            let step = u64_mul_low(U64(v + 1u, 0u), U64(0x27220A95u, 0x517CC1B7u));
            h0 = mix64_fp(u64_xor(h0, u64_add(got_lo, step)));
            h1 = mix64_fp(u64_xor(
                h1,
                u64_xor(u64_rotl(got_lo, 17u), u64_rotl(step, 31u)),
            ));
            h0 = u64_add(h0, h1);
            h1 = u64_xor(u64_rotl(h1, 23u), h0);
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
            let step = u64_mul_low(U64(v + 1u, 0u), U64(0x27220A95u, 0x517CC1B7u));
            h0 = mix64_fp(u64_xor(h0, u64_add(got.lo, step)));
            h1 = mix64_fp(u64_xor(
                h1,
                u64_xor(u64_add(got.hi, u64_rotl(got.lo, 17u)), u64_rotl(step, 31u)),
            ));
            h0 = u64_add(h0, h1);
            h1 = u64_xor(u64_rotl(h1, 23u), h0);
        }
    }

    let wb = (wgpu_off[2] >> 2u) + tid * 4u;
    out_fps[wb] = h0.lo;
    out_fps[wb + 1u] = h0.hi;
    out_fps[wb + 2u] = h1.lo;
    out_fps[wb + 3u] = h1.hi;
}
