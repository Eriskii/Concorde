// WGSL port of `superopt_eval_super` (Wave 65 scalar + 128-bit NEON evaluator).

@group(0) @binding(2) var<storage, read_write> match_count: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> match_indices: array<u32>;
@group(0) @binding(4) var<storage, read> n_cands_buf: array<u32>;
@group(0) @binding(5) var<storage, read> max_matches_buf: array<u32>;

@compute @workgroup_size(256)
fn superopt_eval_super(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let n_cands = n_cands_buf[wgpu_off[4] >> 2u];
    if (tid >= n_cands) { return; }

    let cb = (wgpu_off[0] >> 2u) + tid * 50u;
    let header = cands_buf[cb];
    let n_insts = min(header & 0xFFu, 24u);
    let out_reg = min((header >> 8u) & 0xFFu, 31u);
    let n_in = min(vecs_word(3u), 8u);
    let n_vecs = min(vecs_word(2u), 64u);
    let ty = vecs_word(0u);
    let mask = super_mask();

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
            let got = sregs[out_reg];
            let exp = u64_and(super_expected(v).lo, mask);
            if (u64_ne(got, exp)) { return; }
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
            if (u64_ne(got.lo, exp.lo) || u64_ne(got.hi, exp.hi)) { return; }
        }
    }

    let slot = atomicAdd(&match_count[wgpu_off[2] >> 2u], 1u);
    let max_matches = max_matches_buf[wgpu_off[5] >> 2u];
    if (slot < max_matches) {
        match_indices[(wgpu_off[3] >> 2u) + slot] = tid;
    }
}
