// WGSL port of `superopt_stoke_mutate_score` (Wave 84/96 on-GPU register-resident STOKE mutation).
//
// `GpuStokeParams` word layout (432 bytes / 108 u32 words):
//   0 n_seeds, 1 n_cands, 2 max_ops, 3 max_keep_dist, 4 palette_len, 5 imms_len, 6 shifts_len,
//   7 n_const_pool, 8..9 rng_seed (u64), 10..73 palette[64], 74..89 imms[16], 90..105 shifts[16],
//   106 n_trials, 107 target_max_words.
// `GpuStokeHit` word layout (216 bytes / 54 u32 words):
//   0 seed_idx, 1 bit_err, 2 vec_mismatches, 3 approx_words, 4..53 GpuSuperCand (header, pad, 24 x inst).

@group(0) @binding(2) var<storage, read> params_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> hit_counts: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> out_hits: array<u32>;

// `128 threads * 16 instructions * 8 bytes = 16 KiB` threadgroup SRAM (one private row per thread).
var<workgroup> tg_w0: array<u32, 2048>;
var<workgroup> tg_imm: array<u32, 2048>;

fn p_at(i: u32) -> u32 { return params_buf[(wgpu_off[2] >> 2u) + i]; }
fn palette_at(i: u32) -> u32 { return p_at(10u + i); }
fn imm_at(i: u32) -> u32 { return p_at(74u + i); }
fn shift_at(i: u32) -> u32 { return p_at(90u + i); }

fn seed_base(seed_idx: u32) -> u32 {
    return (wgpu_off[0] >> 2u) + seed_idx * 50u;
}

fn seed_inst_w0(seed_idx: u32, k: u32) -> u32 {
    return cands_buf[seed_base(seed_idx) + 2u + 2u * k];
}
fn seed_inst_imm(seed_idx: u32, k: u32) -> u32 {
    return cands_buf[seed_base(seed_idx) + 3u + 2u * k];
}

struct RngStep {
    val: U64,
    state: U64,
}

fn stoke_rng_next(state: U64) -> RngStep {
    let ns = u64_add(state, U64(0x7F4A7C15u, 0x9E3779B9u));
    var z = ns;
    z = u64_xor(z, u64_shr(z, 30u));
    z = u64_mul_low(z, U64(0x1CE4E5B9u, 0xBF58476Du));
    z = u64_xor(z, u64_shr(z, 27u));
    z = u64_mul_low(z, U64(0x133111EBu, 0x94D049BBu));
    return RngStep(u64_xor(z, u64_shr(z, 31u)), ns);
}

struct PickImmRes {
    out_op: u32,
    imm: u32,
    rng: U64,
}

fn stoke_pick_imm(op: u32, bits: u32, sm: u32, rng_in: U64) -> PickImmRes {
    var res = PickImmRes(op, 0u, rng_in);
    let ilen = max(p_at(5u), 1u);
    let slen = max(p_at(6u), 1u);
    if (op == 1u || op == 128u) {
        let st = stoke_rng_next(res.rng);
        res.rng = st.state;
        let r = st.val;
        if (p_at(7u) > 0u && (r.lo & 3u) == 0u) {
            res.out_op = 128u;
            res.imm = u64_rem_u32(u64_shr(r, 8u), p_at(7u));
            return res;
        }
        res.out_op = 1u;
        res.imm = imm_at(u64_rem_u32(u64_shr(r, 8u), ilen));
        return res;
    }
    if (op >= 29u && op <= 33u) {
        let st = stoke_rng_next(res.rng);
        res.rng = st.state;
        res.imm = imm_at(u64_rem_u32(st.val, ilen));
        return res;
    }
    if (op == 28u || (op >= 34u && op <= 52u)) {
        let st = stoke_rng_next(res.rng);
        res.rng = st.state;
        res.imm = shift_at(u64_rem_u32(st.val, slen)) & sm;
        return res;
    }
    if (op >= 61u && op <= 63u) {
        let st = stoke_rng_next(res.rng);
        res.rng = st.state;
        let r = st.val;
        var lsb = 0u;
        var fw = 0u;
        if ((r.lo & 1u) == 0u) {
            let s_pick = u64_rem_u32(u64_shr(r, 1u), slen + 1u);
            if (s_pick == 0u) { lsb = 0u; } else { lsb = shift_at(s_pick - 1u) & sm; }
            let max_fw = max(min(bits - lsb, 63u), 1u);
            let w_sel = u64_rem_u32(u64_shr(r, 16u), 7u);
            var cand_fw = max_fw;
            if (w_sel == 0u) { cand_fw = 1u; }
            else if (w_sel == 1u) { cand_fw = 4u; }
            else if (w_sel == 2u) { cand_fw = 8u; }
            else if (w_sel == 3u) { cand_fw = 16u; }
            else if (w_sel == 4u) { cand_fw = 24u; }
            else if (w_sel == 5u) { cand_fw = 32u; }
            fw = min(cand_fw, max_fw);
        } else {
            lsb = u64_rem_u32(u64_shr(r, 1u), bits);
            let max_fw = max(min(bits - lsb, 63u), 1u);
            fw = 1u + u64_rem_u32(u64_shr(r, 16u), max_fw);
        }
        res.imm = (lsb & 63u) | ((fw & 63u) << 8u);
        return res;
    }
    if (op >= 84u && op <= 86u) {
        let st = stoke_rng_next(res.rng);
        res.rng = st.state;
        var w = 8u;
        let pick = u64_rem_u32(st.val, 3u);
        if (pick == 1u && bits > 16u) { w = 16u; }
        else if (pick == 2u && bits > 32u) { w = 32u; }
        res.imm = min(w, bits);
        return res;
    }
    return res;
}

struct RandInstRes {
    inst: SuperInst,
    rng: U64,
}

fn stoke_make_random_inst(n_avail: u32, bits: u32, sm: u32, rng_in: U64) -> RandInstRes {
    let plen = clamp_u32(p_at(4u), 1u, 64u);
    let s0 = stoke_rng_next(rng_in);
    let s1 = stoke_rng_next(s0.state);
    let r0 = s0.val;
    let r1 = s1.val;
    let op = palette_at(u64_rem_u32(r0, plen)) & 0xFFu;
    let avail = max(n_avail, 1u);
    var a = u64_rem_u32(u64_shr(r0, 16u), avail);
    let b = u64_rem_u32(r1, avail);
    let c = u64_rem_u32(u64_shr(r1, 16u), avail);
    if (avail > 1u && ((r0.hi >> 8u) & 7u) < 3u) {
        a = avail - 1u;
    }
    let ir = stoke_pick_imm(op, bits, sm, s1.state);
    let word0 = (ir.out_op & 0xFFu) | ((a & 0xFFu) << 8u) | ((b & 0xFFu) << 16u) |
                ((c & 0xFFu) << 24u);
    return RandInstRes(SuperInst(word0, ir.imm), ir.rng);
}

fn stoke_remap_del(r: u32, dead_reg: u32, repl_reg: u32) -> u32 {
    if (r == dead_reg) { return repl_reg; }
    if (r > dead_reg) { return r - 1u; }
    return r;
}

fn stoke_remap_swap(r: u32, r0: u32, r1: u32) -> u32 {
    if (r == r0) { return r1; }
    if (r == r1) { return r0; }
    return r;
}

fn stoke_op_arity(op: u32) -> u32 {
    if (op == 0u || op == 1u || op == 128u) { return 0u; }
    if (op == 2u || op == 15u || op == 16u || op == 20u ||
        (op >= 29u && op <= 37u) || (op >= 53u && op <= 62u) ||
        op == 70u || op == 71u || (op >= 84u && op <= 86u)) {
        return 1u;
    }
    if (op == 7u || op == 8u || (op >= 72u && op <= 75u)) { return 3u; }
    return 2u;
}

fn stoke_eq_seed(row: u32, seed_idx: u32, n_insts: u32) -> bool {
    for (var k: u32 = 0u; k < n_insts; k = k + 1u) {
        if (tg_w0[row + k] != seed_inst_w0(seed_idx, k) ||
            tg_imm[row + k] != seed_inst_imm(seed_idx, k)) {
            return false;
        }
    }
    return true;
}

@compute @workgroup_size(128)
fn superopt_stoke_mutate_score(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let tid = gid.x;
    let n_cands = p_at(1u);
    if (lid >= 128u || tid >= n_cands || p_at(0u) == 0u || vecs_word(0u) == 4u) {
        return;
    }
    let n_in = min(vecs_word(3u), 8u);
    if (n_in == 0u) { return; }
    let eff_max_ops = min(p_at(2u), min(16u, 20u - n_in));
    if (eff_max_ops == 0u) { return; }

    let bits = min(vecs_word(1u), 64u);
    let sm = bits - 1u;
    let mask = super_mask();
    let n_vecs = min(vecs_word(2u), 64u);

    let n_seeds = p_at(0u);
    let seed_idx = tid % n_seeds;
    let header = cands_buf[seed_base(seed_idx)];
    let orig_n_insts = min(header & 0xFFu, eff_max_ops);
    var orig_out_reg = min((header >> 8u) & 0xFFu, n_in + orig_n_insts);
    if (orig_n_insts > 0u && orig_out_reg >= n_in + orig_n_insts) {
        orig_out_reg = n_in + orig_n_insts - 1u;
    } else if (orig_n_insts == 0u && n_in > 0u && orig_out_reg >= n_in) {
        orig_out_reg = 0u;
    }

    let max_keep = p_at(3u);
    let n_trials = clamp_u32(p_at(106u), 1u, 8u);
    let target_in = p_at(107u);
    var target_words = orig_n_insts;
    if (target_in > 0u) { target_words = min(target_in, eff_max_ops); }
    let island_bin = seed_idx & 7u;

    let rng_seed = U64(p_at(8u), p_at(9u));
    let rng_init = u64_xor(
        u64_xor(rng_seed, u64_mul_low(U64(tid, 0u), U64(0x7F4A7C15u, 0x9E3779B9u))),
        U64(0xD192ED03u, 0xD1B54A32u),
    );
    var rng = rng_init;
    let row = lid * 16u;

    for (var trial: u32 = 0u; trial < n_trials; trial = trial + 1u) {
        var n_insts = orig_n_insts;
        var out_reg = orig_out_reg;
        for (var k: u32 = 0u; k < n_insts; k = k + 1u) {
            tg_w0[row + k] = seed_inst_w0(seed_idx, k);
            tg_imm[row + k] = seed_inst_imm(seed_idx, k);
        }

        let rs = stoke_rng_next(rng);
        rng = rs.state;
        let r_step_bits = rs.val.lo & 3u;
        var n_steps = 1u;
        if (r_step_bits >= 2u) {
            if (r_step_bits == 2u) { n_steps = 2u; } else { n_steps = 3u; }
        }
        var changed = false;

        for (var step: u32 = 0u; step < n_steps; step = step + 1u) {
            let s_mv = stoke_rng_next(rng);
            rng = s_mv.state;
            let r_mv = s_mv.val;
            var mv = u64_rem_u32(r_mv, 7u);
            if (n_insts == 0u) {
                mv = 4u;
            } else if (mv == 4u && n_insts >= target_words && trial != 0u) {
                if ((r_mv.lo & 8u) == 0u) { mv = 6u; }
                else if ((r_mv.lo & 16u) == 0u) { mv = 3u; }
                else { mv = 0u; }
            }

            if (mv == 0u && n_insts > 0u) {
                let s_pos = stoke_rng_next(rng);
                rng = s_pos.state;
                let pos = u64_rem_u32(s_pos.val, n_insts);
                let plen = clamp_u32(p_at(4u), 1u, 64u);
                let s_op = stoke_rng_next(rng);
                rng = s_op.state;
                let new_op = palette_at(u64_rem_u32(s_op.val, plen)) & 0xFFu;
                let ir = stoke_pick_imm(new_op, bits, sm, rng);
                rng = ir.rng;
                let old_w0 = tg_w0[row + pos];
                let old_imm = tg_imm[row + pos];
                let w0 = (old_w0 & 0xFFFFFF00u) | (ir.out_op & 0xFFu);
                if (w0 != old_w0 || ir.imm != old_imm) { changed = true; }
                tg_w0[row + pos] = w0;
                tg_imm[row + pos] = ir.imm;
            } else if (mv == 1u && n_insts > 0u) {
                let s_pos = stoke_rng_next(rng);
                rng = s_pos.state;
                let pos = u64_rem_u32(s_pos.val, n_insts);
                let ar = stoke_op_arity(tg_w0[row + pos] & 0xFFu);
                if (ar > 0u) {
                    let avail = max(n_in + pos, 1u);
                    let s_r = stoke_rng_next(rng);
                    rng = s_r.state;
                    let r = s_r.val;
                    let which = u64_rem_u32(r, ar);
                    let reg = u64_rem_u32(u64_shr(r, 8u), avail);
                    let old_w0 = tg_w0[row + pos];
                    var w0 = old_w0;
                    if (which == 0u) {
                        w0 = (w0 & 0xFFFF00FFu) | ((reg & 0xFFu) << 8u);
                    } else if (which == 1u) {
                        w0 = (w0 & 0xFF00FFFFu) | ((reg & 0xFFu) << 16u);
                    } else {
                        w0 = (w0 & 0x00FFFFFFu) | ((reg & 0xFFu) << 24u);
                    }
                    if (w0 != old_w0) { changed = true; }
                    tg_w0[row + pos] = w0;
                }
            } else if (mv == 2u && n_insts > 0u) {
                let s_pos = stoke_rng_next(rng);
                rng = s_pos.state;
                let pos = u64_rem_u32(s_pos.val, n_insts);
                let old_w0 = tg_w0[row + pos];
                let old_imm = tg_imm[row + pos];
                let op = old_w0 & 0xFFu;
                if (op == 1u || op == 128u || (op >= 28u && op <= 52u) ||
                    (op >= 61u && op <= 63u) || (op >= 84u && op <= 86u)) {
                    let ir = stoke_pick_imm(op, bits, sm, rng);
                    rng = ir.rng;
                    let nw0 = (old_w0 & 0xFFFFFF00u) | (ir.out_op & 0xFFu);
                    if (nw0 != old_w0 || ir.imm != old_imm) { changed = true; }
                    tg_w0[row + pos] = nw0;
                    tg_imm[row + pos] = ir.imm;
                } else {
                    let avail = max(n_in + pos, 1u);
                    let s_r = stoke_rng_next(rng);
                    rng = s_r.state;
                    let reg = u64_rem_u32(s_r.val, avail);
                    let nw0 = (old_w0 & 0xFFFF00FFu) | ((reg & 0xFFu) << 8u);
                    if (nw0 != old_w0) { changed = true; }
                    tg_w0[row + pos] = nw0;
                }
            } else if (mv == 3u && n_insts > 1u) {
                let s_del = stoke_rng_next(rng);
                rng = s_del.state;
                let r_del = s_del.val;
                let pos = u64_rem_u32(r_del, n_insts);
                let dead_reg = n_in + pos;
                let ra = (tg_w0[row + pos] >> 8u) & 0xFFu;
                let rb = (tg_w0[row + pos] >> 16u) & 0xFFu;
                var cand_repl = rb;
                if ((r_del.hi & 1u) == 0u) { cand_repl = ra; }
                var repl_reg = 0u;
                if (cand_repl < dead_reg) { repl_reg = cand_repl; }
                else if (ra < dead_reg) { repl_reg = ra; }
                for (var k: u32 = pos; k + 1u < n_insts; k = k + 1u) {
                    let nw0 = tg_w0[row + k + 1u];
                    let nim = tg_imm[row + k + 1u];
                    let op_k = nw0 & 0xFFu;
                    let a_k = stoke_remap_del((nw0 >> 8u) & 0xFFu, dead_reg, repl_reg);
                    let b_k = stoke_remap_del((nw0 >> 16u) & 0xFFu, dead_reg, repl_reg);
                    let c_k = stoke_remap_del((nw0 >> 24u) & 0xFFu, dead_reg, repl_reg);
                    tg_w0[row + k] = op_k | (a_k << 8u) | (b_k << 16u) | (c_k << 24u);
                    tg_imm[row + k] = nim;
                }
                out_reg = stoke_remap_del(out_reg, dead_reg, repl_reg);
                n_insts = n_insts - 1u;
                changed = true;
            } else if (mv == 6u && n_insts >= 2u) {
                let s_f = stoke_rng_next(rng);
                rng = s_f.state;
                let r_f = s_f.val;
                let pos = u64_rem_u32(r_f, n_insts - 1u);
                let r_p = n_in + pos;
                let r_p1 = r_p + 1u;
                let w0 = tg_w0[row + pos];
                let w1 = tg_w0[row + pos + 1u];
                var a0 = (w0 >> 8u) & 0xFFu;
                var b0 = (w0 >> 16u) & 0xFFu;
                let a1 = (w1 >> 8u) & 0xFFu;
                let b1 = (w1 >> 16u) & 0xFFu;
                if (a0 >= r_p) { a0 = 0u; }
                if (b0 >= r_p) { b0 = a0; }
                let u1 = select(a0, a1, a1 < r_p);
                let u2 = select(b0, b1, b1 < r_p);
                var na = a0;
                if (((r_f.lo >> 16u) & 1u) == 0u) {
                    if (a1 == r_p) { na = a0; } else { na = u1; }
                }
                var nb = b0;
                if (((r_f.lo >> 17u) & 1u) == 0u) {
                    if (b1 == r_p) { nb = a0; } else { nb = u2; }
                }
                var nc = u2;
                if (((r_f.lo >> 18u) & 1u) == 0u) { nc = u1; }
                let plen = clamp_u32(p_at(4u), 1u, 64u);
                let s_op = stoke_rng_next(rng);
                rng = s_op.state;
                let new_op = palette_at(u64_rem_u32(s_op.val, plen)) & 0xFFu;
                let ir = stoke_pick_imm(new_op, bits, sm, rng);
                rng = ir.rng;
                tg_w0[row + pos] = (ir.out_op & 0xFFu) | ((na & 0xFFu) << 8u) |
                                   ((nb & 0xFFu) << 16u) | ((nc & 0xFFu) << 24u);
                tg_imm[row + pos] = ir.imm;
                for (var k: u32 = pos + 1u; k + 1u < n_insts; k = k + 1u) {
                    let nw0 = tg_w0[row + k + 1u];
                    let nim = tg_imm[row + k + 1u];
                    let op_k = nw0 & 0xFFu;
                    let a_k = stoke_remap_del((nw0 >> 8u) & 0xFFu, r_p1, r_p);
                    let b_k = stoke_remap_del((nw0 >> 16u) & 0xFFu, r_p1, r_p);
                    let c_k = stoke_remap_del((nw0 >> 24u) & 0xFFu, r_p1, r_p);
                    tg_w0[row + k] = op_k | (a_k << 8u) | (b_k << 16u) | (c_k << 24u);
                    tg_imm[row + k] = nim;
                }
                out_reg = stoke_remap_del(out_reg, r_p1, r_p);
                n_insts = n_insts - 1u;
                changed = true;
            } else if (mv == 4u && n_insts < eff_max_ops) {
                let s_p = stoke_rng_next(rng);
                rng = s_p.state;
                let pos = u64_rem_u32(s_p.val, n_insts + 1u);
                let ins_reg = n_in + pos;
                for (var k: u32 = n_insts; k > pos; k = k - 1u) {
                    let pw0 = tg_w0[row + k - 1u];
                    let pim = tg_imm[row + k - 1u];
                    let op_k = pw0 & 0xFFu;
                    var a_k = (pw0 >> 8u) & 0xFFu;
                    var b_k = (pw0 >> 16u) & 0xFFu;
                    var c_k = (pw0 >> 24u) & 0xFFu;
                    if (a_k >= ins_reg) { a_k = a_k + 1u; }
                    if (b_k >= ins_reg) { b_k = b_k + 1u; }
                    if (c_k >= ins_reg) { c_k = c_k + 1u; }
                    tg_w0[row + k] = op_k | (a_k << 8u) | (b_k << 16u) | (c_k << 24u);
                    tg_imm[row + k] = pim;
                }
                let nr = stoke_make_random_inst(ins_reg, bits, sm, rng);
                rng = nr.rng;
                tg_w0[row + pos] = nr.inst.word0;
                tg_imm[row + pos] = nr.inst.imm;
                if (out_reg >= ins_reg) { out_reg = out_reg + 1u; }
                n_insts = n_insts + 1u;
                changed = true;
            } else if (n_insts > 0u) {
                let s_sub = stoke_rng_next(rng);
                rng = s_sub.state;
                let sub = s_sub.val.lo & 3u;
                if (sub < 2u) {
                    let s_p = stoke_rng_next(rng);
                    rng = s_p.state;
                    let pos = u64_rem_u32(s_p.val, n_insts);
                    let nr = stoke_make_random_inst(n_in + pos, bits, sm, rng);
                    rng = nr.rng;
                    if (nr.inst.word0 != tg_w0[row + pos] ||
                        nr.inst.imm != tg_imm[row + pos]) {
                        changed = true;
                    }
                    tg_w0[row + pos] = nr.inst.word0;
                    tg_imm[row + pos] = nr.inst.imm;
                } else if (sub == 2u && n_insts >= 2u) {
                    let s_p = stoke_rng_next(rng);
                    rng = s_p.state;
                    let pos = u64_rem_u32(s_p.val, n_insts - 1u);
                    let r0 = n_in + pos;
                    let r1 = r0 + 1u;
                    let w1 = tg_w0[row + pos + 1u];
                    let a1 = (w1 >> 8u) & 0xFFu;
                    let b1 = (w1 >> 16u) & 0xFFu;
                    let c1 = (w1 >> 24u) & 0xFFu;
                    if (a1 != r0 && b1 != r0 && c1 != r0) {
                        let tw0 = tg_w0[row + pos];
                        let tmi = tg_imm[row + pos];
                        tg_w0[row + pos] = tg_w0[row + pos + 1u];
                        tg_imm[row + pos] = tg_imm[row + pos + 1u];
                        tg_w0[row + pos + 1u] = tw0;
                        tg_imm[row + pos + 1u] = tmi;
                        for (var k: u32 = pos + 2u; k < n_insts; k = k + 1u) {
                            let wk = tg_w0[row + k];
                            let op_k = wk & 0xFFu;
                            let ak = stoke_remap_swap((wk >> 8u) & 0xFFu, r0, r1);
                            let bk = stoke_remap_swap((wk >> 16u) & 0xFFu, r0, r1);
                            let ck = stoke_remap_swap((wk >> 24u) & 0xFFu, r0, r1);
                            tg_w0[row + k] = op_k | (ak << 8u) | (bk << 16u) | (ck << 24u);
                        }
                        out_reg = stoke_remap_swap(out_reg, r0, r1);
                        changed = true;
                    }
                } else {
                    let total_r = n_in + n_insts;
                    let s_r = stoke_rng_next(rng);
                    rng = s_r.state;
                    let r = s_r.val;
                    var new_out = total_r - 1u;
                    if (!((r.lo & 3u) < 2u)) {
                        new_out = u64_rem_u32(u64_shr(r, 8u), total_r);
                    }
                    if (new_out != out_reg) { changed = true; }
                    out_reg = new_out;
                }
            }
        }

        if (!changed) { continue; }

        let fast_vecs = min(n_vecs, 16u);
        var bit_err = 0u;
        var vec_mismatches = 0u;
        var passed = true;
        for (var v: u32 = 0u; v < fast_vecs; v = v + 1u) {
            for (var i: u32 = 0u; i < n_in; i = i + 1u) {
                sregs[i] = u64_and(super_input(v, i).lo, mask);
            }
            for (var k: u32 = 0u; k < n_insts; k = k + 1u) {
                let inst = SuperInst(tg_w0[row + k], tg_imm[row + k]);
                sregs[n_in + k] = eval_scalar_super(inst, 20u, bits, sm, mask);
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
                if (bit_err > max_keep) {
                    passed = false;
                    break;
                }
            }
        }
        if (!passed) { continue; }

        var eff_words = n_insts;
        if (out_reg < n_in) { eff_words = 0u; }
        if (vec_mismatches == 0u) {
            if (n_insts > target_words) { continue; }
            if (n_vecs > fast_vecs) {
                for (var v: u32 = fast_vecs; v < n_vecs; v = v + 1u) {
                    for (var i: u32 = 0u; i < n_in; i = i + 1u) {
                        sregs[i] = u64_and(super_input(v, i).lo, mask);
                    }
                    for (var k: u32 = 0u; k < n_insts; k = k + 1u) {
                        let inst = SuperInst(tg_w0[row + k], tg_imm[row + k]);
                        sregs[n_in + k] = eval_scalar_super(inst, 20u, bits, sm, mask);
                    }
                    if (u64_ne(sregs[out_reg], u64_and(super_expected(v).lo, mask))) {
                        passed = false;
                        break;
                    }
                }
                if (!passed) { continue; }
            }
        }

        var dst_slot = 512u;
        if (vec_mismatches == 0u) {
            if (eff_words < target_words) {
                let cnt_idx = wgpu_off[3] >> 2u;
                if (atomicLoad(&hit_counts[cnt_idx]) < 192u) {
                    let s = atomicAdd(&hit_counts[cnt_idx], 1u);
                    if (s < 192u) { dst_slot = s; }
                }
            } else if (eff_words == target_words) {
                if (n_insts == orig_n_insts && out_reg == orig_out_reg &&
                    stoke_eq_seed(row, seed_idx, n_insts)) {
                    continue;
                }
                let cnt_idx = (wgpu_off[3] >> 2u) + 1u;
                if (atomicLoad(&hit_counts[cnt_idx]) < 128u) {
                    let s = atomicAdd(&hit_counts[cnt_idx], 1u);
                    if (s < 128u) { dst_slot = 192u + s; }
                }
            }
        } else if (n_insts <= target_words || (trial == 0u && (tid & 3u) == 0u)) {
            let cnt_idx = (wgpu_off[3] >> 2u) + 2u + island_bin;
            if (atomicLoad(&hit_counts[cnt_idx]) < 24u) {
                let s = atomicAdd(&hit_counts[cnt_idx], 1u);
                if (s < 24u) { dst_slot = 320u + island_bin * 24u + s; }
            }
        }

        if (dst_slot < 512u) {
            let hb = (wgpu_off[4] >> 2u) + dst_slot * 54u;
            out_hits[hb] = seed_idx;
            out_hits[hb + 1u] = bit_err;
            out_hits[hb + 2u] = vec_mismatches;
            out_hits[hb + 3u] = eff_words;
            out_hits[hb + 4u] = (n_insts & 0xFFu) | ((out_reg & 0xFFu) << 8u);
            out_hits[hb + 5u] = 0u;
            for (var k: u32 = 0u; k < n_insts; k = k + 1u) {
                out_hits[hb + 6u + 2u * k] = tg_w0[row + k];
                out_hits[hb + 7u + 2u * k] = tg_imm[row + k];
            }
        }
    }
}
