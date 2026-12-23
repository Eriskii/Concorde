//! Multi-strategy program search (0-op identity/const, exhaustive 1..=3-instruction enumerator with observational
//! equivalence deduplication & GPU batch filtering, plus STOKE-style MCMC stochastic search for 4..=8-op windows)
//! wrapped in a mathematically airtight CEGIS loop.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use crate::gpu_eval::{Evaluator, GpuCand, GpuVecs, MAX_GPU_BATCH, N_FAST_VECS, pack_candidate};
use crate::prover::{ProveResult, prove_equiv};
use crate::slice::{
    Cost, Inst, MAX_CAND_INSTS, MAX_INPUTS, Program, Spec, Width, dead_code_eliminate, eval_inst, eval_program,
    inst_cost, op, program_cost,
};
use crate::{SuperoptCfg, SuperoptStats};

/// Deterministic xorshift64* PRNG (zero external dependencies).
#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 { 0 } else { (self.next_u64() as usize) % bound }
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Adversarial 64-vector test bank + dynamically accumulated CEGIS counterexamples.
pub struct TestBank {
    pub gpu_vecs: GpuVecs,
    pub extra_cex: Vec<([u64; MAX_INPUTS], u64)>,
    cex_slot: usize,
}

impl TestBank {
    pub fn for_spec(spec: &Spec, seed: u64, const_pool: [u64; 4]) -> Self {
        let w = spec.width;
        let mask = w.mask();
        let sign = w.sign_bit();
        let mut rng = Rng::new(seed ^ 0xA5A5_5A5A_1234_5678);

        // Carefully curated adversarial edge values across all scalar widths.
        let edges: [u64; 24] = [
            0,
            1,
            2,
            3,
            7,
            8,
            15,
            16,
            31,
            32,
            63,
            64,
            mask,                // -1 / UINT_MAX
            mask.wrapping_sub(1), // -2
            sign,                // INT_MIN
            sign.wrapping_sub(1), // INT_MAX
            sign.wrapping_add(1), // INT_MIN + 1
            sign.wrapping_sub(2), // INT_MAX - 1
            0x5555_5555_5555_5555 & mask,
            0xAAAA_AAAA_AAAA_AAAA & mask,
            0x0F0F_0F0F_0F0F_0F0F & mask,
            0xF0F0_F0F0_F0F0_F0F0 & mask,
            0x00FF_00FF_00FF_00FF & mask,
            0x8000_0001 & mask,
        ];

        let mut inputs = [[0u64; MAX_INPUTS]; N_FAST_VECS];
        // First 24 vectors: structured diagonal & cross-edge combinations.
        for v in 0..24 {
            inputs[v][0] = edges[v];
            inputs[v][1] = edges[(v * 7 + 3) % edges.len()];
            inputs[v][2] = edges[(v * 11 + 5) % edges.len()];
            inputs[v][3] = edges[(v * 13 + 1) % edges.len()];
        }
        // Vectors 24..32: equal-input, off-by-one, negated, and inverted pairs (catches cmp/select edge cases).
        let special_pairs: [(u64, u64); 8] = [
            (0, 0),
            (1, 1),
            (sign, sign),
            (mask, mask),
            (sign, sign.wrapping_sub(1)),
            (sign.wrapping_sub(1), sign),
            (0, mask),
            (0x1234_5678 & mask, (!0x1234_5678u64) & mask),
        ];
        for (k, &(a, b)) in special_pairs.iter().enumerate() {
            let v = 24 + k;
            inputs[v] = [a, b, a ^ b, a.wrapping_add(b) & mask];
        }
        // Vectors 32..64: deterministic pseudo-random 64-bit vectors.
        for row in inputs.iter_mut().skip(32) {
            for slot in row.iter_mut() {
                *slot = rng.next_u64() & mask;
            }
        }

        let mut expected = [0u64; N_FAST_VECS];
        for v in 0..N_FAST_VECS {
            expected[v] = eval_program(spec, &inputs[v]);
        }

        let gpu_vecs = GpuVecs {
            width: w.bits(),
            n_vecs: N_FAST_VECS as u32,
            n_inputs: spec.n_inputs as u32,
            pad: 0,
            mask,
            sign_bit: sign,
            consts: const_pool,
            inputs,
            expected,
        };
        Self { gpu_vecs, extra_cex: Vec::new(), cex_slot: 32 }
    }

    pub fn add_counterexample(&mut self, cex: [u64; MAX_INPUTS], spec: &Spec) {
        let exp = eval_program(spec, &cex);
        self.extra_cex.push((cex, exp));
        let slot = self.cex_slot;
        self.gpu_vecs.inputs[slot] = cex;
        self.gpu_vecs.expected[slot] = exp;
        self.cex_slot = 32 + ((self.cex_slot - 32 + 1) % 32);
    }

    pub fn passes_all(&self, prog: &Program) -> bool {
        for &(inp, exp) in &self.extra_cex {
            if eval_program(prog, &inp) != exp {
                return false;
            }
        }
        for v in 0..(self.gpu_vecs.n_vecs as usize) {
            if eval_program(prog, &self.gpu_vecs.inputs[v]) != self.gpu_vecs.expected[v] {
                return false;
            }
        }
        true
    }
}

/// Focused constant, shift, and bitfield immediate pool derived from `spec`.
struct ImmPool {
    /// General immediates (sign-extended `i32` representable for fast GPU evaluation).
    imms: Vec<u64>,
    /// Shift / rotate amounts (`1..width`).
    shifts: Vec<u64>,
    /// `(lsb, width)` pairs for `UBFX`/`SBFX`.
    bitfields: Vec<(u8, u8)>,
    /// Up to 4 wide 64-bit constants extracted directly from `spec` for `CONST_POOL`.
    const_pool: [u64; 4],
}

impl ImmPool {
    fn from_spec(spec: &Spec) -> Self {
        let w = spec.width;
        let mask = w.mask();
        let bits = w.bits();
        let mut spec_consts: Vec<u64> = Vec::new();
        let mut spec_shifts: Vec<u64> = Vec::new();

        for inst in &spec.insts {
            match inst.op {
                op::CONST | op::ADD_IMM | op::SUB_IMM | op::AND_IMM | op::OR_IMM | op::XOR_IMM => {
                    spec_consts.push(inst.imm & mask);
                }
                op::LSL_IMM | op::LSR_IMM | op::ASR_IMM | op::ROR_IMM => {
                    let s = (inst.imm as u32) & w.shift_mask();
                    if s > 0 {
                        spec_shifts.push(s as u64);
                    }
                }
                op::UBFX | op::SBFX => {
                    if inst.b > 0 {
                        spec_shifts.push(inst.b as u64);
                    }
                    spec_consts.push((1u64.checked_shl(inst.c as u32).unwrap_or(0).wrapping_sub(1)) & mask);
                }
                _ => {}
            }
        }

        // Populate 4-entry 64-bit constant pool for wide constants.
        let mut const_pool = [0u64; 4];
        let mut cp_len = 0;
        for &c in &spec_consts {
            let sext_ok = (((c as i32) as i64 as u64) & mask) == c;
            if !sext_ok && !const_pool[..cp_len].contains(&c) && cp_len < 4 {
                const_pool[cp_len] = c;
                cp_len += 1;
            }
        }

        // Derived constants from pairs of spec constants (covers mask fusion, shift fusion, algebraic folding).
        let mut imm_set = HashSet::new();
        let mut imms = Vec::new();
        let mut push_imm = |v: u64| {
            let v = v & mask;
            let sext_ok = (((v as i32) as i64 as u64) & mask) == v;
            if sext_ok && imm_set.insert(v) {
                imms.push(v);
            }
        };

        for &c in &spec_consts {
            push_imm(c);
            push_imm(!c);
            push_imm(0u64.wrapping_sub(c));
        }
        let n_sc = spec_consts.len().min(6);
        for i in 0..n_sc {
            for j in i..n_sc {
                let a = spec_consts[i];
                let b = spec_consts[j];
                push_imm(a & b);
                push_imm(a | b);
                push_imm(a ^ b);
                push_imm(a.wrapping_add(b));
                push_imm(a.wrapping_sub(b));
                push_imm(b.wrapping_sub(a));
            }
        }
        // Standard small immediates.
        for v in [0u64, 1, 2, 3, 4, 7, 8, 15, 16, 31, 0xFF, 0xFFFF, mask] {
            push_imm(v);
        }
        imms.truncate(18);

        // Derived shift amounts: spec shifts, sums/diffs, complements `(bits - s)` for rotates, plus key widths.
        let mut shift_set = HashSet::new();
        let mut shifts = Vec::new();
        let mut push_shift = |s: u64| {
            if s >= 1 && s < bits as u64 && shift_set.insert(s) {
                shifts.push(s);
            }
        };
        for &s in &spec_shifts {
            push_shift(s);
            push_shift((bits as u64).saturating_sub(s));
        }
        for i in 0..spec_shifts.len().min(6) {
            for j in i..spec_shifts.len().min(6) {
                push_shift(spec_shifts[i] + spec_shifts[j]);
                push_shift(spec_shifts[i].abs_diff(spec_shifts[j]));
            }
        }
        for &c in &spec_consts {
            if c >= 3 && (c - 1).is_power_of_two() {
                push_shift((c - 1).trailing_zeros() as u64);
            }
        }
        for s in [1u64, 2, 3, 4, 5, 7, 8, 16, 24, 31, 32, 63] {
            push_shift(s);
        }
        shifts.truncate(14);

        // Candidate `(lsb, fw)` bitfields derived from:
        // 1. `(x >> s) & ((1 << fw) - 1)`
        // 2. `(x & mask) >> s` where `mask` is a contiguous run of 1-bits
        // 3. `(x << c1) >> c2` -> `(lsb = c2 - c1, fw = bits - c2)` (for `c2 >= c1`)
        let mut bf_set = HashSet::new();
        let mut bitfields = Vec::new();
        let mut push_bf = |lsb: u32, fw: u32| {
            if lsb < bits && fw >= 1 && lsb + fw <= bits && bf_set.insert((lsb as u8, fw as u8)) {
                bitfields.push((lsb as u8, fw as u8));
            }
        };
        for &c in &spec_consts {
            if c > 0 {
                let tz = c.trailing_zeros();
                let norm = c >> tz;
                if ((norm + 1) & norm) == 0 {
                    let fw = norm.count_ones();
                    push_bf(tz, fw);
                    for &s in &spec_shifts {
                        push_bf(s as u32, fw);
                    }
                }
            }
        }
        for &s1 in &spec_shifts {
            push_bf(0, bits.saturating_sub(s1 as u32));
            push_bf(s1 as u32, 8);
            push_bf(s1 as u32, 16);
            for &s2 in &spec_shifts {
                if s2 >= s1 && (s2 as u32) < bits {
                    push_bf((s2 - s1) as u32, bits - (s2 as u32));
                }
            }
        }
        for &(lsb, fw) in &[(0u32, 4u32), (0, 8), (0, 16), (8, 8), (16, 8), (16, 16)] {
            push_bf(lsb, fw);
        }
        bitfields.truncate(16);

        Self { imms, shifts, bitfields, const_pool }
    }
}

/// Computes a 64-bit observational signature for a register's outputs across the first 16 adversarial test vectors.
#[inline]
fn sig_hash_reg(vals: &[u64; 16]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &v in vals {
        h ^= v;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Evaluates a single instruction on the first 16 adversarial test vectors given input values.
#[inline]
fn eval_16_l1(inst: &Inst, vecs: &GpuVecs, w: Width) -> [u64; 16] {
    let mut out = [0u64; 16];
    let n_in = (vecs.n_inputs as usize).min(MAX_INPUTS);
    let mut regs = [0u64; MAX_INPUTS];
    for v in 0..16 {
        regs[..n_in].copy_from_slice(&vecs.inputs[v][..n_in]);
        out[v] = eval_inst(inst, &regs[..n_in], w);
    }
    out
}

/// Evaluates instruction `i2` following `i1` (whose 16-vector output is `l1_vals`) on the first 16 test vectors.
#[inline]
fn eval_16_l2(i2: &Inst, l1_vals: &[u64; 16], vecs: &GpuVecs, w: Width) -> [u64; 16] {
    let mut out = [0u64; 16];
    let n_in = (vecs.n_inputs as usize).min(MAX_INPUTS);
    let mut regs = [0u64; MAX_INPUTS + 1];
    for v in 0..16 {
        regs[..n_in].copy_from_slice(&vecs.inputs[v][..n_in]);
        regs[n_in] = l1_vals[v];
        out[v] = eval_inst(i2, &regs[..=n_in], w);
    }
    out
}

/// Generates all candidate single instructions whose operands come from `0..n_regs` (and if `must_use` is `Some(r)`,
/// at least one operand equals `r`).
fn gen_insts(
    n_regs: u8,
    must_use: Option<u8>,
    pool: &ImmPool,
    rich: bool,
    out: &mut Vec<Inst>,
) {
    let uses_req = |a: u8, b: Option<u8>, c: Option<u8>| -> bool {
        match must_use {
            None => true,
            Some(r) => a == r || b == Some(r) || c == Some(r),
        }
    };

    // Unary ops.
    let unary_ops: &[u8] = if rich {
        &[op::NEG, op::MVN, op::CLZ, op::RBIT, op::REV, op::CMP_SGE0, op::CMP_EQ0]
    } else {
        &[op::NEG, op::MVN, op::CMP_SGE0, op::CMP_EQ0]
    };
    for &opc in unary_ops {
        for a in 0..n_regs {
            if uses_req(a, None, None) {
                out.push(Inst::unary(opc, a));
            }
        }
    }

    // Commutative binary ops (`a <= b`).
    let comm_ops: &[u8] = if rich {
        &[op::ADD, op::MUL, op::AND, op::OR, op::XOR, op::CMP_EQ, op::CMP_NE]
    } else {
        &[op::ADD, op::AND, op::OR, op::XOR]
    };
    for &opc in comm_ops {
        for a in 0..n_regs {
            for b in a..n_regs {
                if uses_req(a, Some(b), None) {
                    // Skip trivial self-ops `AND(a,a)`, `OR(a,a)`, `XOR(a,a)`, `CMP_EQ(a,a)`, `CMP_NE(a,a)`.
                    if a == b && matches!(opc, op::AND | op::OR | op::XOR | op::CMP_EQ | op::CMP_NE) {
                        continue;
                    }
                    out.push(Inst::binary(opc, a, b));
                }
            }
        }
    }

    // Non-commutative binary ops (`a, b`).
    let noncomm_ops: &[u8] = if rich {
        &[
            op::SUB,
            op::BIC,
            op::ORN,
            op::EON,
            op::LSL,
            op::LSR,
            op::ASR,
            op::ROR,
            op::CMP_SLT,
            op::CMP_ULT,
            op::CMP_SLE,
            op::CMP_ULE,
        ]
    } else {
        &[op::SUB, op::BIC, op::ORN, op::EON, op::LSL, op::LSR, op::ASR, op::ROR]
    };
    for &opc in noncomm_ops {
        for a in 0..n_regs {
            for b in 0..n_regs {
                if a == b && matches!(opc, op::SUB | op::BIC | op::ORN | op::EON | op::CMP_SLT | op::CMP_ULT | op::CMP_SLE | op::CMP_ULE) {
                    continue;
                }
                if uses_req(a, Some(b), None) {
                    out.push(Inst::binary(opc, a, b));
                }
            }
        }
    }

    // Immediate ops.
    let imm_limit = if rich { pool.imms.len() } else { pool.imms.len().min(8) };
    for &opc in &[op::ADD_IMM, op::SUB_IMM, op::AND_IMM, op::OR_IMM, op::XOR_IMM] {
        for a in 0..n_regs {
            if !uses_req(a, None, None) {
                continue;
            }
            for &imm in &pool.imms[..imm_limit] {
                if imm == 0 {
                    continue;
                }
                out.push(Inst::reg_imm(opc, a, imm));
            }
        }
    }

    // Immediate shifts & rotates.
    let sh_limit = if rich { pool.shifts.len() } else { pool.shifts.len().min(8) };
    for &opc in &[op::LSL_IMM, op::LSR_IMM, op::ASR_IMM, op::ROR_IMM] {
        for a in 0..n_regs {
            if !uses_req(a, None, None) {
                continue;
            }
            for &s in &pool.shifts[..sh_limit] {
                out.push(Inst::reg_imm(opc, a, s));
            }
        }
    }

    // Bitfields (`UBFX`, `SBFX`).
    if rich {
        for &opc in &[op::UBFX, op::SBFX] {
            for a in 0..n_regs {
                if !uses_req(a, None, None) {
                    continue;
                }
                for &(lsb, fw) in &pool.bitfields {
                    out.push(Inst::bitfield(opc, a, lsb, fw));
                }
            }
        }
    }

    // Ternary ops: `MADD`, `MSUB`, `CSEL`, `CSINC`, `CSINV`, `CSNEG`.
    if rich && n_regs >= 2 {
        // MADD/MSUB (commutative in `a, b`).
        for &opc in &[op::MADD, op::MSUB] {
            for a in 0..n_regs {
                for b in a..n_regs {
                    for c in 0..n_regs {
                        if uses_req(a, Some(b), Some(c)) {
                            out.push(Inst::ternary(opc, a, b, c));
                        }
                    }
                }
            }
        }
        // Conditional ops (`cond = a`): when `must_use` is set, prioritizing `a == must_use` finds `cmp + cs*` fast!
        for &opc in &[op::CSEL, op::CSINC, op::CSINV, op::CSNEG] {
            for a in 0..n_regs {
                for b in 0..n_regs {
                    for c in 0..n_regs {
                        if opc == op::CSEL && b == c {
                            continue;
                        }
                        if uses_req(a, Some(b), Some(c)) {
                            out.push(Inst::ternary(opc, a, b, c));
                        }
                    }
                }
            }
        }
    }

    // ARM64 1-cycle shifted-register ALU ops (`a op (b << s)` / `a op (b >> s)`): generated in Phase 1
    // (`must_use.is_none()`) so `a + (b << s)`, `a - (b << s)`, `a ^ (b >> s)`, `a | (b << s)`, `x * 3/5/9/17/33`
    // are discovered instantaneously without blowing up Phase 2's branching factor!
    if rich && must_use.is_none() {
        let sh_lim = pool.shifts.len().min(8);
        for &opc in &[
            op::ADD_LSL,
            op::ADD_LSR,
            op::SUB_LSL,
            op::SUB_LSR,
            op::AND_LSL,
            op::AND_LSR,
            op::OR_LSL,
            op::OR_LSR,
            op::XOR_LSL,
            op::XOR_LSR,
        ] {
            for a in 0..n_regs {
                for b in 0..n_regs {
                    for &s in &pool.shifts[..sh_lim] {
                        out.push(Inst::shifted_alu(opc, a, b, s as u8));
                    }
                }
            }
        }
    }
}

/// Runs CEGIS SAT verification on `cand` against `spec`. Updates `best` ONLY on `ProveResult::Proven`.
fn cegis_verify(
    spec: &Spec,
    cand: Program,
    best: &mut Option<(Program, Cost)>,
    best_cost: &mut Cost,
    bank: &mut TestBank,
    cfg: &SuperoptCfg,
    stats: &mut SuperoptStats,
) -> bool {
    let cleaned = dead_code_eliminate(&cand);
    let c_cost = program_cost(&cleaned);
    if !c_cost.is_better_than(*best_cost, cfg.prefer_size) {
        return false;
    }
    if !bank.passes_all(&cleaned) {
        return false;
    }
    stats.prover_calls += 1;
    match prove_equiv(spec, &cleaned, cfg.sat_conflict_budget) {
        ProveResult::Proven => {
            stats.prover_proven += 1;
            *best_cost = c_cost;
            *best = Some((cleaned, c_cost));
            true
        }
        ProveResult::Counterexample(cex) => {
            stats.counterexamples_found += 1;
            bank.add_counterexample(cex, spec);
            false
        }
        ProveResult::Unknown => {
            stats.prover_unknown += 1;
            false
        }
    }
}

/// Flushes a batch of candidate programs through `Evaluator` (Metal GPU or CPU) and CEGIS-verifies all hits!
fn flush_batch(
    spec: &Spec,
    batch_progs: &mut Vec<Program>,
    batch_gpu: &mut Vec<GpuCand>,
    best: &mut Option<(Program, Cost)>,
    best_cost: &mut Cost,
    bank: &mut TestBank,
    eval: &mut Evaluator,
    cfg: &SuperoptCfg,
    stats: &mut SuperoptStats,
) {
    if batch_gpu.is_empty() {
        return;
    }
    stats.candidates_tested += batch_gpu.len() as u64;
    let (hits, used_gpu) = eval.eval_batch(batch_gpu, &bank.gpu_vecs);
    if used_gpu {
        stats.gpu_batches += 1;
    }
    for hit_idx in hits {
        let prog = batch_progs[hit_idx as usize].clone();
        cegis_verify(spec, prog, best, best_cost, bank, cfg, stats);
    }
    batch_progs.clear();
    batch_gpu.clear();
}

/// Searches for a strictly cheaper, formally SAT-proven equivalent program for `spec`.
pub fn search_spec(
    spec: &Spec,
    cfg: &SuperoptCfg,
    eval: &mut Evaluator,
    stats: &mut SuperoptStats,
) -> Option<Program> {
    let deadline = Instant::now() + Duration::from_millis(cfg.per_window_ms.max(1));
    let orig_cost = program_cost(spec);
    let mut best_cost = orig_cost;
    let mut best: Option<(Program, Cost)> = None;

    let pool = ImmPool::from_spec(spec);
    let mut bank = TestBank::for_spec(spec, cfg.seed, pool.const_pool);
    let w = spec.width;
    let n_in = spec.n_inputs;

    // ---------------------------------------------------------------------------------------------
    // Phase 0: 0-instruction identity (`out = in[i]`) and single-constant fold (`out = Const(k)`).
    // ---------------------------------------------------------------------------------------------
    for r in 0..n_in {
        let cand = Program { width: w, n_inputs: n_in, insts: Vec::new(), out_reg: r };
        stats.candidates_tested += 1;
        if cegis_verify(spec, cand, &mut best, &mut best_cost, &mut bank, cfg, stats) {
            // 0 instructions (cost = 0, 0) is globally optimal — done immediately!
            return best.map(|(p, _)| p);
        }
    }
    let c0 = bank.gpu_vecs.expected[0];
    if bank.gpu_vecs.expected.iter().all(|&e| e == c0) {
        let cand = Program { width: w, n_inputs: n_in, insts: vec![Inst::konst(c0)], out_reg: n_in };
        stats.candidates_tested += 1;
        if cegis_verify(spec, cand, &mut best, &mut best_cost, &mut bank, cfg, stats)
            && best_cost.latency <= 1
            && best_cost.words <= 1
        {
            return best.map(|(p, _)| p);
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Phase 1: Exhaustive 1-instruction search + observational equivalence table `L1`.
    // ---------------------------------------------------------------------------------------------
    let mut l1_all = Vec::new();
    gen_insts(n_in, None, &pool, true, &mut l1_all);

    let mut batch_progs: Vec<Program> = Vec::with_capacity(4096);
    let mut batch_gpu: Vec<GpuCand> = Vec::with_capacity(4096);

    // Build deduplicated L1 table (cheapest representative per unique 16-vector observational signature).
    let mut seen_sigs: HashMap<u64, usize> = HashMap::new();
    // Seed `seen_sigs` with the raw inputs so we don't waste L1 slots on no-op identities like `x | x`.
    for i in 0..n_in as usize {
        let mut vals = [0u64; 16];
        for v in 0..16 {
            vals[v] = bank.gpu_vecs.inputs[v][i];
        }
        seen_sigs.insert(sig_hash_reg(&vals), usize::MAX);
    }

    struct L1Entry {
        inst: Inst,
        cost: Cost,
        vals16: [u64; 16],
    }
    let mut l1_unique: Vec<L1Entry> = Vec::new();

    for &inst in &l1_all {
        let c = inst_cost(&inst, w);
        if c.is_better_than(best_cost, cfg.prefer_size) {
            let prog = Program { width: w, n_inputs: n_in, insts: vec![inst], out_reg: n_in };
            if let Some(gc) = pack_candidate(&prog, &pool.const_pool) {
                batch_progs.push(prog);
                batch_gpu.push(gc);
                if batch_gpu.len() >= MAX_GPU_BATCH {
                    flush_batch(
                        spec,
                        &mut batch_progs,
                        &mut batch_gpu,
                        &mut best,
                        &mut best_cost,
                        &mut bank,
                        eval,
                        cfg,
                        stats,
                    );
                }
            }
        }
        let vals16 = eval_16_l1(&inst, &bank.gpu_vecs, w);
        let sig = sig_hash_reg(&vals16);
        match seen_sigs.get(&sig).copied() {
            None => {
                let idx = l1_unique.len();
                seen_sigs.insert(sig, idx);
                l1_unique.push(L1Entry { inst, cost: c, vals16 });
            }
            Some(idx) if idx != usize::MAX => {
                if c.is_better_than(l1_unique[idx].cost, cfg.prefer_size) {
                    l1_unique[idx] = L1Entry { inst, cost: c, vals16 };
                }
            }
            _ => {}
        }
    }
    flush_batch(
        spec,
        &mut batch_progs,
        &mut batch_gpu,
        &mut best,
        &mut best_cost,
        &mut bank,
        eval,
        cfg,
        stats,
    );

    // If we already found a 1-cycle, 1-word solution, nothing can beat it!
    let min_2op = Cost { latency: 2, words: 2 };
    if !min_2op.is_better_than(best_cost, cfg.prefer_size) || Instant::now() >= deadline {
        return best.map(|(p, _)| p);
    }

    // Sort L1 by cost so cheaper (and compare-producing!) building blocks are explored first.
    l1_unique.sort_by_key(|e| {
        let is_cmp = matches!(
            e.inst.op,
            op::CMP_EQ
                | op::CMP_NE
                | op::CMP_SLT
                | op::CMP_ULT
                | op::CMP_SLE
                | op::CMP_ULE
                | op::CMP_SGE0
                | op::CMP_EQ0
        );
        // Prioritize 1-word ops & comparisons early so branchless abs/min/max are found in the very first batch.
        (e.cost.key(cfg.prefer_size), u8::from(!is_cmp))
    });

    // ---------------------------------------------------------------------------------------------
    // Phase 2: Exhaustive 2-instruction search over deduplicated L1 (batched through Metal GPU!).
    // ---------------------------------------------------------------------------------------------
    let l1_cap_p2 = l1_unique.len().min(220);
    let mut i2_buf = Vec::new();
    let mut l2_samples: Vec<(Inst, Inst, Cost)> = Vec::new();
    let mut l2_sigs: HashSet<u64> = HashSet::new();

    for entry in &l1_unique[..l1_cap_p2] {
        if Instant::now() >= deadline {
            break;
        }
        let min_with_e = Cost { latency: entry.cost.latency + 1, words: entry.cost.words + 1 };
        if !min_with_e.is_better_than(best_cost, cfg.prefer_size) {
            continue;
        }
        i2_buf.clear();
        gen_insts(n_in + 1, Some(n_in), &pool, true, &mut i2_buf);
        for &i2 in &i2_buf {
            let c2 = inst_cost(&i2, w);
            let tot = Cost { latency: entry.cost.latency + c2.latency, words: entry.cost.words + c2.words };
            if !tot.is_better_than(best_cost, cfg.prefer_size) {
                continue;
            }
            let prog = Program { width: w, n_inputs: n_in, insts: vec![entry.inst, i2], out_reg: n_in + 1 };
            if let Some(gc) = pack_candidate(&prog, &pool.const_pool) {
                batch_progs.push(prog);
                batch_gpu.push(gc);
                if batch_gpu.len() >= MAX_GPU_BATCH {
                    flush_batch(
                        spec,
                        &mut batch_progs,
                        &mut batch_gpu,
                        &mut best,
                        &mut best_cost,
                        &mut bank,
                        eval,
                        cfg,
                        stats,
                    );
                    if !min_2op.is_better_than(best_cost, cfg.prefer_size) || Instant::now() >= deadline {
                        break;
                    }
                }
            }
            // Collect compact unique L2 seeds for Phase 3 if we may need 3-op search.
            if l2_samples.len() < 160 && tot.latency <= 3 {
                let vals16 = eval_16_l2(&i2, &entry.vals16, &bank.gpu_vecs, w);
                let sig = sig_hash_reg(&vals16);
                if !seen_sigs.contains_key(&sig) && l2_sigs.insert(sig) {
                    l2_samples.push((entry.inst, i2, tot));
                }
            }
        }
    }
    flush_batch(
        spec,
        &mut batch_progs,
        &mut batch_gpu,
        &mut best,
        &mut best_cost,
        &mut bank,
        eval,
        cfg,
        stats,
    );

    // ---------------------------------------------------------------------------------------------
    // Phase 3: Pruned 3-instruction search over unique L2 seeds (batched through Metal GPU!).
    // ---------------------------------------------------------------------------------------------
    let min_3op = Cost { latency: 3, words: 3 };
    if min_3op.is_better_than(best_cost, cfg.prefer_size) && Instant::now() < deadline && !l2_samples.is_empty() {
        let mut i3_buf = Vec::new();
        for &(i1, i2, c12) in &l2_samples {
            if Instant::now() >= deadline {
                break;
            }
            let min_with = Cost { latency: c12.latency + 1, words: c12.words + 1 };
            if !min_with.is_better_than(best_cost, cfg.prefer_size) {
                continue;
            }
            i3_buf.clear();
            gen_insts(n_in + 2, Some(n_in + 1), &pool, false, &mut i3_buf);
            for &i3 in &i3_buf {
                let c3 = inst_cost(&i3, w);
                let tot = Cost { latency: c12.latency + c3.latency, words: c12.words + c3.words };
                if !tot.is_better_than(best_cost, cfg.prefer_size) {
                    continue;
                }
                let prog = Program { width: w, n_inputs: n_in, insts: vec![i1, i2, i3], out_reg: n_in + 2 };
                if let Some(gc) = pack_candidate(&prog, &pool.const_pool) {
                    batch_progs.push(prog);
                    batch_gpu.push(gc);
                    if batch_gpu.len() >= MAX_GPU_BATCH {
                        flush_batch(
                            spec,
                            &mut batch_progs,
                            &mut batch_gpu,
                            &mut best,
                            &mut best_cost,
                            &mut bank,
                            eval,
                            cfg,
                            stats,
                        );
                        if !min_3op.is_better_than(best_cost, cfg.prefer_size) || Instant::now() >= deadline {
                            break;
                        }
                    }
                }
            }
        }
        flush_batch(
            spec,
            &mut batch_progs,
            &mut batch_gpu,
            &mut best,
            &mut best_cost,
            &mut bank,
            eval,
            cfg,
            stats,
        );
    }

    // ---------------------------------------------------------------------------------------------
    // Phase 4: STOKE-style MCMC stochastic search for 4..=8-instruction windows.
    // ---------------------------------------------------------------------------------------------
    if cfg.enable_mcmc && spec.insts.len() >= 4 && Instant::now() < deadline {
        mcmc_search(spec, &pool, &mut best, &mut best_cost, &mut bank, cfg, stats, deadline);
    }

    best.map(|(p, _)| p)
}

/// STOKE-style Hamming + log-arithmetic distance energy over the 64-vector test bank.
fn stoke_eq_cost(prog: &Program, bank: &TestBank) -> u32 {
    let mut err = 0u32;
    let n_vecs = (bank.gpu_vecs.n_vecs as usize).min(32);
    let mask = prog.width.mask();
    for v in 0..n_vecs {
        let got = eval_program(prog, &bank.gpu_vecs.inputs[v]) & mask;
        let exp = bank.gpu_vecs.expected[v] & mask;
        if got != exp {
            let hamming = (got ^ exp).count_ones();
            let diff = got.abs_diff(exp);
            let arith = 64 - diff.leading_zeros();
            err = err.saturating_add(hamming + (arith >> 1));
        }
    }
    for &(inp, exp) in &bank.extra_cex {
        let got = eval_program(prog, &inp) & mask;
        if got != (exp & mask) {
            err = err.saturating_add(16 + (got ^ (exp & mask)).count_ones());
        }
    }
    err
}

/// STOKE-style Metropolis-Hastings MCMC search over `3..=min(8, spec.len())`-instruction sequences.
#[allow(clippy::too_many_arguments)]
fn mcmc_search(
    spec: &Spec,
    pool: &ImmPool,
    best: &mut Option<(Program, Cost)>,
    best_cost: &mut Cost,
    bank: &mut TestBank,
    cfg: &SuperoptCfg,
    stats: &mut SuperoptStats,
    deadline: Instant,
) {
    let target_len = (spec.insts.len() - 1).clamp(3, MAX_CAND_INSTS);
    let mut rng = Rng::new(cfg.seed ^ (spec.insts.len() as u64).wrapping_mul(0x9E37_79B9));

    let mcmc_ops: &[u8] = &[
        op::ADD,
        op::SUB,
        op::MUL,
        op::AND,
        op::OR,
        op::XOR,
        op::BIC,
        op::ORN,
        op::EON,
        op::LSL,
        op::LSR,
        op::ASR,
        op::ROR,
        op::NEG,
        op::MVN,
        op::MADD,
        op::MSUB,
        op::CMP_SLT,
        op::CMP_ULT,
        op::CMP_SGE0,
        op::CSEL,
        op::CSINC,
        op::CSINV,
        op::CSNEG,
        op::ADD_IMM,
        op::SUB_IMM,
        op::AND_IMM,
        op::OR_IMM,
        op::XOR_IMM,
        op::LSL_IMM,
        op::LSR_IMM,
        op::ASR_IMM,
        op::ROR_IMM,
    ];

    // Seed initial MCMC state from either current best or a truncated prefix of `spec`.
    let mut cur = if let Some((ref b, _)) = *best {
        b.clone()
    } else {
        let mut p = spec.clone();
        p.insts.truncate(target_len);
        p.out_reg = (p.n_inputs as usize + p.insts.len().saturating_sub(1)) as u8;
        p
    };
    while cur.insts.len() < target_len {
        let r = rng.next_usize(cur.n_inputs as usize + cur.insts.len()) as u8;
        cur.insts.push(Inst::unary(op::COPY, r));
    }

    let energy = |p: &Program, bank: &TestBank| -> f64 {
        let eq = stoke_eq_cost(p, bank) as f64;
        let c = program_cost(&dead_code_eliminate(p));
        let perf = if cfg.prefer_size { c.words as f64 } else { c.latency as f64 };
        eq * 4.0 + perf
    };

    let mut cur_e = energy(&cur, bank);
    let beta = 0.5f64;

    for iter in 0..8_000u32 {
        if (iter & 127) == 0 && Instant::now() >= deadline {
            break;
        }
        if cur.insts.is_empty() {
            break;
        }
        let mut prop = cur.clone();
        let idx = rng.next_usize(prop.insts.len());
        let avail = (prop.n_inputs as usize + idx) as u8;
        match rng.next_usize(5) {
            0 => {
                // Opcode mutation
                let opc = mcmc_ops[rng.next_usize(mcmc_ops.len())];
                prop.insts[idx].op = opc;
                if matches!(opc, op::ADD_IMM | op::SUB_IMM | op::AND_IMM | op::OR_IMM | op::XOR_IMM) && !pool.imms.is_empty() {
                    prop.insts[idx].imm = pool.imms[rng.next_usize(pool.imms.len())];
                } else if matches!(opc, op::LSL_IMM | op::LSR_IMM | op::ASR_IMM | op::ROR_IMM) && !pool.shifts.is_empty() {
                    prop.insts[idx].imm = pool.shifts[rng.next_usize(pool.shifts.len())];
                }
            }
            1 => {
                // Operand mutation
                let which = rng.next_usize(3);
                let r = rng.next_usize(avail as usize) as u8;
                match which {
                    0 => prop.insts[idx].a = r,
                    1 => prop.insts[idx].b = r,
                    _ => prop.insts[idx].c = r,
                }
            }
            2 => {
                // Immediate mutation
                if matches!(prop.insts[idx].op, op::LSL_IMM | op::LSR_IMM | op::ASR_IMM | op::ROR_IMM) {
                    if !pool.shifts.is_empty() {
                        prop.insts[idx].imm = pool.shifts[rng.next_usize(pool.shifts.len())];
                    }
                } else if !pool.imms.is_empty() {
                    prop.insts[idx].imm = pool.imms[rng.next_usize(pool.imms.len())];
                }
            }
            3 => {
                // Replace with COPY (effectively shrinks active DAG length after DCE!)
                let r = rng.next_usize(avail as usize) as u8;
                prop.insts[idx] = Inst::unary(op::COPY, r);
            }
            _ => {
                // Retarget output register
                let total_regs = prop.n_inputs as usize + prop.insts.len();
                prop.out_reg = rng.next_usize(total_regs) as u8;
            }
        }

        stats.candidates_tested += 1;
        let eq = stoke_eq_cost(&prop, bank);
        if eq == 0 {
            if cegis_verify(spec, prop.clone(), best, best_cost, bank, cfg, stats) {
                cur = prop;
                cur_e = energy(&cur, bank);
                continue;
            }
        }
        let prop_e = energy(&prop, bank);
        let accept = prop_e <= cur_e || rng.next_f64() < (-beta * (prop_e - cur_e)).exp();
        if accept {
            cur = prop;
            cur_e = prop_e;
        }
    }
}
