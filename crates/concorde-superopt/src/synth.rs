//! Algebraic & CEGIS Magic-Constant Synthesizer for Apple Silicon ARM64 + 128-bit NEON SIMD.
//!
//! Solves exact 64-bit / 128-bit magic constants directly from [`VecBank`] I/O vectors instead of
//! blind random guessing:
//! - Exact modular inverses `mod 2^W` via Hensel lifting (`mod_inv_2k`)
//! - 1-input & 2-input affine linear forms `a*x + b*y + c (mod 2^W)` (detecting 1-cycle `AddLsl`/`SubLsl`/`MAdd`)
//! - Granlund-Montgomery / Lemire unsigned & signed constant division / remainder (`UMulH`/`SMulH` + shift + `MSub`)
//! - Bit-level sensitivity probing for `Ubfx`/`Sbfx`/`RorImm`/`Bfi`/masked-shift-xor bitfields
//! - 128-bit NEON constant/mask/unary/lane-splat synthesis
//!
//! Every returned program is formally proven equivalent to `spec` via [`crate::prover::cegis_verify_and_refine`].

use crate::isa::{
    AppleCost, AppleCostModel, MAX_SUPER_INPUTS, MAX_VEC_BANK, SuperInst, SuperOp, SuperProg, SuperType, Val128,
    VecBank, eval_prog_cpu, matches_bank,
};
use crate::prover::{RawSuperInst, RawSuperProveResult, prove_super_raw, prove_super_raw_tiered};

/// Formal equivalence verification result between two [`SuperProg`]s (`orig` and `cand`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SuperProveResult {
    /// Formally proven `orig(x) == cand(x)` across ALL `2^(bits * n_inputs)` inputs!
    Proven,
    /// Disproven: exact concrete counterexample inputs where `orig(cex) != cand(cex)`.
    Counterexample([Val128; MAX_SUPER_INPUTS]),
    /// SAT conflict budget exhausted or unsupported/invalid program (MUST be rejected!).
    Unknown,
}

#[inline]
fn to_raw_insts(prog: &SuperProg) -> Vec<RawSuperInst> {
    prog.insts
        .iter()
        .map(|i| RawSuperInst { op: i.op.as_u8(), a: i.a, b: i.b, c: i.c, imm: i.imm, imm_hi: i.imm_hi })
        .collect()
}

fn check_small_exhaustive(orig: &SuperProg, cand: &SuperProg) -> Option<SuperProveResult> {
    match (orig.ty, orig.n_inputs) {
        (SuperType::I8, 1) => {
            for x in 0..256u64 {
                let mut inp = [Val128::ZERO; MAX_SUPER_INPUTS];
                inp[0] = Val128::from_u64(x);
                if eval_prog_cpu(orig, &inp[..1]) != eval_prog_cpu(cand, &inp[..1]) {
                    return Some(SuperProveResult::Counterexample(inp));
                }
            }
            Some(SuperProveResult::Proven)
        }
        (SuperType::I8, 2) => {
            for x in 0..256u64 {
                for y in 0..256u64 {
                    let mut inp = [Val128::ZERO; MAX_SUPER_INPUTS];
                    inp[0] = Val128::from_u64(x);
                    inp[1] = Val128::from_u64(y);
                    if eval_prog_cpu(orig, &inp[..2]) != eval_prog_cpu(cand, &inp[..2]) {
                        return Some(SuperProveResult::Counterexample(inp));
                    }
                }
            }
            Some(SuperProveResult::Proven)
        }
        (SuperType::I16, 1) => {
            for x in 0..65_536u64 {
                let mut inp = [Val128::ZERO; MAX_SUPER_INPUTS];
                inp[0] = Val128::from_u64(x);
                if eval_prog_cpu(orig, &inp[..1]) != eval_prog_cpu(cand, &inp[..1]) {
                    return Some(SuperProveResult::Counterexample(inp));
                }
            }
            Some(SuperProveResult::Proven)
        }
        _ => None,
    }
}

fn finalize_raw_result(orig: &SuperProg, cand: &SuperProg, raw: RawSuperProveResult) -> SuperProveResult {
    match raw {
        RawSuperProveResult::Proven => SuperProveResult::Proven,
        RawSuperProveResult::Unknown => SuperProveResult::Unknown,
        RawSuperProveResult::Counterexample(pairs) => {
            let mut cex = [Val128::ZERO; MAX_SUPER_INPUTS];
            let n_in = (orig.n_inputs as usize).min(MAX_SUPER_INPUTS);
            for i in 0..n_in {
                cex[i] = Val128::new(pairs[i].0, pairs[i].1).mask_for(orig.ty);
            }
            // Defensive concrete double-check guarantees every returned counterexample genuinely disagrees.
            if eval_prog_cpu(orig, &cex[..n_in]) != eval_prog_cpu(cand, &cex[..n_in]) {
                SuperProveResult::Counterexample(cex)
            } else {
                SuperProveResult::Unknown
            }
        }
    }
}

/// Formally checks whether `orig` and `cand` compute the exact same function on ALL `2^(bits * n_inputs)` inputs
/// (supports all 128 scalar ARM64 & 128-bit NEON SIMD `SuperOp`s).
pub fn prove_super_equiv(orig: &SuperProg, cand: &SuperProg, conflict_budget: u32) -> SuperProveResult {
    if orig.ty != cand.ty || orig.n_inputs != cand.n_inputs || !orig.is_valid() || !cand.is_valid() {
        return SuperProveResult::Unknown;
    }
    if let Some(res) = check_small_exhaustive(orig, cand) {
        return res;
    }
    let o_raw = to_raw_insts(orig);
    let c_raw = to_raw_insts(cand);
    let raw = prove_super_raw(orig.ty as u8, orig.n_inputs, &o_raw, orig.out_reg, &c_raw, cand.out_reg, conflict_budget);
    finalize_raw_result(orig, cand, raw)
}

/// Bit-width-tiered formal equivalence proof (`8b` fast disproof when width-polymorphic -> exact full-width
/// AIG + 1-UIP CDCL SAT proof). `Proven` is returned ONLY after full-width formal `UNSAT` or exhaustive proof!
pub fn prove_super_equiv_tiered(orig: &SuperProg, cand: &SuperProg, conflict_budget: u32) -> SuperProveResult {
    if orig.ty != cand.ty || orig.n_inputs != cand.n_inputs || !orig.is_valid() || !cand.is_valid() {
        return SuperProveResult::Unknown;
    }
    if let Some(res) = check_small_exhaustive(orig, cand) {
        return res;
    }
    let o_raw = to_raw_insts(orig);
    let c_raw = to_raw_insts(cand);
    let raw = prove_super_raw_tiered(
        orig.ty as u8,
        orig.n_inputs,
        &o_raw,
        orig.out_reg,
        &c_raw,
        cand.out_reg,
        conflict_budget,
    );
    finalize_raw_result(orig, cand, raw)
}

/// CEGIS verification wrapper: proves `orig == cand` via [`prove_super_equiv_tiered`], and whenever SAT finds a
/// counterexample, injects it at the front of `bank` and grows `bank` across tiers (`64 -> 256 -> 1024`)!
pub fn cegis_verify_and_refine(
    orig: &SuperProg,
    cand: &SuperProg,
    bank: &mut VecBank,
    conflict_budget: u32,
) -> SuperProveResult {
    let res = prove_super_equiv_tiered(orig, cand, conflict_budget);
    if let SuperProveResult::Counterexample(cex) = res {
        let n_in = (orig.n_inputs as usize).min(MAX_SUPER_INPUTS);
        let exp = eval_prog_cpu(orig, &cex[..n_in]).mask_for(orig.ty);
        bank.push_counterexample(cex, exp);
        // Escalate bank density smoothly (`64 -> 256 -> 1024`) as tricky counterexamples accumulate.
        if bank.cegis_count >= 4 && bank.len() < 256 {
            bank.grow(orig, 256, 0xCE61_5256 ^ (bank.cegis_count as u64));
        } else if bank.cegis_count >= 12 && bank.len() < MAX_VEC_BANK {
            bank.grow(orig, MAX_VEC_BANK, 0xCE61_1024 ^ (bank.cegis_count as u64));
        }
    }
    res
}

/// Output of running the algebraic & magic-constant synthesizer on a [`SuperProg`].
#[derive(Clone, Debug, Default)]
pub struct SynthReport {
    /// Formally SAT-proven strictly cheaper equivalent program, if synthesized.
    pub best: Option<(SuperProg, AppleCost)>,
    /// Harvested scalar magic constants (modular inverses, affine multipliers, GM magics, bitmasks)
    /// to seed [`crate::obs_equiv`], [`crate::mcts`], and [`crate::stoke_pt`].
    pub scalar_constants: Vec<u64>,
    /// Harvested 128-bit NEON constants/masks to seed SIMD search engines.
    pub neon_constants: Vec<Val128>,
    pub candidates_tried: u64,
    pub prover_calls: usize,
    pub prover_proven: usize,
    pub counterexamples_found: usize,
}

/// Computes the exact multiplicative inverse `inv` such that `a * inv == 1 (mod 2^bits)` for odd `a`.
/// Uses quadratic-convergence Hensel / Newton-Raphson lifting (5 steps reach full 64-bit precision).
#[inline]
pub fn mod_inv_2k(a: u64, bits: u32) -> Option<u64> {
    if (a & 1) == 0 || bits == 0 || bits > 64 {
        return None;
    }
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let mut inv = 1u64;
    for _ in 0..6 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(a.wrapping_mul(inv)));
    }
    let inv = inv & mask;
    debug_assert_eq!(a.wrapping_mul(inv) & mask, 1 & mask);
    Some(inv)
}

/// Solves `a * dx == df (mod 2^bits)`. Returns `Some((a_low, free_top_bits))` where the lowest
/// `bits - free_top_bits` bits of `a` are uniquely determined.
pub fn solve_linear_mod_2k(dx: u64, df: u64, bits: u32) -> Option<(u64, u32)> {
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let dx = dx & mask;
    let df = df & mask;
    if dx == 0 {
        return if df == 0 { Some((0, bits)) } else { None };
    }
    let tz = dx.trailing_zeros().min(bits);
    if df.trailing_zeros() < tz {
        return None;
    }
    let rem_bits = bits - tz;
    let u = dx >> tz;
    let v = df >> tz;
    let inv = mod_inv_2k(u, rem_bits)?;
    let rem_mask = if rem_bits == 64 { u64::MAX } else { (1u64 << rem_bits) - 1 };
    Some((v.wrapping_mul(inv) & rem_mask, tz))
}

/// Granlund-Montgomery parameters for unsigned constant division `x / d` at width `bits` (`8|16|32|64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnsignedMagic {
    pub mul: u64,
    pub add_fixup: bool,
    pub shift: u32,
}

/// Computes exact Granlund-Montgomery unsigned division constants for `d >= 3` (non-power-of-2) at `bits`.
pub fn compute_unsigned_magic(d: u64, bits: u32) -> Option<UnsignedMagic> {
    if d < 3 || d.is_power_of_two() || !matches!(bits, 8 | 16 | 32 | 64) {
        return None;
    }
    let w = bits as u128;
    let two_w: u128 = 1u128 << w;
    let mask: u128 = two_w - 1;
    let d128 = d as u128;
    if d128 > mask {
        return None;
    }
    // `nc = ((2^W - 1) - ((2^W) % d))` (largest dividend `<= 2^W - 1` congruent to `d - 1` mod `d`).
    let nc = mask - (two_w % d128);
    let mut p = w - 1;
    let mut q1 = (1u128 << (w - 1)) / nc;
    let mut r1 = (1u128 << (w - 1)) - q1 * nc;
    let mut q2 = ((1u128 << (w - 1)) - 1) / d128;
    let mut r2 = ((1u128 << (w - 1)) - 1) - q2 * d128;
    let mut add_fixup = false;

    loop {
        p += 1;
        if r1 >= nc - r1 {
            q1 = 2 * q1 + 1;
            r1 = 2 * r1 - nc;
        } else {
            q1 *= 2;
            r1 *= 2;
        }
        if r2 + 1 >= d128 - r2 {
            if q2 >= (1u128 << (w - 1)) - 1 {
                add_fixup = true;
            }
            q2 = 2 * q2 + 1;
            r2 = 2 * r2 + 1 - d128;
        } else {
            if q2 >= (1u128 << (w - 1)) {
                add_fixup = true;
            }
            q2 *= 2;
            r2 = 2 * r2 + 1;
        }
        let delta = d128 - 1 - r2;
        if !(p < 2 * w && (q1 < delta || (q1 == delta && r1 == 0))) {
            break;
        }
    }

    let mul = ((q2 + 1) & mask) as u64;
    let shift = (p - w) as u32;
    if add_fixup && shift == 0 {
        return None;
    }
    Some(UnsignedMagic { mul, add_fixup, shift })
}

/// Granlund-Montgomery parameters for signed constant division `x / d` (`d >= 3`, non-power-of-2) at `bits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SignedMagic {
    pub mul: u64,
    pub add_x: bool,
    pub shift: u32,
}

/// Computes exact Granlund-Montgomery signed division constants for positive `d >= 3` (non-power-of-2) at `bits`.
pub fn compute_signed_magic(d: i64, bits: u32) -> Option<SignedMagic> {
    if d < 3 || (d as u64).is_power_of_two() || !matches!(bits, 8 | 16 | 32 | 64) {
        return None;
    }
    let w = bits as u128;
    let half: u128 = 1u128 << (w - 1);
    let mask: u128 = (1u128 << w) - 1;
    let ad = d as u128;
    if ad >= half {
        return None;
    }
    let t = half;
    let anc = t - 1 - (t % ad);
    let mut p = w - 1;
    let mut q1 = half / anc;
    let mut r1 = half - q1 * anc;
    let mut q2 = half / ad;
    let mut r2 = half - q2 * ad;

    loop {
        p += 1;
        q1 *= 2;
        r1 *= 2;
        if r1 >= anc {
            q1 += 1;
            r1 -= anc;
        }
        q2 *= 2;
        r2 *= 2;
        if r2 >= ad {
            q2 += 1;
            r2 -= ad;
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    let mul = ((q2 + 1) & mask) as u64;
    let add_x = ((mul as u128) & half) != 0;
    let shift = (p - w) as u32;
    Some(SignedMagic { mul, add_x, shift })
}

/// Extracts high-value scalar constants from `spec` and `bank` (literal constants, ±1/negated/inverted variants,
/// affine multipliers, modular inverses, and Granlund-Montgomery division magics) to seed search engines.
pub fn extract_magic_constants(spec: &SuperProg, bank: &VecBank) -> Vec<u64> {
    if !spec.ty.is_scalar() {
        return Vec::new();
    }
    let bits = spec.ty.bits();
    let mask = spec.ty.scalar_mask();
    let sign = 1u64 << (bits - 1);
    let mut out: Vec<u64> = Vec::with_capacity(48);
    let mut push = |v: u64| {
        let vm = v & mask;
        if !out.contains(&vm) {
            out.push(vm);
        }
    };

    // Core algebraic & Hacker's Delight constants.
    for c in [0u64, 1, 2, 3, mask, mask.wrapping_sub(1), sign, sign.wrapping_sub(1)] {
        push(c);
    }
    for c in [0x5555_5555_5555_5555u64, 0x3333_3333_3333_3333, 0x0F0F_0F0F_0F0F_0F0F, 0x0101_0101_0101_0101] {
        push(c);
    }

    // Constants already present in `spec` plus their algebraic relatives (neg, not, ±1, mod_inv, GM magic).
    for inst in &spec.insts {
        if inst.op.uses_imm() && !matches!(inst.op, SuperOp::Ubfx | SuperOp::Sbfx | SuperOp::Bfi) {
            let c = inst.imm & mask;
            push(c);
            push(c.wrapping_add(1));
            push(c.wrapping_sub(1));
            push(0u64.wrapping_sub(c));
            push(!c);
            if let Some(inv) = mod_inv_2k(c, bits) {
                push(inv);
            }
            if c >= 3 && !c.is_power_of_two() {
                if let Some(um) = compute_unsigned_magic(c, bits) {
                    push(um.mul);
                }
                if (c as i64) >= 3 && c < sign {
                    if let Some(sm) = compute_signed_magic(c as i64, bits) {
                        push(sm.mul);
                    }
                }
            }
        }
    }

    // Probe 1-input affine multiplier directly from `bank`.
    if spec.n_inputs >= 1 && bank.len() >= 2 {
        for inp_idx in 0..(spec.n_inputs as usize).min(MAX_SUPER_INPUTS) {
            for k in 1..bank.len().min(8) {
                let dx = bank.inputs[k][inp_idx].lo.wrapping_sub(bank.inputs[0][inp_idx].lo) & mask;
                let df = bank.expected[k].lo.wrapping_sub(bank.expected[0].lo) & mask;
                if let Some((a, tz)) = solve_linear_mod_2k(dx, df, bits) {
                    if tz == 0 {
                        push(a);
                        let b = bank.expected[0].lo.wrapping_sub(a.wrapping_mul(bank.inputs[0][inp_idx].lo)) & mask;
                        push(b);
                        break;
                    }
                }
            }
        }
    }

    // Probe constant divisor ratio from `bank` for `UDiv`/`URem`/`SDiv`/`SRem` specs.
    if spec.n_inputs == 1 && bank.len() >= 4 {
        for v in 0..bank.len().min(16) {
            let x = bank.inputs[v][0].lo & mask;
            let y = bank.expected[v].lo & mask;
            if x >= 16 && y >= 2 && y < x {
                let d_est = x / y;
                for d in [d_est.saturating_sub(1), d_est, d_est.saturating_add(1)] {
                    if d >= 3 && !d.is_power_of_two() {
                        if let Some(um) = compute_unsigned_magic(d, bits) {
                            push(um.mul);
                        }
                        if d < sign {
                            if let Some(sm) = compute_signed_magic(d as i64, bits) {
                                push(sm.mul);
                            }
                        }
                    }
                }
                break;
            }
        }
    }

    out.truncate(64);
    out
}

/// Extracts high-value 128-bit NEON constants/masks from `spec` and `bank`.
pub fn extract_neon_constants(spec: &SuperProg, bank: &VecBank) -> Vec<Val128> {
    if !spec.ty.is_vec() {
        return Vec::new();
    }
    let mut out: Vec<Val128> = Vec::with_capacity(24);
    let mut push = |v: Val128| {
        if !out.contains(&v) {
            out.push(v);
        }
    };
    push(Val128::ZERO);
    push(Val128::ALL_ONES);
    push(Val128::new(0x0101_0101_0101_0101, 0x0101_0101_0101_0101));
    push(Val128::new(0x8080_8080_8080_8080, 0x8080_8080_8080_8080));
    push(Val128::new(0x0000_0001_0000_0001, 0x0000_0001_0000_0001));
    push(Val128::new(0x8000_0000_8000_0000, 0x8000_0000_8000_0000));
    push(Val128::new(0x5555_5555_5555_5555, 0x5555_5555_5555_5555));
    push(Val128::new(0x0F0F_0F0F_0F0F_0F0F, 0x0F0F_0F0F_0F0F_0F0F));
    push(Val128::new(0x00FF_00FF_00FF_00FF, 0x00FF_00FF_00FF_00FF));

    for inst in &spec.insts {
        if inst.op == SuperOp::ConstVec {
            let v = Val128::new(inst.imm, inst.imm_hi);
            push(v);
            push(Val128::new(!v.lo, !v.hi));
        }
    }
    if let Some(&exp0) = bank.expected.first() {
        push(exp0);
        if spec.n_inputs >= 1 {
            let a0 = bank.inputs[0][0];
            push(Val128::new(exp0.lo ^ a0.lo, exp0.hi ^ a0.hi));
        }
    }
    out.truncate(32);
    out
}

/// Runs the full algebraic & magic-constant synthesis suite against `spec`, verifying every candidate
/// through [`cegis_verify_and_refine`] and returning the best strictly cheaper formally proven [`SuperProg`].
pub fn synthesize_algebraic(
    spec: &SuperProg,
    bank: &mut VecBank,
    cost_model: AppleCostModel,
    sat_budget: u32,
) -> SynthReport {
    let mut report = SynthReport {
        scalar_constants: extract_magic_constants(spec, bank),
        neon_constants: extract_neon_constants(spec, bank),
        ..SynthReport::default()
    };
    let spec_clean = spec.dce();
    let mut best_cost = cost_model.cost(&spec_clean);

    let mut try_cand = |cand: SuperProg, bank: &mut VecBank, report: &mut SynthReport, best_cost: &mut AppleCost| {
        let cand = cand.dce();
        if !cand.is_valid() {
            return;
        }
        let c = cost_model.cost(&cand);
        if !c.is_strictly_better_than(*best_cost) {
            return;
        }
        report.candidates_tried += 1;
        if !matches_bank(&cand, bank) {
            return;
        }
        report.prover_calls += 1;
        match cegis_verify_and_refine(spec, &cand, bank, sat_budget) {
            SuperProveResult::Proven => {
                report.prover_proven += 1;
                *best_cost = c;
                report.best = Some((cand, c));
            }
            SuperProveResult::Counterexample(_) => {
                report.counterexamples_found += 1;
            }
            SuperProveResult::Unknown => {}
        }
    };

    if spec.ty.is_vec() {
        synth_neon_candidates(spec, bank, &mut report, &mut best_cost, &mut try_cand);
        return report;
    }

    // 1. Constants, input identities, and single-instruction unary ops.
    synth_const_and_unary(spec, bank, &mut report, &mut best_cost, &mut try_cand);

    // 2. 1-input affine linear forms `a * x + b (mod 2^W)`.
    synth_affine_1d(spec, bank, &mut report, &mut best_cost, &mut try_cand);

    // 3. 2-input linear combinations `a * x + b * y + c (mod 2^W)`.
    synth_linear_2d(spec, bank, &mut report, &mut best_cost, &mut try_cand);

    // 4. Granlund-Montgomery constant unsigned/signed division & remainder synthesis.
    synth_div_rem_magic(spec, bank, &mut report, &mut best_cost, &mut try_cand);

    // 5. Bitwise affine, shift/rotate, Ubfx/Sbfx, and Bfi bitfield synthesis.
    synth_bitfield_and_bitwise(spec, bank, &mut report, &mut best_cost, &mut try_cand);

    report
}

fn synth_const_and_unary<F>(
    spec: &SuperProg,
    bank: &mut VecBank,
    report: &mut SynthReport,
    best_cost: &mut AppleCost,
    try_cand: &mut F,
) where
    F: FnMut(SuperProg, &mut VecBank, &mut SynthReport, &mut AppleCost),
{
    let ty = spec.ty;
    let n_in = spec.n_inputs;
    if bank.is_empty() {
        return;
    }
    let exp0 = bank.expected[0].lo & ty.scalar_mask();
    if bank.expected.iter().all(|v| (v.lo & ty.scalar_mask()) == exp0) {
        try_cand(SuperProg::new(ty, n_in, vec![SuperInst::konst(exp0)], n_in), bank, report, best_cost);
    }
    for i in 0..n_in {
        // Direct input identity (0 instructions!).
        try_cand(SuperProg::new(ty, n_in, Vec::new(), i), bank, report, best_cost);
        // Single unary instructions.
        for op in [
            SuperOp::Neg,
            SuperOp::Not,
            SuperOp::Abs,
            SuperOp::Clz,
            SuperOp::Cls,
            SuperOp::Ctz,
            SuperOp::Rbit,
            SuperOp::Popcnt,
            SuperOp::Rev16,
            SuperOp::Rev32,
            SuperOp::Rev64,
            SuperOp::ICmpEq0,
            SuperOp::ICmpSGe0,
        ] {
            try_cand(SuperProg::new(ty, n_in, vec![SuperInst::unary(op, i)], n_in), bank, report, best_cost);
        }
    }
}

/// Builds an optimal ARM64 instruction sequence computing `a * x + b (mod 2^W)`.
fn build_affine_1d(ty: SuperType, n_in: u8, x: u8, a: u64, b: u64) -> SuperProg {
    let mask = ty.scalar_mask();
    let a = a & mask;
    let b = b & mask;
    let mut insts: Vec<SuperInst> = Vec::with_capacity(4);
    let base_reg = if a == 0 {
        insts.push(SuperInst::konst(b));
        return SuperProg::new(ty, n_in, insts, n_in);
    } else if a == 1 {
        x
    } else if a == mask {
        // `-x`
        if b == 0 {
            insts.push(SuperInst::unary(SuperOp::Neg, x));
            return SuperProg::new(ty, n_in, insts, n_in);
        }
        insts.push(SuperInst::konst(b));
        insts.push(SuperInst::binary(SuperOp::Sub, n_in, x));
        return SuperProg::new(ty, n_in, insts, n_in + 1);
    } else if a.is_power_of_two() {
        let s = a.trailing_zeros() as u64;
        insts.push(SuperInst::reg_imm(SuperOp::ShlImm, x, s));
        n_in
    } else if a > 2 && (a - 1).is_power_of_two() {
        // `(2^k + 1) * x == x + (x << k)` -> single 1-cycle ARM64 `add x, x, lsl #k`!
        let s = (a - 1).trailing_zeros() as u8;
        insts.push(SuperInst::shifted(SuperOp::AddLsl, x, x, s));
        n_in
    } else if a < mask && (a + 1).is_power_of_two() {
        // `(2^k - 1) * x == (x << k) - x`
        let s = (a + 1).trailing_zeros() as u64;
        insts.push(SuperInst::reg_imm(SuperOp::ShlImm, x, s));
        insts.push(SuperInst::binary(SuperOp::Sub, n_in, x));
        n_in + 1
    } else {
        let ka = n_in;
        insts.push(SuperInst::konst(a));
        if b != 0 {
            let kb = n_in + 1;
            insts.push(SuperInst::konst(b));
            insts.push(SuperInst::ternary(SuperOp::MAdd, x, ka, kb));
            return SuperProg::new(ty, n_in, insts, n_in + 2);
        }
        insts.push(SuperInst::binary(SuperOp::Mul, x, ka));
        return SuperProg::new(ty, n_in, insts, n_in + 1);
    };

    if b == 0 {
        return SuperProg::new(ty, n_in, insts, base_reg);
    }
    let out = n_in + insts.len() as u8;
    insts.push(SuperInst::reg_imm(SuperOp::AddImm, base_reg, b));
    SuperProg::new(ty, n_in, insts, out)
}

fn synth_affine_1d<F>(
    spec: &SuperProg,
    bank: &mut VecBank,
    report: &mut SynthReport,
    best_cost: &mut AppleCost,
    try_cand: &mut F,
) where
    F: FnMut(SuperProg, &mut VecBank, &mut SynthReport, &mut AppleCost),
{
    let ty = spec.ty;
    let bits = ty.bits();
    let mask = ty.scalar_mask();
    let n_in = spec.n_inputs;
    if n_in == 0 || bank.len() < 3 {
        return;
    }

    for inp_idx in 0..(n_in as usize).min(MAX_SUPER_INPUTS) {
        // Find a pair `(i, j)` with odd `dx` (or smallest trailing zeros) so `a` is uniquely determined.
        let mut solved: Option<(u64, u64)> = None;
        for i in 0..bank.len().min(12) {
            for j in (i + 1)..bank.len().min(16) {
                let x0 = bank.inputs[i][inp_idx].lo & mask;
                let x1 = bank.inputs[j][inp_idx].lo & mask;
                let dx = x1.wrapping_sub(x0) & mask;
                if (dx & 1) == 0 {
                    continue;
                }
                let f0 = bank.expected[i].lo & mask;
                let f1 = bank.expected[j].lo & mask;
                let df = f1.wrapping_sub(f0) & mask;
                if let Some((a, 0)) = solve_linear_mod_2k(dx, df, bits) {
                    let b = f0.wrapping_sub(a.wrapping_mul(x0)) & mask;
                    solved = Some((a, b));
                    break;
                }
            }
            if solved.is_some() {
                break;
            }
        }
        // Fallback: probe `(x = 0)` and `(x = 1)` directly on `spec` when `n_inputs == 1`!
        if solved.is_none() && n_in == 1 {
            let f0 = eval_prog_cpu(spec, &[Val128::ZERO]).lo & mask;
            let f1 = eval_prog_cpu(spec, &[Val128::from_u64(1)]).lo & mask;
            let a = f1.wrapping_sub(f0) & mask;
            solved = Some((a, f0));
        }
        if let Some((a, b)) = solved {
            let cand = build_affine_1d(ty, n_in, inp_idx as u8, a, b);
            try_cand(cand, bank, report, best_cost);
        }
    }
}

fn synth_linear_2d<F>(
    spec: &SuperProg,
    bank: &mut VecBank,
    report: &mut SynthReport,
    best_cost: &mut AppleCost,
    try_cand: &mut F,
) where
    F: FnMut(SuperProg, &mut VecBank, &mut SynthReport, &mut AppleCost),
{
    let ty = spec.ty;
    let mask = ty.scalar_mask();
    let n_in = spec.n_inputs;
    if n_in < 2 {
        return;
    }
    let n = (n_in as usize).min(MAX_SUPER_INPUTS);
    // Probe `f(0, ..., 0)` and unit basis vectors `e_i` directly on `spec` to solve `c + sum a_i * x_i`!
    let zero_in = [Val128::ZERO; MAX_SUPER_INPUTS];
    let c = eval_prog_cpu(spec, &zero_in[..n]).lo & mask;
    let mut coeffs = [0u64; MAX_SUPER_INPUTS];
    let mut active: Vec<(u8, u64)> = Vec::new();
    for i in 0..n {
        let mut unit = zero_in;
        unit[i] = Val128::from_u64(1);
        let fi = eval_prog_cpu(spec, &unit[..n]).lo & mask;
        let ai = fi.wrapping_sub(c) & mask;
        coeffs[i] = ai;
        if ai != 0 {
            active.push((i as u8, ai));
        }
    }
    if active.len() != 2 {
        return;
    }
    let (r0, a0) = active[0];
    let (r1, a1) = active[1];
    // Quick concrete check on first 4 bank vectors before building candidate.
    for v in 0..bank.len().min(6) {
        let x0 = bank.inputs[v][r0 as usize].lo & mask;
        let x1 = bank.inputs[v][r1 as usize].lo & mask;
        let pred = c.wrapping_add(a0.wrapping_mul(x0)).wrapping_add(a1.wrapping_mul(x1)) & mask;
        if pred != (bank.expected[v].lo & mask) {
            return;
        }
    }

    // Emit compact ARM64 sequence for `a0*r0 + a1*r1 + c`.
    let mut insts: Vec<SuperInst> = Vec::new();
    let out = if a0 == 1 && a1.is_power_of_two() && a1 > 1 {
        insts.push(SuperInst::shifted(SuperOp::AddLsl, r0, r1, a1.trailing_zeros() as u8));
        n_in
    } else if a1 == 1 && a0.is_power_of_two() && a0 > 1 {
        insts.push(SuperInst::shifted(SuperOp::AddLsl, r1, r0, a0.trailing_zeros() as u8));
        n_in
    } else if a0 == 1 && (0u64.wrapping_sub(a1) & mask).is_power_of_two() && (0u64.wrapping_sub(a1) & mask) > 1 {
        let neg_a1 = 0u64.wrapping_sub(a1) & mask;
        insts.push(SuperInst::shifted(SuperOp::SubLsl, r0, r1, neg_a1.trailing_zeros() as u8));
        n_in
    } else if a1 == 1 && (0u64.wrapping_sub(a0) & mask).is_power_of_two() && (0u64.wrapping_sub(a0) & mask) > 1 {
        let neg_a0 = 0u64.wrapping_sub(a0) & mask;
        insts.push(SuperInst::shifted(SuperOp::SubLsl, r1, r0, neg_a0.trailing_zeros() as u8));
        n_in
    } else if a0 == 1 && a1 == 1 {
        insts.push(SuperInst::binary(SuperOp::Add, r0, r1));
        n_in
    } else if a0 == 1 && a1 == mask {
        insts.push(SuperInst::binary(SuperOp::Sub, r0, r1));
        n_in
    } else if a1 == 1 && a0 == mask {
        insts.push(SuperInst::binary(SuperOp::Sub, r1, r0));
        n_in
    } else if a0 == 1 {
        insts.push(SuperInst::konst(a1));
        insts.push(SuperInst::ternary(SuperOp::MAdd, r1, n_in, r0));
        n_in + 1
    } else if a1 == 1 {
        insts.push(SuperInst::konst(a0));
        insts.push(SuperInst::ternary(SuperOp::MAdd, r0, n_in, r1));
        n_in + 1
    } else if a0 == mask {
        insts.push(SuperInst::konst(a1));
        let p = n_in + 1;
        insts.push(SuperInst::binary(SuperOp::Mul, r1, n_in));
        insts.push(SuperInst::binary(SuperOp::Sub, p, r0));
        n_in + 2
    } else {
        // General `a0 * r0 + a1 * r1`
        let k0 = n_in;
        insts.push(SuperInst::konst(a0));
        let p0 = n_in + 1;
        insts.push(SuperInst::binary(SuperOp::Mul, r0, k0));
        let k1 = n_in + 2;
        insts.push(SuperInst::konst(a1));
        insts.push(SuperInst::ternary(SuperOp::MAdd, r1, k1, p0));
        n_in + 3
    };

    let final_out = if c == 0 {
        out
    } else {
        let f = n_in + insts.len() as u8;
        insts.push(SuperInst::reg_imm(SuperOp::AddImm, out, c));
        f
    };
    try_cand(SuperProg::new(ty, n_in, insts, final_out), bank, report, best_cost);
}

fn synth_div_rem_magic<F>(
    spec: &SuperProg,
    bank: &mut VecBank,
    report: &mut SynthReport,
    best_cost: &mut AppleCost,
    try_cand: &mut F,
) where
    F: FnMut(SuperProg, &mut VecBank, &mut SynthReport, &mut AppleCost),
{
    let ty = spec.ty;
    let bits = ty.bits();
    let mask = ty.scalar_mask();
    let sign = 1u64 << (bits - 1);
    let n_in = spec.n_inputs;
    if n_in == 0 {
        return;
    }

    // Collect candidate divisors from `spec` literals AND from `x / f(x)` probes.
    let mut divisors: Vec<u64> = Vec::new();
    let mut push_d = |d: u64| {
        let d = d & mask;
        if d >= 2 && !divisors.contains(&d) {
            divisors.push(d);
        }
    };
    for inst in &spec.insts {
        if inst.op == SuperOp::Const {
            push_d(inst.imm);
        }
    }
    if n_in == 1 {
        for v in 0..bank.len().min(16) {
            let x = bank.inputs[v][0].lo & mask;
            let y = bank.expected[v].lo & mask;
            if x >= 8 && y >= 2 && y < x {
                let d_est = x / y;
                push_d(d_est);
                push_d(d_est.saturating_add(1));
                push_d(d_est.saturating_sub(1));
            }
        }
    }

    for &d in &divisors {
        for inp_idx in 0..(n_in as usize).min(MAX_SUPER_INPUTS) {
            let r = inp_idx as u8;
            if d.is_power_of_two() {
                let s = d.trailing_zeros() as u64;
                // Unsigned `x / 2^s -> x >> s`, `x % 2^s -> x & (2^s - 1)`.
                try_cand(SuperProg::new(ty, n_in, vec![SuperInst::reg_imm(SuperOp::LShrImm, r, s)], n_in), bank, report, best_cost);
                try_cand(SuperProg::new(ty, n_in, vec![SuperInst::reg_imm(SuperOp::AndImm, r, d - 1)], n_in), bank, report, best_cost);
                continue;
            }
            // Unsigned Granlund-Montgomery `x / d` and `x % d`.
            if let Some(um) = compute_unsigned_magic(d, bits) {
                let mut insts: Vec<SuperInst> = Vec::with_capacity(8);
                let km = n_in;
                insts.push(SuperInst::konst(um.mul));
                let hi = n_in + 1;
                insts.push(SuperInst::binary(SuperOp::UMulH, r, km));
                let q = if um.add_fixup {
                    // `t = (x - hi) >> 1; q = (hi + t) >> (shift - 1)` (overflow-free!)
                    let diff = n_in + 2;
                    insts.push(SuperInst::binary(SuperOp::Sub, r, hi));
                    let sum = n_in + 3;
                    insts.push(SuperInst::shifted(SuperOp::AddLsr, hi, diff, 1));
                    if um.shift > 1 {
                        let q_reg = n_in + 4;
                        insts.push(SuperInst::reg_imm(SuperOp::LShrImm, sum, (um.shift - 1) as u64));
                        q_reg
                    } else {
                        sum
                    }
                } else if um.shift > 0 {
                    let q_reg = n_in + 2;
                    insts.push(SuperInst::reg_imm(SuperOp::LShrImm, hi, um.shift as u64));
                    q_reg
                } else {
                    hi
                };
                try_cand(SuperProg::new(ty, n_in, insts.clone(), q), bank, report, best_cost);

                // Unsigned remainder `x - q * d` via `MSub`.
                let kd = n_in + insts.len() as u8;
                insts.push(SuperInst::konst(d));
                let rem = kd + 1;
                insts.push(SuperInst::ternary(SuperOp::MSub, q, kd, r));
                try_cand(SuperProg::new(ty, n_in, insts, rem), bank, report, best_cost);
            }

            // Signed Granlund-Montgomery `x / d` and `x % d` for positive `d < 2^(W-1)`.
            if d < sign && (d as i64) >= 3 {
                if let Some(sm) = compute_signed_magic(d as i64, bits) {
                    let mut insts: Vec<SuperInst> = Vec::with_capacity(8);
                    let km = n_in;
                    insts.push(SuperInst::konst(sm.mul));
                    let hi = n_in + 1;
                    insts.push(SuperInst::binary(SuperOp::SMulH, r, km));
                    let t = if sm.add_x {
                        let a = n_in + 2;
                        insts.push(SuperInst::binary(SuperOp::Add, hi, r));
                        a
                    } else {
                        hi
                    };
                    let shifted = if sm.shift > 0 {
                        let sh = n_in + insts.len() as u8;
                        insts.push(SuperInst::reg_imm(SuperOp::AShrImm, t, sm.shift as u64));
                        sh
                    } else {
                        t
                    };
                    // `q = shifted + (x >> (bits - 1))` (logical sign bit add!)
                    let q = n_in + insts.len() as u8;
                    insts.push(SuperInst::shifted(SuperOp::AddLsr, shifted, r, (bits - 1) as u8));
                    try_cand(SuperProg::new(ty, n_in, insts.clone(), q), bank, report, best_cost);

                    let kd = n_in + insts.len() as u8;
                    insts.push(SuperInst::konst(d));
                    let rem = kd + 1;
                    insts.push(SuperInst::ternary(SuperOp::MSub, q, kd, r));
                    try_cand(SuperProg::new(ty, n_in, insts, rem), bank, report, best_cost);
                }
            }
        }
    }
}

fn synth_bitfield_and_bitwise<F>(
    spec: &SuperProg,
    bank: &mut VecBank,
    report: &mut SynthReport,
    best_cost: &mut AppleCost,
    try_cand: &mut F,
) where
    F: FnMut(SuperProg, &mut VecBank, &mut SynthReport, &mut AppleCost),
{
    let ty = spec.ty;
    let bits = ty.bits();
    let mask = ty.scalar_mask();
    let n_in = spec.n_inputs;
    if n_in == 0 || bank.is_empty() {
        return;
    }

    // 1. Direct bitwise mask/set/xor against input `r`.
    for inp_idx in 0..(n_in as usize).min(MAX_SUPER_INPUTS) {
        let r = inp_idx as u8;
        let x0 = bank.inputs[0][inp_idx].lo & mask;
        let y0 = bank.expected[0].lo & mask;

        // XorImm candidate: `k = x0 ^ y0`.
        let xor_k = (x0 ^ y0) & mask;
        if xor_k != 0 {
            try_cand(SuperProg::new(ty, n_in, vec![SuperInst::reg_imm(SuperOp::XorImm, r, xor_k)], n_in), bank, report, best_cost);
        }
        // AndImm candidate: infer bits that can ever be 1 in `expected`.
        let mut or_exp = 0u64;
        let mut and_exp = mask;
        for &e in &bank.expected {
            or_exp |= e.lo & mask;
            and_exp &= e.lo & mask;
        }
        if or_exp != mask {
            try_cand(SuperProg::new(ty, n_in, vec![SuperInst::reg_imm(SuperOp::AndImm, r, or_exp)], n_in), bank, report, best_cost);
        }
        if and_exp != 0 {
            try_cand(SuperProg::new(ty, n_in, vec![SuperInst::reg_imm(SuperOp::OrImm, r, and_exp)], n_in), bank, report, best_cost);
        }

        // Shifts, rotates, and exact bitfield extracts (`Ubfx`/`Sbfx`).
        for s in 1..bits {
            for op in [SuperOp::ShlImm, SuperOp::LShrImm, SuperOp::AShrImm, SuperOp::RorImm] {
                try_cand(SuperProg::new(ty, n_in, vec![SuperInst::reg_imm(op, r, s as u64)], n_in), bank, report, best_cost);
            }
        }
        if n_in == 1 {
            // Probe exact bit-width and lsb of `Ubfx`/`Sbfx` using single-bit sensitivity on `spec`!
            let f0 = eval_prog_cpu(spec, &[Val128::ZERO]).lo & mask;
            if f0 == 0 {
                // Find first input bit `lsb` whose flip affects output bit 0.
                let mut lsb: Option<u32> = None;
                for b in 0..bits {
                    let fb = eval_prog_cpu(spec, &[Val128::from_u64(1u64 << b)]).lo & mask;
                    if (fb & 1) != 0 {
                        lsb = Some(b);
                        break;
                    }
                }
                if let Some(lsb) = lsb {
                    // Measure contiguous extracted bitfield width `fw`.
                    let mut fw = 1u32;
                    while lsb + fw < bits {
                        let fb = eval_prog_cpu(spec, &[Val128::from_u64(1u64 << (lsb + fw))]).lo & mask;
                        if ((fb >> fw) & 1) != 0 {
                            fw += 1;
                        } else {
                            break;
                        }
                    }
                    try_cand(
                        SuperProg::new(ty, n_in, vec![SuperInst::bitfield(SuperOp::Ubfx, r, lsb as u8, fw as u8)], n_in),
                        bank,
                        report,
                        best_cost,
                    );
                    try_cand(
                        SuperProg::new(ty, n_in, vec![SuperInst::bitfield(SuperOp::Sbfx, r, lsb as u8, fw as u8)], n_in),
                        bank,
                        report,
                        best_cost,
                    );
                }
            }
        }
    }

    // 2. 2-input `Bfi(r0, r1, lsb, width)` probe for bit-splice patterns.
    if n_in == 2 && bits <= 64 {
        let zero = [Val128::ZERO, Val128::ZERO];
        let ones = [Val128::from_u64(0), Val128::from_u64(mask)];
        let f_zero = eval_prog_cpu(spec, &zero).lo & mask;
        let f_r1_ones = eval_prog_cpu(spec, &ones).lo & mask;
        if f_zero == 0 && f_r1_ones != 0 {
            let lsb = f_r1_ones.trailing_zeros();
            let shifted = f_r1_ones >> lsb;
            if shifted.wrapping_add(1).is_power_of_two() || shifted == u64::MAX {
                let fw = shifted.count_ones().clamp(1, bits - lsb);
                try_cand(
                    SuperProg::new(ty, n_in, vec![SuperInst::bfi(0, 1, lsb as u8, fw as u8)], n_in),
                    bank,
                    report,
                    best_cost,
                );
            }
        }
    }
}

fn synth_neon_candidates<F>(
    spec: &SuperProg,
    bank: &mut VecBank,
    report: &mut SynthReport,
    best_cost: &mut AppleCost,
    try_cand: &mut F,
) where
    F: FnMut(SuperProg, &mut VecBank, &mut SynthReport, &mut AppleCost),
{
    let n_in = spec.n_inputs;
    if bank.is_empty() {
        return;
    }
    let exp0 = bank.expected[0];
    if bank.expected.iter().all(|&v| v == exp0) {
        try_cand(
            SuperProg::new(SuperType::V128, n_in, vec![SuperInst::konst_vec(exp0.lo, exp0.hi)], n_in),
            bank,
            report,
            best_cost,
        );
    }
    for i in 0..n_in {
        try_cand(SuperProg::new(SuperType::V128, n_in, Vec::new(), i), bank, report, best_cost);
        for op in [SuperOp::VecNot, SuperOp::VecAbs4S, SuperOp::VecAbs2D, SuperOp::VecCnt, SuperOp::VecAddv16B, SuperOp::VecAddv4S] {
            try_cand(SuperProg::new(SuperType::V128, n_in, vec![SuperInst::unary(op, i)], n_in), bank, report, best_cost);
        }
        // Solve `x ^ k`, `x & k`, `x | k` directly from `bank`!
        let a0 = bank.inputs[0][i as usize];
        let xor_k = Val128::new(a0.lo ^ exp0.lo, a0.hi ^ exp0.hi);
        if xor_k != Val128::ZERO {
            try_cand(
                SuperProg::new(
                    SuperType::V128,
                    n_in,
                    vec![SuperInst::konst_vec(xor_k.lo, xor_k.hi), SuperInst::binary(SuperOp::VecXor, i, n_in)],
                    n_in + 1,
                ),
                bank,
                report,
                best_cost,
            );
        }
        let mut or_exp = Val128::ZERO;
        let mut and_exp = Val128::ALL_ONES;
        for &e in &bank.expected {
            or_exp.lo |= e.lo;
            or_exp.hi |= e.hi;
            and_exp.lo &= e.lo;
            and_exp.hi &= e.hi;
        }
        if or_exp != Val128::ALL_ONES {
            try_cand(
                SuperProg::new(
                    SuperType::V128,
                    n_in,
                    vec![SuperInst::konst_vec(or_exp.lo, or_exp.hi), SuperInst::binary(SuperOp::VecAnd, i, n_in)],
                    n_in + 1,
                ),
                bank,
                report,
                best_cost,
            );
        }
        if and_exp != Val128::ZERO {
            try_cand(
                SuperProg::new(
                    SuperType::V128,
                    n_in,
                    vec![SuperInst::konst_vec(and_exp.lo, and_exp.hi), SuperInst::binary(SuperOp::VecOr, i, n_in)],
                    n_in + 1,
                ),
                bank,
                report,
                best_cost,
            );
        }
    }
    // 3-input `VecBsl` / `VecEor3` direct check (1-cycle Apple Silicon SHA3/NEON ops!).
    if n_in >= 3 {
        for a in 0..n_in {
            for b in 0..n_in {
                for c in 0..n_in {
                    if a < b && b < c {
                        try_cand(
                            SuperProg::new(SuperType::V128, n_in, vec![SuperInst::ternary(SuperOp::VecEor3, a, b, c)], n_in),
                            bank,
                            report,
                            best_cost,
                        );
                    }
                    if a != b && b != c && a != c {
                        try_cand(
                            SuperProg::new(SuperType::V128, n_in, vec![SuperInst::ternary(SuperOp::VecBsl, a, b, c)], n_in),
                            bank,
                            report,
                            best_cost,
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prover::DEFAULT_CONFLICT_BUDGET;

    #[test]
    fn mod_inv_and_linear_solve_exact_across_widths() {
        for bits in [8u32, 16, 32, 64] {
            let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
            for a in [1u64, 3, 5, 7, 13, 0x9E37_79B9_7F4A_7C15] {
                let am = a & mask;
                let inv = mod_inv_2k(am, bits).expect("odd inverse");
                assert_eq!(am.wrapping_mul(inv) & mask, 1);
            }
            assert!(mod_inv_2k(4, bits).is_none());
        }
        let (a, tz) = solve_linear_mod_2k(6, 18, 32).expect("solve 6*a = 18");
        assert_eq!(tz, 1);
        assert_eq!(a & 0x7FFF_FFFF, 3);
    }

    #[test]
    fn synth_discovers_add_lsl_ubfx_gm_div_and_neon_eor3_with_sat_proof() {
        // 1. `9 * x` -> `AddLsl(x, x, 3)` (1-cycle ARM64 vs 3-cycle Mul + Const!)
        let mul9 = SuperProg::new(
            SuperType::I64,
            1,
            vec![SuperInst::konst(9), SuperInst::binary(SuperOp::Mul, 0, 1)],
            2,
        );
        let mut bank = VecBank::generate_for(&mul9, 64, 42);
        let rep = synthesize_algebraic(&mul9, &mut bank, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
        let (best, cost) = rep.best.expect("must synthesize AddLsl for 9*x");
        assert!(cost.is_strictly_better_than(AppleCostModel::SPEED.cost(&mul9)));
        assert_eq!(best.insts.len(), 1);
        assert_eq!(best.insts[0].op, SuperOp::AddLsl);
        assert_eq!(prove_super_equiv(&mul9, &best, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);

        // 2. `(x >> 4) & 0xFF` -> single-insn `Ubfx(x, 4, 8)`!
        let bf = SuperProg::new(
            SuperType::I32,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::LShrImm, 0, 4),
                SuperInst::reg_imm(SuperOp::AndImm, 1, 0xFF),
            ],
            2,
        );
        let mut bf_bank = VecBank::generate_for(&bf, 64, 7);
        let bf_rep = synthesize_algebraic(&bf, &mut bf_bank, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
        let (bf_best, _) = bf_rep.best.expect("must synthesize Ubfx");
        assert_eq!(bf_best.insts.len(), 1);
        assert_eq!(bf_best.insts[0].op, SuperOp::Ubfx);
        assert_eq!(prove_super_equiv(&bf, &bf_best, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);

        // 3. Unsigned `x / 3` (`I8` exhaustive + `I16` full proof!) -> Granlund-Montgomery `UMulH + LShrImm`!
        let udiv3 = SuperProg::new(
            SuperType::I16,
            1,
            vec![SuperInst::konst(3), SuperInst::binary(SuperOp::UDiv, 0, 1)],
            2,
        );
        let mut div_bank = VecBank::generate_for(&udiv3, 64, 99);
        let div_rep = synthesize_algebraic(&udiv3, &mut div_bank, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
        let (div_best, div_cost) = div_rep.best.expect("must synthesize GM UMulH for x / 3");
        assert!(div_cost.is_strictly_better_than(AppleCostModel::SPEED.cost(&udiv3)));
        assert!(div_best.insts.iter().all(|i| i.op != SuperOp::UDiv));
        assert_eq!(prove_super_equiv(&udiv3, &div_best, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);

        // 4. 128-bit NEON `(a ^ b) ^ c` -> single 1-cycle `VecEor3(a, b, c)` + 128-bit SAT proof!
        let xor3 = SuperProg::new(
            SuperType::V128,
            3,
            vec![SuperInst::binary(SuperOp::VecXor, 0, 1), SuperInst::binary(SuperOp::VecXor, 3, 2)],
            4,
        );
        let mut vbank = VecBank::generate_for(&xor3, 64, 123);
        let vrep = synthesize_algebraic(&xor3, &mut vbank, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
        let (vbest, _) = vrep.best.expect("must synthesize VecEor3");
        assert_eq!(vbest.insts.len(), 1);
        assert_eq!(vbest.insts[0].op, SuperOp::VecEor3);
        assert_eq!(prove_super_equiv(&xor3, &vbest, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);
    }

    #[test]
    fn prover_verifies_new_arm64_and_neon_ops_and_cegis_grows_vec_bank() {
        // `VecBsl(a, b, c) == (a & b) | (!a & c)` proven UNSAT across all 2^384 NEON inputs!
        let naive_bsl = SuperProg::new(
            SuperType::V128,
            3,
            vec![
                SuperInst::binary(SuperOp::VecAnd, 0, 1),
                SuperInst::binary(SuperOp::VecBic, 2, 0),
                SuperInst::binary(SuperOp::VecOr, 3, 4),
            ],
            5,
        );
        let fast_bsl = SuperProg::new(SuperType::V128, 3, vec![SuperInst::ternary(SuperOp::VecBsl, 0, 1, 2)], 3);
        assert_eq!(prove_super_equiv(&naive_bsl, &fast_bsl, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);

        // `VecPmull(a, b) == VecPmull(b, a)` (GF(2) 64x64->128 carry-less multiply commutativity!)
        let pm1 = SuperProg::new(SuperType::V128, 2, vec![SuperInst::binary(SuperOp::VecPmull, 0, 1)], 2);
        let pm2 = SuperProg::new(SuperType::V128, 2, vec![SuperInst::binary(SuperOp::VecPmull, 1, 0)], 2);
        assert_eq!(prove_super_equiv(&pm1, &pm2, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);

        // `Ctz(x) == Clz(Rbit(x))` on full 64-bit domain!
        let ctz = SuperProg::new(SuperType::I64, 1, vec![SuperInst::unary(SuperOp::Ctz, 0)], 1);
        let clz_rbit = SuperProg::new(
            SuperType::I64,
            1,
            vec![SuperInst::unary(SuperOp::Rbit, 0), SuperInst::unary(SuperOp::Clz, 1)],
            2,
        );
        assert_eq!(prove_super_equiv(&ctz, &clz_rbit, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);

        // `SatSubU(x, y)` vs buggy `Sub(x, y)` -> SAT finds exact underflow counterexample & injects into `VecBank`!
        let sat_sub = SuperProg::new(SuperType::I32, 2, vec![SuperInst::binary(SuperOp::SatSubU, 0, 1)], 2);
        let raw_sub = SuperProg::new(SuperType::I32, 2, vec![SuperInst::binary(SuperOp::Sub, 0, 1)], 2);
        let mut bank = VecBank::generate_for(&sat_sub, 64, 5);
        let res = cegis_verify_and_refine(&sat_sub, &raw_sub, &mut bank, DEFAULT_CONFLICT_BUDGET);
        match res {
            SuperProveResult::Counterexample(cex) => {
                assert_ne!(eval_prog_cpu(&sat_sub, &cex[..2]), eval_prog_cpu(&raw_sub, &cex[..2]));
                assert_eq!(bank.cegis_count, 1);
            }
            other => panic!("expected Counterexample, got {other:?}"),
        }
    }

    #[test]
    fn all_128_super_op_aig_circuits_match_cpu_evaluator_bit_exact_and_gm_fixup_divisors() {
        // 1. Verify Granlund-Montgomery synthesis across BOTH `add_fixup = false` (3, 5, 10) AND `add_fixup = true` (7)!
        for d in [3u64, 5, 7, 10] {
            let udiv = SuperProg::new(
                SuperType::I16,
                1,
                vec![SuperInst::konst(d), SuperInst::binary(SuperOp::UDiv, 0, 1)],
                2,
            );
            let mut bank = VecBank::generate_for(&udiv, 64, 1000 + d);
            let rep = synthesize_algebraic(&udiv, &mut bank, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
            let (best, _) = rep.best.unwrap_or_else(|| panic!("must synthesize GM unsigned div by {d}"));
            assert!(best.insts.iter().all(|i| i.op != SuperOp::UDiv));
            assert_eq!(prove_super_equiv(&udiv, &best, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);

            let sdiv = SuperProg::new(
                SuperType::I16,
                1,
                vec![SuperInst::konst(d), SuperInst::binary(SuperOp::SDiv, 0, 1)],
                2,
            );
            let mut sbank = VecBank::generate_for(&sdiv, 64, 2000 + d);
            let srep = synthesize_algebraic(&sdiv, &mut sbank, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
            let (sbest, _) = srep.best.unwrap_or_else(|| panic!("must synthesize GM signed div by {d}"));
            assert!(sbest.insts.iter().all(|i| i.op != SuperOp::SDiv));
            assert_eq!(prove_super_equiv(&sdiv, &sbest, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);
        }

        // 2. Sweep ALL 128 `SuperOp`s (`0..=127`): verify `Aig::blast_super_inst` matches `eval_prog_cpu` bit-exact!
        let a_s = 0x8012_3456_789A_BCDFu64;
        let b_s = 0x0000_0000_0000_001Du64;
        let c_s = 0x7654_3210_FEDC_BA98u64;
        let a_v = Val128::new(0x8012_3456_789A_BCDF, 0xFEDC_BA98_7654_3210);
        let b_v = Val128::new(0x0102_0304_0506_0708, 0x807F_00FF_1122_3344);
        let c_v = Val128::new(0xAAAA_5555_0F0F_F0F0, 0x1234_5678_9ABC_DEF0);

        for raw_op in 0..SuperOp::COUNT {
            let op = SuperOp::from_u8(raw_op as u8).unwrap();
            let ty = if op.is_vec() { SuperType::V128 } else { SuperType::I32 };
            let imm = match op {
                SuperOp::Ubfx | SuperOp::Sbfx | SuperOp::Bfi => 4 | (8 << 8),
                SuperOp::SExt | SuperOp::ZExt | SuperOp::Trunc => 12,
                SuperOp::ShlImm | SuperOp::LShrImm | SuperOp::AShrImm | SuperOp::RorImm | SuperOp::Extr
                | SuperOp::AddLsl | SuperOp::AddLsr | SuperOp::AddAsr | SuperOp::SubLsl | SuperOp::SubLsr
                | SuperOp::SubAsr | SuperOp::AndLsl | SuperOp::AndLsr | SuperOp::AndAsr | SuperOp::OrLsl
                | SuperOp::OrLsr | SuperOp::OrAsr | SuperOp::XorLsl | SuperOp::XorLsr | SuperOp::XorAsr
                | SuperOp::VecShl4S | SuperOp::VecUShr4S | SuperOp::VecSShr4S | SuperOp::VecShl2D => 5,
                SuperOp::ConstVec => 0x1122_3344_5566_7788,
                _ => 0x1234_5678,
            };
            let imm_hi = if op == SuperOp::ConstVec { 0x99AA_BBCC_DDEE_FF00 } else { 0 };
            let inst = SuperInst { op, a: 0, b: 1, c: 2, imm, imm_hi };
            let (prog, exp) = if ty.is_vec() {
                let p = SuperProg::new(
                    ty,
                    0,
                    vec![
                        SuperInst::konst_vec(a_v.lo, a_v.hi),
                        SuperInst::konst_vec(b_v.lo, b_v.hi),
                        SuperInst::konst_vec(c_v.lo, c_v.hi),
                        inst,
                    ],
                    3,
                );
                let e = eval_prog_cpu(&p, &[]);
                (p, SuperProg::new(ty, 0, vec![SuperInst::konst_vec(e.lo, e.hi)], 0))
            } else {
                let m = ty.scalar_mask();
                let p = SuperProg::new(
                    ty,
                    0,
                    vec![
                        SuperInst::konst(a_s & m),
                        SuperInst::konst(b_s & m),
                        SuperInst::konst(c_s & m),
                        inst,
                    ],
                    3,
                );
                let e = eval_prog_cpu(&p, &[]);
                (p, SuperProg::new(ty, 0, vec![SuperInst::konst(e.lo)], 0))
            };
            assert_eq!(
                prove_super_equiv(&prog, &exp, DEFAULT_CONFLICT_BUDGET),
                SuperProveResult::Proven,
                "AIG bit-blaster mismatch for SuperOp::{op:?} (op={raw_op})"
            );
        }
    }
}
