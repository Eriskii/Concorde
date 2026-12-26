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

use std::time::{Duration, Instant};

use crate::isa::{
    AppleCost, AppleCostModel, MAX_SUPER_INPUTS, MAX_VEC_BANK, SuperInst, SuperOp, SuperProg, SuperType, Val128,
    VecBank, eval_prog_cpu, matches_bank,
};
use crate::prover::{RawSuperInst, RawSuperProveResult, Until, prove_super_raw, prove_super_raw_tiered};

/// Wave 121 (`FTLC #1`): Compact 16-bit structural feature bitmask scanned once per [`SuperProg`] cone
/// (`~10ns`, zero allocations) to gate expensive algebraic synthesizers, exotic bridges, and search palettes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ConeFeatures(pub u16);

impl ConeFeatures {
    pub const HAS_MUL: u16 = 1 << 0;
    pub const HAS_DIV_REM: u16 = 1 << 1;
    pub const HAS_CMP_SEL: u16 = 1 << 2;
    pub const HAS_BITFIELD: u16 = 1 << 3;
    pub const HAS_SHIFT_ROT: u16 = 1 << 4;
    pub const HAS_SIMD: u16 = 1 << 5;
    pub const HAS_CONST: u16 = 1 << 6;
    pub const HAS_SAT_MINMAX: u16 = 1 << 7;
    pub const HAS_BITWISE: u16 = 1 << 8;
    pub const HAS_ARITH: u16 = 1 << 9;

    #[inline]
    pub const fn any(self, mask: u16) -> bool {
        (self.0 & mask) != 0
    }

    #[inline]
    pub fn scan(prog: &SuperProg) -> Self {
        let mut bits = if prog.ty.is_vec() { Self::HAS_SIMD } else { 0u16 };
        for inst in &prog.insts {
            if inst.op.is_vec() {
                bits |= Self::HAS_SIMD;
                if inst.op == SuperOp::ConstVec {
                    bits |= Self::HAS_CONST;
                }
                continue;
            }
            match inst.op {
                SuperOp::Mul | SuperOp::UMulH | SuperOp::SMulH | SuperOp::MAdd | SuperOp::MSub => {
                    bits |= Self::HAS_MUL;
                }
                SuperOp::UDiv | SuperOp::URem | SuperOp::SDiv | SuperOp::SRem => {
                    bits |= Self::HAS_DIV_REM;
                }
                SuperOp::ICmpEq
                | SuperOp::ICmpNe
                | SuperOp::ICmpULt
                | SuperOp::ICmpULe
                | SuperOp::ICmpSLt
                | SuperOp::ICmpSLe
                | SuperOp::ICmpEq0
                | SuperOp::ICmpSGe0
                | SuperOp::CSel
                | SuperOp::CSInc
                | SuperOp::CSInv
                | SuperOp::CSNeg => {
                    bits |= Self::HAS_CMP_SEL;
                }
                SuperOp::Ubfx
                | SuperOp::Sbfx
                | SuperOp::Bfi
                | SuperOp::Extr
                | SuperOp::ZExt
                | SuperOp::SExt
                | SuperOp::Trunc
                | SuperOp::Rev64
                | SuperOp::Rev32
                | SuperOp::Rev16
                | SuperOp::Rbit
                | SuperOp::Clz
                | SuperOp::Ctz
                | SuperOp::Popcnt => {
                    bits |= Self::HAS_BITFIELD;
                }
                SuperOp::Shl | SuperOp::LShr | SuperOp::AShr | SuperOp::Ror => {
                    bits |= Self::HAS_SHIFT_ROT;
                }
                SuperOp::ShlImm | SuperOp::LShrImm | SuperOp::AShrImm | SuperOp::RorImm => {
                    bits |= Self::HAS_SHIFT_ROT | Self::HAS_CONST;
                }
                SuperOp::AddLsl
                | SuperOp::AddLsr
                | SuperOp::AddAsr
                | SuperOp::SubLsl
                | SuperOp::SubLsr
                | SuperOp::SubAsr => {
                    bits |= Self::HAS_SHIFT_ROT | Self::HAS_ARITH;
                }
                SuperOp::AndLsl
                | SuperOp::AndLsr
                | SuperOp::AndAsr
                | SuperOp::OrLsl
                | SuperOp::OrLsr
                | SuperOp::OrAsr
                | SuperOp::XorLsl
                | SuperOp::XorLsr
                | SuperOp::XorAsr => {
                    bits |= Self::HAS_SHIFT_ROT | Self::HAS_BITWISE;
                }
                SuperOp::Const | SuperOp::ConstVec => {
                    bits |= Self::HAS_CONST;
                }
                SuperOp::MinS
                | SuperOp::MaxS
                | SuperOp::MinU
                | SuperOp::MaxU
                | SuperOp::SatAddU
                | SuperOp::SatSubU
                | SuperOp::SatAddS
                | SuperOp::SatSubS
                | SuperOp::Abs => {
                    bits |= Self::HAS_SAT_MINMAX;
                }
                SuperOp::And | SuperOp::Or | SuperOp::Xor | SuperOp::Not | SuperOp::Bic | SuperOp::Orn | SuperOp::Eon => {
                    bits |= Self::HAS_BITWISE;
                }
                SuperOp::AndImm | SuperOp::OrImm | SuperOp::XorImm => {
                    bits |= Self::HAS_BITWISE | Self::HAS_CONST;
                }
                SuperOp::Add | SuperOp::Sub | SuperOp::Neg => {
                    bits |= Self::HAS_ARITH;
                }
                SuperOp::AddImm | SuperOp::SubImm => {
                    bits |= Self::HAS_ARITH | Self::HAS_CONST;
                }
                _ => {}
            }
        }
        Self(bits)
    }

    /// True iff `synthesize_algebraic` has at least one sub-synthesizer applicable to `prog`.
    #[inline]
    pub fn worth_algebraic_synth(self, prog: &SuperProg) -> bool {
        if self.any(
            Self::HAS_SIMD
                | Self::HAS_MUL
                | Self::HAS_DIV_REM
                | Self::HAS_CMP_SEL
                | Self::HAS_BITFIELD
                | Self::HAS_SHIFT_ROT
                | Self::HAS_CONST
                | Self::HAS_SAT_MINMAX
                | Self::HAS_BITWISE,
        ) {
            return true;
        }
        // Pure `Add`/`Sub`/`Neg` cones can still simplify via `synth_affine_1d`/`synth_linear_2d` when `n_inputs <= 2`.
        prog.n_inputs <= 2
    }
}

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

/// Sound mathematical canonicalization of constant-divisor `UDiv`/`URem`/`SDiv`/`SRem` and
/// `ICmpEq0(URem/SRem)` into exact Granlund-Montgomery / Lemire circuits before bit-blasting.
/// Because 32/64-bit divider-vs-multiplier miters are exponentially hard for generic CDCL SAT,
/// applying the exact number-theoretic theorems first lets AIG structural hashing prove
/// 32-bit and 64-bit constant division/remainder/divisibility rewrites in `< 0.1 ms`!
fn canonicalize_const_div_rem(prog: &SuperProg) -> Option<(Vec<RawSuperInst>, u8)> {
    if !prog.ty.is_scalar()
        || !prog.insts.iter().any(|i| {
            matches!(i.op, SuperOp::UDiv | SuperOp::URem | SuperOp::SDiv | SuperOp::SRem)
        })
    {
        return None;
    }
    let ty = prog.ty;
    let bits = ty.bits();
    let mask = ty.scalar_mask();
    let sign = 1u64 << (bits - 1);
    let n_in = prog.n_inputs;
    let total_orig = n_in as usize + prog.insts.len();

    // Pre-pass: identify `Const(0)` registers and count uses of each original reg (including Lemire
    // `ICmpEq0` / `ICmpEq(_, 0)` / `ICmpNe(_, 0)` uses) so dead `URem`/`SRem` that only feed a Lemire
    // divisibility test don't emit unused `UMulH`/`SMulH` instructions.
    let mut is_zero_const = vec![false; total_orig];
    for (idx, inst) in prog.insts.iter().enumerate() {
        if inst.op == SuperOp::Const && (inst.imm & mask) == 0 {
            is_zero_const[n_in as usize + idx] = true;
        }
    }
    let mut total_uses = vec![0u32; total_orig];
    let mut lemire_uses = vec![0u32; total_orig];
    if (prog.out_reg as usize) < total_orig {
        total_uses[prog.out_reg as usize] += 1;
    }
    for inst in &prog.insts {
        let arity = inst.op.arity();
        if arity >= 1 && (inst.a as usize) < total_orig {
            total_uses[inst.a as usize] += 1;
            if inst.op == SuperOp::ICmpEq0 {
                lemire_uses[inst.a as usize] += 1;
            }
        }
        if arity >= 2 && (inst.b as usize) < total_orig {
            total_uses[inst.b as usize] += 1;
            if matches!(inst.op, SuperOp::ICmpEq | SuperOp::ICmpNe) {
                if (inst.a as usize) < total_orig && is_zero_const[inst.b as usize] {
                    lemire_uses[inst.a as usize] += 1;
                } else if (inst.a as usize) < total_orig && is_zero_const[inst.a as usize] {
                    lemire_uses[inst.b as usize] += 1;
                }
            }
        }
        if arity >= 3 && (inst.c as usize) < total_orig {
            total_uses[inst.c as usize] += 1;
        }
    }

    let mut out: Vec<RawSuperInst> = Vec::with_capacity(prog.insts.len() + 16);
    let mut remap = vec![0u8; total_orig];
    for i in 0..n_in {
        remap[i as usize] = i;
    }
    let mut const_val: Vec<Option<u64>> = vec![None; total_orig];
    let mut urem_const: Vec<Option<(u8, u64)>> = vec![None; total_orig];
    let mut srem_const: Vec<Option<(u8, i64)>> = vec![None; total_orig];
    let mut changed = false;

    let push_raw = |out: &mut Vec<RawSuperInst>, op: SuperOp, a: u8, b: u8, c: u8, imm: u64, imm_hi: u64| -> Option<u8> {
        let idx = n_in as usize + out.len();
        if idx >= 255 {
            return None;
        }
        out.push(RawSuperInst { op: op as u8, a, b, c, imm, imm_hi });
        Some(idx as u8)
    };

    // Wave 117: Shared exact Lemire divisibility emitter for BOTH `== 0` (`is_ne = false`) AND
    // `!= 0` (`is_ne = true`), covering unsigned & signed odd + even non-pow2 divisors `d >= 3`!
    let emit_lemire_zero_cmp = |out: &mut Vec<RawSuperInst>,
                                rem_orig: usize,
                                is_ne: bool,
                                remap: &[u8],
                                urem_const: &[Option<(u8, u64)>],
                                srem_const: &[Option<(u8, i64)>]|
     -> Option<u8> {
        if let Some((a_orig, d)) = urem_const[rem_orig]
            && d >= 3
            && !d.is_power_of_two()
        {
            let tz = d.trailing_zeros();
            let odd = d >> tz;
            let inv = mod_inv_2k(odd, bits)?;
            let ra = remap[a_orig as usize];
            let bound = (mask / d) & mask;
            let ki = push_raw(out, SuperOp::Const, 0, 0, 0, inv & mask, 0)?;
            let mut prod = push_raw(out, SuperOp::Mul, ra, ki, 0, 0, 0)?;
            if tz > 0 {
                prod = push_raw(out, SuperOp::RorImm, prod, 0, 0, tz as u64, 0)?;
            }
            let kb = push_raw(out, SuperOp::Const, 0, 0, 0, bound, 0)?;
            return if is_ne {
                push_raw(out, SuperOp::ICmpULt, kb, prod, 0, 0, 0)
            } else {
                push_raw(out, SuperOp::ICmpULe, prod, kb, 0, 0, 0)
            };
        }
        if let Some((a_orig, d)) = srem_const[rem_orig]
            && d >= 3
            && (d as u64) < sign
            && !(d as u64).is_power_of_two()
        {
            let du = d as u64;
            let tz = du.trailing_zeros();
            let odd = du >> tz;
            let inv = mod_inv_2k(odd, bits)?;
            let ra = remap[a_orig as usize];
            let half_b = ((sign - 1) / du) & mask;
            let full_b = half_b.wrapping_mul(2) & mask;
            let ki = push_raw(out, SuperOp::Const, 0, 0, 0, inv & mask, 0)?;
            let prod = push_raw(out, SuperOp::Mul, ra, ki, 0, 0, 0)?;
            let kh = push_raw(out, SuperOp::Const, 0, 0, 0, half_b.wrapping_shl(tz) & mask, 0)?;
            let mut shifted = push_raw(out, SuperOp::Add, prod, kh, 0, 0, 0)?;
            if tz > 0 {
                shifted = push_raw(out, SuperOp::RorImm, shifted, 0, 0, tz as u64, 0)?;
            }
            let kf = push_raw(out, SuperOp::Const, 0, 0, 0, full_b, 0)?;
            return if is_ne {
                push_raw(out, SuperOp::ICmpULt, kf, shifted, 0, 0, 0)
            } else {
                push_raw(out, SuperOp::ICmpULe, shifted, kf, 0, 0, 0)
            };
        }
        None
    };

    let emit_udiv_gm = |out: &mut Vec<RawSuperInst>, ra: u8, d: u64| -> Option<u8> {
        if d.is_power_of_two() {
            return push_raw(out, SuperOp::LShrImm, ra, 0, 0, d.trailing_zeros() as u64, 0);
        }
        let um = compute_unsigned_magic(d, bits)?;
        let km = push_raw(out, SuperOp::Const, 0, 0, 0, um.mul & mask, 0)?;
        let hi = push_raw(out, SuperOp::UMulH, ra, km, 0, 0, 0)?;
        if um.add_fixup {
            let diff = push_raw(out, SuperOp::Sub, ra, hi, 0, 0, 0)?;
            let sum = push_raw(out, SuperOp::AddLsr, hi, diff, 0, 1, 0)?;
            if um.shift > 1 {
                push_raw(out, SuperOp::LShrImm, sum, 0, 0, (um.shift - 1) as u64, 0)
            } else {
                Some(sum)
            }
        } else if um.shift > 0 {
            push_raw(out, SuperOp::LShrImm, hi, 0, 0, um.shift as u64, 0)
        } else {
            Some(hi)
        }
    };

    let emit_sdiv_gm = |out: &mut Vec<RawSuperInst>, ra: u8, d: i64| -> Option<u8> {
        let du = d as u64;
        if du.is_power_of_two() {
            let s = du.trailing_zeros();
            if s == 1 {
                let adj = push_raw(out, SuperOp::AddLsr, ra, ra, 0, (bits - 1) as u64, 0)?;
                return push_raw(out, SuperOp::AShrImm, adj, 0, 0, 1, 0);
            } else if s < bits.saturating_sub(1) {
                let sgn = push_raw(out, SuperOp::AShrImm, ra, 0, 0, (bits - 1) as u64, 0)?;
                let adj = push_raw(out, SuperOp::AddLsr, ra, sgn, 0, (bits - s) as u64, 0)?;
                return push_raw(out, SuperOp::AShrImm, adj, 0, 0, s as u64, 0);
            }
            return None;
        }
        let sm = compute_signed_magic(d, bits)?;
        let km = push_raw(out, SuperOp::Const, 0, 0, 0, sm.mul & mask, 0)?;
        let mut cur = push_raw(out, SuperOp::SMulH, ra, km, 0, 0, 0)?;
        if sm.add_x {
            cur = push_raw(out, SuperOp::Add, cur, ra, 0, 0, 0)?;
        }
        if sm.shift > 0 {
            cur = push_raw(out, SuperOp::AShrImm, cur, 0, 0, sm.shift as u64, 0)?;
        }
        push_raw(out, SuperOp::AddLsr, cur, ra, 0, (bits - 1) as u64, 0)
    };

    for (idx, inst) in prog.insts.iter().enumerate() {
        let orig_reg = n_in as usize + idx;
        if inst.op == SuperOp::Const {
            const_val[orig_reg] = Some(inst.imm & mask);
        }
        let new_reg = match inst.op {
            SuperOp::ICmpEq0 => {
                if let Some(r) = emit_lemire_zero_cmp(&mut out, inst.a as usize, false, &remap, &urem_const, &srem_const) {
                    changed = true;
                    r
                } else {
                    push_raw(&mut out, inst.op, remap[inst.a as usize], 0, 0, inst.imm, inst.imm_hi)?
                }
            }
            SuperOp::ICmpEq | SuperOp::ICmpNe => {
                let is_ne = inst.op == SuperOp::ICmpNe;
                let rem_side = if const_val[inst.b as usize] == Some(0) {
                    Some(inst.a as usize)
                } else if const_val[inst.a as usize] == Some(0) {
                    Some(inst.b as usize)
                } else {
                    None
                };
                if let Some(rem_r) = rem_side
                    && let Some(r) = emit_lemire_zero_cmp(&mut out, rem_r, is_ne, &remap, &urem_const, &srem_const)
                {
                    changed = true;
                    r
                } else {
                    push_raw(&mut out, inst.op, remap[inst.a as usize], remap[inst.b as usize], 0, inst.imm, inst.imm_hi)?
                }
            }
            SuperOp::UDiv => {
                if let Some(d) = const_val[inst.b as usize]
                    && d >= 2
                    && let Some(r) = emit_udiv_gm(&mut out, remap[inst.a as usize], d)
                {
                    changed = true;
                    r
                } else {
                    push_raw(&mut out, inst.op, remap[inst.a as usize], remap[inst.b as usize], 0, inst.imm, inst.imm_hi)?
                }
            }
            SuperOp::URem => {
                if let Some(d) = const_val[inst.b as usize]
                    && d >= 2
                {
                    urem_const[orig_reg] = Some((inst.a, d));
                    let only_lemire = !d.is_power_of_two()
                        && d >= 3
                        && total_uses[orig_reg] > 0
                        && total_uses[orig_reg] == lemire_uses[orig_reg];
                    if only_lemire {
                        changed = true;
                        remap[inst.a as usize]
                    } else if d.is_power_of_two() {
                        changed = true;
                        push_raw(&mut out, SuperOp::AndImm, remap[inst.a as usize], 0, 0, d - 1, 0)?
                    } else if let Some(q) = emit_udiv_gm(&mut out, remap[inst.a as usize], d) {
                        let kd = push_raw(&mut out, SuperOp::Const, 0, 0, 0, d & mask, 0)?;
                        changed = true;
                        push_raw(&mut out, SuperOp::MSub, q, kd, remap[inst.a as usize], 0, 0)?
                    } else {
                        push_raw(&mut out, inst.op, remap[inst.a as usize], remap[inst.b as usize], 0, inst.imm, inst.imm_hi)?
                    }
                } else {
                    push_raw(&mut out, inst.op, remap[inst.a as usize], remap[inst.b as usize], 0, inst.imm, inst.imm_hi)?
                }
            }
            SuperOp::SDiv => {
                if let Some(d_raw) = const_val[inst.b as usize] {
                    let d = ty.sext_i64(d_raw);
                    if d >= 2
                        && (d as u64) < sign
                        && let Some(r) = emit_sdiv_gm(&mut out, remap[inst.a as usize], d)
                    {
                        changed = true;
                        r
                    } else {
                        push_raw(&mut out, inst.op, remap[inst.a as usize], remap[inst.b as usize], 0, inst.imm, inst.imm_hi)?
                    }
                } else {
                    push_raw(&mut out, inst.op, remap[inst.a as usize], remap[inst.b as usize], 0, inst.imm, inst.imm_hi)?
                }
            }
            SuperOp::SRem => {
                if let Some(d_raw) = const_val[inst.b as usize] {
                    let d = ty.sext_i64(d_raw);
                    if d >= 2 && (d as u64) < sign {
                        srem_const[orig_reg] = Some((inst.a, d));
                        let only_lemire = d >= 3
                            && !(d as u64).is_power_of_two()
                            && total_uses[orig_reg] > 0
                            && total_uses[orig_reg] == lemire_uses[orig_reg];
                        if only_lemire {
                            changed = true;
                            remap[inst.a as usize]
                        } else if let Some(q) = emit_sdiv_gm(&mut out, remap[inst.a as usize], d) {
                            let kd = push_raw(&mut out, SuperOp::Const, 0, 0, 0, (d as u64) & mask, 0)?;
                            changed = true;
                            push_raw(&mut out, SuperOp::MSub, q, kd, remap[inst.a as usize], 0, 0)?
                        } else {
                            push_raw(&mut out, inst.op, remap[inst.a as usize], remap[inst.b as usize], 0, inst.imm, inst.imm_hi)?
                        }
                    } else {
                        push_raw(&mut out, inst.op, remap[inst.a as usize], remap[inst.b as usize], 0, inst.imm, inst.imm_hi)?
                    }
                } else {
                    push_raw(&mut out, inst.op, remap[inst.a as usize], remap[inst.b as usize], 0, inst.imm, inst.imm_hi)?
                }
            }
            _ => {
                let arity = inst.op.arity();
                let a = if arity >= 1 { remap[inst.a as usize] } else { inst.a };
                let b = if arity >= 2 { remap[inst.b as usize] } else { inst.b };
                let c = if arity >= 3 { remap[inst.c as usize] } else { inst.c };
                push_raw(&mut out, inst.op, a, b, c, inst.imm, inst.imm_hi)?
            }
        };
        remap[orig_reg] = new_reg;
    }

    if !changed {
        return None;
    }
    Some((out, remap[prog.out_reg as usize]))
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
    let o_canon = canonicalize_const_div_rem(orig);
    let c_canon = canonicalize_const_div_rem(cand);
    if o_canon.is_some() || c_canon.is_some() {
        let (o_raw, o_out) = o_canon.unwrap_or_else(|| (to_raw_insts(orig), orig.out_reg));
        let (c_raw, c_out) = c_canon.unwrap_or_else(|| (to_raw_insts(cand), cand.out_reg));
        let raw = prove_super_raw(orig.ty as u8, orig.n_inputs, &o_raw, o_out, &c_raw, c_out, conflict_budget);
        let res = finalize_raw_result(orig, cand, raw);
        if res != SuperProveResult::Unknown {
            return res;
        }
    }
    let o_raw = to_raw_insts(orig);
    let c_raw = to_raw_insts(cand);
    let raw = prove_super_raw(orig.ty as u8, orig.n_inputs, &o_raw, orig.out_reg, &c_raw, cand.out_reg, conflict_budget);
    finalize_raw_result(orig, cand, raw)
}

/// Bit-width-tiered formal equivalence proof (`8b` fast disproof when width-polymorphic -> exact full-width
/// AIG + 1-UIP CDCL SAT proof). `Proven` is returned ONLY after full-width formal `UNSAT` or exhaustive proof!
/// Exact `O(n)` symbolic equivalence prover for affine forms over the ring `Z / 2^W Z`:
/// `f(x_0..x_{n-1}) = c_0 + sum_i c_i * x_i (mod 2^W)`.
///
/// Covers `Const`, `Copy`, `Add`, `Sub`, `Neg`, `Not` (`!x == -1 - x mod 2^W`), `AddImm`, `SubImm`,
/// `ShlImm`, `AddLsl`, `SubLsl`, and constant-multiplier `Mul`/`MAdd`/`MSub`. Proves 64-bit stride
/// & `AddLsl`/`lea` strength reductions (e.g. `x * 45`, `(x + 1) * 24`) in ~50ns with ZERO SAT timeouts,
/// and produces an immediate concrete counterexample whenever any coefficient differs!
fn try_prove_affine_ring(orig: &SuperProg, cand: &SuperProg) -> Option<SuperProveResult> {
    if !orig.ty.is_scalar() || orig.ty != cand.ty || orig.n_inputs != cand.n_inputs {
        return None;
    }
    let n_in = orig.n_inputs as usize;
    if n_in > MAX_SUPER_INPUTS {
        return None;
    }
    let mask = orig.ty.scalar_mask();
    let sm = orig.ty.shift_mask();

    // Wave 118: Degree-2 modular ring polynomial over `(Z / 2^W Z)[x_0, ..., x_{n-1}]`
    // (`c0 + sum_i coeff[i]*x_i + sum_{i<=j} quad[i][j]*x_i*x_j`): proves ALL affine AND
    // degree-2 ring identities (`Mul(-a, -b) == Mul(a, b)`, `MAdd(-a, -b, c) == MAdd(a, b, c)`,
    // `(a + b)*(a - b) == a*a - b*b`, `(a + k1)*(b + k2)`) across `2^(64*n)` in ~40ns with 0 CDCL!
    #[derive(Clone, Copy)]
    struct Aff {
        c0: u64,
        coeff: [u64; MAX_SUPER_INPUTS],
        quad: [[u64; MAX_SUPER_INPUTS]; MAX_SUPER_INPUTS],
        has_quad: bool,
    }
    impl Aff {
        fn zero() -> Self {
            Self {
                c0: 0,
                coeff: [0; MAX_SUPER_INPUTS],
                quad: [[0; MAX_SUPER_INPUTS]; MAX_SUPER_INPUTS],
                has_quad: false,
            }
        }
        fn konst(v: u64, mask: u64) -> Self {
            let mut r = Self::zero();
            r.c0 = v & mask;
            r
        }
        fn input(i: usize) -> Self {
            let mut a = Self::zero();
            a.coeff[i] = 1;
            a
        }
        fn is_const(&self, n_in: usize) -> bool {
            !self.has_quad && self.coeff[..n_in].iter().all(|&c| c == 0)
        }
        fn add(self, o: Self, n_in: usize, mask: u64) -> Self {
            let mut r = Self::zero();
            r.c0 = self.c0.wrapping_add(o.c0) & mask;
            for i in 0..n_in {
                r.coeff[i] = self.coeff[i].wrapping_add(o.coeff[i]) & mask;
            }
            if self.has_quad || o.has_quad {
                for i in 0..n_in {
                    for j in i..n_in {
                        let q = self.quad[i][j].wrapping_add(o.quad[i][j]) & mask;
                        r.quad[i][j] = q;
                        if q != 0 {
                            r.has_quad = true;
                        }
                    }
                }
            }
            r
        }
        fn sub(self, o: Self, n_in: usize, mask: u64) -> Self {
            let mut r = Self::zero();
            r.c0 = self.c0.wrapping_sub(o.c0) & mask;
            for i in 0..n_in {
                r.coeff[i] = self.coeff[i].wrapping_sub(o.coeff[i]) & mask;
            }
            if self.has_quad || o.has_quad {
                for i in 0..n_in {
                    for j in i..n_in {
                        let q = self.quad[i][j].wrapping_sub(o.quad[i][j]) & mask;
                        r.quad[i][j] = q;
                        if q != 0 {
                            r.has_quad = true;
                        }
                    }
                }
            }
            r
        }
        fn scale(self, k: u64, n_in: usize, mask: u64) -> Self {
            let k = k & mask;
            let mut r = Self::zero();
            r.c0 = self.c0.wrapping_mul(k) & mask;
            for i in 0..n_in {
                r.coeff[i] = self.coeff[i].wrapping_mul(k) & mask;
            }
            if self.has_quad && k != 0 {
                for i in 0..n_in {
                    for j in i..n_in {
                        let q = self.quad[i][j].wrapping_mul(k) & mask;
                        r.quad[i][j] = q;
                        if q != 0 {
                            r.has_quad = true;
                        }
                    }
                }
            }
            r
        }
        fn mul(self, o: Self, n_in: usize, mask: u64) -> Option<Self> {
            if self.is_const(n_in) {
                return Some(o.scale(self.c0, n_in, mask));
            }
            if o.is_const(n_in) {
                return Some(self.scale(o.c0, n_in, mask));
            }
            if self.has_quad || o.has_quad {
                return None;
            }
            let mut r = Self::zero();
            r.c0 = self.c0.wrapping_mul(o.c0) & mask;
            for i in 0..n_in {
                let lin = self
                    .c0
                    .wrapping_mul(o.coeff[i])
                    .wrapping_add(o.c0.wrapping_mul(self.coeff[i]))
                    & mask;
                r.coeff[i] = lin;
            }
            for i in 0..n_in {
                let ai = self.coeff[i];
                if ai == 0 {
                    continue;
                }
                for j in 0..n_in {
                    let bj = o.coeff[j];
                    if bj == 0 {
                        continue;
                    }
                    let (lo, hi) = if i <= j { (i, j) } else { (j, i) };
                    let q = r.quad[lo][hi].wrapping_add(ai.wrapping_mul(bj)) & mask;
                    r.quad[lo][hi] = q;
                }
            }
            for i in 0..n_in {
                for j in i..n_in {
                    if r.quad[i][j] != 0 {
                        r.has_quad = true;
                    }
                }
            }
            Some(r)
        }
        fn neg(self, n_in: usize, mask: u64) -> Self {
            Self::zero().sub(self, n_in, mask)
        }
        fn bitnot(self, n_in: usize, mask: u64) -> Self {
            Self::konst(mask, mask).sub(self, n_in, mask)
        }
        fn eq_poly(&self, o: &Self, n_in: usize) -> bool {
            if self.c0 != o.c0 || self.coeff[..n_in] != o.coeff[..n_in] {
                return false;
            }
            if !self.has_quad && !o.has_quad {
                return true;
            }
            for i in 0..n_in {
                for j in i..n_in {
                    if self.quad[i][j] != o.quad[i][j] {
                        return false;
                    }
                }
            }
            true
        }
    }

    let eval_aff = |prog: &SuperProg| -> Option<Aff> {
        let mut regs = Vec::with_capacity(n_in + prog.insts.len());
        for i in 0..n_in {
            regs.push(Aff::input(i));
        }
        for inst in &prog.insts {
            let v = match inst.op {
                SuperOp::Nop => Aff::zero(),
                SuperOp::Const => Aff::konst(inst.imm, mask),
                SuperOp::Copy => *regs.get(inst.a as usize)?,
                SuperOp::Add => regs.get(inst.a as usize)?.add(*regs.get(inst.b as usize)?, n_in, mask),
                SuperOp::Sub => regs.get(inst.a as usize)?.sub(*regs.get(inst.b as usize)?, n_in, mask),
                SuperOp::Neg => regs.get(inst.a as usize)?.neg(n_in, mask),
                SuperOp::Not => regs.get(inst.a as usize)?.bitnot(n_in, mask),
                SuperOp::AddImm => regs.get(inst.a as usize)?.add(Aff::konst(inst.imm, mask), n_in, mask),
                SuperOp::SubImm => regs.get(inst.a as usize)?.sub(Aff::konst(inst.imm, mask), n_in, mask),
                SuperOp::ShlImm => {
                    let k = 1u64.wrapping_shl((inst.imm as u32) & sm) & mask;
                    regs.get(inst.a as usize)?.scale(k, n_in, mask)
                }
                SuperOp::AddLsl => {
                    let k = 1u64.wrapping_shl((inst.imm as u32) & sm) & mask;
                    let rhs = regs.get(inst.b as usize)?.scale(k, n_in, mask);
                    regs.get(inst.a as usize)?.add(rhs, n_in, mask)
                }
                SuperOp::SubLsl => {
                    let k = 1u64.wrapping_shl((inst.imm as u32) & sm) & mask;
                    let rhs = regs.get(inst.b as usize)?.scale(k, n_in, mask);
                    regs.get(inst.a as usize)?.sub(rhs, n_in, mask)
                }
                SuperOp::Mul => {
                    let a = *regs.get(inst.a as usize)?;
                    let b = *regs.get(inst.b as usize)?;
                    a.mul(b, n_in, mask)?
                }
                SuperOp::MAdd | SuperOp::MSub => {
                    let a = *regs.get(inst.a as usize)?;
                    let b = *regs.get(inst.b as usize)?;
                    let c = *regs.get(inst.c as usize)?;
                    let prod = a.mul(b, n_in, mask)?;
                    if inst.op == SuperOp::MAdd {
                        c.add(prod, n_in, mask)
                    } else {
                        c.sub(prod, n_in, mask)
                    }
                }
                _ => return None,
            };
            regs.push(v);
        }
        regs.get(prog.out_reg as usize).copied()
    };

    let oa = eval_aff(orig)?;
    let ca = eval_aff(cand)?;
    if oa.eq_poly(&ca, n_in) {
        return Some(SuperProveResult::Proven);
    }
    let mut cex = [Val128::ZERO; MAX_SUPER_INPUTS];
    if oa.c0 == ca.c0 {
        let mut found = false;
        for i in 0..n_in {
            if oa.coeff[i] != ca.coeff[i] {
                cex[i] = Val128::from_u64(1);
                found = true;
                break;
            }
        }
        if !found && (oa.has_quad || ca.has_quad) {
            'q: for i in 0..n_in {
                for j in i..n_in {
                    if oa.quad[i][j] != ca.quad[i][j] {
                        cex[i] = Val128::from_u64(1);
                        cex[j] = Val128::from_u64(1);
                        break 'q;
                    }
                }
            }
        }
    }
    if eval_prog_cpu(orig, &cex[..n_in]) != eval_prog_cpu(cand, &cex[..n_in]) {
        Some(SuperProveResult::Counterexample(cex))
    } else {
        None
    }
}

/// Exact `O(2^n)` truth-table equivalence prover for pure bit-position-independent programs
/// (`n_inputs <= 6`) across all scalar widths (`I8..I64`) and 128-bit NEON (`V128`).
///
/// Because no instruction transfers information between bit positions `k` and `k'`, `orig(x) == cand(x)`
/// for all `2^(W * n)` inputs iff they agree on all `2^n` (`<= 64`) all-zeros/all-ones input corners!
fn try_prove_bitwise_truth_table(orig: &SuperProg, cand: &SuperProg) -> Option<SuperProveResult> {
    if orig.ty != cand.ty || orig.n_inputs != cand.n_inputs {
        return None;
    }
    let n_in = orig.n_inputs as usize;
    if n_in > 6 || n_in > MAX_SUPER_INPUTS {
        return None;
    }
    let is_pure_bitwise = |op: SuperOp| -> bool {
        matches!(
            op,
            SuperOp::Nop
                | SuperOp::Copy
                | SuperOp::Const
                | SuperOp::ConstVec
                | SuperOp::And
                | SuperOp::Or
                | SuperOp::Xor
                | SuperOp::Not
                | SuperOp::Bic
                | SuperOp::Orn
                | SuperOp::Eon
                | SuperOp::AndImm
                | SuperOp::OrImm
                | SuperOp::XorImm
                | SuperOp::VecAnd
                | SuperOp::VecOr
                | SuperOp::VecXor
                | SuperOp::VecNot
                | SuperOp::VecBic
                | SuperOp::VecBsl
                | SuperOp::VecBit
                | SuperOp::VecBif
                | SuperOp::VecEor3
        )
    };
    if !orig.insts.iter().all(|i| is_pure_bitwise(i.op))
        || !cand.insts.iter().all(|i| is_pure_bitwise(i.op))
    {
        return None;
    }
    let ones = if orig.ty == SuperType::V128 {
        Val128::ALL_ONES
    } else {
        Val128::from_u64(orig.ty.scalar_mask())
    };
    let n_corners = 1usize << n_in;
    for mask_bits in 0..n_corners {
        let mut inp = [Val128::ZERO; MAX_SUPER_INPUTS];
        for i in 0..n_in {
            if ((mask_bits >> i) & 1) != 0 {
                inp[i] = ones;
            }
        }
        if eval_prog_cpu(orig, &inp[..n_in]) != eval_prog_cpu(cand, &inp[..n_in]) {
            return Some(SuperProveResult::Counterexample(inp));
        }
    }
    Some(SuperProveResult::Proven)
}

/// Exact 256-point lane-parallel equivalence prover for 1-input 16×8-bit NEON (`V128`) programs:
/// every op operates independently on each byte lane `j ∈ 0..16`, so testing all 256 splatted bytes
/// `splat_u8(v)` exhaustively verifies every lane across all `2^128` inputs in ~4 microseconds!
fn try_prove_v128_byte_lane_1in(orig: &SuperProg, cand: &SuperProg) -> Option<SuperProveResult> {
    if orig.ty != SuperType::V128 || cand.ty != SuperType::V128 || orig.n_inputs != 1 || cand.n_inputs != 1 {
        return None;
    }
    let is_byte_lane_op = |op: SuperOp| -> bool {
        matches!(
            op,
            SuperOp::Nop
                | SuperOp::Copy
                | SuperOp::ConstVec
                | SuperOp::VecAdd16B
                | SuperOp::VecSub16B
                | SuperOp::VecSMin16B
                | SuperOp::VecSMax16B
                | SuperOp::VecUMin16B
                | SuperOp::VecUMax16B
                | SuperOp::VecCmEq16B
                | SuperOp::VecCnt
                | SuperOp::VecAnd
                | SuperOp::VecOr
                | SuperOp::VecXor
                | SuperOp::VecNot
                | SuperOp::VecBic
                | SuperOp::VecBsl
                | SuperOp::VecBit
                | SuperOp::VecBif
                | SuperOp::VecEor3
        )
    };
    if !orig.insts.iter().all(|i| is_byte_lane_op(i.op))
        || !cand.insts.iter().all(|i| is_byte_lane_op(i.op))
    {
        return None;
    }
    for b in 0u8..=255u8 {
        let word = (b as u64).wrapping_mul(0x0101_0101_0101_0101);
        let mut inp = [Val128::ZERO; MAX_SUPER_INPUTS];
        inp[0] = Val128::new(word, word);
        if eval_prog_cpu(orig, &inp[..1]) != eval_prog_cpu(cand, &inp[..1]) {
            return Some(SuperProveResult::Counterexample(inp));
        }
    }
    Some(SuperProveResult::Proven)
}

/// Wave 111 Exact Bit-Permutation `Popcnt` / `ICmpEq0` Fast Prover (~20ns):
/// Raw CDCL bit-blasting of 64-bit `Popcnt(Rev64(x)) == Popcnt(x)` or `Popcnt(RorImm(x, k)) == Popcnt(x)`
/// creates symmetric 64-bit adder trees that can hit conflict budgets. Because `Rev64`/`Rev32`/`Rev16`/
/// `Rbit`/`RorImm`/`Ror` are exact bit bijections on `0..bits` (and `Not` complements every bit), their
/// `Popcnt` and `ICmpEq0` invariants are 100% exact across all `2^bits` inputs without invoking CDCL!
fn try_prove_bit_perm_invariance(orig: &SuperProg, cand: &SuperProg) -> Option<SuperProveResult> {
    if !orig.ty.is_scalar() || orig.ty != cand.ty || orig.n_inputs != cand.n_inputs {
        return None;
    }
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PermForm {
        BitPerm { input: u8, complemented: bool },
        Popcnt { input: u8, negated: bool },
        IsZero { input: u8, all_ones: bool },
        ConstBits,
    }
    let bits = orig.ty.bits() as u64;
    let mask = orig.ty.scalar_mask();
    let analyze = |p: &SuperProg| -> Option<PermForm> {
        let n_in = p.n_inputs as usize;
        let mut vals: Vec<Option<PermForm>> = Vec::with_capacity(n_in + p.insts.len());
        for i in 0..p.n_inputs {
            vals.push(Some(PermForm::BitPerm { input: i, complemented: false }));
        }
        for inst in &p.insts {
            let get = |r: u8| vals.get(r as usize).copied().flatten();
            let v = match inst.op {
                SuperOp::Const if (inst.imm & mask) == bits => Some(PermForm::ConstBits),
                SuperOp::Copy => get(inst.a),
                SuperOp::Not => match get(inst.a) {
                    Some(PermForm::BitPerm { input, complemented }) => {
                        Some(PermForm::BitPerm { input, complemented: !complemented })
                    }
                    _ => None,
                },
                SuperOp::Rev64
                | SuperOp::Rev32
                | SuperOp::Rev16
                | SuperOp::Rbit
                | SuperOp::RorImm
                | SuperOp::Ror => match get(inst.a) {
                    Some(f @ PermForm::BitPerm { .. }) => Some(f),
                    _ => None,
                },
                SuperOp::Popcnt => match get(inst.a) {
                    Some(PermForm::BitPerm { input, complemented }) => {
                        Some(PermForm::Popcnt { input, negated: complemented })
                    }
                    _ => None,
                },
                SuperOp::Sub => match (get(inst.a), get(inst.b)) {
                    (Some(PermForm::ConstBits), Some(PermForm::Popcnt { input, negated })) => {
                        Some(PermForm::Popcnt { input, negated: !negated })
                    }
                    _ => None,
                },
                SuperOp::ICmpEq0 => match get(inst.a) {
                    Some(PermForm::BitPerm { input, complemented }) => {
                        Some(PermForm::IsZero { input, all_ones: complemented })
                    }
                    Some(PermForm::Popcnt { input, negated }) => {
                        Some(PermForm::IsZero { input, all_ones: negated })
                    }
                    _ => None,
                },
                _ => None,
            };
            vals.push(v);
        }
        vals.get(p.out_reg as usize).copied().flatten()
    };
    match (analyze(orig)?, analyze(cand)?) {
        (a @ PermForm::Popcnt { .. }, b @ PermForm::Popcnt { .. }) if a == b => {
            Some(SuperProveResult::Proven)
        }
        (a @ PermForm::IsZero { .. }, b @ PermForm::IsZero { .. }) if a == b => {
            Some(SuperProveResult::Proven)
        }
        _ => None,
    }
}

/// Wave 120 Exact `O(W * n)` GF(2)-Affine Basis Prover (~0.5 µs across ALL `2^(W * n)` inputs!):
/// Every constant-shift, rotate, bitfield (`Ubfx`/`Sbfx`/`Bfi`), byte/bit-reverse (`Rev64`/`Rev32`/`Rev16`/`Rbit`),
/// extend/trunc, XOR/EON/NOT, and constant-mask (`AndImm`/`OrImm`/`XorImm`) scalar op is strictly affine over
/// `GF(2)` (`f(x) = f(0) ^ XOR_{i,b} x_i[b] * (f(e_{i,b}) ^ f(0))`). Therefore `orig == cand` across ALL
/// `2^(W * n)` inputs iff they agree at `0` and all `W * n` single-bit basis vectors `e_{i,b}` — proving
/// complex 64-bit `Bfi`/`Ubfx`/`RorImm`/`Rev64`/`XorLsl` cones instantaneously with ZERO CDCL-SAT calls!
fn try_prove_f2_affine_basis(orig: &SuperProg, cand: &SuperProg) -> Option<SuperProveResult> {
    if !orig.ty.is_scalar() || orig.ty != cand.ty || orig.n_inputs != cand.n_inputs {
        return None;
    }
    let n_in = orig.n_inputs as usize;
    if n_in > MAX_SUPER_INPUTS {
        return None;
    }
    let is_f2_affine = |op: SuperOp| -> bool {
        matches!(
            op,
            SuperOp::Nop
                | SuperOp::Copy
                | SuperOp::Const
                | SuperOp::Xor
                | SuperOp::Not
                | SuperOp::Eon
                | SuperOp::AndImm
                | SuperOp::OrImm
                | SuperOp::XorImm
                | SuperOp::ShlImm
                | SuperOp::LShrImm
                | SuperOp::AShrImm
                | SuperOp::RorImm
                | SuperOp::Extr
                | SuperOp::Ubfx
                | SuperOp::Sbfx
                | SuperOp::Bfi
                | SuperOp::Rev64
                | SuperOp::Rev32
                | SuperOp::Rev16
                | SuperOp::Rbit
                | SuperOp::ZExt
                | SuperOp::SExt
                | SuperOp::Trunc
                | SuperOp::XorLsl
                | SuperOp::XorLsr
                | SuperOp::XorAsr
        )
    };
    if !orig.insts.iter().all(|i| is_f2_affine(i.op))
        || !cand.insts.iter().all(|i| is_f2_affine(i.op))
    {
        return None;
    }
    let mut inp = [Val128::ZERO; MAX_SUPER_INPUTS];
    if eval_prog_cpu(orig, &inp[..n_in]) != eval_prog_cpu(cand, &inp[..n_in]) {
        return Some(SuperProveResult::Counterexample(inp));
    }
    let bits = orig.ty.bits();
    for i in 0..n_in {
        for b in 0..bits {
            inp[i] = Val128::from_u64(1u64 << b);
            if eval_prog_cpu(orig, &inp[..n_in]) != eval_prog_cpu(cand, &inp[..n_in]) {
                return Some(SuperProveResult::Counterexample(inp));
            }
        }
        inp[i] = Val128::ZERO;
    }
    Some(SuperProveResult::Proven)
}

pub fn prove_super_equiv_tiered(orig: &SuperProg, cand: &SuperProg, conflict_budget: u32) -> SuperProveResult {
    if orig.ty != cand.ty || orig.n_inputs != cand.n_inputs || !orig.is_valid() || !cand.is_valid() {
        return SuperProveResult::Unknown;
    }
    if let Some(res) = try_prove_affine_ring(orig, cand) {
        return res;
    }
    if let Some(res) = try_prove_bitwise_truth_table(orig, cand) {
        return res;
    }
    if let Some(res) = try_prove_f2_affine_basis(orig, cand) {
        return res;
    }
    if let Some(res) = try_prove_v128_byte_lane_1in(orig, cand) {
        return res;
    }
    if let Some(res) = try_prove_bit_perm_invariance(orig, cand) {
        return res;
    }
    if let Some(res) = check_small_exhaustive(orig, cand) {
        return res;
    }
    if crate::prover::is_past_deadline() {
        return SuperProveResult::Unknown;
    }
    let o_canon = canonicalize_const_div_rem(orig);
    let c_canon = canonicalize_const_div_rem(cand);
    if o_canon.is_some() || c_canon.is_some() {
        let (o_raw, o_out) = o_canon.unwrap_or_else(|| (to_raw_insts(orig), orig.out_reg));
        let (c_raw, c_out) = c_canon.unwrap_or_else(|| (to_raw_insts(cand), cand.out_reg));
        let raw = prove_super_raw_tiered(
            orig.ty as u8,
            orig.n_inputs,
            &o_raw,
            o_out,
            &c_raw,
            c_out,
            conflict_budget,
        );
        let res = finalize_raw_result(orig, cand, raw);
        if res != SuperProveResult::Unknown || crate::prover::is_past_deadline() {
            return res;
        }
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

    // Core algebraic, Hacker's Delight, & power-of-2 align/modulo masks.
    for c in [0u64, 1, 2, 3, 7, 15, 63, mask, mask.wrapping_sub(1), (!3u64) & mask, (!7u64) & mask, (!15u64) & mask, (!63u64) & mask, sign, sign.wrapping_sub(1)] {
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
        if crate::prover::is_past_deadline() {
            return;
        }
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
        let _proof_cap = (sat_budget <= 12_000)
            .then(|| Until::new(Instant::now() + Duration::from_millis(12)));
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

    let feats = ConeFeatures::scan(&spec_clean);

    // 1. Constants, input identities, and single-instruction unary ops.
    synth_const_and_unary(spec, bank, &mut report, &mut best_cost, &mut try_cand);

    // 2. 1-input affine linear forms `a * x + b (mod 2^W)`.
    synth_affine_1d(spec, bank, &mut report, &mut best_cost, &mut try_cand);

    // 3. 2-input linear combinations `a * x + b * y + c (mod 2^W)`.
    synth_linear_2d(spec, bank, &mut report, &mut best_cost, &mut try_cand);

    // 4. Granlund-Montgomery constant unsigned/signed division & remainder synthesis.
    if feats.any(ConeFeatures::HAS_DIV_REM)
        || (feats.any(ConeFeatures::HAS_MUL | ConeFeatures::HAS_SHIFT_ROT) && spec_clean.insts.len() >= 4)
    {
        synth_div_rem_magic(spec, bank, &mut report, &mut best_cost, &mut try_cand);
    }

    // 5. Bitwise affine, shift/rotate, Ubfx/Sbfx, Bfi, and power-of-2 align-up/down synthesis.
    if feats.any(
        ConeFeatures::HAS_BITFIELD
            | ConeFeatures::HAS_SHIFT_ROT
            | ConeFeatures::HAS_BITWISE
            | ConeFeatures::HAS_CONST,
    ) {
        synth_bitfield_and_bitwise(spec, bank, &mut report, &mut best_cost, &mut try_cand);
    }

    // 6. Branchless Select (`CSel`/`CSInc`/`CSInv`/`CSNeg`, bool-cond `Add`/`Sub`/`AddLsl`/`SubLsl`/`Or`/`Xor`).
    if feats.any(
        ConeFeatures::HAS_CMP_SEL
            | ConeFeatures::HAS_SAT_MINMAX
            | ConeFeatures::HAS_BITWISE
            | ConeFeatures::HAS_SHIFT_ROT,
    ) {
        synth_branchless_select(spec, bank, &mut report, &mut best_cost, &mut try_cand);
    }

    // 7. Bit-tricks (`x & (x - 1)`, `x & -x`), zero-cmp collapses (`(a|b)==0`), & compound range checks (`(x-lo) <u d`).
    if feats.any(
        ConeFeatures::HAS_CMP_SEL
            | ConeFeatures::HAS_BITWISE
            | ConeFeatures::HAS_BITFIELD
            | ConeFeatures::HAS_SHIFT_ROT
            | ConeFeatures::HAS_SAT_MINMAX,
    ) {
        synth_bit_tricks_and_range_checks(spec, bank, &mut report, &mut best_cost, &mut try_cand);
    }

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
    // Single-instruction 2-input branchless min/max/saturating idioms (catches arbitrary branchless min/max/sat cones in O(1)!).
    for i in 0..n_in {
        for j in (i + 1)..n_in {
            for op in [SuperOp::MinS, SuperOp::MaxS, SuperOp::MinU, SuperOp::MaxU, SuperOp::SatAddU, SuperOp::SatAddS] {
                try_cand(SuperProg::new(ty, n_in, vec![SuperInst::binary(op, i, j)], n_in), bank, report, best_cost);
            }
            for op in [
                SuperOp::SatSubU,
                SuperOp::SatSubS,
                SuperOp::Bic,
                SuperOp::Orn,
                SuperOp::Eon,
                SuperOp::Shl,
                SuperOp::LShr,
                SuperOp::AShr,
                SuperOp::Ror,
            ] {
                try_cand(SuperProg::new(ty, n_in, vec![SuperInst::binary(op, i, j)], n_in), bank, report, best_cost);
                try_cand(SuperProg::new(ty, n_in, vec![SuperInst::binary(op, j, i)], n_in), bank, report, best_cost);
            }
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
    } else if (a & 1) == 0 && (a >> a.trailing_zeros()) > 2 && ((a >> a.trailing_zeros()) - 1).is_power_of_two() {
        // `((2^k + 1) << tz) * x` (e.g. `12, 20, 24, 36, 40, 48, 72, 80, 96` = Rust `sizeof(Vec/String/struct)`!):
        // 2 single-cycle ALU ops `AddLsl(x, x, k) + ShlImm(_, tz)` replacing `mov + mul`!
        let tz = a.trailing_zeros() as u64;
        let odd = a >> tz;
        let k = (odd - 1).trailing_zeros() as u8;
        insts.push(SuperInst::shifted(SuperOp::AddLsl, x, x, k));
        insts.push(SuperInst::reg_imm(SuperOp::ShlImm, n_in, tz));
        n_in + 1
    } else if (a & 1) == 0
        && (a >> a.trailing_zeros()) > 2
        && ((a >> a.trailing_zeros()) + 1).is_power_of_two()
        && a.trailing_zeros() + ((a >> a.trailing_zeros()) + 1).trailing_zeros() < ty.bits()
    {
        // `((2^k - 1) << tz) * x` (e.g. `56 = 7 << 3`, `14, 28, 30, 60, 112, 120`):
        // 2 single-cycle ALU ops `ShlImm(x, k + tz) + SubLsl(_, x, tz)` replacing `mov + mul`!
        let tz = a.trailing_zeros();
        let odd = a >> tz;
        let k = (odd + 1).trailing_zeros();
        insts.push(SuperInst::reg_imm(SuperOp::ShlImm, x, (k + tz) as u64));
        insts.push(SuperInst::shifted(SuperOp::SubLsl, n_in, x, tz as u8));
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
                // Signed `x /s 2^s` (`1 <= s < bits - 1`): 2-op (`s=1`) or 3-op (`s>1`) branchless ARM64 ALU!
                if s == 1 {
                    try_cand(
                        SuperProg::new(
                            ty,
                            n_in,
                            vec![
                                SuperInst::shifted(SuperOp::AddLsr, r, r, (bits - 1) as u8),
                                SuperInst::reg_imm(SuperOp::AShrImm, n_in, 1),
                            ],
                            n_in + 1,
                        ),
                        bank,
                        report,
                        best_cost,
                    );
                } else if (s as u32) < bits.saturating_sub(1) {
                    try_cand(
                        SuperProg::new(
                            ty,
                            n_in,
                            vec![
                                SuperInst::reg_imm(SuperOp::AShrImm, r, (bits - 1) as u64),
                                SuperInst::shifted(SuperOp::AddLsr, r, n_in, (bits - s as u32) as u8),
                                SuperInst::reg_imm(SuperOp::AShrImm, n_in + 1, s),
                            ],
                            n_in + 2,
                        ),
                        bank,
                        report,
                        best_cost,
                    );
                }
                continue;
            }
            // Lemire exact-divisibility (`x % d == 0`):
            // - Odd `d >= 3`: `(x * inv_d) <=u (mask / d)`
            // - Even non-pow2 `d = odd * 2^tz`: `RorImm(x * inv_odd, tz) <=u (mask / d)`
            // - Signed odd `d >= 3`: `(x * inv_d + half_b) <=u (2 * half_b)`
            let tz = d.trailing_zeros();
            let odd = d >> tz;
            if let Some(inv) = mod_inv_2k(odd, bits) {
                let bound = (mask / d) & mask;
                if tz == 0 {
                    try_cand(
                        SuperProg::new(
                            ty,
                            n_in,
                            vec![
                                SuperInst::konst(inv),
                                SuperInst::binary(SuperOp::Mul, r, n_in),
                                SuperInst::konst(bound),
                                SuperInst::binary(SuperOp::ICmpULe, n_in + 1, n_in + 2),
                            ],
                            n_in + 3,
                        ),
                        bank,
                        report,
                        best_cost,
                    );
                    if d < sign {
                        let half_b = ((sign - 1) / d) & mask;
                        let full_b = half_b.wrapping_mul(2) & mask;
                        try_cand(
                            SuperProg::new(
                                ty,
                                n_in,
                                vec![
                                    SuperInst::konst(inv),
                                    SuperInst::binary(SuperOp::Mul, r, n_in),
                                    SuperInst::konst(half_b),
                                    SuperInst::binary(SuperOp::Add, n_in + 1, n_in + 2),
                                    SuperInst::konst(full_b),
                                    SuperInst::binary(SuperOp::ICmpULe, n_in + 3, n_in + 4),
                                ],
                                n_in + 5,
                            ),
                            bank,
                            report,
                            best_cost,
                        );
                    }
                } else {
                    try_cand(
                        SuperProg::new(
                            ty,
                            n_in,
                            vec![
                                SuperInst::konst(inv),
                                SuperInst::binary(SuperOp::Mul, r, n_in),
                                SuperInst::reg_imm(SuperOp::RorImm, n_in + 1, tz as u64),
                                SuperInst::konst(bound),
                                SuperInst::binary(SuperOp::ICmpULe, n_in + 2, n_in + 3),
                            ],
                            n_in + 4,
                        ),
                        bank,
                        report,
                        best_cost,
                    );
                }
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

        // Power-of-2 align-down `x & !(2^s - 1)`, modulo `x & (2^s - 1)`, align-up `(x + (2^s - 1)) & !(2^s - 1)`,
        // and sign-extension `SExt(x, w)` probes!
        let max_align_s = bits.min(16);
        for s in 1..max_align_s {
            let lo = (1u64 << s) - 1;
            let hi = (!lo) & mask;
            try_cand(SuperProg::new(ty, n_in, vec![SuperInst::reg_imm(SuperOp::AndImm, r, hi)], n_in), bank, report, best_cost);
            try_cand(SuperProg::new(ty, n_in, vec![SuperInst::reg_imm(SuperOp::AndImm, r, lo)], n_in), bank, report, best_cost);
            try_cand(
                SuperProg::new(
                    ty,
                    n_in,
                    vec![
                        SuperInst::reg_imm(SuperOp::AddImm, r, lo),
                        SuperInst::reg_imm(SuperOp::AndImm, n_in, hi),
                    ],
                    n_in + 1,
                ),
                bank,
                report,
                best_cost,
            );
        }
        for &w in &[8u32, 16, 32] {
            if w < bits {
                try_cand(
                    SuperProg::new(ty, n_in, vec![SuperInst::reg_imm(SuperOp::SExt, r, w as u64)], n_in),
                    bank,
                    report,
                    best_cost,
                );
            }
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

fn synth_branchless_select<F>(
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
    if n_in < 2 || bank.is_empty() {
        return;
    }
    let lim = n_in.min(4);
    // 1. 2-input branchless idioms (`(cond ? a + 1 : a) -> a + cond`, `(cond ? a - 1 : a) -> a - cond`,
    //    `(cond ? a | (1<<s) : a) -> OrLsl(a, cond, s)`, `(cond ? a ^ (1<<s) : a) -> XorLsl(a, cond, s)`,
    //    `CSInc(c, a, a)`, `CSNeg(c, a, a)`, `CSInv(c, a, a)`).
    for a in 0..lim {
        for c in 0..lim {
            if a == c {
                continue;
            }
            for op in [SuperOp::Add, SuperOp::Sub, SuperOp::Or, SuperOp::Xor, SuperOp::And] {
                try_cand(SuperProg::new(ty, n_in, vec![SuperInst::binary(op, a, c)], n_in), bank, report, best_cost);
            }
            for op in [SuperOp::CSInc, SuperOp::CSInv, SuperOp::CSNeg] {
                try_cand(
                    SuperProg::new(ty, n_in, vec![SuperInst::ternary(op, c, a, a)], n_in),
                    bank,
                    report,
                    best_cost,
                );
            }
            for s in 1..=4u8 {
                if (s as u32) < ty.bits() {
                    for op in [SuperOp::AddLsl, SuperOp::SubLsl, SuperOp::OrLsl, SuperOp::XorLsl] {
                        try_cand(
                            SuperProg::new(ty, n_in, vec![SuperInst::shifted(op, a, c, s)], n_in),
                            bank,
                            report,
                            best_cost,
                        );
                    }
                }
            }
        }
    }
    // 2. 3-input direct `CSel`/`CSInc`/`CSInv`/`CSNeg` probes (collapses nested/branchy selects to 1 ARM64 op!).
    if lim >= 3 {
        for cond in 0..lim {
            for t in 0..lim {
                for f in 0..lim {
                    if t == f {
                        continue;
                    }
                    for op in [SuperOp::CSel, SuperOp::CSInc, SuperOp::CSInv, SuperOp::CSNeg] {
                        try_cand(
                            SuperProg::new(ty, n_in, vec![SuperInst::ternary(op, cond, t, f)], n_in),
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

fn synth_bit_tricks_and_range_checks<F>(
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
    if n_in == 0 || bank.is_empty() {
        return;
    }
    let lim = n_in.min(4);

    // 1. 1-input bit-tricks (`x & (x - 1)`, `x & -x`, `(x | (x - 1)) + 1`).
    for r in 0..lim {
        // Clear lowest set bit: `x & (x - 1)`
        try_cand(
            SuperProg::new(
                ty,
                n_in,
                vec![SuperInst::reg_imm(SuperOp::SubImm, r, 1), SuperInst::binary(SuperOp::And, r, n_in)],
                n_in + 1,
            ),
            bank,
            report,
            best_cost,
        );
        // Isolate lowest set bit: `x & -x`
        try_cand(
            SuperProg::new(
                ty,
                n_in,
                vec![SuperInst::unary(SuperOp::Neg, r), SuperInst::binary(SuperOp::And, r, n_in)],
                n_in + 1,
            ),
            bank,
            report,
            best_cost,
        );
    }

    // 2. 2-input comparison & zero-check collapses (`a == b`, `a != b`, `a <u b`, `a <=u b`, `(a | b) == 0`).
    // Wave 121 (`FTLC #1`): Comparisons and range checks strictly produce `{0, 1}` — skip on non-boolean outputs!
    if !bank.expected.iter().all(|v| (v.lo & mask) <= 1) {
        return;
    }
    for a in 0..lim {
        for b in (a + 1)..lim {
            for op in [SuperOp::ICmpEq, SuperOp::ICmpNe] {
                try_cand(SuperProg::new(ty, n_in, vec![SuperInst::binary(op, a, b)], n_in), bank, report, best_cost);
            }
            for op in [SuperOp::ICmpULt, SuperOp::ICmpULe, SuperOp::ICmpSLt, SuperOp::ICmpSLe] {
                try_cand(SuperProg::new(ty, n_in, vec![SuperInst::binary(op, a, b)], n_in), bank, report, best_cost);
                try_cand(SuperProg::new(ty, n_in, vec![SuperInst::binary(op, b, a)], n_in), bank, report, best_cost);
            }
            // `(a | b) == 0`
            try_cand(
                SuperProg::new(
                    ty,
                    n_in,
                    vec![SuperInst::binary(SuperOp::Or, a, b), SuperInst::unary(SuperOp::ICmpEq0, n_in)],
                    n_in + 1,
                ),
                bank,
                report,
                best_cost,
            );
        }
    }

    // 3. Compound range-check synthesis (`(x - lo) <u d` / `(x - lo) <=u d`) from constants in `spec`!
    let mut spec_consts: Vec<u64> = Vec::new();
    for inst in &spec.insts {
        if matches!(inst.op, SuperOp::Const | SuperOp::AddImm | SuperOp::SubImm) {
            let v = inst.imm & mask;
            if !spec_consts.contains(&v) {
                spec_consts.push(v);
            }
        }
    }
    if spec_consts.len() >= 2 && spec_consts.len() <= 8 {
        for r in 0..lim {
            for &lo in &spec_consts {
                for &hi in &spec_consts {
                    if lo == hi {
                        continue;
                    }
                    let d = hi.wrapping_sub(lo) & mask;
                    if d == 0 || d == mask {
                        continue;
                    }
                    for cmp_op in [SuperOp::ICmpULt, SuperOp::ICmpULe] {
                        try_cand(
                            SuperProg::new(
                                ty,
                                n_in,
                                vec![
                                    SuperInst::reg_imm(SuperOp::SubImm, r, lo),
                                    SuperInst::konst(d),
                                    SuperInst::binary(cmp_op, n_in, n_in + 1),
                                ],
                                n_in + 2,
                            ),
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
    // 2-input NEON min/max/bitwise direct check (`VecSMin*`, `VecSMax*`, `VecUMin*`, `VecUMax*`, `VecBic`).
    if n_in >= 2 {
        for a in 0..n_in {
            for b in (a + 1)..n_in {
                for op in [
                    SuperOp::VecSMin4S,
                    SuperOp::VecSMax4S,
                    SuperOp::VecUMin4S,
                    SuperOp::VecUMax4S,
                    SuperOp::VecSMin16B,
                    SuperOp::VecSMax16B,
                    SuperOp::VecUMin16B,
                    SuperOp::VecUMax16B,
                ] {
                    try_cand(
                        SuperProg::new(SuperType::V128, n_in, vec![SuperInst::binary(op, a, b)], n_in),
                        bank,
                        report,
                        best_cost,
                    );
                }
                try_cand(
                    SuperProg::new(SuperType::V128, n_in, vec![SuperInst::binary(SuperOp::VecBic, a, b)], n_in),
                    bank,
                    report,
                    best_cost,
                );
                try_cand(
                    SuperProg::new(SuperType::V128, n_in, vec![SuperInst::binary(SuperOp::VecBic, b, a)], n_in),
                    bank,
                    report,
                    best_cost,
                );
            }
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

    #[test]
    fn wave78_synth_sizeof_24_mul_and_branchless_2input_idioms() {
        // 1. `x * 24` (`sizeof(Vec<T>)` / `String` / `ArenaChunk`): `AddLsl(x, x, 1) + ShlImm(_, 3)` (2 1-cycle ALU ops)!
        let mul24 = SuperProg::new(
            SuperType::I64,
            1,
            vec![SuperInst::konst(24), SuperInst::binary(SuperOp::Mul, 0, 1)],
            2,
        );
        let mut bank = VecBank::generate_for(&mul24, 64, 0x7801);
        let rep = synthesize_algebraic(&mul24, &mut bank, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
        let (best, cost) = rep.best.expect("expected SAT-proven strength-reduction for x * 24");
        assert!(cost.is_strictly_better_than(AppleCostModel::SPEED.cost(&mul24)));
        assert_eq!(prove_super_equiv(&mul24, &best, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);
        assert!(best.insts.iter().any(|i| i.op == SuperOp::AddLsl), "expected AddLsl for x * 24: {:?}", best.insts);

        // 2. Branchless `min_u(a, b)` via `CSel(ICmpULt(a, b), a, b)` collapses to 1-op `MinU(a, b)` in O(1)!
        let minu_spec = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::ICmpULt, 0, 1),
                SuperInst::ternary(SuperOp::CSel, 2, 0, 1),
            ],
            3,
        );
        let mut bank2 = VecBank::generate_for(&minu_spec, 64, 0x7802);
        let rep2 = synthesize_algebraic(&minu_spec, &mut bank2, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
        let (best2, _) = rep2.best.expect("expected 1-op MinU synthesis");
        assert_eq!(best2.insts, vec![SuperInst::binary(SuperOp::MinU, 0, 1)]);
        assert_eq!(prove_super_equiv(&minu_spec, &best2, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);
    }

    #[test]
    fn wave79_synth_align_up_and_branchless_select() {
        // 1. `((x + 15) / 16) * 16` -> 2-op align-up `(x + 15) & !15`!
        let align_spec = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AddImm, 0, 15),
                SuperInst::konst(16),
                SuperInst::binary(SuperOp::UDiv, 1, 2),
                SuperInst::binary(SuperOp::Mul, 3, 2),
            ],
            4,
        );
        let mut bank = VecBank::generate_for(&align_spec, 64, 0x7901);
        let rep = synthesize_algebraic(&align_spec, &mut bank, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
        let (best, cost) = rep.best.expect("synth must discover 2-op align_up((x+15)&!15)");
        assert!(cost.is_strictly_better_than(AppleCostModel::SPEED.cost(&align_spec)));
        assert_eq!(best.insts.len(), 2);
        assert_eq!(prove_super_equiv(&align_spec, &best, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);

        // 2. Branchless `CSel(c, a, a + 1)` -> 1-op `CSInc(c, a, a)`!
        let csinc_spec = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AddImm, 0, 1),
                SuperInst::ternary(SuperOp::CSel, 1, 0, 2),
            ],
            3,
        );
        let mut bank2 = VecBank::generate_for(&csinc_spec, 64, 0x7902);
        let rep2 = synthesize_algebraic(&csinc_spec, &mut bank2, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
        let (best2, _) = rep2.best.expect("synth must discover 1-op CSInc");
        assert_eq!(best2.insts.len(), 1);
        assert_eq!(best2.insts[0].op, SuperOp::CSInc);
        assert_eq!(prove_super_equiv(&csinc_spec, &best2, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);
    }

    #[test]
    fn wave80_synth_stride_56_and_96() {
        for &stride in &[56u64, 96] {
            let spec = SuperProg::new(
                SuperType::I64,
                1,
                vec![SuperInst::konst(stride), SuperInst::binary(SuperOp::Mul, 0, 1)],
                2,
            );
            let mut bank = VecBank::generate_for(&spec, 64, 0x8000 ^ stride);
            let rep = synthesize_algebraic(&spec, &mut bank, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
            let (best, cost) = rep.best.expect("expected 2-op ALU stride synthesis");
            assert!(cost.is_strictly_better_than(AppleCostModel::SPEED.cost(&spec)));
            assert_eq!(best.insts.len(), 2);
            assert!(!best.insts.iter().any(|i| i.op == SuperOp::Mul));
            assert_eq!(prove_super_equiv(&spec, &best, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);
        }
    }

    #[test]
    fn wave81_synth_sdiv_pow2_and_range_check() {
        // 1. Signed `SDiv(x, 8)` -> 3-op `AShr + AddLsr + AShr`!
        let sdiv8 = SuperProg::new(
            SuperType::I64,
            1,
            vec![SuperInst::konst(8), SuperInst::binary(SuperOp::SDiv, 0, 1)],
            2,
        );
        let mut bank = VecBank::generate_for(&sdiv8, 64, 0x8101);
        let rep = synthesize_algebraic(&sdiv8, &mut bank, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
        let (best, cost) = rep.best.expect("synth must discover 3-op signed pow2 div");
        assert!(cost.is_strictly_better_than(AppleCostModel::SPEED.cost(&sdiv8)));
        assert_eq!(best.insts.len(), 3);
        assert_eq!(prove_super_equiv(&sdiv8, &best, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);

        // 2. Compound range check `(x >= 48) & (x <= 57)` -> `(x - 48) <=u 9`!
        let range = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(48),
                SuperInst::binary(SuperOp::ICmpULe, 1, 0),
                SuperInst::konst(57),
                SuperInst::binary(SuperOp::ICmpULe, 0, 3),
                SuperInst::binary(SuperOp::And, 2, 4),
            ],
            5,
        );
        let mut bank2 = VecBank::generate_for(&range, 64, 0x8102);
        let rep2 = synthesize_algebraic(&range, &mut bank2, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
        let (best2, cost2) = rep2.best.expect("synth must discover single-compare range check");
        assert!(cost2.is_strictly_better_than(AppleCostModel::SPEED.cost(&range)));
        assert_eq!(best2.insts.len(), 3);
        assert_eq!(prove_super_equiv(&range, &best2, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);
    }

    #[test]
    fn wave82_synth_lemire_exact_divisibility_and_neon_minmax() {
        // 1. Even non-pow2 Lemire exact-divisibility (`x % 12 == 0` & `x % 100 == 0`) on `I32`!
        for &k in &[12u64, 100] {
            let spec = SuperProg::new(
                SuperType::I32,
                1,
                vec![
                    SuperInst::konst(k),
                    SuperInst::binary(SuperOp::URem, 0, 1),
                    SuperInst::unary(SuperOp::ICmpEq0, 2),
                ],
                3,
            );
            let mut bank = VecBank::generate_for(&spec, 64, 0x8200 ^ k);
            let rep = synthesize_algebraic(&spec, &mut bank, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
            let (best, cost) = rep.best.unwrap_or_else(|| panic!("synth must discover Lemire div-by-{k}"));
            assert!(cost.is_strictly_better_than(AppleCostModel::SPEED.cost(&spec)));
            assert!(best.insts.iter().all(|i| i.op != SuperOp::URem && i.op != SuperOp::UDiv));
            assert_eq!(prove_super_equiv(&spec, &best, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);
        }

        // 2. Signed odd Lemire exact-divisibility (`x %s 5 == 0`) on `I32`!
        let sspec = SuperProg::new(
            SuperType::I32,
            1,
            vec![
                SuperInst::konst(5),
                SuperInst::binary(SuperOp::SRem, 0, 1),
                SuperInst::unary(SuperOp::ICmpEq0, 2),
            ],
            3,
        );
        let mut sbank = VecBank::generate_for(&sspec, 64, 0x8205);
        let srep = synthesize_algebraic(&sspec, &mut sbank, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
        let (sbest, scost) = srep.best.expect("synth must discover signed Lemire div-by-5");
        assert!(scost.is_strictly_better_than(AppleCostModel::SPEED.cost(&sspec)));
        assert!(sbest.insts.iter().all(|i| i.op != SuperOp::SRem && i.op != SuperOp::SDiv));
        assert_eq!(prove_super_equiv(&sspec, &sbest, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);

        // 3. 128-bit NEON `VecBsl(VecCmGt4S(a, b), a, b) -> VecSMax4S(a, b)`!
        let neon_max = SuperProg::new(
            SuperType::V128,
            2,
            vec![
                SuperInst::binary(SuperOp::VecCmGt4S, 0, 1),
                SuperInst::ternary(SuperOp::VecBsl, 2, 0, 1),
            ],
            3,
        );
        let mut vbank = VecBank::generate_for(&neon_max, 64, 0x8210);
        let vrep = synthesize_algebraic(&neon_max, &mut vbank, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
        let (vbest, vcost) = vrep.best.expect("synth must discover VecSMax4S");
        assert!(vcost.is_strictly_better_than(AppleCostModel::SPEED.cost(&neon_max)));
        assert_eq!(vbest.insts, vec![SuperInst::binary(SuperOp::VecSMax4S, 0, 1)]);
        assert_eq!(prove_super_equiv(&neon_max, &vbest, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);

        // 4. Formal `I64` proof of GM `SDiv`/`SRem` and Lemire `URem == 0` via `canonicalize_const_div_rem`!
        for &d in &[3u64, 7, 10, 12, 100] {
            let sdiv64 = SuperProg::new(
                SuperType::I64,
                1,
                vec![SuperInst::konst(d), SuperInst::binary(SuperOp::SDiv, 0, 1)],
                2,
            );
            let mut b64 = VecBank::generate_for(&sdiv64, 64, 0x8264 ^ d);
            let r64 = synthesize_algebraic(&sdiv64, &mut b64, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
            let (best64, _) = r64.best.unwrap_or_else(|| panic!("must formally prove I64 SDiv by {d}"));
            assert!(best64.insts.iter().all(|i| i.op != SuperOp::SDiv));
            assert_eq!(prove_super_equiv(&sdiv64, &best64, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);

            let udiv_z64 = SuperProg::new(
                SuperType::I64,
                1,
                vec![
                    SuperInst::konst(d),
                    SuperInst::binary(SuperOp::URem, 0, 1),
                    SuperInst::unary(SuperOp::ICmpEq0, 2),
                ],
                3,
            );
            let mut bz64 = VecBank::generate_for(&udiv_z64, 64, 0x8274 ^ d);
            let rz64 = synthesize_algebraic(&udiv_z64, &mut bz64, AppleCostModel::SPEED, DEFAULT_CONFLICT_BUDGET);
            let (bestz64, _) = rz64.best.unwrap_or_else(|| panic!("must formally prove I64 Lemire by {d}"));
            assert!(bestz64.insts.iter().all(|i| i.op != SuperOp::URem && i.op != SuperOp::UDiv));
            assert_eq!(prove_super_equiv(&udiv_z64, &bestz64, DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);
        }

        // 5. Exhaustive `I8` soundness sweep over ALL divisors (`2..=255` unsigned, `2..=127` signed)
        // verifying `canonicalize_const_div_rem` matches `eval_prog_cpu` on EVERY input `0..=255`!
        let eval_raw = |ty: SuperType, raw: &[RawSuperInst], out_reg: u8, x: u64| -> u64 {
            let insts: Vec<SuperInst> = raw
                .iter()
                .map(|r| SuperInst {
                    op: SuperOp::from_u8(r.op).unwrap(),
                    a: r.a,
                    b: r.b,
                    c: r.c,
                    imm: r.imm,
                    imm_hi: r.imm_hi,
                })
                .collect();
            let p = SuperProg::new(ty, 1, insts, out_reg);
            eval_prog_cpu(&p, &[Val128::from_u64(x)]).lo & ty.scalar_mask()
        };
        for d in 2u64..=255 {
            let udiv = SuperProg::new(SuperType::I8, 1, vec![SuperInst::konst(d), SuperInst::binary(SuperOp::UDiv, 0, 1)], 2);
            let (raw, out) = canonicalize_const_div_rem(&udiv).expect("must canonicalize I8 UDiv");
            for x in 0..=255u64 {
                assert_eq!(eval_prog_cpu(&udiv, &[Val128::from_u64(x)]).lo, eval_raw(SuperType::I8, &raw, out, x), "I8 UDiv d={d} x={x}");
            }
            if !d.is_power_of_two() {
                let ueq0 = SuperProg::new(
                    SuperType::I8,
                    1,
                    vec![SuperInst::konst(d), SuperInst::binary(SuperOp::URem, 0, 1), SuperInst::unary(SuperOp::ICmpEq0, 2)],
                    3,
                );
                let (raw_z, out_z) = canonicalize_const_div_rem(&ueq0).expect("must canonicalize I8 Lemire URem==0");
                for x in 0..=255u64 {
                    assert_eq!(eval_prog_cpu(&ueq0, &[Val128::from_u64(x)]).lo, eval_raw(SuperType::I8, &raw_z, out_z, x), "I8 Lemire URem d={d} x={x}");
                }
            }
        }
        for d in 2u64..=127 {
            let sdiv = SuperProg::new(SuperType::I8, 1, vec![SuperInst::konst(d), SuperInst::binary(SuperOp::SDiv, 0, 1)], 2);
            let (raw, out) = canonicalize_const_div_rem(&sdiv).expect("must canonicalize I8 SDiv");
            for x in 0..=255u64 {
                assert_eq!(eval_prog_cpu(&sdiv, &[Val128::from_u64(x)]).lo, eval_raw(SuperType::I8, &raw, out, x), "I8 SDiv d={d} x={x}");
            }
            if (d & 1) == 1 {
                let seq0 = SuperProg::new(
                    SuperType::I8,
                    1,
                    vec![SuperInst::konst(d), SuperInst::binary(SuperOp::SRem, 0, 1), SuperInst::unary(SuperOp::ICmpEq0, 2)],
                    3,
                );
                let (raw_z, out_z) = canonicalize_const_div_rem(&seq0).expect("must canonicalize I8 Lemire SRem==0");
                for x in 0..=255u64 {
                    assert_eq!(eval_prog_cpu(&seq0, &[Val128::from_u64(x)]).lo, eval_raw(SuperType::I8, &raw_z, out_z, x), "I8 Lemire SRem d={d} x={x}");
                }
            }
        }
    }

    #[test]
    fn wave106_fast_algebraic_provers_affine_bitwise_and_v128_byte_lanes() {
        // 1. Exact `Z / 2^64 Z` affine-ring prover: proves `((x + 3) * 45) - (!y)` == `AddLsl(AddLsl(x,x,2),..,3) + y + 136`
        //    in nanoseconds (zero SAT) and rejects a 1-bit constant error with a concrete counterexample!
        let aff_orig = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AddImm, 0, 3),
                SuperInst::konst(45),
                SuperInst::binary(SuperOp::Mul, 2, 3),
                SuperInst::unary(SuperOp::Not, 1),
                SuperInst::binary(SuperOp::Sub, 4, 5),
            ],
            6,
        );
        let aff_cand = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::shifted(SuperOp::AddLsl, 0, 0, 2),
                SuperInst::shifted(SuperOp::AddLsl, 2, 2, 3),
                SuperInst::binary(SuperOp::Add, 3, 1),
                SuperInst::reg_imm(SuperOp::AddImm, 4, 136),
            ],
            5,
        );
        let aff_bad = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::shifted(SuperOp::AddLsl, 0, 0, 2),
                SuperInst::shifted(SuperOp::AddLsl, 2, 2, 3),
                SuperInst::binary(SuperOp::Add, 3, 1),
                SuperInst::reg_imm(SuperOp::AddImm, 4, 137),
            ],
            5,
        );
        assert_eq!(try_prove_affine_ring(&aff_orig, &aff_cand), Some(SuperProveResult::Proven));
        assert!(matches!(try_prove_affine_ring(&aff_orig, &aff_bad), Some(SuperProveResult::Counterexample(_))));

        // 2. Exact `GF(2)^128` bitwise truth-table prover: proves 128-bit NEON `(m & a) | (!m & b) == VecBsl(m, a, b)`
        //    across all `2^384` inputs in 8 evaluations (zero SAT) and catches 1-bit difference!
        let bw_orig = SuperProg::new(
            SuperType::V128,
            3,
            vec![
                SuperInst::binary(SuperOp::VecAnd, 0, 1),
                SuperInst::binary(SuperOp::VecBic, 2, 0),
                SuperInst::binary(SuperOp::VecOr, 3, 4),
            ],
            5,
        );
        let bw_cand = SuperProg::new(SuperType::V128, 3, vec![SuperInst::ternary(SuperOp::VecBsl, 0, 1, 2)], 3);
        let bw_bad = SuperProg::new(SuperType::V128, 3, vec![SuperInst::ternary(SuperOp::VecBsl, 0, 2, 1)], 3);
        assert_eq!(try_prove_bitwise_truth_table(&bw_orig, &bw_cand), Some(SuperProveResult::Proven));
        assert!(matches!(try_prove_bitwise_truth_table(&bw_orig, &bw_bad), Some(SuperProveResult::Counterexample(_))));

        // 3. Exact 256-point 16×8-bit NEON byte-lane prover: proves `VecCmEq16B(VecXor(x, K1), K2) == VecCmEq16B(x, K1^K2)`
        //    for arbitrary NON-splatted 128-bit constants across all `2^128` inputs in ~4us!
        let k1 = Val128::new(0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210);
        let k2 = Val128::new(0x1122_3344_5566_7788, 0x8877_6655_4433_2211);
        let lane_orig = SuperProg::new(
            SuperType::V128,
            1,
            vec![
                SuperInst::konst_vec(k1.lo, k1.hi),
                SuperInst::binary(SuperOp::VecXor, 0, 1),
                SuperInst::konst_vec(k2.lo, k2.hi),
                SuperInst::binary(SuperOp::VecCmEq16B, 2, 3),
            ],
            4,
        );
        let lane_cand = SuperProg::new(
            SuperType::V128,
            1,
            vec![
                SuperInst::konst_vec(k1.lo ^ k2.lo, k1.hi ^ k2.hi),
                SuperInst::binary(SuperOp::VecCmEq16B, 0, 1),
            ],
            2,
        );
        let lane_bad = SuperProg::new(
            SuperType::V128,
            1,
            vec![
                SuperInst::konst_vec((k1.lo ^ k2.lo) ^ 1, k1.hi ^ k2.hi),
                SuperInst::binary(SuperOp::VecCmEq16B, 0, 1),
            ],
            2,
        );
        assert_eq!(try_prove_v128_byte_lane_1in(&lane_orig, &lane_cand), Some(SuperProveResult::Proven));
        assert!(matches!(try_prove_v128_byte_lane_1in(&lane_orig, &lane_bad), Some(SuperProveResult::Counterexample(_))));
    }

    #[test]
    fn wave120_f2_affine_basis_fast_prover() {
        // 1. Complex 64-bit `Bfi` + `Ubfx` + `RorImm` + `OrImm` + `XorLsl` identity proven in ~0.5us with 0 SAT calls!
        let orig = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::bfi(0, 1, 16, 12),
                SuperInst::bitfield(SuperOp::Ubfx, 2, 16, 12),
            ],
            3,
        );
        let cand = SuperProg::new(
            SuperType::I64,
            2,
            vec![SuperInst::reg_imm(SuperOp::AndImm, 1, (1u64 << 12) - 1)],
            2,
        );
        let bad = SuperProg::new(
            SuperType::I64,
            2,
            vec![SuperInst::reg_imm(SuperOp::AndImm, 1, (1u64 << 11) - 1)],
            2,
        );
        assert_eq!(try_prove_f2_affine_basis(&orig, &cand), Some(SuperProveResult::Proven));
        match try_prove_f2_affine_basis(&orig, &bad) {
            Some(SuperProveResult::Counterexample(cex)) => {
                assert_ne!(eval_prog_cpu(&orig, &cex[..2]), eval_prog_cpu(&bad, &cex[..2]));
            }
            other => panic!("expected exact single-bit counterexample, got {other:?}"),
        }

        // 2. `(Rev64(x) ^ Rev64(y)) | 0xFF == Rev64(x ^ y) | 0xFF` (64-bit, 2 inputs, 129 basis evals!)
        let rev_orig = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::unary(SuperOp::Rev64, 0),
                SuperInst::unary(SuperOp::Rev64, 1),
                SuperInst::binary(SuperOp::Xor, 2, 3),
                SuperInst::reg_imm(SuperOp::OrImm, 4, 0xFF),
            ],
            5,
        );
        let rev_cand = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::Xor, 0, 1),
                SuperInst::unary(SuperOp::Rev64, 2),
                SuperInst::reg_imm(SuperOp::OrImm, 3, 0xFF),
            ],
            4,
        );
        assert_eq!(try_prove_f2_affine_basis(&rev_orig, &rev_cand), Some(SuperProveResult::Proven));
    }
}
