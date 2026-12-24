//! Guided Equality Saturation (`egglog`-style E-Graph) with Optimistic Abstract Interpretation,
//! 200+ ARM64 & Minotaur-Style NEON SIMD Rewrite Rules, Dynamic Learned-Lemma Feedback, and
//! Apple-Silicon Critical-Path Cost Extraction.
//!
//! # Architecture
//! - **Pure-Rust Union-Find + Hashcons E-Graph** ([`EGraph`]) operating directly on [`SuperOp`] /
//!   [`SuperInst`] / [`SuperProg`] (`I8`/`I16`/`I32`/`I64` scalar & `V128` 128-bit NEON).
//! - **Optimistic Abstract Interpretation Lattice** ([`ClassData`]): per-eclass Constant,
//!   `KnownBits (zeros, ones)`, unsigned range `[u_min, u_max]`, signed range `[s_min, s_max]`, and
//!   top-down `DemandedBits` propagation. Merging two e-classes performs exact lattice meet
//!   (intersection), tightening facts globally across the entire DAG.
//! - **200+ Mathematically Exact Rewrite Rules** across 6 guided phases (canonicalization & lattice
//!   simplification, algebraic/ring & Granlund-Montgomery/Lemire fast division/mod, Hacker's Delight
//!   bitwise/rotate/`bic`/`orn`/`eon`, branchless `csel`/`csinc`/`csinv`/`csneg`/`min`/`max`/`abs`,
//!   ARM64 `madd`/`msub`/shifted-ALU/`ubfx`/`sbfx`/`bfi`/`extr`, and Minotaur-style 128-bit NEON
//!   SIMD `vabs`/`vsmin`/`vsmax`/`vbsl`/`veor3`/`vbic` rules) with per-rule exponential backoff.
//! - **Dynamic Learned-Lemma Feedback** ([`LearnedLemma`] + [`EGraph::add_learned_lemma`]): injects
//!   newly SAT-proven discoveries from GPU/Obs-Equiv/MCTS/STOKE back into the e-graph so they
//!   compose globally across arbitrary 24-op windows.
//! - **Apple-Silicon Critical-Path Cost Extractor** ([`EGraph::extract_best`]): DAG-sharing-aware
//!   extraction backed by [`AppleCostModel`].

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{Duration, Instant};

use crate::isa::{
    AppleCost, AppleCostModel, MAX_SUPER_INPUTS, MAX_SUPER_OPS, SuperInst, SuperOp, SuperProg,
    SuperType, Val128, eval_super_inst,
};

// ============================================================================
// Core E-Graph Identifiers & Nodes
// ============================================================================

/// Canonical or uncanonicalized identifier of an equivalence class in [`EGraph`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EClassId(pub u32);

/// Single hashconsed expression node inside an e-class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ENode {
    /// Live input register `0..n_inputs`.
    Input(u8),
    /// Operation node with canonicalized child e-class IDs (`args[..arity]`).
    Op {
        op: SuperOp,
        args: [EClassId; 3],
        arity: u8,
        imm: u64,
        imm_hi: u64,
    },
}

impl ENode {
    #[inline]
    pub const fn input(reg: u8) -> Self {
        Self::Input(reg)
    }

    #[inline]
    pub const fn konst(v: u64) -> Self {
        Self::Op { op: SuperOp::Const, args: [EClassId(0); 3], arity: 0, imm: v, imm_hi: 0 }
    }

    #[inline]
    pub const fn konst_vec(lo: u64, hi: u64) -> Self {
        Self::Op { op: SuperOp::ConstVec, args: [EClassId(0); 3], arity: 0, imm: lo, imm_hi: hi }
    }

    #[inline]
    pub const fn unary(op: SuperOp, a: EClassId) -> Self {
        Self::Op { op, args: [a, EClassId(0), EClassId(0)], arity: 1, imm: 0, imm_hi: 0 }
    }

    #[inline]
    pub const fn unary_imm(op: SuperOp, a: EClassId, imm: u64) -> Self {
        Self::Op { op, args: [a, EClassId(0), EClassId(0)], arity: 1, imm, imm_hi: 0 }
    }

    #[inline]
    pub const fn binary(op: SuperOp, a: EClassId, b: EClassId) -> Self {
        Self::Op { op, args: [a, b, EClassId(0)], arity: 2, imm: 0, imm_hi: 0 }
    }

    #[inline]
    pub const fn binary_imm(op: SuperOp, a: EClassId, b: EClassId, imm: u64) -> Self {
        Self::Op { op, args: [a, b, EClassId(0)], arity: 2, imm, imm_hi: 0 }
    }

    #[inline]
    pub const fn ternary(op: SuperOp, a: EClassId, b: EClassId, c: EClassId) -> Self {
        Self::Op { op, args: [a, b, c], arity: 3, imm: 0, imm_hi: 0 }
    }

    #[inline]
    pub const fn bitfield(op: SuperOp, a: EClassId, lsb: u32, width: u32) -> Self {
        let imm = ((lsb as u64) & 63) | (((width as u64) & 63) << 8);
        Self::Op { op, args: [a, EClassId(0), EClassId(0)], arity: 1, imm, imm_hi: 0 }
    }

    #[inline]
    pub const fn bfi(a: EClassId, b: EClassId, lsb: u32, width: u32) -> Self {
        let imm = ((lsb as u64) & 63) | (((width as u64) & 63) << 8);
        Self::Op { op: SuperOp::Bfi, args: [a, b, EClassId(0)], arity: 2, imm, imm_hi: 0 }
    }

    #[inline]
    pub fn children(&self) -> &[EClassId] {
        match self {
            Self::Input(_) => &[],
            Self::Op { args, arity, .. } => &args[..(*arity as usize).min(3)],
        }
    }

    #[inline]
    fn canonicalize_operands(&mut self, uf: &mut UnionFind, ty: SuperType) {
        if let Self::Op { op, args, arity, imm, imm_hi } = self {
            let ar = (*arity as usize).min(3);
            for c in &mut args[..ar] {
                *c = uf.find(*c);
            }
            for c in &mut args[ar..] {
                *c = EClassId(0);
            }
            if !op.uses_imm() {
                *imm = 0;
                *imm_hi = 0;
            } else if *op == SuperOp::Const {
                *imm &= ty.scalar_mask();
                *imm_hi = 0;
            } else if *op != SuperOp::ConstVec {
                *imm_hi = 0;
            }
            // Canonicalize commutative operand order for instant hashcons deduplication.
            if *op == SuperOp::VecEor3 {
                args.sort_unstable();
            } else if op.is_commutative() && ar == 2 {
                if args[0] > args[1] {
                    args.swap(0, 1);
                }
            } else if matches!(*op, SuperOp::MAdd | SuperOp::MSub) && args[0] > args[1] {
                args.swap(0, 1);
            }
        }
    }
}

// ============================================================================
// Optimistic Abstract Interpretation Lattice (Constant + KnownBits + Range + DemandedBits)
// ============================================================================

/// Per-eclass abstract domain combining exact constant propagation, `KnownBits`,
/// unsigned/signed interval ranges, and top-down demanded-bit masks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassData {
    /// Exact constant value if any equivalent expression evaluates to a constant.
    pub const_val: Option<Val128>,
    /// Bits proven to be `0` (over active scalar bits; upper bits outside `ty.scalar_mask()` are always 1).
    pub known_zeros: u64,
    /// Bits proven to be `1` (over active scalar bits).
    pub known_ones: u64,
    /// Proven unsigned lower bound (`0..=ty.scalar_mask()`).
    pub u_min: u64,
    /// Proven unsigned upper bound (`0..=ty.scalar_mask()`).
    pub u_max: u64,
    /// Proven signed lower bound (`[min_s, max_s]`).
    pub s_min: i64,
    /// Proven signed upper bound (`[min_s, max_s]`).
    pub s_max: i64,
    /// Top-down demanded bits mask (bits observed by the root output).
    pub demanded_bits: u64,
}

#[inline]
const fn signed_bounds(ty: SuperType) -> (i64, i64) {
    let bits = ty.bits();
    if bits >= 64 {
        (i64::MIN, i64::MAX)
    } else {
        let min = -(1i64 << (bits - 1));
        let max = (1i64 << (bits - 1)) - 1;
        (min, max)
    }
}

impl ClassData {
    /// Top element (no information beyond active bit-width).
    #[inline]
    pub const fn top(ty: SuperType) -> Self {
        let mask = ty.scalar_mask();
        let (s_min, s_max) = signed_bounds(ty);
        Self {
            const_val: None,
            known_zeros: !mask,
            known_ones: 0,
            u_min: 0,
            u_max: mask,
            s_min,
            s_max,
            demanded_bits: mask,
        }
    }

    /// Exact constant lattice element.
    #[inline]
    pub const fn constant(v: Val128, ty: SuperType) -> Self {
        let mv = v.mask_for(ty);
        if ty.is_vec() {
            let (s_min, s_max) = signed_bounds(ty);
            Self {
                const_val: Some(mv),
                known_zeros: 0,
                known_ones: 0,
                u_min: 0,
                u_max: u64::MAX,
                s_min,
                s_max,
                demanded_bits: u64::MAX,
            }
        } else {
            let mask = ty.scalar_mask();
            let lo = mv.lo & mask;
            let sv = ty.sext_i64(lo);
            Self {
                const_val: Some(mv),
                known_zeros: (!lo) | (!mask),
                known_ones: lo,
                u_min: lo,
                u_max: lo,
                s_min: sv,
                s_max: sv,
                demanded_bits: mask,
            }
        }
    }

    /// Tightens `known_zeros`/`known_ones` against `[u_min, u_max]` & `[s_min, s_max]` and
    /// discovers exact constants when all active bits are known or bounds collapse.
    #[inline]
    pub fn normalize(&mut self, ty: SuperType) {
        if ty.is_vec() {
            return;
        }
        let mask = ty.scalar_mask();
        let (smin_ty, smax_ty) = signed_bounds(ty);
        self.known_zeros |= !mask;
        self.known_ones &= mask;

        // Guard against inconsistent meet (keep safe top if contradictory).
        if (self.known_zeros & self.known_ones) != 0 {
            self.known_zeros = !mask;
            self.known_ones = 0;
        }

        // Propagate KnownBits -> unsigned bounds.
        let kb_umin = self.known_ones;
        let kb_umax = (!self.known_zeros) & mask;
        if kb_umin <= kb_umax {
            if kb_umin > self.u_min {
                self.u_min = kb_umin;
            }
            if kb_umax < self.u_max {
                self.u_max = kb_umax;
            }
        }
        if self.u_min > self.u_max {
            self.u_min = 0;
            self.u_max = mask;
        }

        // Propagate unsigned bounds -> common leading prefix in KnownBits.
        let diff = self.u_min ^ self.u_max;
        if diff == 0 {
            let v = self.u_min & mask;
            self.const_val = Some(Val128::from_u64(v));
            self.known_ones = v;
            self.known_zeros = (!v) | (!mask);
            let sv = ty.sext_i64(v);
            self.s_min = sv;
            self.s_max = sv;
            return;
        }
        let lz = diff.leading_zeros();
        let common_mask = if lz == 0 { 0 } else { (!0u64) << (64 - lz) } & mask;
        self.known_ones |= self.u_min & common_mask;
        self.known_zeros |= (!self.u_min) & common_mask;

        // Propagate sign bit between KnownBits and signed range.
        let sign_bit = 1u64 << (ty.bits() - 1);
        if (self.known_zeros & sign_bit) != 0 {
            // Non-negative value: signed range == unsigned range!
            let s_lo = self.u_min as i64;
            let s_hi = self.u_max as i64;
            if s_lo > self.s_min {
                self.s_min = s_lo;
            }
            if s_hi < self.s_max {
                self.s_max = s_hi;
            }
        } else if (self.known_ones & sign_bit) != 0 {
            // Strictly negative value: signed range == sext(u_min)..=sext(u_max)!
            let s_lo = ty.sext_i64(self.u_min);
            let s_hi = ty.sext_i64(self.u_max);
            if s_lo > self.s_min {
                self.s_min = s_lo;
            }
            if s_hi < self.s_max {
                self.s_max = s_hi;
            }
        }
        if self.s_min >= 0 {
            self.known_zeros |= sign_bit;
            if (self.s_min as u64) > self.u_min {
                self.u_min = self.s_min as u64;
            }
            if (self.s_max as u64) < self.u_max {
                self.u_max = self.s_max as u64;
            }
        } else if self.s_max < 0 {
            self.known_ones |= sign_bit;
        }
        self.s_min = self.s_min.clamp(smin_ty, smax_ty);
        self.s_max = self.s_max.clamp(smin_ty, smax_ty);
        if self.s_min > self.s_max {
            self.s_min = smin_ty;
            self.s_max = smax_ty;
        }

        // Collapse to exact constant if all active bits or signed bounds are known.
        if (self.known_zeros | self.known_ones) == u64::MAX {
            let v = self.known_ones & mask;
            self.const_val = Some(Val128::from_u64(v));
            self.u_min = v;
            self.u_max = v;
            let sv = ty.sext_i64(v);
            self.s_min = sv;
            self.s_max = sv;
        } else if self.s_min == self.s_max {
            let v = (self.s_min as u64) & mask;
            self.const_val = Some(Val128::from_u64(v));
            self.u_min = v;
            self.u_max = v;
            self.known_ones = v;
            self.known_zeros = (!v) | (!mask);
        }
    }

    /// Lattice meet (intersection) when two e-classes are proven equal. Returns `true` if `self` improved.
    pub fn meet_with(&mut self, other: &Self, ty: SuperType) -> bool {
        let before = *self;
        if let Some(cv) = other.const_val {
            if self.const_val.is_none() {
                let d = Self::constant(cv, ty);
                *self = ClassData { demanded_bits: self.demanded_bits | other.demanded_bits, ..d };
                return *self != before;
            }
        }
        if self.const_val.is_some() {
            self.demanded_bits |= other.demanded_bits;
            return *self != before;
        }
        if !ty.is_vec() {
            let nz = self.known_zeros | other.known_zeros;
            let no = self.known_ones | other.known_ones;
            if (nz & no) == 0 {
                self.known_zeros = nz;
                self.known_ones = no;
            }
            let u_lo = self.u_min.max(other.u_min);
            let u_hi = self.u_max.min(other.u_max);
            if u_lo <= u_hi {
                self.u_min = u_lo;
                self.u_max = u_hi;
            }
            let s_lo = self.s_min.max(other.s_min);
            let s_hi = self.s_max.min(other.s_max);
            if s_lo <= s_hi {
                self.s_min = s_lo;
                self.s_max = s_hi;
            }
            self.normalize(ty);
        }
        self.demanded_bits |= other.demanded_bits;
        *self != before
    }

    #[inline]
    pub const fn is_boolean(&self) -> bool {
        self.u_max <= 1
    }

    #[inline]
    pub const fn is_non_zero(&self) -> bool {
        self.u_min >= 1 || self.known_ones != 0
    }

    #[inline]
    pub const fn is_non_negative(&self) -> bool {
        self.s_min >= 0
    }

    #[inline]
    pub const fn is_negative(&self) -> bool {
        self.s_max < 0
    }

    #[inline]
    pub const fn scalar_const(&self) -> Option<u64> {
        match self.const_val {
            Some(v) => Some(v.lo),
            None => None,
        }
    }
}

/// Computes exact `KnownBits` for addition `a + b` using carry-chain propagation.
#[inline]
fn known_bits_add(za: u64, oa: u64, zb: u64, ob: u64, mask: u64) -> (u64, u64) {
    let min_a = oa;
    let max_a = (!za) & mask;
    let min_b = ob;
    let max_b = (!zb) & mask;
    let min_sum = min_a.wrapping_add(min_b);
    let max_sum = max_a.wrapping_add(max_b);
    let known_carry_or_uncertain = (min_sum ^ max_sum) | (min_a ^ max_a) | (min_b ^ max_b);
    let known_bits = (!known_carry_or_uncertain) & mask;
    let ones = min_sum & known_bits;
    let zeros = ((!min_sum) & known_bits) | (!mask);
    (zeros, ones)
}

/// Abstract transfer function evaluating an [`ENode`] over its children's [`ClassData`].
fn analyze_node(node: &ENode, child_data: &[ClassData], ty: SuperType) -> ClassData {
    match *node {
        ENode::Input(_) => ClassData::top(ty),
        ENode::Op { op, arity, imm, imm_hi, .. } => {
            if op == SuperOp::Const {
                return ClassData::constant(Val128::from_u64(imm), ty);
            }
            if op == SuperOp::ConstVec {
                return ClassData::constant(Val128::new(imm, imm_hi), ty);
            }
            if op == SuperOp::Nop {
                return ClassData::constant(Val128::ZERO, ty);
            }
            let ar = (arity as usize).min(3);
            // Exact constant folding for ALL 128 scalar + NEON ops via `eval_super_inst`!
            if (0..ar).all(|i| child_data[i].const_val.is_some()) {
                let mut regs = [Val128::ZERO; 3];
                for i in 0..ar {
                    regs[i] = child_data[i].const_val.unwrap();
                }
                let si = SuperInst { op, a: 0, b: 1, c: 2, imm, imm_hi };
                let out = eval_super_inst(&si, &regs, ty);
                return ClassData::constant(out, ty);
            }
            if ty.is_vec() || op.is_vec() {
                return ClassData::top(ty);
            }

            let bits = ty.bits();
            let mask = ty.scalar_mask();
            let sm = ty.shift_mask();
            let mut out = ClassData::top(ty);
            let a = if ar >= 1 { child_data[0] } else { ClassData::top(ty) };
            let b = if ar >= 2 { child_data[1] } else { ClassData::top(ty) };
            let c = if ar >= 3 { child_data[2] } else { ClassData::top(ty) };

            match op {
                SuperOp::Copy => return a,
                SuperOp::And => {
                    out.known_zeros = a.known_zeros | b.known_zeros | (!mask);
                    out.known_ones = a.known_ones & b.known_ones & mask;
                    out.u_max = a.u_max.min(b.u_max);
                }
                SuperOp::AndImm => {
                    let m = imm & mask;
                    out.known_zeros = a.known_zeros | (!m) | (!mask);
                    out.known_ones = a.known_ones & m;
                    out.u_max = a.u_max.min(m);
                }
                SuperOp::Or => {
                    out.known_zeros = (a.known_zeros & b.known_zeros) | (!mask);
                    out.known_ones = (a.known_ones | b.known_ones) & mask;
                    out.u_min = a.u_min.max(b.u_min);
                }
                SuperOp::OrImm => {
                    let m = imm & mask;
                    out.known_zeros = (a.known_zeros & (!m)) | (!mask);
                    out.known_ones = (a.known_ones | m) & mask;
                    out.u_min = a.u_min.max(m);
                }
                SuperOp::Xor => {
                    out.known_zeros = ((a.known_zeros & b.known_zeros) | (a.known_ones & b.known_ones)) | (!mask);
                    out.known_ones = ((a.known_zeros & b.known_ones) | (a.known_ones & b.known_zeros)) & mask;
                }
                SuperOp::XorImm => {
                    let m = imm & mask;
                    out.known_zeros = ((a.known_zeros & (!m)) | (a.known_ones & m)) | (!mask);
                    out.known_ones = ((a.known_zeros & m) | (a.known_ones & (!m))) & mask;
                }
                SuperOp::Not => {
                    out.known_zeros = a.known_ones | (!mask);
                    out.known_ones = a.known_zeros & mask;
                    out.u_min = (!a.u_max) & mask;
                    out.u_max = (!a.u_min) & mask;
                }
                SuperOp::Bic => {
                    let nb_z = b.known_ones | (!mask);
                    let nb_o = b.known_zeros & mask;
                    out.known_zeros = a.known_zeros | nb_z | (!mask);
                    out.known_ones = a.known_ones & nb_o & mask;
                    out.u_max = a.u_max;
                }
                SuperOp::Orn => {
                    let nb_z = b.known_ones | (!mask);
                    let nb_o = b.known_zeros & mask;
                    out.known_zeros = (a.known_zeros & nb_z) | (!mask);
                    out.known_ones = (a.known_ones | nb_o) & mask;
                }
                SuperOp::Eon => {
                    let nb_z = b.known_ones | (!mask);
                    let nb_o = b.known_zeros & mask;
                    out.known_zeros = ((a.known_zeros & nb_z) | (a.known_ones & nb_o)) | (!mask);
                    out.known_ones = ((a.known_zeros & nb_o) | (a.known_ones & nb_z)) & mask;
                }
                SuperOp::Add => {
                    let (z, o) = known_bits_add(a.known_zeros, a.known_ones, b.known_zeros, b.known_ones, mask);
                    out.known_zeros = z;
                    out.known_ones = o;
                    let sum_max = (a.u_max as u128) + (b.u_max as u128);
                    if sum_max <= mask as u128 {
                        out.u_min = a.u_min + b.u_min;
                        out.u_max = sum_max as u64;
                    }
                    let (smin_ty, smax_ty) = signed_bounds(ty);
                    let s_lo = (a.s_min as i128) + (b.s_min as i128);
                    let s_hi = (a.s_max as i128) + (b.s_max as i128);
                    if s_lo >= smin_ty as i128 && s_hi <= smax_ty as i128 {
                        out.s_min = s_lo as i64;
                        out.s_max = s_hi as i64;
                    }
                }
                SuperOp::AddImm => {
                    let k = imm & mask;
                    let (z, o) = known_bits_add(a.known_zeros, a.known_ones, (!k) | (!mask), k, mask);
                    out.known_zeros = z;
                    out.known_ones = o;
                    let sum_max = (a.u_max as u128) + (k as u128);
                    if sum_max <= mask as u128 {
                        out.u_min = a.u_min + k;
                        out.u_max = sum_max as u64;
                    }
                }
                SuperOp::Sub => {
                    if a.u_min >= b.u_max {
                        out.u_min = a.u_min - b.u_max;
                        out.u_max = a.u_max - b.u_min;
                    }
                }
                SuperOp::SubImm => {
                    let k = imm & mask;
                    if a.u_min >= k {
                        out.u_min = a.u_min - k;
                        out.u_max = a.u_max - k;
                    }
                }
                SuperOp::Mul => {
                    // Trailing zeros of product >= tz(a) + tz(b).
                    let tza = (a.known_zeros & mask).trailing_ones();
                    let tzb = (b.known_zeros & mask).trailing_ones();
                    let tz = (tza + tzb).min(bits);
                    if tz > 0 {
                        let lo_z = if tz >= 64 { u64::MAX } else { (1u64 << tz) - 1 };
                        out.known_zeros |= lo_z;
                    }
                    let prod_max = (a.u_max as u128) * (b.u_max as u128);
                    if prod_max <= mask as u128 {
                        out.u_min = a.u_min * b.u_min;
                        out.u_max = prod_max as u64;
                    }
                }
                SuperOp::ShlImm => {
                    let s = (imm as u32) & sm;
                    let lo_z = if s == 0 { 0 } else { (1u64 << s) - 1 };
                    out.known_zeros = ((a.known_zeros << s) | lo_z) | (!mask);
                    out.known_ones = (a.known_ones << s) & mask;
                    if s == 0 {
                        out.u_min = a.u_min;
                        out.u_max = a.u_max;
                    } else if (a.u_max >> (bits - s)) == 0 {
                        out.u_min = a.u_min << s;
                        out.u_max = a.u_max << s;
                    }
                }
                SuperOp::LShrImm => {
                    let s = (imm as u32) & sm;
                    let hi_z = if s == 0 { 0 } else { (!0u64) << (bits - s) };
                    out.known_zeros = (((a.known_zeros & mask) >> s) | hi_z) | (!mask);
                    out.known_ones = (a.known_ones >> s) & mask;
                    out.u_min = a.u_min >> s;
                    out.u_max = a.u_max >> s;
                }
                SuperOp::AShrImm => {
                    let s = (imm as u32) & sm;
                    let sign_bit = 1u64 << (bits - 1);
                    let hi_mask = if s == 0 { 0 } else { ((!0u64) << (bits - s)) & mask };
                    let mut z = ((a.known_zeros & mask) >> s) | (!mask);
                    let mut o = (a.known_ones >> s) & mask;
                    if (a.known_zeros & sign_bit) != 0 {
                        z |= hi_mask;
                    } else if (a.known_ones & sign_bit) != 0 {
                        o |= hi_mask;
                    }
                    out.known_zeros = z;
                    out.known_ones = o;
                    out.s_min = a.s_min >> s;
                    out.s_max = a.s_max >> s;
                }
                SuperOp::RorImm => {
                    let s = (imm as u32) & sm;
                    if s == 0 {
                        return a;
                    }
                    let az = a.known_zeros & mask;
                    let ao = a.known_ones & mask;
                    out.known_zeros = (((az >> s) | (az << (bits - s))) & mask) | (!mask);
                    out.known_ones = ((ao >> s) | (ao << (bits - s))) & mask;
                }
                SuperOp::Ubfx => {
                    let lsb = ((imm & 63) as u32).min(bits - 1);
                    let fw = (((imm >> 8) & 63) as u32).clamp(1, bits - lsb);
                    let fmask = if fw == 64 { u64::MAX } else { (1u64 << fw) - 1 };
                    out.known_zeros = (((a.known_zeros & mask) >> lsb) | (!fmask)) | (!mask);
                    out.known_ones = ((a.known_ones >> lsb) & fmask) & mask;
                    out.u_max = fmask;
                }
                SuperOp::Sbfx => {
                    let lsb = ((imm & 63) as u32).min(bits - 1);
                    let fw = (((imm >> 8) & 63) as u32).clamp(1, bits - lsb);
                    let lo_s = -(1i64 << (fw - 1));
                    let hi_s = (1i64 << (fw - 1)) - 1;
                    out.s_min = lo_s;
                    out.s_max = hi_s;
                }
                SuperOp::ZExt | SuperOp::Trunc => {
                    let w = (imm as u32).clamp(1, bits);
                    let wm = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                    out.known_zeros = a.known_zeros | (!wm) | (!mask);
                    out.known_ones = a.known_ones & wm;
                    out.u_max = a.u_max.min(wm);
                }
                SuperOp::SExt => {
                    let w = (imm as u32).clamp(1, bits);
                    if w < 64 {
                        out.s_min = -(1i64 << (w - 1));
                        out.s_max = (1i64 << (w - 1)) - 1;
                    }
                }
                SuperOp::Clz | SuperOp::Ctz | SuperOp::Popcnt => {
                    out.u_min = 0;
                    out.u_max = bits as u64;
                }
                SuperOp::Cls => {
                    out.u_min = 0;
                    out.u_max = (bits - 1) as u64;
                }
                SuperOp::ICmpEq
                | SuperOp::ICmpNe
                | SuperOp::ICmpULt
                | SuperOp::ICmpULe
                | SuperOp::ICmpSLt
                | SuperOp::ICmpSLe
                | SuperOp::ICmpEq0
                | SuperOp::ICmpSGe0 => {
                    out.u_min = 0;
                    out.u_max = 1;
                    out.known_zeros = (!1u64) | (!mask);
                    // Range/KnownBits constant resolution for comparisons!
                    let resolved: Option<bool> = match op {
                        SuperOp::ICmpEq0 => {
                            if a.is_non_zero() { Some(false) } else { None }
                        }
                        SuperOp::ICmpSGe0 => {
                            if a.is_non_negative() {
                                Some(true)
                            } else if a.is_negative() {
                                Some(false)
                            } else {
                                None
                            }
                        }
                        SuperOp::ICmpEq => {
                            if a.u_max < b.u_min
                                || b.u_max < a.u_min
                                || ((a.known_zeros & b.known_ones) | (a.known_ones & b.known_zeros)) != 0
                            {
                                Some(false)
                            } else {
                                None
                            }
                        }
                        SuperOp::ICmpNe => {
                            if a.u_max < b.u_min
                                || b.u_max < a.u_min
                                || ((a.known_zeros & b.known_ones) | (a.known_ones & b.known_zeros)) != 0
                            {
                                Some(true)
                            } else {
                                None
                            }
                        }
                        SuperOp::ICmpULt => {
                            if a.u_max < b.u_min {
                                Some(true)
                            } else if a.u_min >= b.u_max {
                                Some(false)
                            } else {
                                None
                            }
                        }
                        SuperOp::ICmpULe => {
                            if a.u_max <= b.u_min {
                                Some(true)
                            } else if a.u_min > b.u_max {
                                Some(false)
                            } else {
                                None
                            }
                        }
                        SuperOp::ICmpSLt => {
                            if a.s_max < b.s_min {
                                Some(true)
                            } else if a.s_min >= b.s_max {
                                Some(false)
                            } else {
                                None
                            }
                        }
                        SuperOp::ICmpSLe => {
                            if a.s_max <= b.s_min {
                                Some(true)
                            } else if a.s_min > b.s_max {
                                Some(false)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(bv) = resolved {
                        return ClassData::constant(Val128::from_u64(u64::from(bv)), ty);
                    }
                }
                SuperOp::CSel => {
                    if a.is_non_zero() {
                        return b;
                    }
                    out.known_zeros = (b.known_zeros & c.known_zeros) | (!mask);
                    out.known_ones = (b.known_ones & c.known_ones) & mask;
                    out.u_min = b.u_min.min(c.u_min);
                    out.u_max = b.u_max.max(c.u_max);
                    out.s_min = b.s_min.min(c.s_min);
                    out.s_max = b.s_max.max(c.s_max);
                }
                SuperOp::MinU => {
                    out.u_min = a.u_min.min(b.u_min);
                    out.u_max = a.u_max.min(b.u_max);
                }
                SuperOp::MaxU => {
                    out.u_min = a.u_min.max(b.u_min);
                    out.u_max = a.u_max.max(b.u_max);
                }
                SuperOp::MinS => {
                    out.s_min = a.s_min.min(b.s_min);
                    out.s_max = a.s_max.min(b.s_max);
                }
                SuperOp::MaxS => {
                    out.s_min = a.s_min.max(b.s_min);
                    out.s_max = a.s_max.max(b.s_max);
                }
                SuperOp::Abs => {
                    let (smin_ty, _) = signed_bounds(ty);
                    if a.s_min > smin_ty {
                        // Never overflows to MIN_S!
                        out.s_min = if a.s_min >= 0 {
                            a.s_min
                        } else if a.s_max <= 0 {
                            -a.s_max
                        } else {
                            0
                        };
                        out.s_max = a.s_min.abs().max(a.s_max.abs());
                        out.u_min = out.s_min as u64;
                        out.u_max = out.s_max as u64;
                    }
                }
                SuperOp::URem => {
                    if b.u_max > 0 {
                        out.u_max = a.u_max.min(b.u_max - 1);
                    }
                }
                SuperOp::UDiv => {
                    if b.u_min >= 1 {
                        out.u_min = a.u_min / b.u_max.max(1);
                        out.u_max = a.u_max / b.u_min;
                    }
                }
                _ => {}
            }
            out.normalize(ty);
            out
        }
    }
}

// ============================================================================
// Union-Find
// ============================================================================

#[derive(Clone, Debug, Default)]
struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    #[inline]
    fn make_set(&mut self) -> EClassId {
        let id = self.parent.len() as u32;
        self.parent.push(id);
        EClassId(id)
    }

    #[inline]
    fn find(&mut self, id: EClassId) -> EClassId {
        let mut cur = id.0;
        while self.parent[cur as usize] != cur {
            let p = self.parent[cur as usize];
            let gp = self.parent[p as usize];
            self.parent[cur as usize] = gp;
            cur = p;
        }
        EClassId(cur)
    }

    #[inline]
    fn find_const(&self, id: EClassId) -> EClassId {
        let mut cur = id.0;
        while self.parent[cur as usize] != cur {
            cur = self.parent[cur as usize];
        }
        EClassId(cur)
    }

    #[inline]
    fn union(&mut self, a: EClassId, b: EClassId) -> (EClassId, EClassId) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return (ra, rb);
        }
        // Keep lower canonical ID as root for determinism.
        let (root, child) = if ra.0 < rb.0 { (ra, rb) } else { (rb, ra) };
        self.parent[child.0 as usize] = root.0;
        (root, child)
    }
}

// ============================================================================
// Dynamic Learned Lemmas (Pattern -> Template compiled from SAT-proven SuperProgs)
// ============================================================================

/// A formally SAT-proven equivalence `lhs == rhs` injected dynamically from GPU/MCTS/STOKE/LemmaDB
/// into the e-graph so it composes globally across larger expressions.
#[derive(Clone, Debug)]
pub struct LearnedLemma {
    pub name: String,
    pub ty: SuperType,
    pub lhs: SuperProg,
    pub rhs: SuperProg,
}

#[derive(Clone, Debug)]
enum PatNode {
    Var(u8),
    Op { op: SuperOp, args: Vec<PatNode>, imm: u64, imm_hi: u64 },
}

#[derive(Clone, Debug)]
struct CompiledLemma {
    lhs: PatNode,
    rhs: PatNode,
}

fn compile_prog_to_pat(prog: &SuperProg) -> Option<PatNode> {
    let n_in = prog.n_inputs as usize;
    let mut nodes: Vec<PatNode> = (0..n_in).map(|i| PatNode::Var(i as u8)).collect();
    for inst in &prog.insts {
        let ar = inst.op.arity() as usize;
        let mut args = Vec::with_capacity(ar);
        if ar >= 1 {
            args.push(nodes.get(inst.a as usize)?.clone());
        }
        if ar >= 2 {
            args.push(nodes.get(inst.b as usize)?.clone());
        }
        if ar >= 3 {
            args.push(nodes.get(inst.c as usize)?.clone());
        }
        let imm = if inst.op.uses_imm() {
            if inst.op == SuperOp::Const { inst.imm & prog.ty.scalar_mask() } else { inst.imm }
        } else {
            0
        };
        let imm_hi = if inst.op == SuperOp::ConstVec { inst.imm_hi } else { 0 };
        nodes.push(PatNode::Op { op: inst.op, args, imm, imm_hi });
    }
    nodes.get(prog.out_reg as usize).cloned()
}

// ============================================================================
// E-Class & E-Graph Core
// ============================================================================

#[derive(Clone, Debug)]
struct EClass {
    nodes: Vec<ENode>,
    parents: Vec<(ENode, EClassId)>,
    data: ClassData,
}

/// Configuration for multi-phase guided equality saturation.
#[derive(Clone, Debug)]
pub struct SaturationCfg {
    /// Maximum outer saturation iterations.
    pub max_iters: usize,
    /// Hard cap on total e-nodes (prevents combinatorial blowup).
    pub max_nodes: usize,
    /// Hard cap on total e-classes.
    pub max_classes: usize,
    /// Wall-clock budget in milliseconds (`0` = unlimited, bounded by `max_iters`/`max_nodes`).
    pub time_budget_ms: u64,
    /// Per-rule match budget before exponential backoff kicks in.
    pub rule_match_limit: usize,
    /// Enable associative/distributive reassociation rules (phase 1b).
    pub enable_reassoc: bool,
    /// Enable top-down demanded-bits dead-bit elimination.
    pub enable_demanded_bits: bool,
}

impl Default for SaturationCfg {
    fn default() -> Self {
        Self {
            max_iters: 12,
            max_nodes: 8_192,
            max_classes: 4_096,
            time_budget_ms: 25,
            rule_match_limit: 512,
            enable_reassoc: true,
            enable_demanded_bits: true,
        }
    }
}

impl SaturationCfg {
    /// Fast preset (`~5ms`) for `-O3` inline simplification.
    pub fn fast() -> Self {
        Self {
            max_iters: 6,
            max_nodes: 2_048,
            max_classes: 1_024,
            time_budget_ms: 5,
            rule_match_limit: 256,
            enable_reassoc: true,
            enable_demanded_bits: true,
        }
    }

    /// Deep preset for `-O4` / hours-long superoptimization with learned lemmas.
    pub fn deep(time_budget_ms: u64) -> Self {
        Self {
            max_iters: 32,
            max_nodes: 32_768,
            max_classes: 16_384,
            time_budget_ms,
            rule_match_limit: 2_048,
            enable_reassoc: true,
            enable_demanded_bits: true,
        }
    }
}

/// Telemetry returned by [`EGraph::saturate`] / [`optimize_prog`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SaturationStats {
    pub iterations: usize,
    pub rules_fired: usize,
    pub learned_lemmas_fired: usize,
    pub final_classes: usize,
    pub final_nodes: usize,
    pub saturated: bool,
    pub timed_out: bool,
    pub node_limit_hit: bool,
    pub elapsed_us: u64,
}

/// Pure-Rust `egglog`-style E-Graph with optimistic abstract interpretation and guided saturation.
#[derive(Clone, Debug)]
pub struct EGraph {
    ty: SuperType,
    n_inputs: u8,
    live_in_types: [SuperType; MAX_SUPER_INPUTS],
    uf: UnionFind,
    classes: Vec<Option<EClass>>,
    hashcons: HashMap<ENode, EClassId>,
    worklist: Vec<EClassId>,
    total_nodes: usize,
    live_classes: usize,
    learned: Vec<CompiledLemma>,
    /// Per-rule backoff state: `(ban_length, banned_until_iter)`.
    rule_backoff: HashMap<u32, (usize, usize)>,
}

impl EGraph {
    pub fn new(ty: SuperType, n_inputs: u8) -> Self {
        Self {
            ty,
            n_inputs,
            live_in_types: [ty; MAX_SUPER_INPUTS],
            uf: UnionFind::default(),
            classes: Vec::new(),
            hashcons: HashMap::new(),
            worklist: Vec::new(),
            total_nodes: 0,
            live_classes: 0,
            learned: Vec::new(),
            rule_backoff: HashMap::new(),
        }
    }

    #[inline]
    pub fn ty(&self) -> SuperType {
        self.ty
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.total_nodes
    }

    #[inline]
    pub fn num_classes(&self) -> usize {
        self.live_classes
    }

    #[inline]
    pub fn find(&mut self, id: EClassId) -> EClassId {
        self.uf.find(id)
    }

    #[inline]
    pub fn find_const(&self, id: EClassId) -> EClassId {
        self.uf.find_const(id)
    }

    #[inline]
    pub fn class_data(&self, id: EClassId) -> &ClassData {
        let root = self.uf.find_const(id);
        &self.classes[root.0 as usize].as_ref().expect("live e-class").data
    }

    /// Registers a formally SAT-proven [`LearnedLemma`] so future saturation passes apply it globally.
    pub fn add_learned_lemma(&mut self, lemma: LearnedLemma) -> bool {
        if lemma.ty != self.ty {
            return false;
        }
        let Some(lhs) = compile_prog_to_pat(&lemma.lhs) else { return false };
        let Some(rhs) = compile_prog_to_pat(&lemma.rhs) else { return false };
        self.learned.push(CompiledLemma { lhs, rhs });
        true
    }

    /// Registers a slice of learned lemmas matching `self.ty`.
    pub fn add_learned_lemmas(&mut self, lemmas: &[LearnedLemma]) -> usize {
        let mut added = 0;
        for l in lemmas {
            if self.add_learned_lemma(l.clone()) {
                added += 1;
            }
        }
        added
    }

    /// Inserts an [`ENode`] (canonicalized) and returns its e-class ID.
    pub fn add(&mut self, mut node: ENode) -> EClassId {
        node.canonicalize_operands(&mut self.uf, self.ty);
        if let Some(&existing) = self.hashcons.get(&node) {
            return self.uf.find(existing);
        }

        // Compute abstract interpretation lattice data from children.
        let mut child_buf = [ClassData::top(self.ty); 3];
        let children = node.children();
        let n_ch = children.len();
        let mut ch_ids = [EClassId(0); 3];
        for i in 0..n_ch {
            ch_ids[i] = children[i];
            child_buf[i] = self.classes[ch_ids[i].0 as usize].as_ref().expect("live child").data;
        }
        let data = analyze_node(&node, &child_buf[..n_ch], self.ty);

        let id = self.uf.make_set();
        self.classes.push(Some(EClass { nodes: vec![node], parents: Vec::new(), data }));
        self.hashcons.insert(node, id);
        self.total_nodes += 1;
        self.live_classes += 1;

        for &c in &ch_ids[..n_ch] {
            if let Some(ec) = self.classes[c.0 as usize].as_mut() {
                ec.parents.push((node, id));
            }
        }

        // If abstract interpretation already proved this node is a constant, immediately union with Const!
        if let Some(cv) = data.const_val {
            let is_already_const = matches!(
                node,
                ENode::Op { op: SuperOp::Const | SuperOp::ConstVec, .. }
            );
            if !is_already_const {
                let cnode = if self.ty.is_vec() {
                    ENode::konst_vec(cv.lo, cv.hi)
                } else {
                    ENode::konst(cv.lo)
                };
                let cid = self.add(cnode);
                self.union(id, cid);
            }
        }
        self.uf.find(id)
    }

    /// Merges two e-classes and schedules congruence closure repair. Returns `true` if they were distinct.
    pub fn union(&mut self, a: EClassId, b: EClassId) -> bool {
        let ra = self.uf.find(a);
        let rb = self.uf.find(b);
        if ra == rb {
            return false;
        }
        let (root, child) = self.uf.union(ra, rb);
        let child_cls = self.classes[child.0 as usize].take().expect("child class live");
        self.live_classes -= 1;

        let ty = self.ty;
        let root_cls = self.classes[root.0 as usize].as_mut().expect("root class live");
        let old_const = root_cls.data.const_val;
        root_cls.data.meet_with(&child_cls.data, ty);
        let new_const = root_cls.data.const_val;
        root_cls.nodes.extend(child_cls.nodes);
        root_cls.parents.extend(child_cls.parents);
        self.worklist.push(root);

        // If lattice meet newly discovered an exact constant, insert & union the constant node!
        if old_const.is_none()
            && let Some(cv) = new_const
        {
            let cnode = if ty.is_vec() {
                ENode::konst_vec(cv.lo, cv.hi)
            } else {
                ENode::konst(cv.lo)
            };
            let cid = self.add(cnode);
            self.union(root, cid);
        }
        true
    }

    /// Restores hashcons congruence closure and propagates improved [`ClassData`] upward.
    pub fn rebuild(&mut self) {
        while !self.worklist.is_empty() {
            let mut todo: Vec<EClassId> = self.worklist.drain(..).map(|id| self.uf.find(id)).collect();
            todo.sort_unstable();
            todo.dedup();
            for id in todo {
                self.repair(id);
            }
        }
    }

    fn repair(&mut self, id: EClassId) {
        let root = self.uf.find(id);
        let Some(cls) = self.classes[root.0 as usize].as_mut() else {
            return;
        };
        let parents = std::mem::take(&mut cls.parents);
        let mut new_parents: HashMap<ENode, EClassId> = HashMap::with_capacity(parents.len());
        let mut merges: Vec<(EClassId, EClassId)> = Vec::new();
        let mut data_updates: Vec<(EClassId, ClassData)> = Vec::new();

        for (mut pnode, pclass) in parents {
            self.hashcons.remove(&pnode);
            pnode.canonicalize_operands(&mut self.uf, self.ty);
            let pclass_root = self.uf.find(pclass);

            if let Some(&prev_class) = self.hashcons.get(&pnode) {
                let prev_root = self.uf.find(prev_class);
                if prev_root != pclass_root {
                    merges.push((prev_root, pclass_root));
                }
            } else {
                self.hashcons.insert(pnode, pclass_root);
            }

            if let Some(&other) = new_parents.get(&pnode) {
                let o_root = self.uf.find(other);
                if o_root != pclass_root {
                    merges.push((o_root, pclass_root));
                }
            } else {
                new_parents.insert(pnode, pclass_root);
            }

            // Re-evaluate parent's abstract interpretation using tightened child ClassData.
            let children = pnode.children();
            let mut child_buf = [ClassData::top(self.ty); 3];
            let mut valid = true;
            for (i, &c) in children.iter().enumerate() {
                let cr = self.uf.find(c);
                if let Some(ec) = self.classes[cr.0 as usize].as_ref() {
                    child_buf[i] = ec.data;
                } else {
                    valid = false;
                    break;
                }
            }
            if valid {
                let nd = analyze_node(&pnode, &child_buf[..children.len()], self.ty);
                data_updates.push((pclass_root, nd));
            }
        }

        // Canonicalize and deduplicate `nodes` inside `root` itself.
        let ty = self.ty;
        if let Some(cls) = self.classes[root.0 as usize].as_mut() {
            let old_len = cls.nodes.len();
            for n in &mut cls.nodes {
                n.canonicalize_operands(&mut self.uf, ty);
            }
            cls.nodes.sort_unstable();
            cls.nodes.dedup();
            self.total_nodes = self.total_nodes.saturating_sub(old_len - cls.nodes.len());
            cls.parents.extend(new_parents);
        }

        for (cid, nd) in data_updates {
            let cr = self.uf.find(cid);
            if let Some(ec) = self.classes[cr.0 as usize].as_mut() {
                let had_const = ec.data.const_val.is_some();
                if ec.data.meet_with(&nd, ty) {
                    self.worklist.push(cr);
                    if !had_const
                        && let Some(cv) = ec.data.const_val
                    {
                        let cnode = if ty.is_vec() {
                            ENode::konst_vec(cv.lo, cv.hi)
                        } else {
                            ENode::konst(cv.lo)
                        };
                        let cid2 = self.add(cnode);
                        merges.push((cr, cid2));
                    }
                }
            }
        }

        for (a, b) in merges {
            self.union(a, b);
        }
    }

    /// Inserts a complete [`SuperProg`] DAG into the e-graph and returns the root e-class ID.
    pub fn insert_prog(&mut self, prog: &SuperProg) -> EClassId {
        self.live_in_types = prog.live_in_types;
        let n_in = (prog.n_inputs as usize).min(MAX_SUPER_INPUTS);
        let mut regs: Vec<EClassId> = Vec::with_capacity(n_in + prog.insts.len());
        for i in 0..n_in {
            regs.push(self.add(ENode::input(i as u8)));
        }
        for inst in &prog.insts {
            let ar = inst.op.arity();
            let a = if ar >= 1 { regs[inst.a as usize] } else { EClassId(0) };
            let b = if ar >= 2 { regs[inst.b as usize] } else { EClassId(0) };
            let c = if ar >= 3 { regs[inst.c as usize] } else { EClassId(0) };
            let node = ENode::Op {
                op: inst.op,
                args: [a, b, c],
                arity: ar,
                imm: inst.imm,
                imm_hi: inst.imm_hi,
            };
            regs.push(self.add(node));
        }
        self.rebuild();
        let root = regs.get(prog.out_reg as usize).copied().unwrap_or(EClassId(0));
        self.find(root)
    }

    /// Returns all currently live canonical e-class IDs.
    fn live_class_ids(&self) -> Vec<EClassId> {
        let mut out = Vec::with_capacity(self.live_classes);
        for (i, slot) in self.classes.iter().enumerate() {
            if slot.is_some() {
                out.push(EClassId(i as u32));
            }
        }
        out
    }

    /// Helper: returns the scalar constant value of e-class `id`, if known.
    #[inline]
    fn const_u64(&self, id: EClassId) -> Option<u64> {
        if self.ty.is_vec() {
            return None;
        }
        self.class_data(id).scalar_const()
    }

    /// Helper: returns the 128-bit constant value of e-class `id`, if known.
    #[inline]
    fn const_v128(&self, id: EClassId) -> Option<Val128> {
        self.class_data(id).const_val
    }

    /// Top-down demanded-bits propagation from `root`. Sets `demanded_bits` on every reachable e-class.
    pub fn propagate_demanded_bits(&mut self, root: EClassId) {
        if self.ty.is_vec() {
            return;
        }
        let mask = self.ty.scalar_mask();
        let root = self.find(root);
        for slot in self.classes.iter_mut().flatten() {
            slot.data.demanded_bits = 0;
        }
        if let Some(ec) = self.classes[root.0 as usize].as_mut() {
            ec.data.demanded_bits = mask;
        }
        let mut queue = vec![root];
        let mut iters = 0usize;
        let max_steps = self.live_classes.saturating_mul(6).max(64);
        while let Some(cid) = queue.pop() {
            iters += 1;
            if iters > max_steps {
                break;
            }
            let Some(ec) = self.classes[cid.0 as usize].as_ref() else {
                continue;
            };
            let dem = ec.data.demanded_bits & mask;
            if dem == 0 {
                continue;
            }
            let nodes = ec.nodes.clone();
            let bits = self.ty.bits();
            let sm = self.ty.shift_mask();
            for node in nodes {
                let ENode::Op { op, args, arity, imm, .. } = node else { continue };
                let ar = (arity as usize).min(3);
                let mut child_dem = [mask; 3];
                match op {
                    SuperOp::Copy | SuperOp::Not => {
                        child_dem[0] = dem;
                    }
                    SuperOp::And | SuperOp::Or | SuperOp::Xor | SuperOp::Bic | SuperOp::Orn | SuperOp::Eon => {
                        child_dem[0] = dem;
                        child_dem[1] = dem;
                    }
                    SuperOp::AndImm => {
                        child_dem[0] = dem & (imm & mask);
                    }
                    SuperOp::OrImm => {
                        child_dem[0] = dem & (!(imm & mask) & mask);
                    }
                    SuperOp::XorImm => {
                        child_dem[0] = dem;
                    }
                    SuperOp::ShlImm => {
                        let s = (imm as u32) & sm;
                        child_dem[0] = (dem >> s) & mask;
                    }
                    SuperOp::LShrImm => {
                        let s = (imm as u32) & sm;
                        child_dem[0] = (dem << s) & mask;
                    }
                    SuperOp::Add | SuperOp::Sub | SuperOp::Mul | SuperOp::Neg => {
                        // Arithmetic only depends on bits `0..=highest_demanded_bit`.
                        let hi = 64 - dem.leading_zeros();
                        let low_mask = if hi >= 64 { u64::MAX } else { (1u64 << hi) - 1 };
                        let d = low_mask & mask;
                        child_dem[0] = d;
                        child_dem[1] = d;
                    }
                    SuperOp::AddImm | SuperOp::SubImm => {
                        let hi = 64 - dem.leading_zeros();
                        let low_mask = if hi >= 64 { u64::MAX } else { (1u64 << hi) - 1 };
                        child_dem[0] = low_mask & mask;
                    }
                    SuperOp::Ubfx => {
                        let lsb = ((imm & 63) as u32).min(bits - 1);
                        let fw = (((imm >> 8) & 63) as u32).clamp(1, bits - lsb);
                        let fmask = if fw == 64 { u64::MAX } else { (1u64 << fw) - 1 };
                        child_dem[0] = ((dem & fmask) << lsb) & mask;
                    }
                    SuperOp::ZExt | SuperOp::Trunc => {
                        let w = (imm as u32).clamp(1, bits);
                        let wm = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                        child_dem[0] = dem & wm;
                    }
                    SuperOp::CSel => {
                        child_dem[0] = mask;
                        child_dem[1] = dem;
                        child_dem[2] = dem;
                    }
                    _ => {}
                }
                for i in 0..ar {
                    let ch = self.find_const(args[i]);
                    if let Some(cec) = self.classes[ch.0 as usize].as_mut() {
                        let prev = cec.data.demanded_bits;
                        let next = prev | (child_dem[i] & mask);
                        if next != prev {
                            cec.data.demanded_bits = next;
                            queue.push(ch);
                        }
                    }
                }
            }
        }
    }

    // ========================================================================
    // Multi-Phase Guided Saturation Engine (200+ Built-In Rules + Learned Lemmas)
    // ========================================================================

    /// Runs multi-phase guided equality saturation from `root` under `cfg`.
    pub fn saturate(&mut self, root: EClassId, cfg: &SaturationCfg) -> SaturationStats {
        let t0 = Instant::now();
        let deadline = if cfg.time_budget_ms > 0 {
            Some(t0 + Duration::from_millis(cfg.time_budget_ms))
        } else {
            None
        };
        let mut stats = SaturationStats::default();
        self.rule_backoff.clear();

        for iter in 0..cfg.max_iters {
            if let Some(dl) = deadline
                && Instant::now() >= dl
            {
                stats.timed_out = true;
                break;
            }
            if self.total_nodes >= cfg.max_nodes || self.live_classes >= cfg.max_classes {
                stats.node_limit_hit = true;
                break;
            }
            stats.iterations += 1;

            if cfg.enable_demanded_bits && !self.ty.is_vec() {
                let r = self.find(root);
                self.propagate_demanded_bits(r);
            }

            // Collect proposed actions `(rule_id, target_class, new_node_or_existing_class)` per phase.
            let mut actions: Vec<(u32, EClassId, Action)> = Vec::new();
            let mut rule_hits: HashMap<u32, usize> = HashMap::new();
            let live = self.live_class_ids();

            // Phase 0..5 built-in rules (200+ algebraic, bitwise, Hacker's Delight, GM fastdiv,
            // branchless, ARM64 fusion, and Minotaur NEON SIMD rules).
            for &cid in &live {
                if actions.len() >= cfg.max_nodes.saturating_sub(self.total_nodes).max(256) {
                    break;
                }
                let Some(ec) = self.classes[cid.0 as usize].as_ref() else { continue };
                let nodes = ec.nodes.clone();
                for node in &nodes {
                    self.match_builtin_rules(cid, node, iter, cfg, &mut rule_hits, &mut actions);
                }
            }

            // Phase 6: Dynamic Learned-Lemma Feedback (composes SAT-proven GPU/MCTS/STOKE lemmas globally!).
            let learned_before = actions.len();
            if !self.learned.is_empty() {
                let lemmas = self.learned.clone();
                for (li, lem) in lemmas.iter().enumerate() {
                    let rid = 10_000 + li as u32;
                    if self.is_rule_banned(rid, iter) {
                        continue;
                    }
                    for &cid in &live {
                        let mut env = [None; MAX_SUPER_INPUTS];
                        let mut matches = Vec::new();
                        self.match_pat(&lem.lhs, cid, &mut env, &mut matches, 16);
                        for subst in matches {
                            let h = rule_hits.entry(rid).or_insert(0);
                            if *h >= cfg.rule_match_limit {
                                break;
                            }
                            *h += 1;
                            actions.push((rid, cid, Action::Instantiate(lem.rhs.clone(), subst)));
                        }
                    }
                }
            }
            let learned_candidates = actions.len() - learned_before;

            // Update exponential backoff for over-firing rules.
            for (rid, count) in &rule_hits {
                if *count >= cfg.rule_match_limit {
                    let entry = self.rule_backoff.entry(*rid).or_insert((1, 0));
                    entry.1 = iter + entry.0;
                    entry.0 = (entry.0 * 2).min(16);
                }
            }

            // Apply all queued actions deterministically, respecting node/class caps.
            let mut changed = false;
            let mut applied_learned = 0usize;
            for (idx, (_rid, target, act)) in actions.into_iter().enumerate() {
                if self.total_nodes >= cfg.max_nodes || self.live_classes >= cfg.max_classes {
                    stats.node_limit_hit = true;
                    break;
                }
                let t = self.find(target);
                let rhs_id = match act {
                    Action::UnionClass(other) => self.find(other),
                    Action::AddNode(n) => self.add(n),
                    Action::BuildSeq(seq) => self.materialize_seq(&seq),
                    Action::Instantiate(pat, subst) => self.instantiate_pat(&pat, &subst),
                };
                if self.union(t, rhs_id) {
                    changed = true;
                    stats.rules_fired += 1;
                    if idx >= learned_before {
                        applied_learned += 1;
                    }
                }
            }
            let _ = learned_candidates;
            stats.learned_lemmas_fired += applied_learned;

            self.rebuild();

            if !changed {
                // Only declare saturated if no rule is currently banned in backoff.
                let any_banned = self.rule_backoff.values().any(|&(_, until)| until > iter);
                if !any_banned {
                    stats.saturated = true;
                    break;
                }
            }
        }

        stats.final_classes = self.live_classes;
        stats.final_nodes = self.total_nodes;
        stats.elapsed_us = t0.elapsed().as_micros() as u64;
        stats
    }

    #[inline]
    fn is_rule_banned(&self, rid: u32, iter: usize) -> bool {
        self.rule_backoff.get(&rid).is_some_and(|&(_, until)| iter < until)
    }

    /// Detects SwissTable SWAR byte-expansion `u | (u - (u >>u 7))` (or `Xor` / `SubLsr(u, u, 7)`)
    /// where `u` is known to only have bits inside `0x8080_8080_8080_8080 & mask`, returning `Some(u)`.
    fn match_swar_byte_expand(&self, cid: EClassId, bits: u32, sm: u32, mask: u64) -> Option<EClassId> {
        if bits < 8 {
            return None;
        }
        let m80 = 0x8080_8080_8080_8080u64 & mask;
        for n in self.nodes_of(cid) {
            if let ENode::Op { op: SuperOp::Or | SuperOp::Xor, args: aa, .. } = *n {
                let (a0, a1) = (self.find_const(aa[0]), self.find_const(aa[1]));
                for (u, sub_c) in [(a0, a1), (a1, a0)] {
                    if ((self.class_data(u).known_zeros | m80) & mask) != mask {
                        continue;
                    }
                    let is_swar_sub = self.nodes_of(sub_c).iter().any(|sn| match *sn {
                        ENode::Op { op: SuperOp::SubLsr, args: sa, imm: s_raw, .. } => {
                            ((s_raw as u32) & sm) == 7
                                && self.find_const(sa[0]) == u
                                && self.find_const(sa[1]) == u
                        }
                        ENode::Op { op: SuperOp::Sub, args: sa, .. } if self.find_const(sa[0]) == u => {
                            let rhs = self.find_const(sa[1]);
                            self.nodes_of(rhs).iter().any(|rn| {
                                matches!(
                                    *rn,
                                    ENode::Op { op: SuperOp::LShrImm, args: ra, imm: s_raw, .. }
                                        if ((s_raw as u32) & sm) == 7 && self.find_const(ra[0]) == u
                                )
                            })
                        }
                        _ => false,
                    });
                    if is_swar_sub {
                        return Some(u);
                    }
                }
            }
        }
        None
    }

    #[inline]
    fn emit(
        &self,
        rid: u32,
        iter: usize,
        cfg: &SaturationCfg,
        rule_hits: &mut HashMap<u32, usize>,
        actions: &mut Vec<(u32, EClassId, Action)>,
        target: EClassId,
        act: Action,
    ) {
        if self.is_rule_banned(rid, iter) {
            return;
        }
        let h = rule_hits.entry(rid).or_insert(0);
        if *h >= cfg.rule_match_limit {
            return;
        }
        *h += 1;
        actions.push((rid, target, act));
    }

    fn materialize_seq(&mut self, seq: &[BuildStep]) -> EClassId {
        let mut temps: Vec<EClassId> = Vec::with_capacity(seq.len());
        for step in seq {
            let resolve = |r: RefId, temps: &[EClassId]| -> EClassId {
                match r {
                    RefId::Class(c) => c,
                    RefId::Temp(t) => temps[t as usize],
                }
            };
            let id = match *step {
                BuildStep::Const(v) => self.add(ENode::konst(v)),
                BuildStep::ConstVec(lo, hi) => self.add(ENode::konst_vec(lo, hi)),
                BuildStep::Unary(op, a) => {
                    let ca = resolve(a, &temps);
                    self.add(ENode::unary(op, ca))
                }
                BuildStep::UnaryImm(op, a, imm) => {
                    let ca = resolve(a, &temps);
                    self.add(ENode::unary_imm(op, ca, imm))
                }
                BuildStep::Binary(op, a, b) => {
                    let ca = resolve(a, &temps);
                    let cb = resolve(b, &temps);
                    self.add(ENode::binary(op, ca, cb))
                }
                BuildStep::BinaryImm(op, a, b, imm) => {
                    let ca = resolve(a, &temps);
                    let cb = resolve(b, &temps);
                    self.add(ENode::binary_imm(op, ca, cb, imm))
                }
                BuildStep::Ternary(op, a, b, c) => {
                    let ca = resolve(a, &temps);
                    let cb = resolve(b, &temps);
                    let cc = resolve(c, &temps);
                    self.add(ENode::ternary(op, ca, cb, cc))
                }
                BuildStep::Bitfield(op, a, lsb, w) => {
                    let ca = resolve(a, &temps);
                    self.add(ENode::bitfield(op, ca, lsb, w))
                }
                BuildStep::Bfi(a, b, lsb, w) => {
                    let ca = resolve(a, &temps);
                    let cb = resolve(b, &temps);
                    self.add(ENode::bfi(ca, cb, lsb, w))
                }
            };
            temps.push(id);
        }
        *temps.last().expect("non-empty BuildSeq")
    }

    fn match_pat(
        &self,
        pat: &PatNode,
        cid: EClassId,
        env: &mut [Option<EClassId>; MAX_SUPER_INPUTS],
        out: &mut Vec<[Option<EClassId>; MAX_SUPER_INPUTS]>,
        limit: usize,
    ) {
        if out.len() >= limit {
            return;
        }
        let croot = self.find_const(cid);
        match pat {
            PatNode::Var(v) => {
                let vi = *v as usize;
                if vi >= MAX_SUPER_INPUTS {
                    return;
                }
                if let Some(bound) = env[vi] {
                    if self.find_const(bound) == croot {
                        out.push(*env);
                    }
                } else {
                    let mut next = *env;
                    next[vi] = Some(croot);
                    out.push(next);
                }
            }
            PatNode::Op { op, args, imm, imm_hi } => {
                let Some(ec) = self.classes[croot.0 as usize].as_ref() else { return };
                for node in &ec.nodes {
                    let ENode::Op { op: nop, args: nargs, arity, imm: nimm, imm_hi: nimm_hi } = node else {
                        continue;
                    };
                    if nop != op || (*arity as usize) != args.len() {
                        continue;
                    }
                    if op.uses_imm() && (*nimm != *imm || (*op == SuperOp::ConstVec && *nimm_hi != *imm_hi)) {
                        continue;
                    }
                    // Match children (trying both operand orders if commutative!).
                    let orders: &[[usize; 3]] = if op.is_commutative() && args.len() == 2 {
                        &[[0, 1, 2], [1, 0, 2]]
                    } else {
                        &[[0, 1, 2]]
                    };
                    for ord in orders {
                        let mut cur_envs = vec![*env];
                        for (pi, pat_ch) in args.iter().enumerate() {
                            let mut next_envs = Vec::new();
                            for mut e in cur_envs {
                                self.match_pat(pat_ch, nargs[ord[pi]], &mut e, &mut next_envs, limit);
                                if next_envs.len() >= limit {
                                    break;
                                }
                            }
                            cur_envs = next_envs;
                            if cur_envs.is_empty() {
                                break;
                            }
                        }
                        for e in cur_envs {
                            out.push(e);
                            if out.len() >= limit {
                                return;
                            }
                        }
                    }
                }
            }
        }
    }

    fn instantiate_pat(&mut self, pat: &PatNode, env: &[Option<EClassId>; MAX_SUPER_INPUTS]) -> EClassId {
        match pat {
            PatNode::Var(v) => env[*v as usize].expect("pattern var bound"),
            PatNode::Op { op, args, imm, imm_hi } => {
                let mut cargs = [EClassId(0); 3];
                for (i, a) in args.iter().enumerate().take(3) {
                    cargs[i] = self.instantiate_pat(a, env);
                }
                self.add(ENode::Op {
                    op: *op,
                    args: cargs,
                    arity: args.len() as u8,
                    imm: *imm,
                    imm_hi: *imm_hi,
                })
            }
        }
    }

    /// Helper: returns nodes inside canonical e-class `id`.
    #[inline]
    fn nodes_of(&self, id: EClassId) -> &[ENode] {
        let r = self.find_const(id);
        match self.classes[r.0 as usize].as_ref() {
            Some(ec) => &ec.nodes,
            None => &[],
        }
    }

    // ========================================================================
    // Built-In 200+ Rule Matcher (Phases 0..=5)
    // ========================================================================

    fn match_builtin_rules(
        &self,
        cid: EClassId,
        node: &ENode,
        iter: usize,
        cfg: &SaturationCfg,
        hits: &mut HashMap<u32, usize>,
        out: &mut Vec<(u32, EClassId, Action)>,
    ) {
        let ENode::Op { op, args, imm, imm_hi, .. } = *node else { return };
        let ty = self.ty;
        if ty.is_vec() || op.is_vec() {
            self.match_neon_rules(cid, op, args, imm, imm_hi, iter, cfg, hits, out);
            return;
        }

        let bits = ty.bits();
        let mask = ty.scalar_mask();
        let sm = ty.shift_mask();
        let a = self.find_const(args[0]);
        let b = self.find_const(args[1]);
        let c = self.find_const(args[2]);
        let da = *self.class_data(a);
        let db = *self.class_data(b);
        let dc = *self.class_data(c);
        let dself = *self.class_data(cid);

        // ---- Phase 0: Canonicalization, DemandedBits & Lattice Simplifications (Rules 1..=35) ----
        if op == SuperOp::Copy {
            self.emit(1, iter, cfg, hits, out, cid, Action::UnionClass(a));
            return;
        }
        if op == SuperOp::Nop {
            self.emit(2, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
            return;
        }
        // KnownBits constant/identity collapses driven by optimistic abstract interpretation:
        match op {
            SuperOp::And => {
                // Rule 3: (a & b) where (a.known_zeros | b.known_zeros) covers mask -> 0
                if ((da.known_zeros | db.known_zeros) & mask) == mask {
                    self.emit(3, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                }
                // Rule 4: (a & b) where every possibly-1 bit of a is known-1 in b -> a
                if ((da.known_zeros | db.known_ones) & mask) == mask {
                    self.emit(4, iter, cfg, hits, out, cid, Action::UnionClass(a));
                }
                if ((db.known_zeros | da.known_ones) & mask) == mask {
                    self.emit(4, iter, cfg, hits, out, cid, Action::UnionClass(b));
                }
                // Rule 5: normalize `And(a, Const(k))` -> `AndImm(a, k)`
                if let Some(k) = self.const_u64(b) {
                    self.emit(5, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AndImm, a, k)));
                }
                if let Some(k) = self.const_u64(a) {
                    self.emit(5, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AndImm, b, k)));
                }
            }
            SuperOp::AndImm => {
                let k = imm & mask;
                // Rule 6: x & 0 = 0, x & mask = x, redundant mask via KnownBits
                if k == 0 {
                    self.emit(6, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                } else if k == mask || ((da.known_zeros | k) & mask) == mask {
                    self.emit(7, iter, cfg, hits, out, cid, Action::UnionClass(a));
                }
                // Rule 8: DemandedBits — if `demanded & k == demanded`, mask is dead!
                if cfg.enable_demanded_bits && dself.demanded_bits != 0 && (dself.demanded_bits & k) == dself.demanded_bits {
                    // Only safe if root demands strictly subset bits; handled via root-level extraction/mask rule below.
                }
                // Rule 9: Ubfx(x, 0, w) when k == (1<<w)-1 and 1 <= w < bits
                if let Some(w) = low_mask_width(k, bits)
                    && w < bits
                    && w <= 63
                {
                    self.emit(9, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Ubfx, a, 0, w)));
                }
            }
            SuperOp::Or => {
                // Rule 10: (a | b) where (a.known_ones | b.known_ones) == mask -> mask
                if ((da.known_ones | db.known_ones) & mask) == mask {
                    self.emit(10, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(mask)));
                }
                // Rule 11: if b's possibly-1 bits are already known-1 in a -> a
                if ((db.known_zeros | da.known_ones) & mask) == mask {
                    self.emit(11, iter, cfg, hits, out, cid, Action::UnionClass(a));
                }
                if ((da.known_zeros | db.known_ones) & mask) == mask {
                    self.emit(11, iter, cfg, hits, out, cid, Action::UnionClass(b));
                }
                // Rule 12: normalize `Or(a, Const(k))` -> `OrImm(a, k)`
                if let Some(k) = self.const_u64(b) {
                    self.emit(12, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::OrImm, a, k)));
                }
                if let Some(k) = self.const_u64(a) {
                    self.emit(12, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::OrImm, b, k)));
                }
            }
            SuperOp::OrImm => {
                let k = imm & mask;
                if k == 0 || (da.known_ones & k) == k {
                    self.emit(13, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if k == mask {
                    self.emit(14, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(mask)));
                }
            }
            SuperOp::Xor => {
                if let Some(k) = self.const_u64(b) {
                    self.emit(15, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::XorImm, a, k)));
                }
                if let Some(k) = self.const_u64(a) {
                    self.emit(15, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::XorImm, b, k)));
                }
            }
            SuperOp::XorImm => {
                let k = imm & mask;
                if k == 0 {
                    self.emit(16, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if k == mask {
                    self.emit(17, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Not, a)));
                }
            }
            SuperOp::Add => {
                if let Some(k) = self.const_u64(b) {
                    self.emit(18, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AddImm, a, k)));
                }
                if let Some(k) = self.const_u64(a) {
                    self.emit(18, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AddImm, b, k)));
                }
                // Rule 19: Disjoint-bit addition (no carries possible!) == Or == Xor!
                if ((da.known_zeros | db.known_zeros) & mask) == mask {
                    self.emit(19, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Or, a, b)));
                    self.emit(20, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Xor, a, b)));
                }
            }
            SuperOp::AddImm => {
                let k = imm & mask;
                if k == 0 {
                    self.emit(21, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if ((da.known_zeros | (!k)) & mask) == mask {
                    self.emit(22, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::OrImm, a, k)));
                }
                // Negative small imm <-> SubImm(a, -k) for 1-word ARM64 encoding!
                let neg_k = 0u64.wrapping_sub(k) & mask;
                if neg_k > 0 && neg_k <= 0xFFF && k > 0xFFF {
                    self.emit(23, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::SubImm, a, neg_k)));
                }
            }
            SuperOp::Sub => {
                if let Some(k) = self.const_u64(b) {
                    self.emit(24, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::SubImm, a, k)));
                }
                if let Some(0) = self.const_u64(a) {
                    self.emit(25, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Neg, b)));
                }
            }
            SuperOp::SubImm => {
                let k = imm & mask;
                if k == 0 {
                    self.emit(26, iter, cfg, hits, out, cid, Action::UnionClass(a));
                }
                let neg_k = 0u64.wrapping_sub(k) & mask;
                if neg_k > 0 && neg_k <= 0xFFF && k > 0xFFF {
                    self.emit(27, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AddImm, a, neg_k)));
                }
            }
            SuperOp::Shl | SuperOp::LShr | SuperOp::AShr | SuperOp::Ror => {
                let (imm_op, rule_id) = match op {
                    SuperOp::Shl => (SuperOp::ShlImm, 28u32),
                    SuperOp::LShr => (SuperOp::LShrImm, 29u32),
                    SuperOp::AShr => (SuperOp::AShrImm, 30u32),
                    _ => (SuperOp::RorImm, 31u32),
                };
                if let Some(k) = self.const_u64(b) {
                    self.emit(rule_id, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(imm_op, a, (k as u32 & sm) as u64)));
                }
                if op != SuperOp::Ror && let Some(0) = self.const_u64(a) {
                    self.emit(rule_id, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                }
                // BitSet / rotate shift-mask elimination: ARM64/x86_64 shifts already mask shift amount by `bits - 1`,
                // so `op(a, b & (bits - 1)) -> op(a, b)` (kills `& 63` / `& 31` in every `1 << (i & 63)`!).
                let sm64 = sm as u64;
                for bn in self.nodes_of(b) {
                    match *bn {
                        ENode::Op { op: SuperOp::AndImm, args: ba, imm: m_raw, .. }
                            if (m_raw & sm64) == sm64 =>
                        {
                            self.emit(250, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(op, a, self.find_const(ba[0]))));
                        }
                        ENode::Op { op: SuperOp::AddImm | SuperOp::SubImm, args: ba, imm: k_raw, .. }
                            if (k_raw & sm64) == 0 =>
                        {
                            self.emit(250, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(op, a, self.find_const(ba[0]))));
                        }
                        _ => {}
                    }
                }
            }
            SuperOp::Abs => {
                // Rule 32: Lattice-proven non-negative -> Abs(x) == x!
                if da.is_non_negative() {
                    self.emit(32, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if da.is_negative() {
                    self.emit(33, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Neg, a)));
                }
            }
            SuperOp::ZExt | SuperOp::Trunc => {
                let w = (imm as u32).clamp(1, bits);
                if w >= bits {
                    self.emit(34, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else {
                    let wm = (1u64 << w) - 1;
                    if ((da.known_zeros | wm) & mask) == mask {
                        self.emit(34, iter, cfg, hits, out, cid, Action::UnionClass(a));
                    } else {
                        self.emit(35, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AndImm, a, wm)));
                    }
                    // Collapse extend/trunc chains:
                    // `ZExt/Trunc(ZExt/Trunc(x, w1), w2) -> ZExt(x, min(w1, w2))`
                    // `ZExt/Trunc(SExt(x, w1), w2) -> ZExt(x, w2)` when `w2 <= w1`
                    for an in self.nodes_of(a) {
                        match *an {
                            ENode::Op { op: SuperOp::ZExt | SuperOp::Trunc, args: aa, imm: w1_raw, .. } => {
                                let w1 = (w1_raw as u32).clamp(1, bits);
                                let w_min = w.min(w1);
                                self.emit(
                                    35,
                                    iter,
                                    cfg,
                                    hits,
                                    out,
                                    cid,
                                    Action::AddNode(ENode::unary_imm(SuperOp::ZExt, self.find_const(aa[0]), w_min as u64)),
                                );
                            }
                            ENode::Op { op: SuperOp::SExt, args: aa, imm: w1_raw, .. } => {
                                let w1 = (w1_raw as u32).clamp(1, bits);
                                if w <= w1 {
                                    self.emit(
                                        35,
                                        iter,
                                        cfg,
                                        hits,
                                        out,
                                        cid,
                                        Action::AddNode(ENode::unary_imm(SuperOp::ZExt, self.find_const(aa[0]), w as u64)),
                                    );
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            SuperOp::SExt => {
                let w = (imm as u32).clamp(1, bits);
                if w >= bits {
                    self.emit(36, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if w <= 63 {
                    let lo_s = -(1i64 << (w - 1));
                    let hi_s = (1i64 << (w - 1)) - 1;
                    let non_neg_mask = (1u64 << (w - 1)) - 1;
                    if (da.s_min >= lo_s && da.s_max <= hi_s)
                        || ((da.known_zeros | non_neg_mask) & mask) == mask
                    {
                        self.emit(36, iter, cfg, hits, out, cid, Action::UnionClass(a));
                    } else {
                        self.emit(37, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Sbfx, a, 0, w)));
                    }
                    // Collapse sign/zero-extend chains:
                    // `SExt(SExt(x, w1), w2) -> SExt(x, min(w1, w2))`
                    // `SExt(ZExt/Trunc(x, w1), w2) -> ZExt(x, w1)` if `w1 < w2`, else `SExt(x, w2)`
                    for an in self.nodes_of(a) {
                        match *an {
                            ENode::Op { op: SuperOp::SExt, args: aa, imm: w1_raw, .. } => {
                                let w1 = (w1_raw as u32).clamp(1, bits);
                                let w_min = w.min(w1);
                                self.emit(
                                    37,
                                    iter,
                                    cfg,
                                    hits,
                                    out,
                                    cid,
                                    Action::AddNode(ENode::unary_imm(SuperOp::SExt, self.find_const(aa[0]), w_min as u64)),
                                );
                            }
                            ENode::Op { op: SuperOp::ZExt | SuperOp::Trunc, args: aa, imm: w1_raw, .. } => {
                                let w1 = (w1_raw as u32).clamp(1, bits);
                                let x = self.find_const(aa[0]);
                                if w1 < w {
                                    self.emit(
                                        37,
                                        iter,
                                        cfg,
                                        hits,
                                        out,
                                        cid,
                                        Action::AddNode(ENode::unary_imm(SuperOp::ZExt, x, w1 as u64)),
                                    );
                                } else {
                                    self.emit(
                                        37,
                                        iter,
                                        cfg,
                                        hits,
                                        out,
                                        cid,
                                        Action::AddNode(ENode::unary_imm(SuperOp::SExt, x, w as u64)),
                                    );
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }

        // ---- Phase 1: Algebraic, Ring & Granlund-Montgomery Fast Division/Mod (Rules 40..=95) ----
        match op {
            SuperOp::Add => {
                // Rule 40: x + x = x << 1
                if a == b {
                    self.emit(40, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::ShlImm, a, 1)));
                }
                // Rule 41..46: inspect children for cancellations, sign flips, MAdd, Shifted-ALU, Hacker's Delight!
                for (x, y) in [(a, b), (b, a)] {
                    for yn in self.nodes_of(y) {
                        match *yn {
                            // x + (-z) = x - z
                            ENode::Op { op: SuperOp::Neg, args: ya, .. } => {
                                let z = self.find_const(ya[0]);
                                self.emit(41, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Sub, x, z)));
                            }
                            // (z - x) + x = z
                            ENode::Op { op: SuperOp::Sub, args: ya, .. } => {
                                let y0 = self.find_const(ya[0]);
                                let y1 = self.find_const(ya[1]);
                                if y1 == x {
                                    self.emit(42, iter, cfg, hits, out, cid, Action::UnionClass(y0));
                                }
                            }
                            // x + (p * q) = MAdd(p, q, x)
                            ENode::Op { op: SuperOp::Mul, args: ya, .. } => {
                                let p = self.find_const(ya[0]);
                                let q = self.find_const(ya[1]);
                                self.emit(160, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::MAdd, p, q, x)));
                                // Factoring: x + x*q = x*(q + 1)
                                if p == x {
                                    self.emit(43, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                        BuildStep::UnaryImm(SuperOp::AddImm, RefId::Class(q), 1),
                                        BuildStep::Binary(SuperOp::Mul, RefId::Class(x), RefId::Temp(0)),
                                    ]));
                                } else if q == x {
                                    self.emit(43, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                        BuildStep::UnaryImm(SuperOp::AddImm, RefId::Class(p), 1),
                                        BuildStep::Binary(SuperOp::Mul, RefId::Class(x), RefId::Temp(0)),
                                    ]));
                                }
                            }
                            // Shifted-register ALU fusion: x + (z << s) = AddLsl(x, z, s) etc.
                            ENode::Op { op: SuperOp::ShlImm, args: ya, imm: s, .. } => {
                                let z = self.find_const(ya[0]);
                                self.emit(161, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::AddLsl, x, z, (s as u32 & sm) as u64)));
                                // (x + (x << s)) when s > 0 -> Mul(x, (1<<s)+1)
                                // Also Hacker's Delight: `(p ^ q) + ((p & q) << 1) == p + q`!
                                if (s as u32 & sm) == 1 {
                                    for zn in self.nodes_of(z) {
                                        if let ENode::Op { op: SuperOp::And, args: za, .. } = *zn {
                                            let p = self.find_const(za[0]);
                                            let q = self.find_const(za[1]);
                                            for xn in self.nodes_of(x) {
                                                if let ENode::Op { op: SuperOp::Xor, args: xa, .. } = *xn {
                                                    let xp = self.find_const(xa[0]);
                                                    let xq = self.find_const(xa[1]);
                                                    if (xp == p && xq == q) || (xp == q && xq == p) {
                                                        self.emit(112, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Add, p, q)));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            ENode::Op { op: SuperOp::LShrImm, args: ya, imm: s, .. } => {
                                let z = self.find_const(ya[0]);
                                self.emit(162, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::AddLsr, x, z, (s as u32 & sm) as u64)));
                            }
                            ENode::Op { op: SuperOp::AShrImm, args: ya, imm: s, .. } => {
                                let z = self.find_const(ya[0]);
                                self.emit(163, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::AddAsr, x, z, (s as u32 & sm) as u64)));
                            }
                            // Hacker's Delight: `(p | q) + (p & q) == p + q`
                            ENode::Op { op: SuperOp::And, args: ya, .. } => {
                                let p = self.find_const(ya[0]);
                                let q = self.find_const(ya[1]);
                                for xn in self.nodes_of(x) {
                                    if let ENode::Op { op: SuperOp::Or, args: xa, .. } = *xn {
                                        let xp = self.find_const(xa[0]);
                                        let xq = self.find_const(xa[1]);
                                        if (xp == p && xq == q) || (xp == q && xq == p) {
                                            self.emit(113, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Add, p, q)));
                                        }
                                    }
                                }
                            }
                            // (u + k) + x = (u + x) + k (constant reassociation)
                            ENode::Op { op: SuperOp::AddImm, args: ya, imm: k, .. } if cfg.enable_reassoc => {
                                let u = self.find_const(ya[0]);
                                self.emit(44, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::Binary(SuperOp::Add, RefId::Class(x), RefId::Class(u)),
                                    BuildStep::UnaryImm(SuperOp::AddImm, RefId::Temp(0), k & mask),
                                ]));
                            }
                            // Associativity: (u + v) + x = u + (v + x)
                            ENode::Op { op: SuperOp::Add, args: ya, .. } if cfg.enable_reassoc => {
                                let u = self.find_const(ya[0]);
                                let v = self.find_const(ya[1]);
                                self.emit(45, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::Binary(SuperOp::Add, RefId::Class(v), RefId::Class(x)),
                                    BuildStep::Binary(SuperOp::Add, RefId::Class(u), RefId::Temp(0)),
                                ]));
                            }
                            _ => {}
                        }
                    }
                }
                // Distributivity factoring: `p*a1 + p*b1 = p*(a1 + b1)` and `(p << s) + (q << s) = (p + q) << s`
                for an in self.nodes_of(a) {
                    for bn in self.nodes_of(b) {
                        match (*an, *bn) {
                            (
                                ENode::Op { op: SuperOp::Mul, args: aa, .. },
                                ENode::Op { op: SuperOp::Mul, args: ba, .. },
                            ) => {
                                let (a0, a1) = (self.find_const(aa[0]), self.find_const(aa[1]));
                                let (b0, b1) = (self.find_const(ba[0]), self.find_const(ba[1]));
                                let factored = if a0 == b0 {
                                    Some((a0, a1, b1))
                                } else if a0 == b1 {
                                    Some((a0, a1, b0))
                                } else if a1 == b0 {
                                    Some((a1, a0, b1))
                                } else if a1 == b1 {
                                    Some((a1, a0, b0))
                                } else {
                                    None
                                };
                                if let Some((common, x1, x2)) = factored {
                                    if let (Some(k1), Some(k2)) = (self.const_u64(x1), self.const_u64(x2)) {
                                        // Direct stride fold: `(x * k1) + (x * k2) -> x * (k1 + k2)`!
                                        self.emit(230, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::Const(k1.wrapping_add(k2) & mask),
                                            BuildStep::Binary(SuperOp::Mul, RefId::Class(common), RefId::Temp(0)),
                                        ]));
                                    } else {
                                        self.emit(46, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::Binary(SuperOp::Add, RefId::Class(x1), RefId::Class(x2)),
                                            BuildStep::Binary(SuperOp::Mul, RefId::Class(common), RefId::Temp(0)),
                                        ]));
                                    }
                                }
                            }
                            (
                                ENode::Op { op: SuperOp::ShlImm, args: aa, imm: s1, .. },
                                ENode::Op { op: SuperOp::ShlImm, args: ba, imm: s2, .. },
                            ) => {
                                let sh1 = (s1 as u32) & sm;
                                let sh2 = (s2 as u32) & sm;
                                let p = self.find_const(aa[0]);
                                let q = self.find_const(ba[0]);
                                if sh1 == sh2 {
                                    self.emit(47, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                        BuildStep::Binary(SuperOp::Add, RefId::Class(p), RefId::Class(q)),
                                        BuildStep::UnaryImm(SuperOp::ShlImm, RefId::Temp(0), sh1 as u64),
                                    ]));
                                } else if p == q && sh1 < bits && sh2 < bits {
                                    let ksum = ((1u64 << sh1).wrapping_add(1u64 << sh2)) & mask;
                                    self.emit(230, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                        BuildStep::Const(ksum),
                                        BuildStep::Binary(SuperOp::Mul, RefId::Class(p), RefId::Temp(0)),
                                    ]));
                                }
                            }
                            // Constant-offset reassociation: `(x + c1) + (y + c2) -> (x + y) + (c1 + c2)`!
                            (
                                ENode::Op { op: SuperOp::AddImm, args: aa, imm: c1, .. },
                                ENode::Op { op: SuperOp::AddImm, args: ba, imm: c2, .. },
                            ) if cfg.enable_reassoc => {
                                self.emit(231, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::Binary(SuperOp::Add, RefId::Class(self.find_const(aa[0])), RefId::Class(self.find_const(ba[0]))),
                                    BuildStep::UnaryImm(SuperOp::AddImm, RefId::Temp(0), c1.wrapping_add(c2) & mask),
                                ]));
                            }
                            (
                                ENode::Op { op: SuperOp::AddImm, args: aa, imm: c1, .. },
                                ENode::Op { op: SuperOp::SubImm, args: ba, imm: c2, .. },
                            ) if cfg.enable_reassoc => {
                                self.emit(231, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::Binary(SuperOp::Add, RefId::Class(self.find_const(aa[0])), RefId::Class(self.find_const(ba[0]))),
                                    BuildStep::UnaryImm(SuperOp::AddImm, RefId::Temp(0), c1.wrapping_sub(c2) & mask),
                                ]));
                            }
                            // Disjoint bitmask split reassembly: `(x & m1) + (x & m2) -> x & (m1 | m2)` (and `-> x` when
                            // `m1 | m2 == mask`, e.g. `(x & !(k - 1)) + (x & (k - 1)) -> x`!).
                            (
                                ENode::Op { op: SuperOp::AndImm, args: aa, imm: m1, .. },
                                ENode::Op { op: SuperOp::AndImm, args: ba, imm: m2, .. },
                            ) if self.find_const(aa[0]) == self.find_const(ba[0])
                                && ((m1 & m2) & mask) == 0 =>
                            {
                                let x = self.find_const(aa[0]);
                                let comb = (m1 | m2) & mask;
                                if comb == mask {
                                    self.emit(220, iter, cfg, hits, out, cid, Action::UnionClass(x));
                                } else {
                                    self.emit(
                                        220,
                                        iter,
                                        cfg,
                                        hits,
                                        out,
                                        cid,
                                        Action::AddNode(ENode::unary_imm(SuperOp::AndImm, x, comb)),
                                    );
                                }
                            }
                            // FxHash disjoint shift-sum rotate: `(x << s1) + (x >>u s2) -> RorImm(x, s2)` when `s1 + s2 == bits`!
                            (
                                ENode::Op { op: SuperOp::ShlImm, args: aa, imm: s1_raw, .. },
                                ENode::Op { op: SuperOp::LShrImm, args: ba, imm: s2_raw, .. },
                            ) if self.find_const(aa[0]) == self.find_const(ba[0]) => {
                                let s1 = (s1_raw as u32) & sm;
                                let s2 = (s2_raw as u32) & sm;
                                if s1 > 0 && s2 > 0 && s1 + s2 == bits {
                                    self.emit(251, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::RorImm, self.find_const(aa[0]), s2 as u64)));
                                }
                            }
                            // Wave 93 Rule 269: `(p + c) + (i << s) -> AddLsl(p, i, s) + c` (exposes constant offset folding!).
                            (
                                ENode::Op { op: SuperOp::AddImm, args: aa, imm: c_raw, .. },
                                ENode::Op { op: SuperOp::ShlImm, args: ba, imm: s_raw, .. },
                            ) if cfg.enable_reassoc => {
                                let s = (s_raw as u32) & sm;
                                self.emit(269, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::BinaryImm(SuperOp::AddLsl, RefId::Class(self.find_const(aa[0])), RefId::Class(self.find_const(ba[0])), s as u64),
                                    BuildStep::UnaryImm(SuperOp::AddImm, RefId::Temp(0), c_raw & mask),
                                ]));
                            }
                            _ => {}
                        }
                    }
                }
            }
            SuperOp::AddImm => {
                let k = imm & mask;
                for an in self.nodes_of(a) {
                    match *an {
                        // (x + c1) + c2 = x + (c1 + c2)
                        ENode::Op { op: SuperOp::AddImm, args: aa, imm: c1, .. } => {
                            let x = self.find_const(aa[0]);
                            let csum = c1.wrapping_add(k) & mask;
                            self.emit(48, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AddImm, x, csum)));
                        }
                        // (x - c1) + c2 = x + (c2 - c1)
                        ENode::Op { op: SuperOp::SubImm, args: aa, imm: c1, .. } => {
                            let x = self.find_const(aa[0]);
                            let cdiff = k.wrapping_sub(c1) & mask;
                            self.emit(49, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AddImm, x, cdiff)));
                        }
                        // (!x) + 1 = -x!
                        ENode::Op { op: SuperOp::Not, args: aa, .. } if k == 1 => {
                            let x = self.find_const(aa[0]);
                            self.emit(50, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Neg, x)));
                        }
                        // Scaled-offset factoring: `(x << s) + (c << s) -> (x + c) << s`!
                        ENode::Op { op: SuperOp::ShlImm, args: aa, imm: s_raw, .. } => {
                            let s = (s_raw as u32) & sm;
                            if s > 0 && s < bits && (k & ((1u64 << s) - 1)) == 0 {
                                let x = self.find_const(aa[0]);
                                self.emit(232, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::UnaryImm(SuperOp::AddImm, RefId::Class(x), k >> s),
                                    BuildStep::UnaryImm(SuperOp::ShlImm, RefId::Temp(0), s as u64),
                                ]));
                            }
                        }
                        // Wave 88 Rule 261: `MAdd(p, q, c) + k -> MAdd(p, q, c + k)` & `MSub(p, q, c) + k -> MSub(p, q, c + k)` when `c` const!
                        ENode::Op { op: mop @ (SuperOp::MAdd | SuperOp::MSub), args: aa, .. } => {
                            let (p, q, mc) = (self.find_const(aa[0]), self.find_const(aa[1]), self.find_const(aa[2]));
                            if let Some(c0) = self.const_u64(mc) {
                                self.emit(261, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::Const(c0.wrapping_add(k) & mask),
                                    BuildStep::Ternary(mop, RefId::Class(p), RefId::Class(q), RefId::Temp(0)),
                                ]));
                            }
                        }
                        _ => {}
                    }
                }
            }
            SuperOp::Sub => {
                // Rule 51: x - x = 0
                if a == b {
                    self.emit(51, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                }
                for bn in self.nodes_of(b) {
                    match *bn {
                        // a - (-z) = a + z
                        ENode::Op { op: SuperOp::Neg, args: ba, .. } => {
                            let z = self.find_const(ba[0]);
                            self.emit(52, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Add, a, z)));
                        }
                        // a - (p * q) = MSub(p, q, a)
                        ENode::Op { op: SuperOp::Mul, args: ba, .. } => {
                            let p = self.find_const(ba[0]);
                            let q = self.find_const(ba[1]);
                            self.emit(164, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::MSub, p, q, a)));
                        }
                        // a - (a - z) = z
                        ENode::Op { op: SuperOp::Sub, args: ba, .. } if self.find_const(ba[0]) == a => {
                            self.emit(53, iter, cfg, hits, out, cid, Action::UnionClass(self.find_const(ba[1])));
                        }
                        // a - (a + z) = -z
                        ENode::Op { op: SuperOp::Add, args: ba, .. } => {
                            let b0 = self.find_const(ba[0]);
                            let b1 = self.find_const(ba[1]);
                            if b0 == a {
                                self.emit(54, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Neg, b1)));
                            } else if b1 == a {
                                self.emit(54, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Neg, b0)));
                            }
                        }
                        // Shifted-register ALU fusion: a - (z << s) = SubLsl(a, z, s) etc.
                        ENode::Op { op: SuperOp::ShlImm, args: ba, imm: s, .. } => {
                            let z = self.find_const(ba[0]);
                            self.emit(165, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::SubLsl, a, z, (s as u32 & sm) as u64)));
                        }
                        ENode::Op { op: SuperOp::LShrImm, args: ba, imm: s, .. } => {
                            let z = self.find_const(ba[0]);
                            self.emit(166, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::SubLsr, a, z, (s as u32 & sm) as u64)));
                        }
                        ENode::Op { op: SuperOp::AShrImm, args: ba, imm: s, .. } => {
                            let z = self.find_const(ba[0]);
                            let sh = (s as u32) & sm;
                            self.emit(167, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::SubAsr, a, z, sh as u64)));
                            // Branchless Abs pattern: `(x ^ m) - m` where `m = x >>s (bits - 1)` -> `Abs(x)`!
                            if sh == bits - 1 {
                                for an in self.nodes_of(a) {
                                    if let ENode::Op { op: SuperOp::Xor, args: aa, .. } = *an {
                                        let a0 = self.find_const(aa[0]);
                                        let a1 = self.find_const(aa[1]);
                                        if (a0 == z && a1 == b) || (a1 == z && a0 == b) {
                                            self.emit(140, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Abs, z)));
                                        }
                                    }
                                }
                            }
                        }
                            // Hacker's Delight: `a - (a & y) = Bic(a, y)` and `(x | y) - (x & y) = x ^ y`
                            // Plus bit-tricks: `x - (x & (x - 1)) = x & -x`, `x - (x & -x) = x & (x - 1)`!
                            ENode::Op { op: SuperOp::And, args: ba, .. } => {
                                let b0 = self.find_const(ba[0]);
                                let b1 = self.find_const(ba[1]);
                                if b0 == a {
                                    self.emit(114, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Bic, a, b1)));
                                    for y1n in self.nodes_of(b1) {
                                        match *y1n {
                                            ENode::Op { op: SuperOp::SubImm, args: ya, imm: 1, .. } if self.find_const(ya[0]) == a => {
                                                self.emit(235, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                    BuildStep::Unary(SuperOp::Neg, RefId::Class(a)),
                                                    BuildStep::Binary(SuperOp::And, RefId::Class(a), RefId::Temp(0)),
                                                ]));
                                            }
                                            ENode::Op { op: SuperOp::Neg, args: ya, .. } if self.find_const(ya[0]) == a => {
                                                self.emit(235, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                    BuildStep::UnaryImm(SuperOp::SubImm, RefId::Class(a), 1),
                                                    BuildStep::Binary(SuperOp::And, RefId::Class(a), RefId::Temp(0)),
                                                ]));
                                            }
                                            _ => {}
                                        }
                                    }
                                } else if b1 == a {
                                    self.emit(114, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Bic, a, b0)));
                                    for y0n in self.nodes_of(b0) {
                                        match *y0n {
                                            ENode::Op { op: SuperOp::SubImm, args: ya, imm: 1, .. } if self.find_const(ya[0]) == a => {
                                                self.emit(235, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                    BuildStep::Unary(SuperOp::Neg, RefId::Class(a)),
                                                    BuildStep::Binary(SuperOp::And, RefId::Class(a), RefId::Temp(0)),
                                                ]));
                                            }
                                            ENode::Op { op: SuperOp::Neg, args: ya, .. } if self.find_const(ya[0]) == a => {
                                                self.emit(235, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                    BuildStep::UnaryImm(SuperOp::SubImm, RefId::Class(a), 1),
                                                    BuildStep::Binary(SuperOp::And, RefId::Class(a), RefId::Temp(0)),
                                                ]));
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                                for an in self.nodes_of(a) {
                                    if let ENode::Op { op: SuperOp::Or, args: aa, .. } = *an {
                                        let a0 = self.find_const(aa[0]);
                                        let a1 = self.find_const(aa[1]);
                                        if (a0 == b0 && a1 == b1) || (a0 == b1 && a1 == b0) {
                                            self.emit(115, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Xor, b0, b1)));
                                        }
                                    }
                                }
                            }
                        // Bitmask complement subtraction: `x - (x & m) = x & !m`
                        // Catches `x - (x & !(2^s - 1)) -> x & (2^s - 1)` AND `x - (x & (2^s - 1)) -> x & !(2^s - 1)`!
                        ENode::Op { op: SuperOp::AndImm, args: ba, imm: m, .. } if self.find_const(ba[0]) == a => {
                            self.emit(
                                221,
                                iter,
                                cfg,
                                hits,
                                out,
                                cid,
                                Action::AddNode(ENode::unary_imm(SuperOp::AndImm, a, (!m) & mask)),
                            );
                        }
                        _ => {}
                    }
                }
                for an in self.nodes_of(a) {
                    match *an {
                        // (x + b) - b = x
                        ENode::Op { op: SuperOp::Add, args: aa, .. } => {
                            let a0 = self.find_const(aa[0]);
                            let a1 = self.find_const(aa[1]);
                            if a0 == b {
                                self.emit(55, iter, cfg, hits, out, cid, Action::UnionClass(a1));
                            } else if a1 == b {
                                self.emit(55, iter, cfg, hits, out, cid, Action::UnionClass(a0));
                            }
                        }
                        // (x | b) - b = Bic(x, b)
                        ENode::Op { op: SuperOp::Or, args: aa, .. } => {
                            let a0 = self.find_const(aa[0]);
                            let a1 = self.find_const(aa[1]);
                            if a0 == b {
                                self.emit(116, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Bic, a1, b)));
                            } else if a1 == b {
                                self.emit(116, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Bic, a0, b)));
                            }
                        }
                        // MaxU(x, b) - b = SatSubU(x, b)
                        ENode::Op { op: SuperOp::MaxU, args: aa, .. } => {
                            let a0 = self.find_const(aa[0]);
                            let a1 = self.find_const(aa[1]);
                            if a0 == b {
                                self.emit(155, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::SatSubU, a1, b)));
                            } else if a1 == b {
                                self.emit(155, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::SatSubU, a0, b)));
                            }
                        }
                        // Constant-offset reassociation: `(x + c1) - y -> (x - y) + c1`!
                        ENode::Op { op: SuperOp::AddImm, args: aa, imm: c1, .. } if cfg.enable_reassoc => {
                            self.emit(231, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                BuildStep::Binary(SuperOp::Sub, RefId::Class(self.find_const(aa[0])), RefId::Class(b)),
                                BuildStep::UnaryImm(SuperOp::AddImm, RefId::Temp(0), c1 & mask),
                            ]));
                        }
                        // Wave 88 Rule 261: `(p * q + b) - b -> p * q`!
                        ENode::Op { op: SuperOp::MAdd, args: aa, .. } if self.find_const(aa[2]) == b => {
                            self.emit(261, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Mul, self.find_const(aa[0]), self.find_const(aa[1]))));
                        }
                        // Wave 93 Rule 269: `slice::Iter` pointer-distance cancellation:
                        // `AddLsl(p, i, s) - p -> ShlImm(i, s)` & `AddLsr(p, i, s) - p -> LShrImm(i, s)`!
                        ENode::Op { op: SuperOp::AddLsl, args: aa, imm: s_raw, .. } if self.find_const(aa[0]) == b => {
                            self.emit(269, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::ShlImm, self.find_const(aa[1]), ((s_raw as u32) & sm) as u64)));
                        }
                        ENode::Op { op: SuperOp::AddLsr, args: aa, imm: s_raw, .. } if self.find_const(aa[0]) == b => {
                            self.emit(269, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::LShrImm, self.find_const(aa[1]), ((s_raw as u32) & sm) as u64)));
                        }
                        _ => {}
                    }
                }
                // Stride & scaled-shift subtraction factoring:
                // `(x * k1) - (x * k2) -> x * (k1 - k2)`, `(p << s) - (q << s) -> (p - q) << s`,
                // `AddLsl(p, i, s) - AddLsl(p, j, s) -> (i - j) << s`, `(x + c1) - (y + c2) -> (x - y) + (c1 - c2)`!
                for an in self.nodes_of(a) {
                    for bn in self.nodes_of(b) {
                        match (*an, *bn) {
                            (
                                ENode::Op { op: SuperOp::AddLsl, args: aa, imm: s1_raw, .. },
                                ENode::Op { op: SuperOp::AddLsl, args: ba, imm: s2_raw, .. },
                            ) if self.find_const(aa[0]) == self.find_const(ba[0])
                                && ((s1_raw as u32) & sm) == ((s2_raw as u32) & sm) =>
                            {
                                let s = ((s1_raw as u32) & sm) as u64;
                                self.emit(269, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::Binary(SuperOp::Sub, RefId::Class(self.find_const(aa[1])), RefId::Class(self.find_const(ba[1]))),
                                    BuildStep::UnaryImm(SuperOp::ShlImm, RefId::Temp(0), s),
                                ]));
                            }
                            (
                                ENode::Op { op: SuperOp::Mul, args: aa, .. },
                                ENode::Op { op: SuperOp::Mul, args: ba, .. },
                            ) => {
                                let (a0, a1) = (self.find_const(aa[0]), self.find_const(aa[1]));
                                let (b0, b1) = (self.find_const(ba[0]), self.find_const(ba[1]));
                                let factored = if a0 == b0 {
                                    Some((a0, a1, b1))
                                } else if a0 == b1 {
                                    Some((a0, a1, b0))
                                } else if a1 == b0 {
                                    Some((a1, a0, b1))
                                } else if a1 == b1 {
                                    Some((a1, a0, b0))
                                } else {
                                    None
                                };
                                if let Some((common, x1, x2)) = factored {
                                    if let (Some(k1), Some(k2)) = (self.const_u64(x1), self.const_u64(x2)) {
                                        self.emit(230, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::Const(k1.wrapping_sub(k2) & mask),
                                            BuildStep::Binary(SuperOp::Mul, RefId::Class(common), RefId::Temp(0)),
                                        ]));
                                    } else {
                                        self.emit(230, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::Binary(SuperOp::Sub, RefId::Class(x1), RefId::Class(x2)),
                                            BuildStep::Binary(SuperOp::Mul, RefId::Class(common), RefId::Temp(0)),
                                        ]));
                                    }
                                }
                            }
                            (
                                ENode::Op { op: SuperOp::ShlImm, args: aa, imm: s1, .. },
                                ENode::Op { op: SuperOp::ShlImm, args: ba, imm: s2, .. },
                            ) if (s1 as u32 & sm) == (s2 as u32 & sm) => {
                                self.emit(232, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::Binary(SuperOp::Sub, RefId::Class(self.find_const(aa[0])), RefId::Class(self.find_const(ba[0]))),
                                    BuildStep::UnaryImm(SuperOp::ShlImm, RefId::Temp(0), (s1 as u32 & sm) as u64),
                                ]));
                            }
                            (
                                ENode::Op { op: SuperOp::AddImm, args: aa, imm: c1, .. },
                                ENode::Op { op: SuperOp::AddImm, args: ba, imm: c2, .. },
                            ) if cfg.enable_reassoc => {
                                self.emit(231, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::Binary(SuperOp::Sub, RefId::Class(self.find_const(aa[0])), RefId::Class(self.find_const(ba[0]))),
                                    BuildStep::UnaryImm(SuperOp::AddImm, RefId::Temp(0), c1.wrapping_sub(c2) & mask),
                                ]));
                            }
                            _ => {}
                        }
                    }
                }
            }
            SuperOp::SubImm => {
                let k = imm & mask;
                for an in self.nodes_of(a) {
                    match *an {
                        ENode::Op { op: SuperOp::SubImm, args: aa, imm: c1, .. } => {
                            let x = self.find_const(aa[0]);
                            self.emit(56, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::SubImm, x, c1.wrapping_add(k) & mask)));
                        }
                        ENode::Op { op: SuperOp::AddImm, args: aa, imm: c1, .. } => {
                            let x = self.find_const(aa[0]);
                            self.emit(57, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AddImm, x, c1.wrapping_sub(k) & mask)));
                        }
                        // (-x) - 1 = !x
                        ENode::Op { op: SuperOp::Neg, args: aa, .. } if k == 1 => {
                            let x = self.find_const(aa[0]);
                            self.emit(58, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Not, x)));
                        }
                        // Wave 88 Rule 261: `MAdd/MSub(p, q, c) - k -> MAdd/MSub(p, q, c - k)` when `c` const!
                        ENode::Op { op: mop @ (SuperOp::MAdd | SuperOp::MSub), args: aa, .. } => {
                            let (p, q, mc) = (self.find_const(aa[0]), self.find_const(aa[1]), self.find_const(aa[2]));
                            if let Some(c0) = self.const_u64(mc) {
                                self.emit(261, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::Const(c0.wrapping_sub(k) & mask),
                                    BuildStep::Ternary(mop, RefId::Class(p), RefId::Class(q), RefId::Temp(0)),
                                ]));
                            }
                        }
                        _ => {}
                    }
                }
            }
            SuperOp::Neg => {
                for an in self.nodes_of(a) {
                    match *an {
                        // --x = x
                        ENode::Op { op: SuperOp::Neg, args: aa, .. } => {
                            self.emit(59, iter, cfg, hits, out, cid, Action::UnionClass(self.find_const(aa[0])));
                        }
                        // -(x - y) = y - x
                        ENode::Op { op: SuperOp::Sub, args: aa, .. } => {
                            self.emit(60, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Sub, self.find_const(aa[1]), self.find_const(aa[0]))));
                        }
                        // -(!x) = x + 1
                        ENode::Op { op: SuperOp::Not, args: aa, .. } => {
                            self.emit(61, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AddImm, self.find_const(aa[0]), 1)));
                        }
                        _ => {}
                    }
                }
            }
            SuperOp::Mul => {
                // Constant multiplier strength reduction (0, 1, -1, 2^k, 2^k+1, 2^k-1)!
                for (x, kclass) in [(a, b), (b, a)] {
                    if let Some(k) = self.const_u64(kclass) {
                        if k == 0 {
                            self.emit(62, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                        } else if k == 1 {
                            self.emit(63, iter, cfg, hits, out, cid, Action::UnionClass(x));
                        } else if k == mask {
                            self.emit(64, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Neg, x)));
                        } else if k.is_power_of_two() {
                            let sh = k.trailing_zeros() as u64;
                            self.emit(65, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::ShlImm, x, sh)));
                        } else if k > 2 && (k - 1).is_power_of_two() {
                            // `x * (2^s + 1) = AddLsl(x, x, s)` — 1-cycle ARM64 vs 3-cycle MUL!
                            let sh = (k - 1).trailing_zeros() as u64;
                            if sh < bits as u64 {
                                self.emit(66, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::AddLsl, x, x, sh)));
                            }
                        } else if k > 2 && (k + 1).is_power_of_two() {
                            // `x * (2^s - 1) = (x << s) - x` — 2-cycle ALU vs 3-cycle MUL!
                            let sh = (k + 1).trailing_zeros() as u64;
                            if sh < bits as u64 {
                                self.emit(67, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::UnaryImm(SuperOp::ShlImm, RefId::Class(x), sh),
                                    BuildStep::Binary(SuperOp::Sub, RefId::Temp(0), RefId::Class(x)),
                                ]));
                            }
                        } else if (k & 1) == 0 {
                            // Rust struct/slice stride strength-reduction for ALL `((2^s ± 1) << tz)`:
                            // - `((2^s + 1) << tz)` (`12, 20, 24, 36, 40, 48, 72, 80, 96, ...`):
                            //   `AddLsl(x, x, s)` then `ShlImm(_, tz)` (2 single-cycle ALU ops vs `mov + mul`!)
                            // - `((2^s - 1) << tz)` (`14, 28, 30, 56, 60, 112, 120, ...`):
                            //   `ShlImm(x, s + tz)` then `SubLsl(_, x, tz)` (2 single-cycle ALU ops!)
                            let tz = k.trailing_zeros();
                            let odd = k >> tz;
                            if odd > 2 && (odd - 1).is_power_of_two() {
                                let s = (odd - 1).trailing_zeros();
                                if s < bits && tz < bits {
                                    self.emit(233, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                        BuildStep::BinaryImm(SuperOp::AddLsl, RefId::Class(x), RefId::Class(x), s as u64),
                                        BuildStep::UnaryImm(SuperOp::ShlImm, RefId::Temp(0), tz as u64),
                                    ]));
                                }
                            } else if odd > 2 && (odd + 1).is_power_of_two() {
                                let s = (odd + 1).trailing_zeros();
                                if s + tz < bits {
                                    self.emit(233, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                        BuildStep::UnaryImm(SuperOp::ShlImm, RefId::Class(x), (s + tz) as u64),
                                        BuildStep::BinaryImm(SuperOp::SubLsl, RefId::Temp(0), RefId::Class(x), tz as u64),
                                    ]));
                                }
                            }
                        }
                    }
                    // Associativity of Mul with constants: `(u * c1) * c2 = u * (c1 * c2)`
                    if let Some(c2) = self.const_u64(kclass) {
                        for xn in self.nodes_of(x) {
                            if let ENode::Op { op: SuperOp::Mul, args: xa, .. } = *xn {
                                let (x0, x1) = (self.find_const(xa[0]), self.find_const(xa[1]));
                                if let Some(c1) = self.const_u64(x1) {
                                    self.emit(68, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                        BuildStep::Const(c1.wrapping_mul(c2) & mask),
                                        BuildStep::Binary(SuperOp::Mul, RefId::Class(x0), RefId::Temp(0)),
                                    ]));
                                }
                            }
                        }
                    }
                }
                // (-x) * (-y) = x * y
                for an in self.nodes_of(a) {
                    if let ENode::Op { op: SuperOp::Neg, args: aa, .. } = *an {
                        for bn in self.nodes_of(b) {
                            if let ENode::Op { op: SuperOp::Neg, args: ba, .. } = *bn {
                                self.emit(69, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Mul, self.find_const(aa[0]), self.find_const(ba[0]))));
                            }
                        }
                    }
                }
            }
            SuperOp::MAdd => {
                if let Some(0) = self.const_u64(c) {
                    self.emit(70, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Mul, a, b)));
                }
                if let Some(0) = self.const_u64(a) {
                    self.emit(71, iter, cfg, hits, out, cid, Action::UnionClass(c));
                }
                if let Some(0) = self.const_u64(b) {
                    self.emit(71, iter, cfg, hits, out, cid, Action::UnionClass(c));
                }
                if let Some(1) = self.const_u64(b) {
                    self.emit(72, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Add, a, c)));
                }
                if let Some(1) = self.const_u64(a) {
                    self.emit(72, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Add, b, c)));
                }
                if let Some(k) = self.const_u64(b)
                    && k.is_power_of_two()
                {
                    let sh = k.trailing_zeros() as u64;
                    self.emit(73, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::AddLsl, c, a, sh)));
                }
                if let Some(k) = self.const_u64(a)
                    && k.is_power_of_two()
                {
                    let sh = k.trailing_zeros() as u64;
                    self.emit(73, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::AddLsl, c, b, sh)));
                }
                if self.const_u64(b) == Some(mask) {
                    self.emit(73, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Sub, c, a)));
                } else if self.const_u64(a) == Some(mask) {
                    self.emit(73, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Sub, c, b)));
                }
                // Wave 88 Rule 261: `MAdd(a, -b, c) -> MSub(a, b, c)` & `MAdd(-a, b, c) -> MSub(a, b, c)`!
                for an in self.nodes_of(a) {
                    if let ENode::Op { op: SuperOp::Neg, args: aa, .. } = *an {
                        self.emit(261, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::MSub, self.find_const(aa[0]), b, c)));
                    }
                }
                for bn in self.nodes_of(b) {
                    if let ENode::Op { op: SuperOp::Neg, args: ba, .. } = *bn {
                        self.emit(261, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::MSub, a, self.find_const(ba[0]), c)));
                    }
                }
            }
            SuperOp::MSub => {
                if let Some(0) = self.const_u64(a) {
                    self.emit(74, iter, cfg, hits, out, cid, Action::UnionClass(c));
                }
                if let Some(0) = self.const_u64(b) {
                    self.emit(74, iter, cfg, hits, out, cid, Action::UnionClass(c));
                }
                if let Some(1) = self.const_u64(b) {
                    self.emit(75, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Sub, c, a)));
                }
                if let Some(1) = self.const_u64(a) {
                    self.emit(75, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Sub, c, b)));
                }
                if let Some(k) = self.const_u64(b)
                    && k.is_power_of_two()
                {
                    let sh = k.trailing_zeros() as u64;
                    self.emit(76, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::SubLsl, c, a, sh)));
                }
                if let Some(k) = self.const_u64(a)
                    && k.is_power_of_two()
                {
                    let sh = k.trailing_zeros() as u64;
                    self.emit(76, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::SubLsl, c, b, sh)));
                }
                if self.const_u64(b) == Some(mask) {
                    self.emit(76, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Add, c, a)));
                } else if self.const_u64(a) == Some(mask) {
                    self.emit(76, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Add, c, b)));
                }
                // Wave 88 Rule 261: `MSub(a, -b, c) -> MAdd(a, b, c)` & `MSub(-a, b, c) -> MAdd(a, b, c)`!
                for an in self.nodes_of(a) {
                    if let ENode::Op { op: SuperOp::Neg, args: aa, .. } = *an {
                        self.emit(261, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::MAdd, self.find_const(aa[0]), b, c)));
                    }
                }
                for bn in self.nodes_of(b) {
                    if let ENode::Op { op: SuperOp::Neg, args: ba, .. } = *bn {
                        self.emit(261, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::MAdd, a, self.find_const(ba[0]), c)));
                    }
                }
            }
            // Granlund-Montgomery Exact Unsigned Division & Lemire/GM Modulo!
            SuperOp::UDiv => {
                if let Some(0) = self.const_u64(a) {
                    self.emit(80, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                }
                if let Some(d) = self.const_u64(b) {
                    if d == 0 {
                        self.emit(81, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                    } else if d == 1 {
                        self.emit(82, iter, cfg, hits, out, cid, Action::UnionClass(a));
                    } else if d.is_power_of_two() {
                        let sh = d.trailing_zeros() as u64;
                        self.emit(83, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::LShrImm, a, sh)));
                    } else {
                        let (magic, add_ind, shift) = compute_magicu(d, bits);
                        if !add_ind {
                            let mut seq = vec![
                                BuildStep::Const(magic),
                                BuildStep::Binary(SuperOp::UMulH, RefId::Class(a), RefId::Temp(0)),
                            ];
                            if shift > 0 {
                                seq.push(BuildStep::UnaryImm(SuperOp::LShrImm, RefId::Temp(1), shift as u64));
                            }
                            self.emit(84, iter, cfg, hits, out, cid, Action::BuildSeq(seq));
                        } else {
                            // `t = UMulH(a, magic); q = AddLsr(t, Sub(a, t), 1) >> (shift - 1)`
                            let mut seq = vec![
                                BuildStep::Const(magic),
                                BuildStep::Binary(SuperOp::UMulH, RefId::Class(a), RefId::Temp(0)),
                                BuildStep::Binary(SuperOp::Sub, RefId::Class(a), RefId::Temp(1)),
                                BuildStep::BinaryImm(SuperOp::AddLsr, RefId::Temp(1), RefId::Temp(2), 1),
                            ];
                            if shift > 1 {
                                seq.push(BuildStep::UnaryImm(SuperOp::LShrImm, RefId::Temp(3), (shift - 1) as u64));
                            }
                            self.emit(85, iter, cfg, hits, out, cid, Action::BuildSeq(seq));
                        }
                    }
                }
            }
            SuperOp::URem => {
                if let Some(0) = self.const_u64(a) {
                    self.emit(86, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                }
                if let Some(d) = self.const_u64(b) {
                    if d == 0 {
                        self.emit(87, iter, cfg, hits, out, cid, Action::UnionClass(a));
                    } else if d == 1 {
                        self.emit(88, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                    } else if d.is_power_of_two() {
                        self.emit(89, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AndImm, a, d - 1)));
                    } else {
                        // `a % d = MSub(UDiv(a, d), d, a)` -> composes with GM UDiv above!
                        self.emit(90, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                            BuildStep::Binary(SuperOp::UDiv, RefId::Class(a), RefId::Class(b)),
                            BuildStep::Ternary(SuperOp::MSub, RefId::Temp(0), RefId::Class(b), RefId::Class(a)),
                        ]));
                    }
                }
            }
            SuperOp::SDiv => {
                if let Some(0) = self.const_u64(a) {
                    self.emit(91, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                }
                if let Some(d_raw) = self.const_u64(b) {
                    let d = ty.sext_i64(d_raw);
                    if d == 0 {
                        self.emit(92, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                    } else if d == 1 {
                        self.emit(93, iter, cfg, hits, out, cid, Action::UnionClass(a));
                    } else if d == -1 {
                        // Exact even at MIN_S: `MIN_S / -1 == MIN_S == wrapping_neg(MIN_S)`!
                        self.emit(93, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Neg, a)));
                    } else if d == 2 {
                        if da.is_non_negative() {
                            self.emit(94, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::LShrImm, a, 1)));
                        }
                        // `x / 2 = (x + (x >>u (bits - 1))) >>s 1` -> 2 cycles!
                        self.emit(94, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                            BuildStep::BinaryImm(SuperOp::AddLsr, RefId::Class(a), RefId::Class(a), (bits - 1) as u64),
                            BuildStep::UnaryImm(SuperOp::AShrImm, RefId::Temp(0), 1),
                        ]));
                    } else if d > 2 && (d as u64).is_power_of_two() {
                        let k = (d as u64).trailing_zeros();
                        if k < bits - 1 {
                            if da.is_non_negative() {
                                self.emit(95, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::LShrImm, a, k as u64)));
                            }
                            // `sign = x >>s (bits-1); (x + (sign >>u (bits-k))) >>s k` -> 3 cycles!
                            self.emit(95, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                BuildStep::UnaryImm(SuperOp::AShrImm, RefId::Class(a), (bits - 1) as u64),
                                BuildStep::BinaryImm(SuperOp::AddLsr, RefId::Class(a), RefId::Temp(0), (bits - k) as u64),
                                BuildStep::UnaryImm(SuperOp::AShrImm, RefId::Temp(1), k as u64),
                            ]));
                        }
                    } else if d < -1 && (0i64.wrapping_sub(d) as u64).is_power_of_two() {
                        let pos_d = 0i64.wrapping_sub(d) as u64;
                        let k = pos_d.trailing_zeros();
                        if k < bits - 1 {
                            self.emit(95, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                BuildStep::Const(pos_d & mask),
                                BuildStep::Binary(SuperOp::SDiv, RefId::Class(a), RefId::Temp(0)),
                                BuildStep::Unary(SuperOp::Neg, RefId::Temp(1)),
                            ]));
                        }
                    } else if d >= 3 && (d as u64) < (1u64 << (bits - 1)) && !(d as u64).is_power_of_two() {
                        // Granlund-Montgomery exact signed constant division (`3, 5, 6, 7, 9, 10, 12, 13, 100, ...`)!
                        if let Some(smagic) = crate::synth::compute_signed_magic(d, bits) {
                            let mut seq = vec![
                                BuildStep::Const(smagic.mul & mask),
                                BuildStep::Binary(SuperOp::SMulH, RefId::Class(a), RefId::Temp(0)),
                            ];
                            let mut cur_t = 1u8;
                            if smagic.add_x {
                                seq.push(BuildStep::Binary(SuperOp::Add, RefId::Temp(cur_t), RefId::Class(a)));
                                cur_t += 1;
                            }
                            if smagic.shift > 0 {
                                seq.push(BuildStep::UnaryImm(SuperOp::AShrImm, RefId::Temp(cur_t), smagic.shift as u64));
                                cur_t += 1;
                            }
                            seq.push(BuildStep::BinaryImm(
                                SuperOp::AddLsr,
                                RefId::Temp(cur_t),
                                RefId::Class(a),
                                (bits - 1) as u64,
                            ));
                            self.emit(246, iter, cfg, hits, out, cid, Action::BuildSeq(seq));
                        }
                    }
                }
            }
            SuperOp::SRem => {
                if let Some(d_raw) = self.const_u64(b) {
                    let d = ty.sext_i64(d_raw);
                    if d == 0 {
                        self.emit(96, iter, cfg, hits, out, cid, Action::UnionClass(a));
                    } else if d == 1 || d == -1 {
                        self.emit(97, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                    } else if d > 1 && (d as u64) < (1u64 << (bits - 1)) {
                        // `a %s d = MSub(SDiv(a, d), d, a)` -> composes with BOTH pow2 & GM SDiv above!
                        self.emit(98, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                            BuildStep::Binary(SuperOp::SDiv, RefId::Class(a), RefId::Class(b)),
                            BuildStep::Ternary(SuperOp::MSub, RefId::Temp(0), RefId::Class(b), RefId::Class(a)),
                        ]));
                    }
                }
            }
            _ => {}
        }

        // ---- Phase 2: Bitwise, Boolean Algebra, Hacker's Delight, Rotate & Bitmanip (Rules 100..=139) ----
        match op {
            SuperOp::And => {
                if a == b {
                    self.emit(100, iter, cfg, hits, out, cid, Action::UnionClass(a));
                }
                for (x, y) in [(a, b), (b, a)] {
                    for yn in self.nodes_of(y) {
                        match *yn {
                            // x & !z = Bic(x, z); x & !x = 0
                            ENode::Op { op: SuperOp::Not, args: ya, .. } => {
                                let z = self.find_const(ya[0]);
                                if z == x {
                                    self.emit(101, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                                } else {
                                    self.emit(102, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Bic, x, z)));
                                }
                            }
                            // Absorption: x & (x | z) = x; x & (!x | z) = x & z;
                            // Wave 93 Rule 268: `m & ((u & m) | v) = m & (u | v)` (strips redundant inner mask!).
                            ENode::Op { op: SuperOp::Or, args: ya, .. } => {
                                let y0 = self.find_const(ya[0]);
                                let y1 = self.find_const(ya[1]);
                                if y0 == x || y1 == x {
                                    self.emit(103, iter, cfg, hits, out, cid, Action::UnionClass(x));
                                }
                                for (p, q) in [(y0, y1), (y1, y0)] {
                                    for pn in self.nodes_of(p) {
                                        match *pn {
                                            ENode::Op { op: SuperOp::Not, args: pa, .. }
                                                if self.find_const(pa[0]) == x =>
                                            {
                                                self.emit(104, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::And, x, q)));
                                            }
                                            ENode::Op { op: SuperOp::And, args: pa, .. } => {
                                                let (p0, p1) = (self.find_const(pa[0]), self.find_const(pa[1]));
                                                if p0 == x {
                                                    self.emit(268, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                        BuildStep::Binary(SuperOp::Or, RefId::Class(p1), RefId::Class(q)),
                                                        BuildStep::Binary(SuperOp::And, RefId::Temp(0), RefId::Class(x)),
                                                    ]));
                                                } else if p1 == x {
                                                    self.emit(268, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                        BuildStep::Binary(SuperOp::Or, RefId::Class(p0), RefId::Class(q)),
                                                        BuildStep::Binary(SuperOp::And, RefId::Temp(0), RefId::Class(x)),
                                                    ]));
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                            // Wave 93 Rule 268: `m & ((u & m) ^ v) = m & (u ^ v)`.
                            ENode::Op { op: SuperOp::Xor, args: ya, .. } => {
                                let (y0, y1) = (self.find_const(ya[0]), self.find_const(ya[1]));
                                for (p, q) in [(y0, y1), (y1, y0)] {
                                    for pn in self.nodes_of(p) {
                                        if let ENode::Op { op: SuperOp::And, args: pa, .. } = *pn {
                                            let (p0, p1) = (self.find_const(pa[0]), self.find_const(pa[1]));
                                            if p0 == x {
                                                self.emit(268, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                    BuildStep::Binary(SuperOp::Xor, RefId::Class(p1), RefId::Class(q)),
                                                    BuildStep::Binary(SuperOp::And, RefId::Temp(0), RefId::Class(x)),
                                                ]));
                                            } else if p1 == x {
                                                self.emit(268, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                    BuildStep::Binary(SuperOp::Xor, RefId::Class(p0), RefId::Class(q)),
                                                    BuildStep::Binary(SuperOp::And, RefId::Temp(0), RefId::Class(x)),
                                                ]));
                                            }
                                        }
                                    }
                                }
                            }
                            // x & Orn(z, x) = x & z
                            ENode::Op { op: SuperOp::Orn, args: ya, .. } if self.find_const(ya[1]) == x => {
                                self.emit(104, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::And, x, self.find_const(ya[0]))));
                            }
                            // x & Bic(p, q) = Bic(x & p, q)
                            ENode::Op { op: SuperOp::Bic, args: ya, .. } => {
                                let p = self.find_const(ya[0]);
                                let q = self.find_const(ya[1]);
                                if q == x {
                                    self.emit(101, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                                }
                                let _ = p;
                            }
                            // Shifted ALU: x & (z << s) = AndLsl(x, z, s) etc.
                            ENode::Op { op: SuperOp::ShlImm, args: ya, imm: s, .. } => {
                                self.emit(168, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::AndLsl, x, self.find_const(ya[0]), (s as u32 & sm) as u64)));
                            }
                            ENode::Op { op: SuperOp::LShrImm, args: ya, imm: s, .. } => {
                                self.emit(169, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::AndLsr, x, self.find_const(ya[0]), (s as u32 & sm) as u64)));
                            }
                            ENode::Op { op: SuperOp::AShrImm, args: ya, imm: s, .. } => {
                                self.emit(170, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::AndAsr, x, self.find_const(ya[0]), (s as u32 & sm) as u64)));
                            }
                            // Associativity of And
                            ENode::Op { op: SuperOp::And, args: ya, .. } if cfg.enable_reassoc => {
                                let y0 = self.find_const(ya[0]);
                                let y1 = self.find_const(ya[1]);
                                if y0 == x || y1 == x {
                                    self.emit(105, iter, cfg, hits, out, cid, Action::UnionClass(y));
                                }
                            }
                            // Bit-tricks:
                            // - Even `x`: `x & (x + 1) == x`!
                            // - Isolate-lowest-bit `y = x & -x`: `y & -y == y`, `y & (y - 1) == 0`!
                            ENode::Op { op: SuperOp::AddImm, args: ya, imm: 1, .. }
                                if self.find_const(ya[0]) == x && (self.class_data(x).known_zeros & 1) == 1 =>
                            {
                                self.emit(235, iter, cfg, hits, out, cid, Action::UnionClass(x));
                            }
                            ENode::Op { op: SuperOp::Neg, args: ya, .. } if self.find_const(ya[0]) == x => {
                                for xn in self.nodes_of(x) {
                                    if let ENode::Op { op: SuperOp::And, args: xa, .. } = *xn {
                                        let (x0, x1) = (self.find_const(xa[0]), self.find_const(xa[1]));
                                        let is_iso = self.nodes_of(x1).iter().any(|n| matches!(*n, ENode::Op { op: SuperOp::Neg, args: na, .. } if self.find_const(na[0]) == x0))
                                            || self.nodes_of(x0).iter().any(|n| matches!(*n, ENode::Op { op: SuperOp::Neg, args: na, .. } if self.find_const(na[0]) == x1));
                                        if is_iso {
                                            self.emit(235, iter, cfg, hits, out, cid, Action::UnionClass(x));
                                        }
                                    }
                                }
                            }
                            ENode::Op { op: SuperOp::SubImm, args: ya, imm: 1, .. } if self.find_const(ya[0]) == x => {
                                for xn in self.nodes_of(x) {
                                    if let ENode::Op { op: SuperOp::And, args: xa, .. } = *xn {
                                        let (x0, x1) = (self.find_const(xa[0]), self.find_const(xa[1]));
                                        let is_iso = self.nodes_of(x1).iter().any(|n| matches!(*n, ENode::Op { op: SuperOp::Neg, args: na, .. } if self.find_const(na[0]) == x0))
                                            || self.nodes_of(x0).iter().any(|n| matches!(*n, ENode::Op { op: SuperOp::Neg, args: na, .. } if self.find_const(na[0]) == x1));
                                        if is_iso {
                                            self.emit(235, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                // Wave 81: `(a == 0) & (b == 0) -> (a | b) == 0` AND Compound Range Checks
                // (`(x >= lo) & (x < hi) -> (x - lo) <u (hi - lo)`, `(x >= lo) & (x <= hi) -> (x - lo) <=u (hi - lo)`
                // for BOTH unsigned AND signed bounds — HUGE in Rust parsers, UTF-8, `rustc_lexer`, `concorde-lex`!)
                for (l, r) in [(a, b), (b, a)] {
                    for ln in self.nodes_of(l) {
                        for rn in self.nodes_of(r) {
                            match (*ln, *rn) {
                                (
                                    ENode::Op { op: SuperOp::ICmpEq0, args: la, .. },
                                    ENode::Op { op: SuperOp::ICmpEq0, args: ra, .. },
                                ) => {
                                    self.emit(236, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                        BuildStep::Binary(SuperOp::Or, RefId::Class(self.find_const(la[0])), RefId::Class(self.find_const(ra[0]))),
                                        BuildStep::Unary(SuperOp::ICmpEq0, RefId::Temp(0)),
                                    ]));
                                }
                                // Unsigned `(lo <=u x) & (x <u hi)` -> `(x - lo) <u (hi - lo)`
                                (
                                    ENode::Op { op: SuperOp::ICmpULe, args: la, .. },
                                    ENode::Op { op: SuperOp::ICmpULt, args: ra, .. },
                                ) => {
                                    let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                    let (r0, r1) = (self.find_const(ra[0]), self.find_const(ra[1]));
                                    if l1 == r0
                                        && let (Some(lo), Some(hi)) = (self.const_u64(l0), self.const_u64(r1))
                                    {
                                        if lo >= hi {
                                            self.emit(237, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                                        } else {
                                            let diff = (hi - lo) & mask;
                                            self.emit(237, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                BuildStep::UnaryImm(SuperOp::SubImm, RefId::Class(r0), lo),
                                                BuildStep::Const(diff),
                                                BuildStep::Binary(SuperOp::ICmpULt, RefId::Temp(0), RefId::Temp(1)),
                                            ]));
                                        }
                                    }
                                }
                                // Unsigned `(lo <=u x) & (x <=u hi)` -> `(x - lo) <=u (hi - lo)`
                                (
                                    ENode::Op { op: SuperOp::ICmpULe, args: la, .. },
                                    ENode::Op { op: SuperOp::ICmpULe, args: ra, .. },
                                ) => {
                                    let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                    let (r0, r1) = (self.find_const(ra[0]), self.find_const(ra[1]));
                                    if l1 == r0
                                        && let (Some(lo), Some(hi)) = (self.const_u64(l0), self.const_u64(r1))
                                    {
                                        if lo > hi {
                                            self.emit(237, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                                        } else if lo == hi {
                                            self.emit(237, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpEq, r0, l0)));
                                        } else if hi - lo == mask {
                                            self.emit(237, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(1)));
                                        } else {
                                            let diff = (hi - lo) & mask;
                                            self.emit(237, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                BuildStep::UnaryImm(SuperOp::SubImm, RefId::Class(r0), lo),
                                                BuildStep::Const(diff),
                                                BuildStep::Binary(SuperOp::ICmpULe, RefId::Temp(0), RefId::Temp(1)),
                                            ]));
                                        }
                                    }
                                }
                                // Unsigned `(lo <u x) & (x <u hi)` -> `(x - (lo + 1)) <u (hi - lo - 1)`
                                (
                                    ENode::Op { op: SuperOp::ICmpULt, args: la, .. },
                                    ENode::Op { op: SuperOp::ICmpULt, args: ra, .. },
                                ) => {
                                    let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                    let (r0, r1) = (self.find_const(ra[0]), self.find_const(ra[1]));
                                    if l1 == r0
                                        && let (Some(lo), Some(hi)) = (self.const_u64(l0), self.const_u64(r1))
                                    {
                                        if lo >= hi || hi - lo <= 1 {
                                            self.emit(237, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                                        } else {
                                            let lo1 = (lo + 1) & mask;
                                            let diff = (hi - lo - 1) & mask;
                                            self.emit(237, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                BuildStep::UnaryImm(SuperOp::SubImm, RefId::Class(r0), lo1),
                                                BuildStep::Const(diff),
                                                BuildStep::Binary(SuperOp::ICmpULt, RefId::Temp(0), RefId::Temp(1)),
                                            ]));
                                        }
                                    }
                                }
                                // Unsigned `(lo <u x) & (x <=u hi)` -> `(x - (lo + 1)) <=u (hi - lo - 1)`
                                (
                                    ENode::Op { op: SuperOp::ICmpULt, args: la, .. },
                                    ENode::Op { op: SuperOp::ICmpULe, args: ra, .. },
                                ) => {
                                    let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                    let (r0, r1) = (self.find_const(ra[0]), self.find_const(ra[1]));
                                    if l1 == r0
                                        && let (Some(lo), Some(hi)) = (self.const_u64(l0), self.const_u64(r1))
                                    {
                                        if lo >= hi {
                                            self.emit(237, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                                        } else {
                                            let lo1 = (lo + 1) & mask;
                                            let diff = (hi - lo - 1) & mask;
                                            self.emit(237, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                BuildStep::UnaryImm(SuperOp::SubImm, RefId::Class(r0), lo1),
                                                BuildStep::Const(diff),
                                                BuildStep::Binary(SuperOp::ICmpULe, RefId::Temp(0), RefId::Temp(1)),
                                            ]));
                                        }
                                    }
                                }
                                // Signed `(lo <=s x) & (x <s hi)` -> `(x - lo) <u ((hi - lo) & mask)`!
                                (
                                    ENode::Op { op: SuperOp::ICmpSLe, args: la, .. },
                                    ENode::Op { op: SuperOp::ICmpSLt, args: ra, .. },
                                ) => {
                                    let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                    let (r0, r1) = (self.find_const(ra[0]), self.find_const(ra[1]));
                                    if l1 == r0
                                        && let (Some(lo), Some(hi)) = (self.const_u64(l0), self.const_u64(r1))
                                    {
                                        let (s_lo, s_hi) = (ty.sext_i64(lo), ty.sext_i64(hi));
                                        if s_lo >= s_hi {
                                            self.emit(237, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                                        } else {
                                            let diff = hi.wrapping_sub(lo) & mask;
                                            self.emit(237, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                BuildStep::UnaryImm(SuperOp::SubImm, RefId::Class(r0), lo),
                                                BuildStep::Const(diff),
                                                BuildStep::Binary(SuperOp::ICmpULt, RefId::Temp(0), RefId::Temp(1)),
                                            ]));
                                        }
                                    }
                                }
                                // Signed `(lo <=s x) & (x <=s hi)` -> `(x - lo) <=u ((hi - lo) & mask)`!
                                (
                                    ENode::Op { op: SuperOp::ICmpSLe, args: la, .. },
                                    ENode::Op { op: SuperOp::ICmpSLe, args: ra, .. },
                                ) => {
                                    let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                    let (r0, r1) = (self.find_const(ra[0]), self.find_const(ra[1]));
                                    if l1 == r0
                                        && let (Some(lo), Some(hi)) = (self.const_u64(l0), self.const_u64(r1))
                                    {
                                        let (s_lo, s_hi) = (ty.sext_i64(lo), ty.sext_i64(hi));
                                        if s_lo > s_hi {
                                            self.emit(237, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                                        } else if s_lo == s_hi {
                                            self.emit(237, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpEq, r0, l0)));
                                        } else {
                                            let diff = hi.wrapping_sub(lo) & mask;
                                            if diff == mask {
                                                self.emit(237, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(1)));
                                            } else {
                                                self.emit(237, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                    BuildStep::UnaryImm(SuperOp::SubImm, RefId::Class(r0), lo),
                                                    BuildStep::Const(diff),
                                                    BuildStep::Binary(SuperOp::ICmpULe, RefId::Temp(0), RefId::Temp(1)),
                                                ]));
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            SuperOp::AndImm => {
                let k = imm & mask;
                for an in self.nodes_of(a) {
                    match *an {
                        // `(x & m1) & m2 = x & (m1 & m2)`
                        ENode::Op { op: SuperOp::AndImm, args: aa, imm: m1, .. } => {
                            self.emit(106, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AndImm, self.find_const(aa[0]), (m1 & k) & mask)));
                        }
                        // `Ubfx(x, lsb, fw) & ((1 << w2) - 1) -> Ubfx(x, lsb, min(fw, w2))` (eliminates redundant post-mask!).
                        ENode::Op { op: SuperOp::Ubfx, args: aa, imm: bf, .. } => {
                            let lsb = ((bf & 63) as u32).min(bits - 1);
                            let fw = (((bf >> 8) & 63) as u32).clamp(1, bits - lsb);
                            if let Some(w2) = low_mask_width(k, bits) {
                                if w2 >= fw {
                                    self.emit(256, iter, cfg, hits, out, cid, Action::UnionClass(a));
                                } else if w2 >= 1 {
                                    self.emit(256, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Ubfx, self.find_const(aa[0]), lsb, w2)));
                                }
                            }
                        }
                        // `(x >>u lsb) & ((1<<w)-1) = Ubfx(x, lsb, w)` (or plain `LShrImm(x, lsb)` when `k` covers all top bits,
                        // e.g. SwissTable `h2 = (h >> 57) & 0x7f -> h >> 57`!).
                        ENode::Op { op: SuperOp::LShrImm, args: aa, imm: lsb_raw, .. } => {
                            let lsb = (lsb_raw as u32) & sm;
                            let top_avail = (mask >> lsb) & mask;
                            if (k & top_avail) == top_avail {
                                self.emit(255, iter, cfg, hits, out, cid, Action::UnionClass(a));
                            } else if let Some(w) = low_mask_width(k, bits)
                                && w <= 63
                                && lsb + w <= bits
                            {
                                self.emit(175, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Ubfx, self.find_const(aa[0]), lsb, w)));
                            }
                        }
                        // `(x | m1) & m2` when `(m1 & m2) == 0` -> `x & m2`
                        ENode::Op { op: SuperOp::OrImm, args: aa, imm: m1, .. } if (m1 & k) == 0 => {
                            self.emit(107, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AndImm, self.find_const(aa[0]), k)));
                        }
                        // `(x | y) & k` when `y` has all bits in `k` known zero -> `x & k`,
                        // PLUS SwissTable SWAR dead-3-insn identity (`#2096` `#2 intern_ty`!):
                        // When `u` only has bits in `M80 = 0x8080..` (e.g. `u = ctrl & M80`),
                        // `t1 = u - (u >>u 7)` has EVERY byte `0x7F` or `0x00` (`t1 & M80 == 0`), so:
                        // `((u | (u - (u >>u 7))) & M80) == u` (same for `Xor`) — kills 3 insns in every hashbrown probe!
                        ENode::Op { op: SuperOp::Or | SuperOp::Xor, args: aa, .. } => {
                            let a0 = self.find_const(aa[0]);
                            let a1 = self.find_const(aa[1]);
                            if (self.class_data(a1).known_zeros & k) == k {
                                self.emit(108, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AndImm, a0, k)));
                            } else if (self.class_data(a0).known_zeros & k) == k {
                                self.emit(108, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AndImm, a1, k)));
                            }
                            let m80 = 0x8080_8080_8080_8080u64 & mask;
                            if bits >= 8 && (k & !m80) == 0 && k != 0 {
                                for (u, sub_c) in [(a0, a1), (a1, a0)] {
                                    if ((self.class_data(u).known_zeros | m80) & mask) != mask {
                                        continue;
                                    }
                                    let is_swar_sub = self.nodes_of(sub_c).iter().any(|sn| match *sn {
                                        ENode::Op { op: SuperOp::SubLsr, args: sa, imm: s_raw, .. } => {
                                            ((s_raw as u32) & sm) == 7
                                                && self.find_const(sa[0]) == u
                                                && self.find_const(sa[1]) == u
                                        }
                                        ENode::Op { op: SuperOp::Sub, args: sa, .. }
                                            if self.find_const(sa[0]) == u =>
                                        {
                                            let rhs = self.find_const(sa[1]);
                                            self.nodes_of(rhs).iter().any(|rn| {
                                                matches!(
                                                    *rn,
                                                    ENode::Op { op: SuperOp::LShrImm, args: ra, imm: s_raw, .. }
                                                        if ((s_raw as u32) & sm) == 7 && self.find_const(ra[0]) == u
                                                )
                                            })
                                        }
                                        _ => false,
                                    });
                                    if is_swar_sub {
                                        if k == m80 {
                                            self.emit(255, iter, cfg, hits, out, cid, Action::UnionClass(u));
                                        } else {
                                            self.emit(255, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AndImm, u, k)));
                                        }
                                    }
                                }
                            }
                        }
                        // Power-of-2 align-up idempotence & absorption + Wave 93 Rule 268 modular `bucket_mask`:
                        ENode::Op { op: SuperOp::AddImm, args: aa, imm: c_raw, .. } if k != 0 => {
                            let lo = (!k) & mask;
                            let c = c_raw & mask;
                            let u = self.find_const(aa[0]);
                            if lo != 0 && lo < mask && (lo + 1).is_power_of_two() && c <= lo {
                                if (self.class_data(u).known_zeros & lo) == lo {
                                    self.emit(222, iter, cfg, hits, out, cid, Action::UnionClass(u));
                                }
                            }
                            if low_mask_width(k, bits).is_some() {
                                for xn in self.nodes_of(u) {
                                    if let ENode::Op { op: SuperOp::AndImm, args: xa, imm: k2, .. } = *xn
                                        && (k2 & k) == k
                                    {
                                        self.emit(268, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::UnaryImm(SuperOp::AddImm, RefId::Class(self.find_const(xa[0])), c),
                                            BuildStep::UnaryImm(SuperOp::AndImm, RefId::Temp(0), k),
                                        ]));
                                    }
                                }
                            }
                        }
                        // Demanded-bits through Add/Sub + Wave 93 Rule 268 modular `bucket_mask` on Add/Sub/Mul:
                        ENode::Op { op: bop @ (SuperOp::Add | SuperOp::Sub | SuperOp::Mul), args: aa, .. } if k != 0 => {
                            let a0 = self.find_const(aa[0]);
                            let a1 = self.find_const(aa[1]);
                            if matches!(bop, SuperOp::Add | SuperOp::Sub) {
                                let hi = 64 - k.leading_zeros();
                                let low_m = if hi >= 64 { u64::MAX } else { (1u64 << hi) - 1 };
                                if (self.class_data(a1).known_zeros & low_m) == low_m {
                                    self.emit(108, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AndImm, a0, k)));
                                } else if bop == SuperOp::Add
                                    && (self.class_data(a0).known_zeros & low_m) == low_m
                                {
                                    self.emit(108, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AndImm, a1, k)));
                                }
                            }
                            if low_mask_width(k, bits).is_some() {
                                for xn in self.nodes_of(a0) {
                                    if let ENode::Op { op: SuperOp::AndImm, args: xa, imm: k2, .. } = *xn
                                        && (k2 & k) == k
                                    {
                                        self.emit(268, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::Binary(bop, RefId::Class(self.find_const(xa[0])), RefId::Class(a1)),
                                            BuildStep::UnaryImm(SuperOp::AndImm, RefId::Temp(0), k),
                                        ]));
                                    }
                                }
                                for yn in self.nodes_of(a1) {
                                    if let ENode::Op { op: SuperOp::AndImm, args: ya, imm: k2, .. } = *yn
                                        && (k2 & k) == k
                                    {
                                        self.emit(268, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::Binary(bop, RefId::Class(a0), RefId::Class(self.find_const(ya[0]))),
                                            BuildStep::UnaryImm(SuperOp::AndImm, RefId::Temp(0), k),
                                        ]));
                                    }
                                }
                            }
                        }
                        // Demanded-bits through shifted ALU: `AddLsl/SubLsl/OrLsl/XorLsl(x, y, s) & k == x & k` when `k < (1 << s)`!
                        ENode::Op {
                            op: SuperOp::AddLsl | SuperOp::SubLsl | SuperOp::OrLsl | SuperOp::XorLsl,
                            args: aa,
                            imm: s_raw,
                            ..
                        } if k != 0 => {
                            let s = (s_raw as u32) & sm;
                            if s > 0 && (k >> s) == 0 {
                                self.emit(108, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AndImm, self.find_const(aa[0]), k)));
                            }
                        }
                        _ => {}
                    }
                }
            }
            SuperOp::Or => {
                if a == b {
                    self.emit(109, iter, cfg, hits, out, cid, Action::UnionClass(a));
                }
                for (x, y) in [(a, b), (b, a)] {
                    for yn in self.nodes_of(y) {
                        match *yn {
                            // x | !z = Orn(x, z); x | !x = -1
                            ENode::Op { op: SuperOp::Not, args: ya, .. } => {
                                let z = self.find_const(ya[0]);
                                if z == x {
                                    self.emit(110, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(mask)));
                                } else {
                                    self.emit(111, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Orn, x, z)));
                                }
                            }
                            // Absorption: x | (x & z) = x; x | (!x & z) = x | z
                            ENode::Op { op: SuperOp::And, args: ya, .. } => {
                                let y0 = self.find_const(ya[0]);
                                let y1 = self.find_const(ya[1]);
                                if y0 == x || y1 == x {
                                    self.emit(117, iter, cfg, hits, out, cid, Action::UnionClass(x));
                                }
                            }
                            // x | Bic(z, x) = x | z
                            ENode::Op { op: SuperOp::Bic, args: ya, .. } if self.find_const(ya[1]) == x => {
                                self.emit(118, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Or, x, self.find_const(ya[0]))));
                            }
                            // Shifted ALU: x | (z << s) = OrLsl(x, z, s) etc.
                            ENode::Op { op: SuperOp::ShlImm, args: ya, imm: s, .. } => {
                                self.emit(171, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::OrLsl, x, self.find_const(ya[0]), (s as u32 & sm) as u64)));
                            }
                            ENode::Op { op: SuperOp::LShrImm, args: ya, imm: s, .. } => {
                                self.emit(172, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::OrLsr, x, self.find_const(ya[0]), (s as u32 & sm) as u64)));
                            }
                            ENode::Op { op: SuperOp::AShrImm, args: ya, imm: s, .. } => {
                                self.emit(173, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::OrAsr, x, self.find_const(ya[0]), (s as u32 & sm) as u64)));
                            }
                            // Odd `x`: `x | (x - 1) == x` (so `((x | (x - 1)) + 1) -> x + 1`)!
                            ENode::Op { op: SuperOp::SubImm, args: ya, imm: 1, .. }
                                if self.find_const(ya[0]) == x && (self.class_data(x).known_ones & 1) == 1 =>
                            {
                                self.emit(235, iter, cfg, hits, out, cid, Action::UnionClass(x));
                            }
                            ENode::Op { op: SuperOp::Or, args: ya, .. } => {
                                let y0 = self.find_const(ya[0]);
                                let y1 = self.find_const(ya[1]);
                                if y0 == x || y1 == x {
                                    self.emit(119, iter, cfg, hits, out, cid, Action::UnionClass(y));
                                }
                            }
                            _ => {}
                        }
                    }
                }
                // Rotate & EXTR fusion: `(x << k) | (x >>u (bits - k)) = RorImm(x, bits - k)`
                // and `(p << (bits - s)) | (q >>u s) = Extr(p, q, s)`!
                // Plus consensus: `(p & q) | (p & !q) = p` and BFI fusion!
                // Plus branchless mux: `(a & Neg(c)) | (b & !Neg(c)) = CSel(c, a, b)`!
                for (l, r) in [(a, b), (b, a)] {
                    for ln in self.nodes_of(l) {
                        for rn in self.nodes_of(r) {
                            match (*ln, *rn) {
                                (
                                    ENode::Op { op: SuperOp::ShlImm, args: la, imm: s1, .. },
                                    ENode::Op { op: SuperOp::LShrImm, args: ra, imm: s2, .. },
                                ) => {
                                    let sl = (s1 as u32) & sm;
                                    let sr = (s2 as u32) & sm;
                                    if sl > 0 && sr > 0 && sl + sr == bits {
                                        let p = self.find_const(la[0]);
                                        let q = self.find_const(ra[0]);
                                        if p == q {
                                            self.emit(120, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::RorImm, p, sr as u64)));
                                        } else {
                                            self.emit(121, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::Extr, p, q, sr as u64)));
                                        }
                                    }
                                }
                                // BFI fusion: `(dst & !(fmask << lsb)) | ((src & fmask) << lsb)` -> `Bfi(dst, src, lsb, w)`!
                                (
                                    ENode::Op { op: SuperOp::AndImm, args: la, imm: clear_m, .. },
                                    ENode::Op { op: SuperOp::ShlImm, args: ra, imm: lsb_raw, .. },
                                ) => {
                                    let lsb = (lsb_raw as u32) & sm;
                                    let cleared = (!clear_m) & mask;
                                    if cleared != 0 && cleared.trailing_zeros() == lsb {
                                        let shifted = cleared >> lsb;
                                        if let Some(w) = low_mask_width(shifted, bits)
                                            && w <= 63
                                            && lsb + w <= bits
                                        {
                                            let dst = self.find_const(la[0]);
                                            let src_masked = self.find_const(ra[0]);
                                            // If `src_masked` is `src & shifted` (or already fits in `w` bits), fuse to `Bfi`!
                                            if (self.class_data(src_masked).known_zeros & (!shifted & mask)) == (!shifted & mask) {
                                                self.emit(176, iter, cfg, hits, out, cid, Action::AddNode(ENode::bfi(dst, src_masked, lsb, w)));
                                            }
                                            for sn in self.nodes_of(src_masked) {
                                                if let ENode::Op { op: SuperOp::AndImm, args: sa, imm: fm, .. } = *sn
                                                    && (fm & mask) == shifted
                                                {
                                                    self.emit(176, iter, cfg, hits, out, cid, Action::AddNode(ENode::bfi(dst, self.find_const(sa[0]), lsb, w)));
                                                }
                                            }
                                        }
                                    }
                                }
                                // Distributivity & same-base mask union:
                                // `(x & m1) | (x & m2) = x & (m1 | m2)` (catches `(x & !(k-1)) | (x & (k-1)) -> x`!)
                                // `(x & m) | (y & m) = (x | y) & m`
                                (
                                    ENode::Op { op: SuperOp::AndImm, args: la, imm: m1, .. },
                                    ENode::Op { op: SuperOp::AndImm, args: ra, imm: m2, .. },
                                ) => {
                                    let l0 = self.find_const(la[0]);
                                    let r0 = self.find_const(ra[0]);
                                    if l0 == r0 {
                                        let comb = (m1 | m2) & mask;
                                        if comb == mask {
                                            self.emit(223, iter, cfg, hits, out, cid, Action::UnionClass(l0));
                                        } else {
                                            self.emit(
                                                223,
                                                iter,
                                                cfg,
                                                hits,
                                                out,
                                                cid,
                                                Action::AddNode(ENode::unary_imm(SuperOp::AndImm, l0, comb)),
                                            );
                                        }
                                    } else if (m1 & mask) == (m2 & mask) {
                                        self.emit(122, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::Binary(SuperOp::Or, RefId::Class(l0), RefId::Class(r0)),
                                            BuildStep::UnaryImm(SuperOp::AndImm, RefId::Temp(0), m1 & mask),
                                        ]));
                                    }
                                }
                                // Consensus: `(p & q) | Bic(p, q) = p`
                                (
                                    ENode::Op { op: SuperOp::And, args: la, .. },
                                    ENode::Op { op: SuperOp::Bic, args: ra, .. },
                                ) => {
                                    let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                    let (r0, r1) = (self.find_const(ra[0]), self.find_const(ra[1]));
                                    if (l0 == r0 && l1 == r1) || (l1 == r0 && l0 == r1) {
                                        self.emit(123, iter, cfg, hits, out, cid, Action::UnionClass(r0));
                                    }
                                    // Branchless mux: `(t & mask) | Bic(f, mask)` where `mask = Neg(bool_cond)` -> `CSel(bool_cond, t, f)`!
                                    if l1 == r1 {
                                        for mn in self.nodes_of(l1) {
                                            if let ENode::Op { op: SuperOp::Neg, args: ma, .. } = *mn {
                                                let cond = self.find_const(ma[0]);
                                                if self.class_data(cond).is_boolean() {
                                                    self.emit(148, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::CSel, cond, l0, r0)));
                                                }
                                            }
                                        }
                                    } else if l0 == r1 {
                                        for mn in self.nodes_of(l0) {
                                            if let ENode::Op { op: SuperOp::Neg, args: ma, .. } = *mn {
                                                let cond = self.find_const(ma[0]);
                                                if self.class_data(cond).is_boolean() {
                                                    self.emit(148, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::CSel, cond, l1, r0)));
                                                }
                                            }
                                        }
                                    }
                                }
                                // Wave 81: Disjunctive out-of-range checks `(x < lo) | (x >= hi) -> (x - lo) >=u (hi - lo)`!
                                (
                                    ENode::Op { op: SuperOp::ICmpULt, args: la, .. },
                                    ENode::Op { op: SuperOp::ICmpULe, args: ra, .. },
                                ) => {
                                    let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                    let (r0, r1) = (self.find_const(ra[0]), self.find_const(ra[1]));
                                    if l0 == r1
                                        && let (Some(lo), Some(hi)) = (self.const_u64(l1), self.const_u64(r0))
                                    {
                                        if lo >= hi {
                                            self.emit(237, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(1)));
                                        } else {
                                            let diff = (hi - lo) & mask;
                                            self.emit(237, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                BuildStep::UnaryImm(SuperOp::SubImm, RefId::Class(l0), lo),
                                                BuildStep::Const(diff),
                                                BuildStep::Binary(SuperOp::ICmpULe, RefId::Temp(1), RefId::Temp(0)),
                                            ]));
                                        }
                                    }
                                }
                                (
                                    ENode::Op { op: SuperOp::ICmpULt, args: la, .. },
                                    ENode::Op { op: SuperOp::ICmpULt, args: ra, .. },
                                ) => {
                                    let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                    let (r0, r1) = (self.find_const(ra[0]), self.find_const(ra[1]));
                                    if l0 == r1
                                        && let (Some(lo), Some(hi)) = (self.const_u64(l1), self.const_u64(r0))
                                    {
                                        if lo > hi {
                                            self.emit(237, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(1)));
                                        } else if hi - lo == mask {
                                            self.emit(237, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                                        } else {
                                            let diff = (hi - lo) & mask;
                                            self.emit(237, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                BuildStep::UnaryImm(SuperOp::SubImm, RefId::Class(l0), lo),
                                                BuildStep::Const(diff),
                                                BuildStep::Binary(SuperOp::ICmpULt, RefId::Temp(1), RefId::Temp(0)),
                                            ]));
                                        }
                                    }
                                }
                                (
                                    ENode::Op { op: SuperOp::ICmpSLt, args: la, .. },
                                    ENode::Op { op: SuperOp::ICmpSLe, args: ra, .. },
                                ) => {
                                    let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                    let (r0, r1) = (self.find_const(ra[0]), self.find_const(ra[1]));
                                    if l0 == r1
                                        && let (Some(lo), Some(hi)) = (self.const_u64(l1), self.const_u64(r0))
                                    {
                                        let (s_lo, s_hi) = (ty.sext_i64(lo), ty.sext_i64(hi));
                                        if s_lo >= s_hi {
                                            self.emit(237, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(1)));
                                        } else {
                                            let diff = hi.wrapping_sub(lo) & mask;
                                            self.emit(237, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                BuildStep::UnaryImm(SuperOp::SubImm, RefId::Class(l0), lo),
                                                BuildStep::Const(diff),
                                                BuildStep::Binary(SuperOp::ICmpULe, RefId::Temp(1), RefId::Temp(0)),
                                            ]));
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            SuperOp::OrImm => {
                let k = imm & mask;
                for an in self.nodes_of(a) {
                    if let ENode::Op { op: SuperOp::OrImm, args: aa, imm: m1, .. } = *an {
                        self.emit(124, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::OrImm, self.find_const(aa[0]), (m1 | k) & mask)));
                    }
                }
            }
            SuperOp::Xor => {
                if a == b {
                    self.emit(125, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                }
                for (x, y) in [(a, b), (b, a)] {
                    for yn in self.nodes_of(y) {
                        match *yn {
                            // x ^ !z = Eon(x, z); x ^ !x = -1
                            ENode::Op { op: SuperOp::Not, args: ya, .. } => {
                                let z = self.find_const(ya[0]);
                                if z == x {
                                    self.emit(126, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(mask)));
                                } else {
                                    self.emit(127, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Eon, x, z)));
                                }
                            }
                            // (z ^ x) ^ x = z
                            ENode::Op { op: SuperOp::Xor, args: ya, .. } => {
                                let y0 = self.find_const(ya[0]);
                                let y1 = self.find_const(ya[1]);
                                if y0 == x {
                                    self.emit(128, iter, cfg, hits, out, cid, Action::UnionClass(y1));
                                } else if y1 == x {
                                    self.emit(128, iter, cfg, hits, out, cid, Action::UnionClass(y0));
                                }
                            }
                            // (x & z) ^ x = Bic(x, z); (x | z) ^ x = Bic(z, x)
                            // Plus bit-tricks: `x ^ (x & (x - 1)) -> x & -x` and `x ^ (x & -x) -> x & (x - 1)`!
                            ENode::Op { op: SuperOp::And, args: ya, .. } => {
                                let y0 = self.find_const(ya[0]);
                                let y1 = self.find_const(ya[1]);
                                if y0 == x {
                                    self.emit(129, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Bic, x, y1)));
                                    for yn1 in self.nodes_of(y1) {
                                        match *yn1 {
                                            ENode::Op { op: SuperOp::SubImm, args: za, imm: 1, .. } if self.find_const(za[0]) == x => {
                                                self.emit(235, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                    BuildStep::Unary(SuperOp::Neg, RefId::Class(x)),
                                                    BuildStep::Binary(SuperOp::And, RefId::Class(x), RefId::Temp(0)),
                                                ]));
                                            }
                                            ENode::Op { op: SuperOp::Neg, args: za, .. } if self.find_const(za[0]) == x => {
                                                self.emit(235, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                    BuildStep::UnaryImm(SuperOp::SubImm, RefId::Class(x), 1),
                                                    BuildStep::Binary(SuperOp::And, RefId::Class(x), RefId::Temp(0)),
                                                ]));
                                            }
                                            _ => {}
                                        }
                                    }
                                } else if y1 == x {
                                    self.emit(129, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Bic, x, y0)));
                                    for yn0 in self.nodes_of(y0) {
                                        match *yn0 {
                                            ENode::Op { op: SuperOp::SubImm, args: za, imm: 1, .. } if self.find_const(za[0]) == x => {
                                                self.emit(235, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                    BuildStep::Unary(SuperOp::Neg, RefId::Class(x)),
                                                    BuildStep::Binary(SuperOp::And, RefId::Class(x), RefId::Temp(0)),
                                                ]));
                                            }
                                            ENode::Op { op: SuperOp::Neg, args: za, .. } if self.find_const(za[0]) == x => {
                                                self.emit(235, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                    BuildStep::UnaryImm(SuperOp::SubImm, RefId::Class(x), 1),
                                                    BuildStep::Binary(SuperOp::And, RefId::Class(x), RefId::Temp(0)),
                                                ]));
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                                // Branchless mask-mux collapse: `x ^ ((t ^ x) & Neg(bool_cond))` -> `CSel(bool_cond, t, x)`!
                                for (xor_c, mask_c) in [(y0, y1), (y1, y0)] {
                                    for mn in self.nodes_of(mask_c) {
                                        if let ENode::Op { op: SuperOp::Neg, args: ma, .. } = *mn {
                                            let cond = self.find_const(ma[0]);
                                            if self.class_data(cond).is_boolean() {
                                                for xn in self.nodes_of(xor_c) {
                                                    if let ENode::Op { op: SuperOp::Xor, args: xa, .. } = *xn {
                                                        let x0 = self.find_const(xa[0]);
                                                        let x1 = self.find_const(xa[1]);
                                                        if x0 == x {
                                                            self.emit(149, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::CSel, cond, x1, x)));
                                                        } else if x1 == x {
                                                            self.emit(149, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::CSel, cond, x0, x)));
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            ENode::Op { op: SuperOp::Or, args: ya, .. } => {
                                let y0 = self.find_const(ya[0]);
                                let y1 = self.find_const(ya[1]);
                                if y0 == x {
                                    self.emit(130, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Bic, y1, x)));
                                } else if y1 == x {
                                    self.emit(130, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Bic, y0, x)));
                                }
                            }
                            // Branchless Abs alt form: `(x + m) ^ m` where `m = x >>s (bits - 1)` -> `Abs(x)`!
                            ENode::Op { op: SuperOp::AShrImm, args: ya, imm: s, .. }
                                if (s as u32 & sm) == bits - 1 =>
                            {
                                let orig = self.find_const(ya[0]);
                                for xn in self.nodes_of(x) {
                                    if let ENode::Op { op: SuperOp::Add, args: xa, .. } = *xn {
                                        let x0 = self.find_const(xa[0]);
                                        let x1 = self.find_const(xa[1]);
                                        if (x0 == orig && x1 == y) || (x1 == orig && x0 == y) {
                                            self.emit(141, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Abs, orig)));
                                        }
                                    }
                                }
                            }
                            // Shifted ALU: x ^ (z << s) = XorLsl(x, z, s) etc.
                            ENode::Op { op: SuperOp::ShlImm, args: ya, imm: s, .. } => {
                                self.emit(174, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::XorLsl, x, self.find_const(ya[0]), (s as u32 & sm) as u64)));
                            }
                            ENode::Op { op: SuperOp::LShrImm, args: ya, imm: s, .. } => {
                                self.emit(174, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::XorLsr, x, self.find_const(ya[0]), (s as u32 & sm) as u64)));
                            }
                            ENode::Op { op: SuperOp::AShrImm, args: ya, imm: s, .. } => {
                                self.emit(174, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::XorAsr, x, self.find_const(ya[0]), (s as u32 & sm) as u64)));
                            }
                            _ => {}
                        }
                    }
                }
                // Rotate via Xor: `(x << sl) ^ (x >>u sr)` when `sl + sr == bits` -> `RorImm(x, sr)`!
                for (l, r) in [(a, b), (b, a)] {
                    for ln in self.nodes_of(l) {
                        for rn in self.nodes_of(r) {
                            if let (
                                ENode::Op { op: SuperOp::ShlImm, args: la, imm: s1, .. },
                                ENode::Op { op: SuperOp::LShrImm, args: ra, imm: s2, .. },
                            ) = (*ln, *rn)
                            {
                                let sl = (s1 as u32) & sm;
                                let sr = (s2 as u32) & sm;
                                if sl > 0 && sr > 0 && sl + sr == bits {
                                    let p = self.find_const(la[0]);
                                    let q = self.find_const(ra[0]);
                                    if p == q {
                                        self.emit(120, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::RorImm, p, sr as u64)));
                                    } else {
                                        self.emit(121, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::Extr, p, q, sr as u64)));
                                    }
                                }
                            } else if let (
                                ENode::Op { op: SuperOp::AndImm, args: la, imm: m1, .. },
                                ENode::Op { op: SuperOp::AndImm, args: ra, imm: m2, .. },
                            ) = (*ln, *rn)
                            {
                                let l0 = self.find_const(la[0]);
                                if l0 == self.find_const(ra[0]) {
                                    let comb = (m1 ^ m2) & mask;
                                    if comb == mask {
                                        self.emit(223, iter, cfg, hits, out, cid, Action::UnionClass(l0));
                                    } else {
                                        self.emit(
                                            223,
                                            iter,
                                            cfg,
                                            hits,
                                            out,
                                            cid,
                                            Action::AddNode(ENode::unary_imm(SuperOp::AndImm, l0, comb)),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            SuperOp::XorImm => {
                let k = imm & mask;
                for an in self.nodes_of(a) {
                    match *an {
                        ENode::Op { op: SuperOp::XorImm, args: aa, imm: m1, .. } => {
                            self.emit(131, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::XorImm, self.find_const(aa[0]), (m1 ^ k) & mask)));
                        }
                        // Boolean comparison inversion: `XorImm(ICmp*, 1)` -> opposite ICmp!
                        ENode::Op { op: SuperOp::ICmpEq, args: aa, .. } if k == 1 => {
                            self.emit(142, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpNe, self.find_const(aa[0]), self.find_const(aa[1]))));
                        }
                        ENode::Op { op: SuperOp::ICmpNe, args: aa, .. } if k == 1 => {
                            self.emit(142, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpEq, self.find_const(aa[0]), self.find_const(aa[1]))));
                        }
                        ENode::Op { op: SuperOp::ICmpULt, args: aa, .. } if k == 1 => {
                            self.emit(142, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpULe, self.find_const(aa[1]), self.find_const(aa[0]))));
                        }
                        ENode::Op { op: SuperOp::ICmpULe, args: aa, .. } if k == 1 => {
                            self.emit(142, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpULt, self.find_const(aa[1]), self.find_const(aa[0]))));
                        }
                        ENode::Op { op: SuperOp::ICmpSLt, args: aa, .. } if k == 1 => {
                            self.emit(142, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpSLe, self.find_const(aa[1]), self.find_const(aa[0]))));
                        }
                        ENode::Op { op: SuperOp::ICmpSLe, args: aa, .. } if k == 1 => {
                            self.emit(142, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpSLt, self.find_const(aa[1]), self.find_const(aa[0]))));
                        }
                        _ => {}
                    }
                }
            }
            SuperOp::Not => {
                for an in self.nodes_of(a) {
                    match *an {
                        // !!x = x
                        ENode::Op { op: SuperOp::Not, args: aa, .. } => {
                            self.emit(132, iter, cfg, hits, out, cid, Action::UnionClass(self.find_const(aa[0])));
                        }
                        // De Morgan: !(!x & !y) = x | y, !(!x | !y) = x & y, !(x ^ y) = Eon(x, y)
                        ENode::Op { op: SuperOp::And, args: aa, .. } => {
                            let (a0, a1) = (self.find_const(aa[0]), self.find_const(aa[1]));
                            for n0 in self.nodes_of(a0) {
                                if let ENode::Op { op: SuperOp::Not, args: p, .. } = *n0 {
                                    for n1 in self.nodes_of(a1) {
                                        if let ENode::Op { op: SuperOp::Not, args: q, .. } = *n1 {
                                            self.emit(133, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Or, self.find_const(p[0]), self.find_const(q[0]))));
                                        }
                                    }
                                }
                            }
                        }
                        ENode::Op { op: SuperOp::Or, args: aa, .. } => {
                            let (a0, a1) = (self.find_const(aa[0]), self.find_const(aa[1]));
                            for n0 in self.nodes_of(a0) {
                                if let ENode::Op { op: SuperOp::Not, args: p, .. } = *n0 {
                                    for n1 in self.nodes_of(a1) {
                                        if let ENode::Op { op: SuperOp::Not, args: q, .. } = *n1 {
                                            self.emit(133, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::And, self.find_const(p[0]), self.find_const(q[0]))));
                                        }
                                    }
                                }
                            }
                        }
                        ENode::Op { op: SuperOp::Xor, args: aa, .. } => {
                            self.emit(134, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Eon, self.find_const(aa[0]), self.find_const(aa[1]))));
                        }
                        ENode::Op { op: SuperOp::Bic, args: aa, .. } => {
                            // !(x & !y) = y | !x = Orn(y, x)
                            self.emit(134, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Orn, self.find_const(aa[1]), self.find_const(aa[0]))));
                        }
                        ENode::Op { op: SuperOp::Orn, args: aa, .. } => {
                            // !(x | !y) = y & !x = Bic(y, x)
                            self.emit(134, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Bic, self.find_const(aa[1]), self.find_const(aa[0]))));
                        }
                        ENode::Op { op: SuperOp::Eon, args: aa, .. } => {
                            self.emit(134, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Xor, self.find_const(aa[0]), self.find_const(aa[1]))));
                        }
                        // !(-x) = x - 1
                        ENode::Op { op: SuperOp::Neg, args: aa, .. } => {
                            self.emit(135, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::SubImm, self.find_const(aa[0]), 1)));
                        }
                        _ => {}
                    }
                }
            }
            SuperOp::Bic => {
                if a == b {
                    self.emit(136, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                } else if let Some(0) = self.const_u64(b) {
                    self.emit(136, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if let Some(k) = self.const_u64(b) {
                    self.emit(136, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AndImm, a, (!k) & mask)));
                } else if let Some(0) = self.const_u64(a) {
                    self.emit(136, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                } else if let Some(k) = self.const_u64(a)
                    && k == mask
                {
                    self.emit(136, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Not, b)));
                }
                for bn in self.nodes_of(b) {
                    if let ENode::Op { op: SuperOp::Not, args: ba, .. } = *bn {
                        self.emit(136, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::And, a, self.find_const(ba[0]))));
                    }
                }
            }
            SuperOp::Orn => {
                if a == b {
                    self.emit(137, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(mask)));
                } else if let Some(k) = self.const_u64(b) {
                    self.emit(137, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::OrImm, a, (!k) & mask)));
                }
                for bn in self.nodes_of(b) {
                    if let ENode::Op { op: SuperOp::Not, args: ba, .. } = *bn {
                        self.emit(137, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Or, a, self.find_const(ba[0]))));
                    }
                }
            }
            SuperOp::Eon => {
                if a == b {
                    self.emit(138, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(mask)));
                } else if let Some(k) = self.const_u64(b) {
                    self.emit(138, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::XorImm, a, (!k) & mask)));
                }
                for bn in self.nodes_of(b) {
                    if let ENode::Op { op: SuperOp::Not, args: ba, .. } = *bn {
                        self.emit(138, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Xor, a, self.find_const(ba[0]))));
                    }
                }
            }
            SuperOp::ShlImm => {
                let s = (imm as u32) & sm;
                if s == 0 {
                    self.emit(139, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else {
                    for an in self.nodes_of(a) {
                        match *an {
                            ENode::Op { op: SuperOp::ShlImm, args: aa, imm: s0, .. } => {
                                let tot = ((s0 as u32) & sm) + s;
                                if tot < bits {
                                    self.emit(139, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::ShlImm, self.find_const(aa[0]), tot as u64)));
                                } else {
                                    self.emit(139, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                                }
                            }
                            // `(x >>u sr) << sl` and `(x >>s sr) << sl`:
                            // - `sr == sl` -> `AndImm(x, !((1 << s) - 1) & mask)` (single 1-cycle ARM64 `and` immediate!
                            //   Also folds `UDiv(x, 2^s) * 2^s -> x & !(2^s - 1)` and `((x + k - 1) >> s) << s -> align_up`!)
                            // - `LShrImm` with `sl > sr` -> `(x << (sl - sr)) & !((1 << sl) - 1)`
                            // - `LShrImm` with `sl < sr` -> `(x >>u (sr - sl)) & !((1 << sl) - 1)`
                            ENode::Op { op: SuperOp::LShrImm, args: aa, imm: sr_raw, .. } => {
                                let sr = (sr_raw as u32) & sm;
                                let x = self.find_const(aa[0]);
                                let align_m = (!((1u64 << s) - 1)) & mask;
                                if sr == s {
                                    self.emit(
                                        224,
                                        iter,
                                        cfg,
                                        hits,
                                        out,
                                        cid,
                                        Action::AddNode(ENode::unary_imm(SuperOp::AndImm, x, align_m)),
                                    );
                                } else if s > sr && sr > 0 {
                                    self.emit(
                                        224,
                                        iter,
                                        cfg,
                                        hits,
                                        out,
                                        cid,
                                        Action::BuildSeq(vec![
                                            BuildStep::UnaryImm(SuperOp::ShlImm, RefId::Class(x), (s - sr) as u64),
                                            BuildStep::UnaryImm(SuperOp::AndImm, RefId::Temp(0), align_m),
                                        ]),
                                    );
                                } else if s < sr && sr < bits {
                                    self.emit(
                                        224,
                                        iter,
                                        cfg,
                                        hits,
                                        out,
                                        cid,
                                        Action::BuildSeq(vec![
                                            BuildStep::UnaryImm(SuperOp::LShrImm, RefId::Class(x), (sr - s) as u64),
                                            BuildStep::UnaryImm(SuperOp::AndImm, RefId::Temp(0), align_m),
                                        ]),
                                    );
                                }
                            }
                            ENode::Op { op: SuperOp::AShrImm, args: aa, imm: sr_raw, .. }
                                if ((sr_raw as u32) & sm) == s =>
                            {
                                let x = self.find_const(aa[0]);
                                let align_m = (!((1u64 << s) - 1)) & mask;
                                self.emit(
                                    224,
                                    iter,
                                    cfg,
                                    hits,
                                    out,
                                    cid,
                                    Action::AddNode(ENode::unary_imm(SuperOp::AndImm, x, align_m)),
                                );
                            }
                            // Distribute `(x + c) << s -> (x << s) + (c << s)` when `c << s` fits ARM64 `add imm12`,
                            // enabling outer constant-offset folding (`((i + 1) << 3) + 16 -> (i << 3) + 24`)!
                            ENode::Op { op: SuperOp::AddImm, args: aa, imm: c_raw, .. } if cfg.enable_reassoc => {
                                let scaled = (c_raw & mask).wrapping_shl(s) & mask;
                                if scaled <= 0xFFF {
                                    self.emit(232, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                        BuildStep::UnaryImm(SuperOp::ShlImm, RefId::Class(self.find_const(aa[0])), s as u64),
                                        BuildStep::UnaryImm(SuperOp::AddImm, RefId::Temp(0), scaled),
                                    ]));
                                }
                            }
                            // Dead high-bit mask before left-shift: `(x & m) << s == x << s` when `((!m) << s) & mask == 0`!
                            ENode::Op { op: SuperOp::AndImm, args: aa, imm: m, .. }
                                if (((!m) & mask).wrapping_shl(s) & mask) == 0 =>
                            {
                                self.emit(139, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::ShlImm, self.find_const(aa[0]), s as u64)));
                            }
                            ENode::Op { op: SuperOp::OrImm, args: aa, imm: m, .. }
                                if ((m & mask).wrapping_shl(s) & mask) == 0 =>
                            {
                                self.emit(139, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::ShlImm, self.find_const(aa[0]), s as u64)));
                            }
                            _ => {}
                        }
                    }
                }
            }
            SuperOp::LShrImm => {
                let s = (imm as u32) & sm;
                if s == 0 {
                    self.emit(139, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else {
                    for an in self.nodes_of(a) {
                        match *an {
                            ENode::Op { op: SuperOp::LShrImm, args: aa, imm: s0, .. } => {
                                let tot = ((s0 as u32) & sm) + s;
                                if tot < bits {
                                    self.emit(139, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::LShrImm, self.find_const(aa[0]), tot as u64)));
                                } else {
                                    self.emit(139, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                                }
                            }
                            // `(x << sl) >>u sr`:
                            // - `sr >= sl` -> `Ubfx(x, sr - sl, bits - sr)`!
                            // - `sl > sr` -> `(x << (sl - sr)) & (mask >> sr)` (clears top `sr` bits; folds to 1-op `ShlImm` when top bits are known 0!)
                            ENode::Op { op: SuperOp::ShlImm, args: aa, imm: sl_raw, .. } => {
                                let sl = (sl_raw as u32) & sm;
                                let x = self.find_const(aa[0]);
                                if s >= sl {
                                    let fw = bits - s;
                                    let lsb = s - sl;
                                    if fw >= 1 && fw <= 63 && lsb + fw <= bits {
                                        self.emit(177, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Ubfx, x, lsb, fw)));
                                    }
                                } else if sl < bits {
                                    let hi_mask = (mask >> s) & mask;
                                    self.emit(
                                        225,
                                        iter,
                                        cfg,
                                        hits,
                                        out,
                                        cid,
                                        Action::BuildSeq(vec![
                                            BuildStep::UnaryImm(SuperOp::ShlImm, RefId::Class(x), (sl - s) as u64),
                                            BuildStep::UnaryImm(SuperOp::AndImm, RefId::Temp(0), hi_mask),
                                        ]),
                                    );
                                }
                            }
                            // `(x & (fmask << s)) >>u s` -> `Ubfx(x, s, w)` or dead low-mask elimination!
                            ENode::Op { op: SuperOp::AndImm, args: aa, imm: m_raw, .. } => {
                                let m = m_raw & mask;
                                if (((!m) & mask) >> s) == 0 {
                                    self.emit(139, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::LShrImm, self.find_const(aa[0]), s as u64)));
                                } else if m != 0 && m.trailing_zeros() >= s {
                                    let shifted = m >> s;
                                    if let Some(w) = low_mask_width(shifted, bits)
                                        && w <= 63
                                        && s + w <= bits
                                    {
                                        self.emit(177, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Ubfx, self.find_const(aa[0]), s, w)));
                                    }
                                }
                            }
                            ENode::Op { op: SuperOp::OrImm, args: aa, imm: m_raw, .. }
                                if ((m_raw & mask) >> s) == 0 =>
                            {
                                self.emit(139, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::LShrImm, self.find_const(aa[0]), s as u64)));
                            }
                            // `Ubfx(x, lsb, fw) >>u s -> Ubfx(x, lsb + s, fw - s)` (or `0` when `s >= fw`)!
                            ENode::Op { op: SuperOp::Ubfx, args: aa, imm: bf, .. } => {
                                let lsb = ((bf & 63) as u32).min(bits - 1);
                                let fw = (((bf >> 8) & 63) as u32).clamp(1, bits - lsb);
                                if s >= fw {
                                    self.emit(256, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                                } else {
                                    self.emit(256, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Ubfx, self.find_const(aa[0]), lsb + s, fw - s)));
                                }
                            }
                            // `#2110` SwissTable SWAR `BitMask::lowest_set_bit`:
                            // `Ctz(u | (u - (u >>u 7))) >>u 3 == Ctz(u) >>u 3` when `u` only has bits in `0x8080..`!
                            // (Kills `sub lsr #7; orr` before `rbit/clz/lsr #3` in every hashbrown probe loop!)
                            ENode::Op { op: SuperOp::Ctz, args: aa, .. } if s == 3 && bits >= 8 => {
                                let inner = self.find_const(aa[0]);
                                if let Some(u) = self.match_swar_byte_expand(inner, bits, sm, mask) {
                                    self.emit(255, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                        BuildStep::Unary(SuperOp::Ctz, RefId::Class(u)),
                                        BuildStep::UnaryImm(SuperOp::LShrImm, RefId::Temp(0), 3),
                                    ]));
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            SuperOp::Ubfx => {
                let lsb = ((imm & 63) as u32).min(bits - 1);
                let fw = (((imm >> 8) & 63) as u32).clamp(1, bits - lsb);
                let fmask = if fw == 64 { u64::MAX } else { (1u64 << fw) - 1 };
                let field_bits = (fmask << lsb) & mask;
                if lsb == 0 && ((da.known_zeros | fmask) & mask) == mask {
                    self.emit(177, iter, cfg, hits, out, cid, Action::UnionClass(a));
                }
                for an in self.nodes_of(a) {
                    match *an {
                        ENode::Op { op: SuperOp::AndImm, args: aa, imm: m_raw, .. }
                            if ((m_raw & mask) & field_bits) == field_bits =>
                        {
                            self.emit(177, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Ubfx, self.find_const(aa[0]), lsb, fw)));
                        }
                        ENode::Op { op: SuperOp::Or | SuperOp::Xor, args: aa, .. } => {
                            let (a0, a1) = (self.find_const(aa[0]), self.find_const(aa[1]));
                            if (self.class_data(a1).known_zeros & field_bits) == field_bits {
                                self.emit(177, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Ubfx, a0, lsb, fw)));
                            } else if (self.class_data(a0).known_zeros & field_bits) == field_bits {
                                self.emit(177, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Ubfx, a1, lsb, fw)));
                            }
                        }
                        // Wave 88 Rule 263: `Ubfx(LShrImm(x, s1), lsb, fw) -> Ubfx(x, s1 + lsb, fw)` &
                        // `Ubfx(ShlImm(x, s1), lsb, fw) -> Ubfx(x, lsb - s1, fw)` & nested `Ubfx(Ubfx(..))`!
                        ENode::Op { op: SuperOp::LShrImm, args: aa, imm: s1_raw, .. } => {
                            let s1 = (s1_raw as u32) & sm;
                            if s1 + lsb + fw <= bits {
                                self.emit(263, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Ubfx, self.find_const(aa[0]), s1 + lsb, fw)));
                            }
                        }
                        ENode::Op { op: SuperOp::ShlImm, args: aa, imm: s1_raw, .. } => {
                            let s1 = (s1_raw as u32) & sm;
                            if lsb >= s1 {
                                self.emit(263, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Ubfx, self.find_const(aa[0]), lsb - s1, fw)));
                            }
                        }
                        ENode::Op { op: SuperOp::Ubfx, args: aa, imm: bf1, .. } => {
                            let lsb1 = ((bf1 & 63) as u32).min(bits - 1);
                            let fw1 = (((bf1 >> 8) & 63) as u32).clamp(1, bits - lsb1);
                            if lsb >= fw1 {
                                self.emit(263, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                            } else if lsb + fw <= fw1 {
                                self.emit(263, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Ubfx, self.find_const(aa[0]), lsb1 + lsb, fw)));
                            } else {
                                self.emit(263, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Ubfx, self.find_const(aa[0]), lsb1 + lsb, fw1 - lsb)));
                            }
                        }
                        _ => {}
                    }
                }
            }
            SuperOp::Sbfx => {
                let lsb = ((imm & 63) as u32).min(bits - 1);
                let fw = (((imm >> 8) & 63) as u32).clamp(1, bits - lsb);
                for an in self.nodes_of(a) {
                    match *an {
                        // Wave 88 Rule 263: `Sbfx(AShrImm(x, s1), lsb, fw) -> Sbfx(x, s1 + lsb, fw)` &
                        // `Sbfx(ShlImm(x, s1), lsb, fw) -> Sbfx(x, lsb - s1, fw)` & nested `Sbfx(Sbfx(..))`!
                        ENode::Op { op: SuperOp::AShrImm, args: aa, imm: s1_raw, .. } => {
                            let s1 = (s1_raw as u32) & sm;
                            if s1 + lsb + fw <= bits {
                                self.emit(263, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Sbfx, self.find_const(aa[0]), s1 + lsb, fw)));
                            }
                        }
                        ENode::Op { op: SuperOp::ShlImm, args: aa, imm: s1_raw, .. } => {
                            let s1 = (s1_raw as u32) & sm;
                            if lsb >= s1 {
                                self.emit(263, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Sbfx, self.find_const(aa[0]), lsb - s1, fw)));
                            }
                        }
                        ENode::Op { op: SuperOp::Sbfx, args: aa, imm: bf1, .. } => {
                            let lsb1 = ((bf1 & 63) as u32).min(bits - 1);
                            let fw1 = (((bf1 >> 8) & 63) as u32).clamp(1, bits - lsb1);
                            if lsb + fw <= fw1 {
                                self.emit(263, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Sbfx, self.find_const(aa[0]), lsb1 + lsb, fw)));
                            }
                        }
                        _ => {}
                    }
                }
            }
            SuperOp::AShrImm => {
                let s = (imm as u32) & sm;
                if s == 0 {
                    self.emit(139, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else {
                    if da.is_non_negative() {
                        self.emit(139, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::LShrImm, a, s as u64)));
                    }
                    for an in self.nodes_of(a) {
                        match *an {
                            ENode::Op { op: SuperOp::AShrImm, args: aa, imm: s0, .. } => {
                                let tot = (((s0 as u32) & sm) + s).min(bits - 1);
                                self.emit(139, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AShrImm, self.find_const(aa[0]), tot as u64)));
                            }
                            // `(x << sl) >>s sr` -> `Sbfx(x, sr - sl, bits - sr)` when `sr >= sl` (and `SExt` when `sr == sl`)!
                            ENode::Op { op: SuperOp::ShlImm, args: aa, imm: sl_raw, .. } => {
                                let sl = (sl_raw as u32) & sm;
                                if s >= sl {
                                    let fw = bits - s;
                                    let lsb = s - sl;
                                    let x = self.find_const(aa[0]);
                                    if fw >= 1 && fw <= 63 && lsb + fw <= bits {
                                        self.emit(178, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Sbfx, x, lsb, fw)));
                                        if lsb == 0 {
                                            self.emit(178, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::SExt, x, fw as u64)));
                                        }
                                    }
                                }
                            }
                            // Lowered 4-op signed div by `2^s`:
                            // `((x + ((x >>s (W-1)) & ((1<<s) - 1))) >>s s)`:
                            // - `s == 1` -> 2-op `AShrImm(AddLsr(x, x, W-1), 1)`!
                            // - `1 < s < W-1` -> 3-op `AShrImm(AddLsr(x, AShrImm(x, W-1), W-s), s)`!
                            ENode::Op { op: SuperOp::Add, args: aa, .. } if s >= 1 && s < bits - 1 => {
                                let bias_mask = (1u64 << s) - 1;
                                let (a0, a1) = (self.find_const(aa[0]), self.find_const(aa[1]));
                                for (x, bias_c) in [(a0, a1), (a1, a0)] {
                                    for bn in self.nodes_of(bias_c) {
                                        if let ENode::Op { op: SuperOp::AndImm, args: ba, imm: m_raw, .. } = *bn
                                            && (m_raw & mask) == bias_mask
                                        {
                                            let sign_c = self.find_const(ba[0]);
                                            for sn in self.nodes_of(sign_c) {
                                                if let ENode::Op { op: SuperOp::AShrImm, args: sa, imm: sw_raw, .. } = *sn
                                                    && ((sw_raw as u32) & sm) == bits - 1
                                                    && self.find_const(sa[0]) == x
                                                {
                                                    if s == 1 {
                                                        self.emit(234, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                            BuildStep::BinaryImm(SuperOp::AddLsr, RefId::Class(x), RefId::Class(x), (bits - 1) as u64),
                                                            BuildStep::UnaryImm(SuperOp::AShrImm, RefId::Temp(0), 1),
                                                        ]));
                                                    } else {
                                                        self.emit(234, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                            BuildStep::UnaryImm(SuperOp::AShrImm, RefId::Class(x), (bits - 1) as u64),
                                                            BuildStep::BinaryImm(SuperOp::AddLsr, RefId::Class(x), RefId::Temp(0), (bits - s) as u64),
                                                            BuildStep::UnaryImm(SuperOp::AShrImm, RefId::Temp(1), s as u64),
                                                        ]));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            SuperOp::RorImm => {
                let s = (imm as u32) & sm;
                if s == 0 {
                    self.emit(139, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else {
                    for an in self.nodes_of(a) {
                        if let ENode::Op { op: SuperOp::RorImm, args: aa, imm: s0, .. } = *an {
                            let tot = (((s0 as u32) & sm) + s) & sm;
                            self.emit(139, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::RorImm, self.find_const(aa[0]), tot as u64)));
                        }
                    }
                }
            }
            SuperOp::Extr => {
                let s = (imm as u32) & sm;
                if s == 0 {
                    self.emit(179, iter, cfg, hits, out, cid, Action::UnionClass(b));
                } else if a == b {
                    self.emit(179, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::RorImm, a, s as u64)));
                }
            }
            SuperOp::Rbit => {
                for an in self.nodes_of(a) {
                    if let ENode::Op { op: SuperOp::Rbit, args: aa, .. } = *an {
                        self.emit(180, iter, cfg, hits, out, cid, Action::UnionClass(self.find_const(aa[0])));
                    }
                }
            }
            SuperOp::Rev64 | SuperOp::Rev32 | SuperOp::Rev16 => {
                for an in self.nodes_of(a) {
                    if let ENode::Op { op: aop, args: aa, .. } = *an
                        && aop == op
                    {
                        self.emit(181, iter, cfg, hits, out, cid, Action::UnionClass(self.find_const(aa[0])));
                    }
                }
            }
            SuperOp::Clz => {
                for an in self.nodes_of(a) {
                    if let ENode::Op { op: SuperOp::Rbit, args: aa, .. } = *an {
                        self.emit(182, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Ctz, self.find_const(aa[0]))));
                    }
                }
            }
            SuperOp::Ctz => {
                for an in self.nodes_of(a) {
                    if let ENode::Op { op: SuperOp::Rbit, args: aa, .. } = *an {
                        self.emit(182, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Clz, self.find_const(aa[0]))));
                    }
                }
            }
            SuperOp::AddLsl => {
                let s = (imm as u32) & sm;
                if s == 0 {
                    self.emit(183, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Add, a, b)));
                } else {
                    if let Some(k) = self.const_u64(b) {
                        self.emit(257, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AddImm, a, k.wrapping_shl(s) & mask)));
                    }
                    // `PtrIdx` stride & offset folding:
                    // `AddLsl(base, ShlImm(i, t), s) -> AddLsl(base, i, s + t)` (fuses scaled shift into single `PtrIdx`!),
                    // `AddLsl(base, AddImm/SubImm(i, c), s) -> AddImm/SubImm(AddLsl(base, i, s), c << s)` (hoists offset into `LdrImm`/`StrImm`!).
                    for bn in self.nodes_of(b) {
                        match *bn {
                            ENode::Op { op: SuperOp::ShlImm, args: ba, imm: t_raw, .. } => {
                                let t = (t_raw as u32) & sm;
                                if s + t < bits {
                                    self.emit(257, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::AddLsl, a, self.find_const(ba[0]), (s + t) as u64)));
                                }
                            }
                            ENode::Op { op: SuperOp::AddImm, args: ba, imm: c, .. }
                                if iter < 4 && self.total_nodes < cfg.max_nodes / 2 =>
                            {
                                let shifted_c = (c & mask).wrapping_shl(s) & mask;
                                self.emit(258, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::BinaryImm(SuperOp::AddLsl, RefId::Class(a), RefId::Class(self.find_const(ba[0])), s as u64),
                                    BuildStep::UnaryImm(SuperOp::AddImm, RefId::Temp(0), shifted_c),
                                ]));
                            }
                            ENode::Op { op: SuperOp::SubImm, args: ba, imm: c, .. }
                                if iter < 4 && self.total_nodes < cfg.max_nodes / 2 =>
                            {
                                let shifted_c = (c & mask).wrapping_shl(s) & mask;
                                self.emit(258, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::BinaryImm(SuperOp::AddLsl, RefId::Class(a), RefId::Class(self.find_const(ba[0])), s as u64),
                                    BuildStep::UnaryImm(SuperOp::SubImm, RefId::Temp(0), shifted_c),
                                ]));
                            }
                            // Wave 88 Rule 262: `AddLsl(a, -b, s) -> SubLsl(a, b, s)`!
                            ENode::Op { op: SuperOp::Neg, args: ba, .. } => {
                                self.emit(262, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::SubLsl, a, self.find_const(ba[0]), s as u64)));
                            }
                            _ => {}
                        }
                    }
                    // `AddLsl(AddImm(base, c), i, s) -> AddImm(AddLsl(base, i, s), c)` so stacked field/index
                    // offsets merge into ONE constant offset on top of `PtrIdx(base, i, s)`!
                    if iter < 4 && self.total_nodes < cfg.max_nodes / 2 {
                        for an in self.nodes_of(a) {
                            if let ENode::Op { op: SuperOp::AddImm, args: aa, imm: c, .. } = *an {
                                self.emit(258, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::BinaryImm(SuperOp::AddLsl, RefId::Class(self.find_const(aa[0])), RefId::Class(b), s as u64),
                                    BuildStep::UnaryImm(SuperOp::AddImm, RefId::Temp(0), c & mask),
                                ]));
                            }
                        }
                    }
                }
            }
            SuperOp::AddLsr => {
                let s = (imm as u32) & sm;
                if s == 0 {
                    self.emit(183, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Add, a, b)));
                } else {
                    if let Some(k) = self.const_u64(b) {
                        self.emit(262, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AddImm, a, (k & mask) >> s)));
                    }
                    for bn in self.nodes_of(b) {
                        if let ENode::Op { op: SuperOp::LShrImm, args: ba, imm: t_raw, .. } = *bn {
                            let t = (t_raw as u32) & sm;
                            if s + t < bits {
                                self.emit(262, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::AddLsr, a, self.find_const(ba[0]), (s + t) as u64)));
                            }
                        }
                    }
                }
            }
            SuperOp::AddAsr => {
                if ((imm as u32) & sm) == 0 {
                    self.emit(183, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Add, a, b)));
                }
            }
            SuperOp::SubLsl => {
                let s = (imm as u32) & sm;
                if s == 0 {
                    self.emit(183, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Sub, a, b)));
                } else {
                    if let Some(k) = self.const_u64(b) {
                        self.emit(262, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::SubImm, a, k.wrapping_shl(s) & mask)));
                    }
                    for bn in self.nodes_of(b) {
                        match *bn {
                            ENode::Op { op: SuperOp::ShlImm, args: ba, imm: t_raw, .. } => {
                                let t = (t_raw as u32) & sm;
                                if s + t < bits {
                                    self.emit(262, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::SubLsl, a, self.find_const(ba[0]), (s + t) as u64)));
                                }
                            }
                            ENode::Op { op: SuperOp::Neg, args: ba, .. } => {
                                self.emit(262, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::AddLsl, a, self.find_const(ba[0]), s as u64)));
                            }
                            _ => {}
                        }
                    }
                }
            }
            SuperOp::SubLsr => {
                let s = (imm as u32) & sm;
                if s == 0 {
                    self.emit(183, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Sub, a, b)));
                } else {
                    if let Some(k) = self.const_u64(b) {
                        self.emit(262, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::SubImm, a, (k & mask) >> s)));
                    }
                    for bn in self.nodes_of(b) {
                        if let ENode::Op { op: SuperOp::LShrImm, args: ba, imm: t_raw, .. } = *bn {
                            let t = (t_raw as u32) & sm;
                            if s + t < bits {
                                self.emit(262, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::SubLsr, a, self.find_const(ba[0]), (s + t) as u64)));
                            }
                        }
                    }
                }
            }
            SuperOp::SubAsr => {
                if ((imm as u32) & sm) == 0 {
                    self.emit(183, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Sub, a, b)));
                }
            }
            SuperOp::AndLsl | SuperOp::AndLsr | SuperOp::AndAsr => {
                if ((imm as u32) & sm) == 0 {
                    self.emit(183, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::And, a, b)));
                }
            }
            SuperOp::OrLsl | SuperOp::OrLsr | SuperOp::OrAsr => {
                if ((imm as u32) & sm) == 0 {
                    self.emit(183, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Or, a, b)));
                }
            }
            SuperOp::XorLsl | SuperOp::XorLsr | SuperOp::XorAsr => {
                if ((imm as u32) & sm) == 0 {
                    self.emit(183, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Xor, a, b)));
                }
            }
            _ => {}
        }

        // ---- Phase 3: Branchless Comparisons, CSel/CSInc/CSInv/CSNeg, Min/Max/Abs/Sat (Rules 143..=159) ----
        match op {
            SuperOp::ICmpEq => {
                if a == b {
                    self.emit(143, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(1)));
                } else if let Some(0) = self.const_u64(b) {
                    self.emit(143, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::ICmpEq0, a)));
                } else if let Some(0) = self.const_u64(a) {
                    self.emit(143, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::ICmpEq0, b)));
                } else {
                    // Single-bit equality + Wave 88 Rule 264 2-input ICmp fusion:
                    // `(x + k1) == k2 -> x == (k2 - k1)`, `(x - k1) == k2 -> x == (k2 + k1)`, `(x ^ k1) == k2 -> x == (k1 ^ k2)`,
                    // `(x + y) == x -> y == 0`, `(x - y) == x -> y == 0`, `(x ^ y) == x -> y == 0`, `(!x == !y) / (-x == -y) -> x == y`!
                    for (lhs, rhs) in [(a, b), (b, a)] {
                        if let Some(kc) = self.const_u64(rhs) {
                            let is_pow2 = kc.is_power_of_two();
                            let s = kc.trailing_zeros();
                            for ln in self.nodes_of(lhs) {
                                match *ln {
                                    ENode::Op { op: SuperOp::AndImm, args: la, imm: m_raw, .. }
                                        if is_pow2 && (m_raw & mask) == kc =>
                                    {
                                        let x = self.find_const(la[0]);
                                        if s == 0 {
                                            self.emit(259, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AndImm, x, 1)));
                                        } else if s < bits {
                                            self.emit(259, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Ubfx, x, s, 1)));
                                        }
                                    }
                                    ENode::Op { op: SuperOp::AddImm, args: la, imm: k1, .. } => {
                                        let diff = kc.wrapping_sub(k1) & mask;
                                        self.emit(264, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::Const(diff),
                                            BuildStep::Binary(SuperOp::ICmpEq, RefId::Class(self.find_const(la[0])), RefId::Temp(0)),
                                        ]));
                                    }
                                    ENode::Op { op: SuperOp::SubImm, args: la, imm: k1, .. } => {
                                        let sum = kc.wrapping_add(k1) & mask;
                                        self.emit(264, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::Const(sum),
                                            BuildStep::Binary(SuperOp::ICmpEq, RefId::Class(self.find_const(la[0])), RefId::Temp(0)),
                                        ]));
                                    }
                                    ENode::Op { op: SuperOp::XorImm, args: la, imm: k1, .. } => {
                                        let xr = (kc ^ k1) & mask;
                                        self.emit(264, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::Const(xr),
                                            BuildStep::Binary(SuperOp::ICmpEq, RefId::Class(self.find_const(la[0])), RefId::Temp(0)),
                                        ]));
                                    }
                                    _ => {}
                                }
                            }
                        } else {
                            for ln in self.nodes_of(lhs) {
                                match *ln {
                                    ENode::Op { op: SuperOp::Add | SuperOp::Xor, args: la, .. } => {
                                        let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                        if l0 == rhs {
                                            self.emit(264, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::ICmpEq0, l1)));
                                        } else if l1 == rhs {
                                            self.emit(264, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::ICmpEq0, l0)));
                                        }
                                    }
                                    ENode::Op { op: SuperOp::Sub, args: la, .. } if self.find_const(la[0]) == rhs => {
                                        self.emit(264, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::ICmpEq0, self.find_const(la[1]))));
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    for an in self.nodes_of(a) {
                        for bn in self.nodes_of(b) {
                            match (*an, *bn) {
                                (ENode::Op { op: SuperOp::Not, args: aa, .. }, ENode::Op { op: SuperOp::Not, args: ba, .. })
                                | (ENode::Op { op: SuperOp::Neg, args: aa, .. }, ENode::Op { op: SuperOp::Neg, args: ba, .. }) => {
                                    self.emit(264, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpEq, self.find_const(aa[0]), self.find_const(ba[0]))));
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            SuperOp::ICmpNe => {
                if a == b {
                    self.emit(143, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                } else if let Some(0) = self.const_u64(b) {
                    if da.is_boolean() {
                        self.emit(143, iter, cfg, hits, out, cid, Action::UnionClass(a));
                    }
                    for an in self.nodes_of(a) {
                        match *an {
                            ENode::Op { op: SuperOp::Xor | SuperOp::Sub, args: aa, .. } => {
                                self.emit(236, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpNe, self.find_const(aa[0]), self.find_const(aa[1]))));
                            }
                            // BitSet / SwissTable single-bit test: `(x & (1 << s)) != 0 -> Ubfx(x, s, 1)` (or `AndImm(x, 1)` for `s==0`)!
                            ENode::Op { op: SuperOp::AndImm, args: aa, imm: m_raw, .. } => {
                                let m = m_raw & mask;
                                if m.is_power_of_two() {
                                    let s = m.trailing_zeros();
                                    let x = self.find_const(aa[0]);
                                    if s == 0 {
                                        self.emit(252, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AndImm, x, 1)));
                                    } else if s < bits {
                                        self.emit(252, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Ubfx, x, s, 1)));
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                } else if let Some(0) = self.const_u64(a) {
                    if db.is_boolean() {
                        self.emit(143, iter, cfg, hits, out, cid, Action::UnionClass(b));
                    }
                    for bn in self.nodes_of(b) {
                        match *bn {
                            ENode::Op { op: SuperOp::Xor | SuperOp::Sub, args: ba, .. } => {
                                self.emit(236, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpNe, self.find_const(ba[0]), self.find_const(ba[1]))));
                            }
                            ENode::Op { op: SuperOp::AndImm, args: ba, imm: m_raw, .. } => {
                                let m = m_raw & mask;
                                if m.is_power_of_two() {
                                    let s = m.trailing_zeros();
                                    let x = self.find_const(ba[0]);
                                    if s == 0 {
                                        self.emit(252, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::AndImm, x, 1)));
                                    } else if s < bits {
                                        self.emit(252, iter, cfg, hits, out, cid, Action::AddNode(ENode::bitfield(SuperOp::Ubfx, x, s, 1)));
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                } else {
                    // Wave 88 Rule 264: `(x + k1) != k2 -> x != (k2 - k1)`, `(x - k1) != k2 -> x != (k2 + k1)`,
                    // `(x ^ k1) != k2 -> x != (k1 ^ k2)`, `(!x != !y) / (-x != -y) -> x != y`!
                    for (lhs, rhs) in [(a, b), (b, a)] {
                        if let Some(kc) = self.const_u64(rhs) {
                            for ln in self.nodes_of(lhs) {
                                match *ln {
                                    ENode::Op { op: SuperOp::AddImm, args: la, imm: k1, .. } => {
                                        let diff = kc.wrapping_sub(k1) & mask;
                                        self.emit(264, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::Const(diff),
                                            BuildStep::Binary(SuperOp::ICmpNe, RefId::Class(self.find_const(la[0])), RefId::Temp(0)),
                                        ]));
                                    }
                                    ENode::Op { op: SuperOp::SubImm, args: la, imm: k1, .. } => {
                                        let sum = kc.wrapping_add(k1) & mask;
                                        self.emit(264, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::Const(sum),
                                            BuildStep::Binary(SuperOp::ICmpNe, RefId::Class(self.find_const(la[0])), RefId::Temp(0)),
                                        ]));
                                    }
                                    ENode::Op { op: SuperOp::XorImm, args: la, imm: k1, .. } => {
                                        let xr = (kc ^ k1) & mask;
                                        self.emit(264, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::Const(xr),
                                            BuildStep::Binary(SuperOp::ICmpNe, RefId::Class(self.find_const(la[0])), RefId::Temp(0)),
                                        ]));
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    for an in self.nodes_of(a) {
                        for bn in self.nodes_of(b) {
                            match (*an, *bn) {
                                (ENode::Op { op: SuperOp::Not, args: aa, .. }, ENode::Op { op: SuperOp::Not, args: ba, .. })
                                | (ENode::Op { op: SuperOp::Neg, args: aa, .. }, ENode::Op { op: SuperOp::Neg, args: ba, .. }) => {
                                    self.emit(264, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpNe, self.find_const(aa[0]), self.find_const(ba[0]))));
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            SuperOp::ICmpULt => {
                if a == b || self.const_u64(b) == Some(0) {
                    self.emit(144, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                } else if self.const_u64(b) == Some(1) {
                    self.emit(144, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::ICmpEq0, a)));
                }
                // Unsigned carry idioms (`u64::checked_add` / `(x + y) <u x` / `(x + k) <u x`):
                for an in self.nodes_of(a) {
                    match *an {
                        ENode::Op { op: SuperOp::Add, args: aa, .. } => {
                            let (a0, a1) = (self.find_const(aa[0]), self.find_const(aa[1]));
                            if a0 == b {
                                self.emit(238, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpULt, a, a1)));
                            } else if a1 == b {
                                self.emit(238, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpULt, a, a0)));
                            }
                        }
                        ENode::Op { op: SuperOp::AddImm, args: aa, imm: k_raw, .. } if self.find_const(aa[0]) == b => {
                            let k = k_raw & mask;
                            if k == 0 {
                                self.emit(238, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                            } else if k == 1 {
                                self.emit(238, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::Const(mask),
                                    BuildStep::Binary(SuperOp::ICmpEq, RefId::Class(b), RefId::Temp(0)),
                                ]));
                            } else if k == mask {
                                self.emit(238, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::Const(0),
                                    BuildStep::Binary(SuperOp::ICmpNe, RefId::Class(b), RefId::Temp(0)),
                                ]));
                            } else {
                                self.emit(238, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::Const((mask - k) & mask),
                                    BuildStep::Binary(SuperOp::ICmpULt, RefId::Temp(0), RefId::Class(b)),
                                ]));
                            }
                        }
                        _ => {}
                    }
                }
                // Unsigned borrow idioms (`x <u (x - y) <=> x <u y`, `x <u (x - k) <=> x <u k`):
                for bn in self.nodes_of(b) {
                    match *bn {
                        ENode::Op { op: SuperOp::Sub, args: ba, .. } if self.find_const(ba[0]) == a => {
                            self.emit(238, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpULt, a, self.find_const(ba[1]))));
                        }
                        ENode::Op { op: SuperOp::SubImm, args: ba, imm: k_raw, .. } if self.find_const(ba[0]) == a => {
                            let k = k_raw & mask;
                            if k == 0 {
                                self.emit(238, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                            } else if k == 1 {
                                self.emit(238, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::ICmpEq0, a)));
                            } else {
                                self.emit(238, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::Const(k),
                                    BuildStep::Binary(SuperOp::ICmpULt, RefId::Class(a), RefId::Temp(0)),
                                ]));
                            }
                        }
                        _ => {}
                    }
                }
            }
            SuperOp::ICmpULe => {
                if a == b || self.const_u64(a) == Some(0) || self.const_u64(b) == Some(mask) {
                    self.emit(144, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(1)));
                } else if self.const_u64(b) == Some(0) {
                    self.emit(144, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::ICmpEq0, a)));
                }
            }
            SuperOp::ICmpSLt => {
                if a == b {
                    self.emit(145, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                }
            }
            SuperOp::ICmpSLe => {
                if a == b {
                    self.emit(145, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(1)));
                } else if self.const_u64(a) == Some(0) {
                    self.emit(145, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::ICmpSGe0, b)));
                }
            }
            SuperOp::ICmpEq0 => {
                // `#2110` SwissTable SWAR zero-check: `(u | (u - (u >>u 7))) == 0 <=> u == 0` when `u` only has `0x8080..` bits!
                if bits >= 8
                    && let Some(u) = self.match_swar_byte_expand(a, bits, sm, mask)
                {
                    self.emit(255, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::ICmpEq0, u)));
                }
                for an in self.nodes_of(a) {
                    match *an {
                        ENode::Op { op: SuperOp::Popcnt | SuperOp::Neg, args: aa, .. } => {
                            self.emit(143, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::ICmpEq0, self.find_const(aa[0]))));
                        }
                        // `(x ^ y) == 0 -> x == y`, `(x - y) == 0 -> x == y`
                        ENode::Op { op: SuperOp::Xor | SuperOp::Sub, args: aa, .. } => {
                            self.emit(236, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpEq, self.find_const(aa[0]), self.find_const(aa[1]))));
                        }
                        ENode::Op { op: SuperOp::XorImm | SuperOp::SubImm, args: aa, imm: k_raw, .. } => {
                            self.emit(236, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                BuildStep::Const(k_raw & mask),
                                BuildStep::Binary(SuperOp::ICmpEq, RefId::Class(self.find_const(aa[0])), RefId::Temp(0)),
                            ]));
                        }
                        ENode::Op { op: SuperOp::AddImm, args: aa, imm: k_raw, .. } => {
                            self.emit(236, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                BuildStep::Const(0u64.wrapping_sub(k_raw) & mask),
                                BuildStep::Binary(SuperOp::ICmpEq, RefId::Class(self.find_const(aa[0])), RefId::Temp(0)),
                            ]));
                        }
                        ENode::Op { op: SuperOp::Not, args: aa, .. } => {
                            self.emit(236, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                BuildStep::Const(mask),
                                BuildStep::Binary(SuperOp::ICmpEq, RefId::Class(self.find_const(aa[0])), RefId::Temp(0)),
                            ]));
                        }
                        // Lemire exact-divisibility (zero division!):
                        // - Unsigned odd `k >= 3`: `(x % k) == 0 <=> (x * inv_k) <=u (mask / k)`!
                        // - Unsigned even non-pow2 `k = odd * 2^tz` (`6, 10, 12, 14, 20, 24, 100, ...`):
                        //   `(x % k) == 0 <=> RorImm(x * inv_odd, tz) <=u (mask / k)`!
                        ENode::Op { op: SuperOp::URem, args: aa, .. } => {
                            let x = self.find_const(aa[0]);
                            if let Some(k) = self.const_u64(self.find_const(aa[1]))
                                && k >= 3
                                && !k.is_power_of_two()
                            {
                                let tz = k.trailing_zeros();
                                let odd = k >> tz;
                                if let Some(inv) = crate::synth::mod_inv_2k(odd, bits) {
                                    let bound = (mask / k) & mask;
                                    if tz == 0 {
                                        self.emit(247, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::Const(inv),
                                            BuildStep::Binary(SuperOp::Mul, RefId::Class(x), RefId::Temp(0)),
                                            BuildStep::Const(bound),
                                            BuildStep::Binary(SuperOp::ICmpULe, RefId::Temp(1), RefId::Temp(2)),
                                        ]));
                                    } else {
                                        self.emit(247, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::Const(inv),
                                            BuildStep::Binary(SuperOp::Mul, RefId::Class(x), RefId::Temp(0)),
                                            BuildStep::UnaryImm(SuperOp::RorImm, RefId::Temp(1), tz as u64),
                                            BuildStep::Const(bound),
                                            BuildStep::Binary(SuperOp::ICmpULe, RefId::Temp(2), RefId::Temp(3)),
                                        ]));
                                    }
                                }
                            }
                        }
                        // Signed odd exact-divisibility (`k >= 3` odd):
                        // `(x %s k) == 0 <=> (x * inv_k + half_bound) <=u (2 * half_bound)`!
                        ENode::Op { op: SuperOp::SRem, args: aa, .. } => {
                            let x = self.find_const(aa[0]);
                            if let Some(k_raw) = self.const_u64(self.find_const(aa[1])) {
                                let dk = ty.sext_i64(k_raw);
                                let sign = 1u64 << (bits - 1);
                                if dk >= 3 && (dk as u64) < sign && (dk & 1) == 1 {
                                    let k = dk as u64;
                                    if let Some(inv) = crate::synth::mod_inv_2k(k, bits) {
                                        let half_b = ((sign - 1) / k) & mask;
                                        let full_b = half_b.wrapping_mul(2) & mask;
                                        self.emit(247, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::Const(inv),
                                            BuildStep::Binary(SuperOp::Mul, RefId::Class(x), RefId::Temp(0)),
                                            BuildStep::Const(half_b),
                                            BuildStep::Binary(SuperOp::Add, RefId::Temp(1), RefId::Temp(2)),
                                            BuildStep::Const(full_b),
                                            BuildStep::Binary(SuperOp::ICmpULe, RefId::Temp(3), RefId::Temp(4)),
                                        ]));
                                    }
                                }
                            }
                        }
                        // `(x | y) == 0 <-> (x == 0) & (y == 0)`
                        ENode::Op { op: SuperOp::Or, args: aa, .. } => {
                            self.emit(236, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                BuildStep::Unary(SuperOp::ICmpEq0, RefId::Class(self.find_const(aa[0]))),
                                BuildStep::Unary(SuperOp::ICmpEq0, RefId::Class(self.find_const(aa[1]))),
                                BuildStep::Binary(SuperOp::And, RefId::Temp(0), RefId::Temp(1)),
                            ]));
                        }
                        // Negated comparison collapses (`!(x == y) -> x != y`, `!(x <u y) -> y <=u x`, etc.)!
                        ENode::Op { op: SuperOp::ICmpEq, args: aa, .. } => {
                            self.emit(236, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpNe, self.find_const(aa[0]), self.find_const(aa[1]))));
                        }
                        ENode::Op { op: SuperOp::ICmpNe, args: aa, .. } => {
                            self.emit(236, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpEq, self.find_const(aa[0]), self.find_const(aa[1]))));
                        }
                        ENode::Op { op: SuperOp::ICmpULt, args: aa, .. } => {
                            self.emit(236, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpULe, self.find_const(aa[1]), self.find_const(aa[0]))));
                        }
                        ENode::Op { op: SuperOp::ICmpULe, args: aa, .. } => {
                            self.emit(236, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpULt, self.find_const(aa[1]), self.find_const(aa[0]))));
                        }
                        ENode::Op { op: SuperOp::ICmpSLt, args: aa, .. } => {
                            self.emit(236, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpSLe, self.find_const(aa[1]), self.find_const(aa[0]))));
                        }
                        ENode::Op { op: SuperOp::ICmpSLe, args: aa, .. } => {
                            self.emit(236, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::ICmpSLt, self.find_const(aa[1]), self.find_const(aa[0]))));
                        }
                        // `ICmpEq0(Ubfx(x, s, 1)) -> ICmpEq0(AndImm(x, 1 << s))` (fuses straight into ARM64 `tst`/`tbz`!)
                        ENode::Op { op: SuperOp::Ubfx, args: aa, imm: bf, .. } => {
                            let lsb = ((bf & 63) as u32).min(bits - 1);
                            let fw = (((bf >> 8) & 63) as u32).clamp(1, bits - lsb);
                            if fw == 1 && lsb > 0 && lsb < bits {
                                let x = self.find_const(aa[0]);
                                self.emit(259, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::UnaryImm(SuperOp::AndImm, RefId::Class(x), (1u64 << lsb) & mask),
                                    BuildStep::Unary(SuperOp::ICmpEq0, RefId::Temp(0)),
                                ]));
                            }
                        }
                        _ => {}
                    }
                }
            }
            SuperOp::CSel => {
                if b == c {
                    self.emit(146, iter, cfg, hits, out, cid, Action::UnionClass(b));
                } else if let Some(0) = self.const_u64(a) {
                    self.emit(146, iter, cfg, hits, out, cid, Action::UnionClass(c));
                } else if da.is_non_zero() {
                    self.emit(146, iter, cfg, hits, out, cid, Action::UnionClass(b));
                } else if self.const_u64(b) == Some(1) && self.const_u64(c) == Some(0) {
                    if da.is_boolean() {
                        self.emit(146, iter, cfg, hits, out, cid, Action::UnionClass(a));
                    } else {
                        self.emit(146, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                            BuildStep::Const(0),
                            BuildStep::Binary(SuperOp::ICmpNe, RefId::Class(a), RefId::Temp(0)),
                        ]));
                    }
                } else if self.const_u64(b) == Some(0) && self.const_u64(c) == Some(1) {
                    self.emit(146, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::ICmpEq0, a)));
                } else if da.is_boolean() {
                    // Boolean-to-bitmask / power-of-2 branchless idioms:
                    // `CSel(bool, 2^s, 0) -> ShlImm(bool, s)`, `CSel(bool, -1, 0) -> Neg(bool)`, `CSel(bool, 0, -1) -> SubImm(bool, 1)`.
                    if let (Some(kb), Some(0)) = (self.const_u64(b), self.const_u64(c)) {
                        if kb > 1 && kb.is_power_of_two() {
                            self.emit(
                                226,
                                iter,
                                cfg,
                                hits,
                                out,
                                cid,
                                Action::AddNode(ENode::unary_imm(SuperOp::ShlImm, a, kb.trailing_zeros() as u64)),
                            );
                        } else if kb == mask {
                            self.emit(226, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Neg, a)));
                        }
                    } else if self.const_u64(b) == Some(0) && self.const_u64(c) == Some(mask) {
                        self.emit(
                            226,
                            iter,
                            cfg,
                            hits,
                            out,
                            cid,
                            Action::AddNode(ENode::unary_imm(SuperOp::SubImm, a, 1)),
                        );
                    }
                }
                // Wave 88 Rule 264: redundant select over equality (`(x == y) ? x : y -> y`, `(x != y) ? x : y -> x`)!
                for an in self.nodes_of(a) {
                    match *an {
                        ENode::Op { op: SuperOp::ICmpEq, args: aa, .. } => {
                            let (a0, a1) = (self.find_const(aa[0]), self.find_const(aa[1]));
                            if (a0 == b && a1 == c) || (a0 == c && a1 == b) {
                                self.emit(264, iter, cfg, hits, out, cid, Action::UnionClass(c));
                            }
                        }
                        ENode::Op { op: SuperOp::ICmpNe, args: aa, .. } => {
                            let (a0, a1) = (self.find_const(aa[0]), self.find_const(aa[1]));
                            if (a0 == b && a1 == c) || (a0 == c && a1 == b) {
                                self.emit(264, iter, cfg, hits, out, cid, Action::UnionClass(b));
                            }
                        }
                        _ => {}
                    }
                }
                // Fuse CSel -> CSInc / CSInv / CSNeg + boolean arithmetic/bitwise idioms + nested CSel collapse!
                for bn in self.nodes_of(b) {
                    match *bn {
                        ENode::Op { op: SuperOp::CSel, args: ba, .. } => {
                            let inner_cond = self.find_const(ba[0]);
                            if inner_cond == a {
                                self.emit(148, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::CSel, a, self.find_const(ba[1]), c)));
                            } else {
                                // `CSel(a, CSel(ICmpEq0(a), x, y), c) -> CSel(a, y, c)`
                                for icn in self.nodes_of(inner_cond) {
                                    if let ENode::Op { op: SuperOp::ICmpEq0, args: ia, .. } = *icn
                                        && self.find_const(ia[0]) == a
                                    {
                                        self.emit(227, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::CSel, a, self.find_const(ba[2]), c)));
                                    }
                                }
                            }
                        }
                        ENode::Op { op: SuperOp::AddImm, args: ba, imm: k_raw, .. } => {
                            let x = self.find_const(ba[0]);
                            let k = k_raw & mask;
                            if k == 1 {
                                if x == c && da.is_boolean() {
                                    // `(cond ? c + 1 : c) -> c + zext(cond)` (1 single-cycle `add`!)
                                    self.emit(228, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Add, c, a)));
                                }
                                self.emit(148, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::Unary(SuperOp::ICmpEq0, RefId::Class(a)),
                                    BuildStep::Ternary(SuperOp::CSInc, RefId::Temp(0), RefId::Class(c), RefId::Class(x)),
                                ]));
                            } else if x == c && da.is_boolean() && k > 1 && k.is_power_of_two() {
                                // `(cond ? c + 2^s : c) -> AddLsl(c, cond, s)` (1 single-cycle ARM64 `add`!)
                                let s = k.trailing_zeros() as u64;
                                self.emit(228, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::AddLsl, c, a, s)));
                            }
                        }
                        ENode::Op { op: SuperOp::SubImm, args: ba, imm: k_raw, .. } if da.is_boolean() => {
                            let x = self.find_const(ba[0]);
                            let k = k_raw & mask;
                            if x == c {
                                if k == 1 {
                                    // `(cond ? c - 1 : c) -> c - zext(cond)` (1 single-cycle `sub`!)
                                    self.emit(228, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Sub, c, a)));
                                } else if k > 1 && k.is_power_of_two() {
                                    // `(cond ? c - 2^s : c) -> SubLsl(c, cond, s)`
                                    let s = k.trailing_zeros() as u64;
                                    self.emit(228, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::SubLsl, c, a, s)));
                                }
                            }
                        }
                        ENode::Op { op: SuperOp::OrImm, args: ba, imm: k_raw, .. } if da.is_boolean() => {
                            let x = self.find_const(ba[0]);
                            let k = k_raw & mask;
                            if x == c && k.is_power_of_two() {
                                let s = k.trailing_zeros() as u64;
                                if s == 0 {
                                    self.emit(229, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Or, c, a)));
                                } else {
                                    self.emit(229, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::OrLsl, c, a, s)));
                                }
                            }
                        }
                        ENode::Op { op: SuperOp::XorImm, args: ba, imm: k_raw, .. } if da.is_boolean() => {
                            let x = self.find_const(ba[0]);
                            let k = k_raw & mask;
                            if x == c && k.is_power_of_two() {
                                let s = k.trailing_zeros() as u64;
                                if s == 0 {
                                    self.emit(229, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Xor, c, a)));
                                } else {
                                    self.emit(229, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary_imm(SuperOp::XorLsl, c, a, s)));
                                }
                            }
                        }
                        ENode::Op { op: SuperOp::AndImm, args: ba, imm: m_raw, .. } if da.is_boolean() => {
                            let x = self.find_const(ba[0]);
                            if x == c && ((!m_raw) & mask) == 1 {
                                self.emit(229, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Bic, c, a)));
                            }
                        }
                        ENode::Op { op: SuperOp::Not, args: ba, .. } => {
                            let x = self.find_const(ba[0]);
                            self.emit(148, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                BuildStep::Unary(SuperOp::ICmpEq0, RefId::Class(a)),
                                BuildStep::Ternary(SuperOp::CSInv, RefId::Temp(0), RefId::Class(c), RefId::Class(x)),
                            ]));
                        }
                        ENode::Op { op: SuperOp::Neg, args: ba, .. } => {
                            let x = self.find_const(ba[0]);
                            self.emit(148, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                BuildStep::Unary(SuperOp::ICmpEq0, RefId::Class(a)),
                                BuildStep::Ternary(SuperOp::CSNeg, RefId::Temp(0), RefId::Class(c), RefId::Class(x)),
                            ]));
                        }
                        _ => {}
                    }
                }
                for cn in self.nodes_of(c) {
                    match *cn {
                        ENode::Op { op: SuperOp::CSel, args: ca, .. } => {
                            let inner_cond = self.find_const(ca[0]);
                            if inner_cond == a {
                                self.emit(148, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::CSel, a, b, self.find_const(ca[2]))));
                            } else {
                                // `CSel(a, b, CSel(ICmpEq0(a), x, y)) -> CSel(a, b, x)`
                                for icn in self.nodes_of(inner_cond) {
                                    if let ENode::Op { op: SuperOp::ICmpEq0, args: ia, .. } = *icn
                                        && self.find_const(ia[0]) == a
                                    {
                                        self.emit(227, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::CSel, a, b, self.find_const(ca[1]))));
                                    }
                                }
                            }
                        }
                        ENode::Op { op: SuperOp::AddImm, args: ca, imm: k_raw, .. } => {
                            let x = self.find_const(ca[0]);
                            let k = k_raw & mask;
                            if k == 1 {
                                self.emit(147, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::CSInc, a, b, x)));
                                if x == b {
                                    self.emit(228, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                        BuildStep::Unary(SuperOp::ICmpEq0, RefId::Class(a)),
                                        BuildStep::Binary(SuperOp::Add, RefId::Class(b), RefId::Temp(0)),
                                    ]));
                                }
                            } else if x == b && k > 1 && k.is_power_of_two() {
                                // Wave 93 Rule 270: mirrored `slice::Iter` stride advance
                                // `CSel(cond, b, b + 2^s) -> AddLsl(b, ICmpEq0(cond), s)`!
                                let s = k.trailing_zeros() as u64;
                                self.emit(270, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::Unary(SuperOp::ICmpEq0, RefId::Class(a)),
                                    BuildStep::BinaryImm(SuperOp::AddLsl, RefId::Class(b), RefId::Temp(0), s),
                                ]));
                            }
                        }
                        ENode::Op { op: SuperOp::SubImm, args: ca, imm: k_raw, .. } => {
                            let x = self.find_const(ca[0]);
                            let k = k_raw & mask;
                            if x == b {
                                if k == 1 {
                                    self.emit(228, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                        BuildStep::Unary(SuperOp::ICmpEq0, RefId::Class(a)),
                                        BuildStep::Binary(SuperOp::Sub, RefId::Class(b), RefId::Temp(0)),
                                    ]));
                                } else if k > 1 && k.is_power_of_two() {
                                    // Wave 93 Rule 270: `CSel(cond, b, b - 2^s) -> SubLsl(b, ICmpEq0(cond), s)`!
                                    let s = k.trailing_zeros() as u64;
                                    self.emit(270, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                        BuildStep::Unary(SuperOp::ICmpEq0, RefId::Class(a)),
                                        BuildStep::BinaryImm(SuperOp::SubLsl, RefId::Class(b), RefId::Temp(0), s),
                                    ]));
                                }
                            }
                        }
                        ENode::Op { op: SuperOp::Not, args: ca, .. } => {
                            self.emit(147, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::CSInv, a, b, self.find_const(ca[0]))));
                        }
                        ENode::Op { op: SuperOp::Neg, args: ca, .. } => {
                            self.emit(147, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::CSNeg, a, b, self.find_const(ca[0]))));
                        }
                        _ => {}
                    }
                }
                // Fuse CSel(ICmp*, ...) -> MinS/MaxS/MinU/MaxU/Abs/SatSubU/flipped CSel!
                for an in self.nodes_of(a) {
                    match *an {
                        ENode::Op { op: SuperOp::ICmpEq0, args: aa, .. } => {
                            let x = self.find_const(aa[0]);
                            if self.const_u64(b) == Some(0) && c == x {
                                // `if x == 0 { 0 } else { x } == x`!
                                self.emit(253, iter, cfg, hits, out, cid, Action::UnionClass(x));
                            } else {
                                self.emit(150, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::CSel, x, c, b)));
                            }
                        }
                        ENode::Op { op: SuperOp::ICmpEq, args: aa, .. } => {
                            let (p, q) = (self.find_const(aa[0]), self.find_const(aa[1]));
                            if (p == b && q == c) || (p == c && q == b) {
                                self.emit(150, iter, cfg, hits, out, cid, Action::UnionClass(c));
                            }
                        }
                        ENode::Op { op: SuperOp::ICmpNe, args: aa, .. } => {
                            let (p, q) = (self.find_const(aa[0]), self.find_const(aa[1]));
                            if (p == b && q == c) || (p == c && q == b) {
                                self.emit(150, iter, cfg, hits, out, cid, Action::UnionClass(b));
                            } else if self.const_u64(q) == Some(0) {
                                // Option tag check `if tag != 0 { b } else { c } -> CSel(tag, b, c)` (kills ICmpNe!).
                                if b == p && self.const_u64(c) == Some(0) {
                                    self.emit(253, iter, cfg, hits, out, cid, Action::UnionClass(p));
                                } else {
                                    self.emit(253, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::CSel, p, b, c)));
                                }
                            } else if self.const_u64(p) == Some(0) {
                                if b == q && self.const_u64(c) == Some(0) {
                                    self.emit(253, iter, cfg, hits, out, cid, Action::UnionClass(q));
                                } else {
                                    self.emit(253, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::CSel, q, b, c)));
                                }
                            } else {
                                self.emit(150, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::Binary(SuperOp::ICmpEq, RefId::Class(p), RefId::Class(q)),
                                    BuildStep::Ternary(SuperOp::CSel, RefId::Temp(0), RefId::Class(c), RefId::Class(b)),
                                ]));
                            }
                        }
                        ENode::Op { op: SuperOp::ICmpSLt | SuperOp::ICmpSLe, args: aa, .. } => {
                            let (p, q) = (self.find_const(aa[0]), self.find_const(aa[1]));
                            if p == b && q == c {
                                self.emit(151, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::MinS, b, c)));
                            } else if p == c && q == b {
                                self.emit(151, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::MaxS, b, c)));
                            }
                            // CSel(x <s 0, -x, x) -> Abs(x)
                            if self.const_u64(q) == Some(0) && p == c {
                                for bn in self.nodes_of(b) {
                                    if let ENode::Op { op: SuperOp::Neg, args: ba, .. } = *bn
                                        && self.find_const(ba[0]) == p
                                    {
                                        self.emit(152, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Abs, p)));
                                    }
                                }
                            }
                        }
                        ENode::Op { op: cmp_op @ (SuperOp::ICmpULt | SuperOp::ICmpULe), args: aa, .. } => {
                            let (p, q) = (self.find_const(aa[0]), self.find_const(aa[1]));
                            if p == b && q == c {
                                self.emit(151, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::MinU, b, c)));
                            } else if p == c && q == b {
                                self.emit(151, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::MaxU, b, c)));
                            }
                            // CSel(p <u q, 0, p - q) -> SatSubU(p, q) (exact for both `<u` and `<=u`!)
                            if self.const_u64(b) == Some(0) {
                                for cn in self.nodes_of(c) {
                                    if let ENode::Op { op: SuperOp::Sub, args: ca, .. } = *cn
                                        && self.find_const(ca[0]) == p
                                        && self.find_const(ca[1]) == q
                                    {
                                        self.emit(153, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::SatSubU, p, q)));
                                    }
                                }
                            }
                            // Mirrored `CSel(p <=u q, q - p, 0) -> SatSubU(q, p)` (exact for both `<u` and `<=u`!)
                            if self.const_u64(c) == Some(0) {
                                for bn in self.nodes_of(b) {
                                    if let ENode::Op { op: SuperOp::Sub, args: ba, .. } = *bn
                                        && self.find_const(ba[0]) == q
                                        && self.find_const(ba[1]) == p
                                    {
                                        self.emit(253, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::SatSubU, q, p)));
                                    }
                                }
                            }
                            // Saturating unsigned add (strictly `<u` for overflow / `<=u` for non-overflow so `y == 0` is exact!):
                            if cmp_op == SuperOp::ICmpULt && self.const_u64(b) == Some(mask) && p == c {
                                for cn in self.nodes_of(c) {
                                    if let ENode::Op { op: SuperOp::Add, args: ca, .. } = *cn {
                                        let (c0, c1) = (self.find_const(ca[0]), self.find_const(ca[1]));
                                        if c0 == q || c1 == q {
                                            self.emit(253, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::SatAddU, c0, c1)));
                                        }
                                    }
                                }
                            }
                            if cmp_op == SuperOp::ICmpULe && self.const_u64(c) == Some(mask) && q == b {
                                for bn in self.nodes_of(b) {
                                    if let ENode::Op { op: SuperOp::Add, args: ba, .. } = *bn {
                                        let (b0, b1) = (self.find_const(ba[0]), self.find_const(ba[1]));
                                        if b0 == p || b1 == p {
                                            self.emit(253, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::SatAddU, b0, b1)));
                                        }
                                    }
                                }
                            }
                        }
                        ENode::Op { op: SuperOp::ICmpSGe0, args: aa, .. } => {
                            let x = self.find_const(aa[0]);
                            if b == x {
                                for cn in self.nodes_of(c) {
                                    if let ENode::Op { op: SuperOp::Neg, args: ca, .. } = *cn
                                        && self.find_const(ca[0]) == x
                                    {
                                        self.emit(152, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Abs, x)));
                                    }
                                }
                            }
                        }
                        // `CSel(Ubfx(x, s, 1), b, c) -> CSel(AndImm(x, 1 << s), b, c)` (fuses straight into ARM64 `tst + csel`!)
                        ENode::Op { op: SuperOp::Ubfx, args: aa, imm: bf, .. } => {
                            let lsb = ((bf & 63) as u32).min(bits - 1);
                            let fw = (((bf >> 8) & 63) as u32).clamp(1, bits - lsb);
                            if fw == 1 && lsb > 0 && lsb < bits {
                                let x = self.find_const(aa[0]);
                                self.emit(259, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::UnaryImm(SuperOp::AndImm, RefId::Class(x), (1u64 << lsb) & mask),
                                    BuildStep::Ternary(SuperOp::CSel, RefId::Temp(0), RefId::Class(b), RefId::Class(c)),
                                ]));
                            }
                        }
                        _ => {}
                    }
                }
            }
            SuperOp::CSInc | SuperOp::CSInv | SuperOp::CSNeg => {
                if op == SuperOp::CSNeg && b == c {
                    // CSNeg(ICmpSGe0(x), x, x) = Abs(x)
                    for an in self.nodes_of(a) {
                        if let ENode::Op { op: SuperOp::ICmpSGe0, args: aa, .. } = *an
                            && self.find_const(aa[0]) == b
                        {
                            self.emit(152, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Abs, b)));
                        }
                    }
                }
                if let Some(0) = self.const_u64(a) {
                    let fallback = match op {
                        SuperOp::CSInc => ENode::unary_imm(SuperOp::AddImm, c, 1),
                        SuperOp::CSInv => ENode::unary(SuperOp::Not, c),
                        SuperOp::CSNeg => ENode::unary(SuperOp::Neg, c),
                        _ => unreachable!(),
                    };
                    self.emit(260, iter, cfg, hits, out, cid, Action::AddNode(fallback));
                } else if da.is_non_zero() {
                    self.emit(260, iter, cfg, hits, out, cid, Action::UnionClass(b));
                } else if op == SuperOp::CSInc && self.const_u64(b) == Some(0) && self.const_u64(c) == Some(0) {
                    self.emit(260, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::ICmpEq0, a)));
                } else if op == SuperOp::CSInv && self.const_u64(b) == Some(0) && self.const_u64(c) == Some(mask) {
                    self.emit(260, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                } else if op == SuperOp::CSNeg && self.const_u64(b) == Some(0) && self.const_u64(c) == Some(0) {
                    self.emit(260, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                }
                // Strip redundant `ICmpNe(x, 0)` and fold `Ubfx(x, s, 1) -> AndImm(x, 1 << s)` feeding `CSInc`/`CSInv`/`CSNeg`!
                for an in self.nodes_of(a) {
                    match *an {
                        ENode::Op { op: SuperOp::ICmpNe, args: aa, .. } => {
                            let (a0, a1) = (self.find_const(aa[0]), self.find_const(aa[1]));
                            if self.const_u64(a1) == Some(0) {
                                self.emit(260, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(op, a0, b, c)));
                            } else if self.const_u64(a0) == Some(0) {
                                self.emit(260, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(op, a1, b, c)));
                            }
                        }
                        ENode::Op { op: SuperOp::Ubfx, args: aa, imm: bf, .. } => {
                            let lsb = ((bf & 63) as u32).min(bits - 1);
                            let fw = (((bf >> 8) & 63) as u32).clamp(1, bits - lsb);
                            if fw == 1 && lsb > 0 && lsb < bits {
                                let x = self.find_const(aa[0]);
                                self.emit(260, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::UnaryImm(SuperOp::AndImm, RefId::Class(x), (1u64 << lsb) & mask),
                                    BuildStep::Ternary(op, RefId::Temp(0), RefId::Class(b), RefId::Class(c)),
                                ]));
                            }
                        }
                        _ => {}
                    }
                }
            }
            SuperOp::Abs => {
                for an in self.nodes_of(a) {
                    if let ENode::Op { op: SuperOp::Neg | SuperOp::Abs, args: aa, .. } = *an {
                        self.emit(154, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::Abs, self.find_const(aa[0]))));
                    }
                }
            }
            SuperOp::MinS => {
                if a == b || da.s_max <= db.s_min {
                    self.emit(156, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if db.s_max <= da.s_min {
                    self.emit(156, iter, cfg, hits, out, cid, Action::UnionClass(b));
                }
                // Absorption: MinS(a, MaxS(a, x)) = a; constant fold MinS(MinS(x, c1), c2)
                for (x, y) in [(a, b), (b, a)] {
                    for yn in self.nodes_of(y) {
                        match *yn {
                            ENode::Op { op: SuperOp::MaxS, args: ya, .. }
                                if self.find_const(ya[0]) == x || self.find_const(ya[1]) == x =>
                            {
                                self.emit(157, iter, cfg, hits, out, cid, Action::UnionClass(x));
                            }
                            ENode::Op { op: SuperOp::MinS, args: ya, .. } => {
                                if let Some(c1) = self.const_u64(x) {
                                    let (y0, y1) = (self.find_const(ya[0]), self.find_const(ya[1]));
                                    for (u, kc) in [(y0, y1), (y1, y0)] {
                                        if let Some(c2) = self.const_u64(kc) {
                                            let m = ty.sext_i64(c1).min(ty.sext_i64(c2)) as u64 & mask;
                                            self.emit(158, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                BuildStep::Const(m),
                                                BuildStep::Binary(SuperOp::MinS, RefId::Class(u), RefId::Temp(0)),
                                            ]));
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            SuperOp::MaxS => {
                if a == b || da.s_min >= db.s_max {
                    self.emit(156, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if db.s_min >= da.s_max {
                    self.emit(156, iter, cfg, hits, out, cid, Action::UnionClass(b));
                }
                for (x, y) in [(a, b), (b, a)] {
                    for yn in self.nodes_of(y) {
                        match *yn {
                            ENode::Op { op: SuperOp::MinS, args: ya, .. }
                                if self.find_const(ya[0]) == x || self.find_const(ya[1]) == x =>
                            {
                                self.emit(157, iter, cfg, hits, out, cid, Action::UnionClass(x));
                            }
                            ENode::Op { op: SuperOp::MaxS, args: ya, .. } => {
                                if let Some(c1) = self.const_u64(x) {
                                    let (y0, y1) = (self.find_const(ya[0]), self.find_const(ya[1]));
                                    for (u, kc) in [(y0, y1), (y1, y0)] {
                                        if let Some(c2) = self.const_u64(kc) {
                                            let m = ty.sext_i64(c1).max(ty.sext_i64(c2)) as u64 & mask;
                                            self.emit(158, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                BuildStep::Const(m),
                                                BuildStep::Binary(SuperOp::MaxS, RefId::Class(u), RefId::Temp(0)),
                                            ]));
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            SuperOp::MinU => {
                if a == b || da.u_max <= db.u_min {
                    self.emit(156, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if db.u_max <= da.u_min {
                    self.emit(156, iter, cfg, hits, out, cid, Action::UnionClass(b));
                }
                for (x, y) in [(a, b), (b, a)] {
                    for yn in self.nodes_of(y) {
                        match *yn {
                            ENode::Op { op: SuperOp::MaxU, args: ya, .. }
                                if self.find_const(ya[0]) == x || self.find_const(ya[1]) == x =>
                            {
                                self.emit(157, iter, cfg, hits, out, cid, Action::UnionClass(x));
                            }
                            ENode::Op { op: SuperOp::MinU, args: ya, .. } => {
                                if let Some(c1) = self.const_u64(x) {
                                    let (y0, y1) = (self.find_const(ya[0]), self.find_const(ya[1]));
                                    for (u, kc) in [(y0, y1), (y1, y0)] {
                                        if let Some(c2) = self.const_u64(kc) {
                                            let m = c1.min(c2) & mask;
                                            self.emit(158, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                BuildStep::Const(m),
                                                BuildStep::Binary(SuperOp::MinU, RefId::Class(u), RefId::Temp(0)),
                                            ]));
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            SuperOp::MaxU => {
                if a == b || da.u_min >= db.u_max {
                    self.emit(156, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if db.u_min >= da.u_max {
                    self.emit(156, iter, cfg, hits, out, cid, Action::UnionClass(b));
                }
                for (x, y) in [(a, b), (b, a)] {
                    for yn in self.nodes_of(y) {
                        match *yn {
                            ENode::Op { op: SuperOp::MinU, args: ya, .. }
                                if self.find_const(ya[0]) == x || self.find_const(ya[1]) == x =>
                            {
                                self.emit(157, iter, cfg, hits, out, cid, Action::UnionClass(x));
                            }
                            ENode::Op { op: SuperOp::MaxU, args: ya, .. } => {
                                if let Some(c1) = self.const_u64(x) {
                                    let (y0, y1) = (self.find_const(ya[0]), self.find_const(ya[1]));
                                    for (u, kc) in [(y0, y1), (y1, y0)] {
                                        if let Some(c2) = self.const_u64(kc) {
                                            let m = c1.max(c2) & mask;
                                            self.emit(158, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                BuildStep::Const(m),
                                                BuildStep::Binary(SuperOp::MaxU, RefId::Class(u), RefId::Temp(0)),
                                            ]));
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            SuperOp::SatAddU => {
                if self.const_u64(b) == Some(0) {
                    self.emit(159, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if self.const_u64(a) == Some(0) {
                    self.emit(159, iter, cfg, hits, out, cid, Action::UnionClass(b));
                } else if self.const_u64(a) == Some(mask) || self.const_u64(b) == Some(mask) {
                    self.emit(159, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(mask)));
                } else if (da.u_max as u128) + (db.u_max as u128) <= mask as u128 {
                    // Lattice proves zero unsigned overflow -> plain 1-cycle Add!
                    self.emit(159, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Add, a, b)));
                }
            }
            SuperOp::SatSubU => {
                if a == b || self.const_u64(a) == Some(0) || da.u_max <= db.u_min {
                    self.emit(159, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                } else if self.const_u64(b) == Some(0) {
                    self.emit(159, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if da.u_min >= db.u_max {
                    // Lattice proves zero underflow -> plain 1-cycle Sub!
                    self.emit(159, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::Sub, a, b)));
                }
            }
            SuperOp::SatAddS => {
                if self.const_u64(b) == Some(0) {
                    self.emit(159, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if self.const_u64(a) == Some(0) {
                    self.emit(159, iter, cfg, hits, out, cid, Action::UnionClass(b));
                }
            }
            SuperOp::SatSubS => {
                if a == b {
                    self.emit(159, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst(0)));
                } else if self.const_u64(b) == Some(0) {
                    self.emit(159, iter, cfg, hits, out, cid, Action::UnionClass(a));
                }
            }
            _ => {}
        }
        let _ = dc;
    }

    // ========================================================================
    // Phase 5: Minotaur-Style 128-Bit NEON SIMD Rewrite Rules (Rules 200..=245)
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    fn match_neon_rules(
        &self,
        cid: EClassId,
        op: SuperOp,
        args: [EClassId; 3],
        imm: u64,
        _imm_hi: u64,
        iter: usize,
        cfg: &SaturationCfg,
        hits: &mut HashMap<u32, usize>,
        out: &mut Vec<(u32, EClassId, Action)>,
    ) {
        let a = self.find_const(args[0]);
        let b = self.find_const(args[1]);
        let c = self.find_const(args[2]);
        let ca = self.const_v128(a);
        let cb = self.const_v128(b);

        match op {
            SuperOp::Copy => {
                self.emit(200, iter, cfg, hits, out, cid, Action::UnionClass(a));
            }
            SuperOp::VecAdd16B | SuperOp::VecAdd8H | SuperOp::VecAdd4S | SuperOp::VecAdd2D => {
                if ca == Some(Val128::ZERO) {
                    self.emit(201, iter, cfg, hits, out, cid, Action::UnionClass(b));
                } else if cb == Some(Val128::ZERO) {
                    self.emit(201, iter, cfg, hits, out, cid, Action::UnionClass(a));
                }
                if a == b {
                    if op == SuperOp::VecAdd4S {
                        self.emit(202, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::VecShl4S, a, 1)));
                    } else if op == SuperOp::VecAdd2D {
                        self.emit(202, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::VecShl2D, a, 1)));
                    }
                }
                let sub_op = match op {
                    SuperOp::VecAdd16B => SuperOp::VecSub16B,
                    SuperOp::VecAdd8H => SuperOp::VecSub8H,
                    SuperOp::VecAdd4S => SuperOp::VecSub4S,
                    _ => SuperOp::VecSub2D,
                };
                // (x - y) + y = x, and lane-wise Hacker's Delight `(p | q) + (p & q) = p + q`!
                for (x, y) in [(a, b), (b, a)] {
                    for xn in self.nodes_of(x) {
                        match *xn {
                            ENode::Op { op: xop, args: xa, .. }
                                if xop == sub_op && self.find_const(xa[1]) == y =>
                            {
                                self.emit(203, iter, cfg, hits, out, cid, Action::UnionClass(self.find_const(xa[0])));
                            }
                            ENode::Op { op: SuperOp::VecOr, args: xa, .. } => {
                                let (p, q) = (self.find_const(xa[0]), self.find_const(xa[1]));
                                for yn in self.nodes_of(y) {
                                    if let ENode::Op { op: SuperOp::VecAnd, args: ya, .. } = *yn {
                                        let (yp, yq) = (self.find_const(ya[0]), self.find_const(ya[1]));
                                        if (p == yp && q == yq) || (p == yq && q == yp) {
                                            self.emit(203, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(op, p, q)));
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            SuperOp::VecSub16B | SuperOp::VecSub8H | SuperOp::VecSub4S | SuperOp::VecSub2D => {
                if a == b {
                    self.emit(204, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst_vec(0, 0)));
                } else if cb == Some(Val128::ZERO) {
                    self.emit(205, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if ca == Some(Val128::ZERO) {
                    // Double NEON lane negation: `0 - (0 - x) = x`!
                    for bn in self.nodes_of(b) {
                        if let ENode::Op { op: bop, args: ba, .. } = *bn
                            && bop == op
                            && self.const_v128(self.find_const(ba[0])) == Some(Val128::ZERO)
                        {
                            self.emit(205, iter, cfg, hits, out, cid, Action::UnionClass(self.find_const(ba[1])));
                        }
                    }
                }
                let add_op = match op {
                    SuperOp::VecSub16B => SuperOp::VecAdd16B,
                    SuperOp::VecSub8H => SuperOp::VecAdd8H,
                    SuperOp::VecSub4S => SuperOp::VecAdd4S,
                    _ => SuperOp::VecAdd2D,
                };
                for an in self.nodes_of(a) {
                    if let ENode::Op { op: aop, args: aa, .. } = *an
                        && aop == add_op
                    {
                        let (a0, a1) = (self.find_const(aa[0]), self.find_const(aa[1]));
                        if a0 == b {
                            self.emit(206, iter, cfg, hits, out, cid, Action::UnionClass(a1));
                        } else if a1 == b {
                            self.emit(206, iter, cfg, hits, out, cid, Action::UnionClass(a0));
                        }
                    }
                }
                // Lane-wise zero-borrow identity: `a - (a & x) == VecBic(a, x)`!
                for bn in self.nodes_of(b) {
                    if let ENode::Op { op: SuperOp::VecAnd, args: ba, .. } = *bn {
                        let (b0, b1) = (self.find_const(ba[0]), self.find_const(ba[1]));
                        if b0 == a {
                            self.emit(206, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecBic, a, b1)));
                        } else if b1 == a {
                            self.emit(206, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecBic, a, b0)));
                        }
                    }
                }
                // Minotaur NEON `vabs.4s` discovery: `m = VecSShr4S(x, 31); VecSub4S(VecXor(x, m), m) -> VecAbs4S(x)`!
                if op == SuperOp::VecSub4S {
                    for bn in self.nodes_of(b) {
                        if let ENode::Op { op: SuperOp::VecSShr4S, args: ba, imm: 31, .. } = *bn {
                            let x = self.find_const(ba[0]);
                            for an in self.nodes_of(a) {
                                if let ENode::Op { op: SuperOp::VecXor, args: aa, .. } = *an {
                                    let (a0, a1) = (self.find_const(aa[0]), self.find_const(aa[1]));
                                    if (a0 == x && a1 == b) || (a1 == x && a0 == b) {
                                        self.emit(207, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::VecAbs4S, x)));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            SuperOp::VecMul4S => {
                for (x, kc) in [(a, cb), (b, ca)] {
                    if let Some(kv) = kc {
                        let lanes = kv.to_lanes_u32();
                        if lanes == [0; 4] {
                            self.emit(208, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst_vec(0, 0)));
                        } else if lanes == [1; 4] {
                            self.emit(209, iter, cfg, hits, out, cid, Action::UnionClass(x));
                        } else if lanes == [u32::MAX; 4] {
                            self.emit(209, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                BuildStep::ConstVec(0, 0),
                                BuildStep::Binary(SuperOp::VecSub4S, RefId::Temp(0), RefId::Class(x)),
                            ]));
                        } else if lanes == [lanes[0]; 4] {
                            let k = lanes[0];
                            if k.is_power_of_two() {
                                self.emit(210, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::VecShl4S, x, k.trailing_zeros() as u64)));
                            } else if k > 2 && (k - 1).is_power_of_two() {
                                // `x * (2^s + 1) == x + (x << s)` (replaces 3-cycle NEON `mul` with 2-cycle `shl + add`!)
                                let sh = (k - 1).trailing_zeros() as u64;
                                self.emit(210, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::UnaryImm(SuperOp::VecShl4S, RefId::Class(x), sh),
                                    BuildStep::Binary(SuperOp::VecAdd4S, RefId::Class(x), RefId::Temp(0)),
                                ]));
                            } else if k >= 3 && k < u32::MAX && (k + 1).is_power_of_two() {
                                // `x * (2^s - 1) == (x << s) - x`
                                let sh = (k + 1).trailing_zeros() as u64;
                                self.emit(210, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                    BuildStep::UnaryImm(SuperOp::VecShl4S, RefId::Class(x), sh),
                                    BuildStep::Binary(SuperOp::VecSub4S, RefId::Temp(0), RefId::Class(x)),
                                ]));
                            }
                        }
                    }
                }
            }
            SuperOp::VecMul8H => {
                for (x, kc) in [(a, cb), (b, ca)] {
                    if let Some(kv) = kc {
                        let lanes = kv.to_lanes_u16();
                        if lanes == [0; 8] {
                            self.emit(211, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst_vec(0, 0)));
                        } else if lanes == [1; 8] {
                            self.emit(212, iter, cfg, hits, out, cid, Action::UnionClass(x));
                        }
                    }
                }
            }
            SuperOp::VecAnd => {
                if a == b {
                    self.emit(213, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if ca == Some(Val128::ZERO) || cb == Some(Val128::ZERO) {
                    self.emit(214, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst_vec(0, 0)));
                } else if ca == Some(Val128::ALL_ONES) {
                    self.emit(215, iter, cfg, hits, out, cid, Action::UnionClass(b));
                } else if cb == Some(Val128::ALL_ONES) {
                    self.emit(215, iter, cfg, hits, out, cid, Action::UnionClass(a));
                }
                for (x, y) in [(a, b), (b, a)] {
                    let cx = self.const_v128(x);
                    for yn in self.nodes_of(y) {
                        match *yn {
                            ENode::Op { op: SuperOp::VecNot, args: ya, .. } => {
                                let z = self.find_const(ya[0]);
                                if z == x {
                                    self.emit(216, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst_vec(0, 0)));
                                } else {
                                    self.emit(217, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecBic, x, z)));
                                }
                            }
                            // Wave 93 Rule 266: NEON Boolean absorption `x & (x | z) == x`!
                            ENode::Op { op: SuperOp::VecOr, args: ya, .. } => {
                                let (y0, y1) = (self.find_const(ya[0]), self.find_const(ya[1]));
                                if y0 == x || y1 == x {
                                    self.emit(266, iter, cfg, hits, out, cid, Action::UnionClass(x));
                                }
                            }
                            // Wave 93 Rule 266: `VecAnd(VecAnd(u, K1), K2) -> VecAnd(u, K1 & K2)` (collapses double hashbrown masks!).
                            ENode::Op { op: SuperOp::VecAnd, args: ya, .. } => {
                                if let Some(k2) = cx {
                                    let (y0, y1) = (self.find_const(ya[0]), self.find_const(ya[1]));
                                    for (u, kc) in [(y0, y1), (y1, y0)] {
                                        if let Some(k1) = self.const_v128(kc) {
                                            self.emit(266, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                BuildStep::ConstVec(k1.lo & k2.lo, k1.hi & k2.hi),
                                                BuildStep::Binary(SuperOp::VecAnd, RefId::Class(u), RefId::Temp(0)),
                                            ]));
                                        }
                                    }
                                }
                            }
                            // Wave 93 Rule 266: `VecAnd(VecBic(u, K1), K2) -> VecAnd(u, K2 & !K1)`.
                            ENode::Op { op: SuperOp::VecBic, args: ya, .. } => {
                                if let Some(k2) = cx
                                    && let Some(k1) = self.const_v128(self.find_const(ya[1]))
                                {
                                    self.emit(266, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                        BuildStep::ConstVec(k2.lo & !k1.lo, k2.hi & !k1.hi),
                                        BuildStep::Binary(SuperOp::VecAnd, RefId::Class(self.find_const(ya[0])), RefId::Temp(0)),
                                    ]));
                                }
                            }
                            // Wave 93 Rule 267: `VecAnd(VecXor(u, K), M) -> VecAnd(u, M)` when `K & M == 0`
                            // (kills dead low-bit tag XORs before `0x80` sign extraction in hashbrown NEON!).
                            ENode::Op { op: SuperOp::VecXor, args: ya, .. } => {
                                if let Some(m) = cx {
                                    let (y0, y1) = (self.find_const(ya[0]), self.find_const(ya[1]));
                                    for (u, kc) in [(y0, y1), (y1, y0)] {
                                        if let Some(k) = self.const_v128(kc)
                                            && (k.lo & m.lo) == 0
                                            && (k.hi & m.hi) == 0
                                        {
                                            self.emit(267, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecAnd, u, x)));
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            SuperOp::VecOr => {
                if a == b {
                    self.emit(218, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if ca == Some(Val128::ZERO) {
                    self.emit(219, iter, cfg, hits, out, cid, Action::UnionClass(b));
                } else if cb == Some(Val128::ZERO) {
                    self.emit(219, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if ca == Some(Val128::ALL_ONES) || cb == Some(Val128::ALL_ONES) {
                    self.emit(220, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst_vec(u64::MAX, u64::MAX)));
                }
                // NEON `vbsl` fusion, consensus, Boolean absorption & constant-mask associativity!
                for (l, r) in [(a, b), (b, a)] {
                    let cr = self.const_v128(r);
                    for ln in self.nodes_of(l) {
                        match *ln {
                            ENode::Op { op: SuperOp::VecAnd, args: la, .. } => {
                                let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                // Wave 93 Rule 266: NEON Boolean absorption `r | (r & z) == r`!
                                if l0 == r || l1 == r {
                                    self.emit(266, iter, cfg, hits, out, cid, Action::UnionClass(r));
                                }
                                for rn in self.nodes_of(r) {
                                    if let ENode::Op { op: SuperOp::VecBic, args: ra, .. } = *rn {
                                        let (rc_val, rm) = (self.find_const(ra[0]), self.find_const(ra[1]));
                                        if (l0 == rc_val && l1 == rm) || (l1 == rc_val && l0 == rm) {
                                            self.emit(221, iter, cfg, hits, out, cid, Action::UnionClass(rc_val));
                                        } else if l0 == rm {
                                            self.emit(221, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::VecBsl, rm, l1, rc_val)));
                                        } else if l1 == rm {
                                            self.emit(221, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::VecBsl, rm, l0, rc_val)));
                                        }
                                    }
                                }
                            }
                            // Wave 93 Rule 266: `VecOr(VecOr(u, K1), K2) -> VecOr(u, K1 | K2)`.
                            ENode::Op { op: SuperOp::VecOr, args: la, .. } => {
                                if let Some(k2) = cr {
                                    let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                    for (u, kc) in [(l0, l1), (l1, l0)] {
                                        if let Some(k1) = self.const_v128(kc) {
                                            self.emit(266, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                BuildStep::ConstVec(k1.lo | k2.lo, k1.hi | k2.hi),
                                                BuildStep::Binary(SuperOp::VecOr, RefId::Class(u), RefId::Temp(0)),
                                            ]));
                                        }
                                    }
                                }
                            }
                            // Wave 93 Rule 267: `VecOr(VecXor(u, K), M) -> VecOr(u, M)` when `(K & !M) == 0`.
                            ENode::Op { op: SuperOp::VecXor, args: la, .. } => {
                                if let Some(m) = cr {
                                    let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                    for (u, kc) in [(l0, l1), (l1, l0)] {
                                        if let Some(k) = self.const_v128(kc)
                                            && (k.lo & !m.lo) == 0
                                            && (k.hi & !m.hi) == 0
                                        {
                                            self.emit(267, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecOr, u, r)));
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            SuperOp::VecXor => {
                if a == b {
                    self.emit(222, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst_vec(0, 0)));
                } else if ca == Some(Val128::ZERO) {
                    self.emit(223, iter, cfg, hits, out, cid, Action::UnionClass(b));
                } else if cb == Some(Val128::ZERO) {
                    self.emit(223, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if ca == Some(Val128::ALL_ONES) {
                    self.emit(224, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::VecNot, b)));
                } else if cb == Some(Val128::ALL_ONES) {
                    self.emit(224, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::VecNot, a)));
                }
                for (x, y) in [(a, b), (b, a)] {
                    let cx = self.const_v128(x);
                    for yn in self.nodes_of(y) {
                        match *yn {
                            // Apple Silicon 1-cycle `eor3`: `(p ^ q) ^ x -> VecEor3(p, q, x)` + cancellation + const folding!
                            ENode::Op { op: SuperOp::VecXor, args: ya, .. } => {
                                let (p, q) = (self.find_const(ya[0]), self.find_const(ya[1]));
                                if p == x {
                                    self.emit(225, iter, cfg, hits, out, cid, Action::UnionClass(q));
                                } else if q == x {
                                    self.emit(225, iter, cfg, hits, out, cid, Action::UnionClass(p));
                                } else if let Some(k2) = cx {
                                    // Wave 93 Rule 267: `VecXor(VecXor(u, K1), K2) -> VecXor(u, K1 ^ K2)`!
                                    if let Some(k1) = self.const_v128(q) {
                                        self.emit(267, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::ConstVec(k1.lo ^ k2.lo, k1.hi ^ k2.hi),
                                            BuildStep::Binary(SuperOp::VecXor, RefId::Class(p), RefId::Temp(0)),
                                        ]));
                                    } else if let Some(k1) = self.const_v128(p) {
                                        self.emit(267, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::ConstVec(k1.lo ^ k2.lo, k1.hi ^ k2.hi),
                                            BuildStep::Binary(SuperOp::VecXor, RefId::Class(q), RefId::Temp(0)),
                                        ]));
                                    } else {
                                        self.emit(226, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::VecEor3, p, q, x)));
                                    }
                                } else {
                                    self.emit(226, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::VecEor3, p, q, x)));
                                }
                            }
                            // Classic NEON XOR-blend -> `vbsl`: `c ^ (m & (b ^ c)) -> VecBsl(m, b, c)`!
                            ENode::Op { op: SuperOp::VecAnd, args: ya, .. } => {
                                let (y0, y1) = (self.find_const(ya[0]), self.find_const(ya[1]));
                                for (m_cls, xor_cls) in [(y0, y1), (y1, y0)] {
                                    for xn in self.nodes_of(xor_cls) {
                                        if let ENode::Op { op: SuperOp::VecXor, args: xa, .. } = *xn {
                                            let (x0, x1) = (self.find_const(xa[0]), self.find_const(xa[1]));
                                            if x0 == x {
                                                self.emit(227, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::VecBsl, m_cls, x1, x)));
                                            } else if x1 == x {
                                                self.emit(227, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::VecBsl, m_cls, x0, x)));
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            SuperOp::VecNot => {
                for an in self.nodes_of(a) {
                    match *an {
                        ENode::Op { op: SuperOp::VecNot, args: aa, .. } => {
                            self.emit(228, iter, cfg, hits, out, cid, Action::UnionClass(self.find_const(aa[0])));
                        }
                        ENode::Op { op: SuperOp::VecAnd, args: aa, .. } => {
                            let (a0, a1) = (self.find_const(aa[0]), self.find_const(aa[1]));
                            for n0 in self.nodes_of(a0) {
                                if let ENode::Op { op: SuperOp::VecNot, args: p, .. } = *n0 {
                                    for n1 in self.nodes_of(a1) {
                                        if let ENode::Op { op: SuperOp::VecNot, args: q, .. } = *n1 {
                                            self.emit(229, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecOr, self.find_const(p[0]), self.find_const(q[0]))));
                                        }
                                    }
                                }
                            }
                        }
                        ENode::Op { op: SuperOp::VecOr, args: aa, .. } => {
                            let (a0, a1) = (self.find_const(aa[0]), self.find_const(aa[1]));
                            for n0 in self.nodes_of(a0) {
                                if let ENode::Op { op: SuperOp::VecNot, args: p, .. } = *n0 {
                                    for n1 in self.nodes_of(a1) {
                                        if let ENode::Op { op: SuperOp::VecNot, args: q, .. } = *n1 {
                                            self.emit(229, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecAnd, self.find_const(p[0]), self.find_const(q[0]))));
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            SuperOp::VecBic => {
                if a == b || cb == Some(Val128::ALL_ONES) || ca == Some(Val128::ZERO) {
                    self.emit(230, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst_vec(0, 0)));
                } else if cb == Some(Val128::ZERO) {
                    self.emit(230, iter, cfg, hits, out, cid, Action::UnionClass(a));
                }
                for bn in self.nodes_of(b) {
                    if let ENode::Op { op: SuperOp::VecNot, args: ba, .. } = *bn {
                        self.emit(231, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecAnd, a, self.find_const(ba[0]))));
                    }
                }
                // Wave 93 Rule 266: `VecBic(VecAnd(u, K1), K2) -> VecAnd(u, K1 & !K2)` & `VecBic(VecBic(u, K1), K2) -> VecBic(u, K1 | K2)`.
                if let Some(k2) = cb {
                    for an in self.nodes_of(a) {
                        match *an {
                            ENode::Op { op: SuperOp::VecAnd, args: aa, .. } => {
                                let (a0, a1) = (self.find_const(aa[0]), self.find_const(aa[1]));
                                for (u, kc) in [(a0, a1), (a1, a0)] {
                                    if let Some(k1) = self.const_v128(kc) {
                                        self.emit(266, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::ConstVec(k1.lo & !k2.lo, k1.hi & !k2.hi),
                                            BuildStep::Binary(SuperOp::VecAnd, RefId::Class(u), RefId::Temp(0)),
                                        ]));
                                    }
                                }
                            }
                            ENode::Op { op: SuperOp::VecBic, args: aa, .. } => {
                                if let Some(k1) = self.const_v128(self.find_const(aa[1])) {
                                    self.emit(266, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                        BuildStep::ConstVec(k1.lo | k2.lo, k1.hi | k2.hi),
                                        BuildStep::Binary(SuperOp::VecBic, RefId::Class(self.find_const(aa[0])), RefId::Temp(0)),
                                    ]));
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            SuperOp::VecEor3 => {
                if a == b {
                    self.emit(232, iter, cfg, hits, out, cid, Action::UnionClass(c));
                } else if b == c {
                    self.emit(232, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else if a == c {
                    self.emit(232, iter, cfg, hits, out, cid, Action::UnionClass(b));
                } else if ca == Some(Val128::ZERO) {
                    self.emit(232, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecXor, b, c)));
                } else if cb == Some(Val128::ZERO) {
                    self.emit(232, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecXor, a, c)));
                } else if self.const_v128(c) == Some(Val128::ZERO) {
                    self.emit(232, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecXor, a, b)));
                }
            }
            SuperOp::VecBsl => {
                if b == c {
                    self.emit(233, iter, cfg, hits, out, cid, Action::UnionClass(b));
                } else if ca == Some(Val128::ALL_ONES) {
                    self.emit(233, iter, cfg, hits, out, cid, Action::UnionClass(b));
                } else if ca == Some(Val128::ZERO) {
                    self.emit(233, iter, cfg, hits, out, cid, Action::UnionClass(c));
                } else if self.const_v128(c) == Some(Val128::ZERO) {
                    self.emit(233, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecAnd, a, b)));
                } else if cb == Some(Val128::ZERO) {
                    self.emit(233, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecBic, c, a)));
                } else if cb == Some(Val128::ALL_ONES) {
                    self.emit(233, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecOr, a, c)));
                } else if b == a {
                    // `(a & a) | (!a & c) = a | c`
                    self.emit(233, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecOr, a, c)));
                } else if c == a {
                    // `(a & b) | (!a & a) = a & b`
                    self.emit(233, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecAnd, a, b)));
                }
                for bn in self.nodes_of(b) {
                    match *bn {
                        ENode::Op { op: SuperOp::VecBsl, args: ba, .. } if self.find_const(ba[0]) == a => {
                            self.emit(234, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::VecBsl, a, self.find_const(ba[1]), c)));
                        }
                        // Wave 93 Rule 267: `VecBsl(m, VecAnd(m, x), y) -> VecBsl(m, x, y)`.
                        ENode::Op { op: SuperOp::VecAnd, args: ba, .. } => {
                            let (b0, b1) = (self.find_const(ba[0]), self.find_const(ba[1]));
                            if b0 == a {
                                self.emit(267, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::VecBsl, a, b1, c)));
                            } else if b1 == a {
                                self.emit(267, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::VecBsl, a, b0, c)));
                            }
                        }
                        _ => {}
                    }
                }
                for cn in self.nodes_of(c) {
                    match *cn {
                        ENode::Op { op: SuperOp::VecBsl, args: ca_args, .. } if self.find_const(ca_args[0]) == a => {
                            self.emit(234, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::VecBsl, a, b, self.find_const(ca_args[2]))));
                        }
                        // Wave 93 Rule 267: `VecBsl(m, x, VecBic(y, m)) -> VecBsl(m, x, y)`.
                        ENode::Op { op: SuperOp::VecBic, args: ca_args, .. } if self.find_const(ca_args[1]) == a => {
                            self.emit(267, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::VecBsl, a, b, self.find_const(ca_args[0]))));
                        }
                        _ => {}
                    }
                }
                for an in self.nodes_of(a) {
                    match *an {
                        // VecBsl(VecNot(m), b, c) = VecBsl(m, c, b)
                        ENode::Op { op: SuperOp::VecNot, args: aa, .. } => {
                            self.emit(234, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::VecBsl, self.find_const(aa[0]), c, b)));
                        }
                        // Minotaur NEON `vsmax.4s` / `vsmin.4s` / `vabs.4s` discovery from `cmgt + bsl`!
                        ENode::Op { op: SuperOp::VecCmGt4S, args: aa, .. } => {
                            let (p, q) = (self.find_const(aa[0]), self.find_const(aa[1]));
                            if p == b && q == c {
                                self.emit(235, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecSMax4S, b, c)));
                            } else if p == c && q == b {
                                self.emit(235, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(SuperOp::VecSMin4S, b, c)));
                            }
                            // `VecBsl(VecCmGt4S(x, 0), x, 0 - x) -> VecAbs4S(x)` and `VecBsl(VecCmGt4S(0, x), 0 - x, x) -> VecAbs4S(x)`!
                            if self.const_v128(q) == Some(Val128::ZERO) && p == b {
                                for cn in self.nodes_of(c) {
                                    if let ENode::Op { op: SuperOp::VecSub4S, args: ca_args, .. } = *cn
                                        && self.const_v128(self.find_const(ca_args[0])) == Some(Val128::ZERO)
                                        && self.find_const(ca_args[1]) == p
                                    {
                                        self.emit(248, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::VecAbs4S, p)));
                                    }
                                }
                            } else if self.const_v128(p) == Some(Val128::ZERO) && q == c {
                                for bn in self.nodes_of(b) {
                                    if let ENode::Op { op: SuperOp::VecSub4S, args: ba_args, .. } = *bn
                                        && self.const_v128(self.find_const(ba_args[0])) == Some(Val128::ZERO)
                                        && self.find_const(ba_args[1]) == q
                                    {
                                        self.emit(248, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::VecAbs4S, q)));
                                    }
                                }
                            }
                        }
                        // `VecBsl(VecCmGt2D(x, 0), x, 0 - x)` / `VecBsl(VecCmGt2D(0, x), 0 - x, x)` -> `VecAbs2D(x)`!
                        ENode::Op { op: SuperOp::VecCmGt2D, args: aa, .. } => {
                            let (p, q) = (self.find_const(aa[0]), self.find_const(aa[1]));
                            if self.const_v128(q) == Some(Val128::ZERO) && p == b {
                                for cn in self.nodes_of(c) {
                                    if let ENode::Op { op: SuperOp::VecSub2D, args: ca_args, .. } = *cn
                                        && self.const_v128(self.find_const(ca_args[0])) == Some(Val128::ZERO)
                                        && self.find_const(ca_args[1]) == p
                                    {
                                        self.emit(248, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::VecAbs2D, p)));
                                    }
                                }
                            } else if self.const_v128(p) == Some(Val128::ZERO) && q == c {
                                for bn in self.nodes_of(b) {
                                    if let ENode::Op { op: SuperOp::VecSub2D, args: ba_args, .. } = *bn
                                        && self.const_v128(self.find_const(ba_args[0])) == Some(Val128::ZERO)
                                        && self.find_const(ba_args[1]) == q
                                    {
                                        self.emit(248, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::VecAbs2D, q)));
                                    }
                                }
                            }
                        }
                        // `VecBsl(VecSShr4S(x, 31), 0 - x, x) -> VecAbs4S(x)`!
                        ENode::Op { op: SuperOp::VecSShr4S, args: aa, imm: s, .. }
                            if (s & 31) == 31 && self.find_const(aa[0]) == c =>
                        {
                            for bn in self.nodes_of(b) {
                                if let ENode::Op { op: SuperOp::VecSub4S, args: ba_args, .. } = *bn
                                    && self.const_v128(self.find_const(ba_args[0])) == Some(Val128::ZERO)
                                    && self.find_const(ba_args[1]) == c
                                {
                                    self.emit(248, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::VecAbs4S, c)));
                                }
                            }
                        }
                        // Minotaur NEON `cmeq(a, b)` select collapse: `VecBsl(VecCmEq*(a, b), a, b) == b`!
                        ENode::Op { op: SuperOp::VecCmEq16B | SuperOp::VecCmEq4S, args: aa, .. } => {
                            let (p, q) = (self.find_const(aa[0]), self.find_const(aa[1]));
                            if (p == b && q == c) || (p == c && q == b) {
                                self.emit(235, iter, cfg, hits, out, cid, Action::UnionClass(c));
                            }
                        }
                        _ => {}
                    }
                }
            }
            SuperOp::VecBit => {
                // VecBit(a, b, c) == VecBsl(c, b, a)
                self.emit(236, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::VecBsl, c, b, a)));
            }
            SuperOp::VecBif => {
                // VecBif(a, b, c) == VecBsl(c, a, b)
                self.emit(237, iter, cfg, hits, out, cid, Action::AddNode(ENode::ternary(SuperOp::VecBsl, c, a, b)));
            }
            SuperOp::VecAbs4S | SuperOp::VecAbs2D => {
                let sub_op = if op == SuperOp::VecAbs4S { SuperOp::VecSub4S } else { SuperOp::VecSub2D };
                for an in self.nodes_of(a) {
                    if let ENode::Op { op: aop, args: aa, .. } = *an {
                        if aop == op {
                            self.emit(238, iter, cfg, hits, out, cid, Action::UnionClass(a));
                        } else if aop == sub_op && self.const_v128(self.find_const(aa[0])) == Some(Val128::ZERO) {
                            // `abs(-x) == abs(x)`!
                            self.emit(248, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(op, self.find_const(aa[1]))));
                        }
                    }
                }
            }
            SuperOp::VecSMin4S
            | SuperOp::VecSMax4S
            | SuperOp::VecUMin4S
            | SuperOp::VecUMax4S
            | SuperOp::VecSMin16B
            | SuperOp::VecSMax16B
            | SuperOp::VecUMin16B
            | SuperOp::VecUMax16B => {
                if a == b {
                    self.emit(239, iter, cfg, hits, out, cid, Action::UnionClass(a));
                }
                // Unsigned identity / absorbing elements (`0` & `ALL_ONES`):
                let is_umin = matches!(op, SuperOp::VecUMin4S | SuperOp::VecUMin16B);
                let is_umax = matches!(op, SuperOp::VecUMax4S | SuperOp::VecUMax16B);
                if is_umin {
                    if ca == Some(Val128::ZERO) || cb == Some(Val128::ZERO) {
                        self.emit(249, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst_vec(0, 0)));
                    } else if ca == Some(Val128::ALL_ONES) {
                        self.emit(249, iter, cfg, hits, out, cid, Action::UnionClass(b));
                    } else if cb == Some(Val128::ALL_ONES) {
                        self.emit(249, iter, cfg, hits, out, cid, Action::UnionClass(a));
                    }
                } else if is_umax {
                    if ca == Some(Val128::ALL_ONES) || cb == Some(Val128::ALL_ONES) {
                        self.emit(249, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst_vec(u64::MAX, u64::MAX)));
                    } else if ca == Some(Val128::ZERO) {
                        self.emit(249, iter, cfg, hits, out, cid, Action::UnionClass(b));
                    } else if cb == Some(Val128::ZERO) {
                        self.emit(249, iter, cfg, hits, out, cid, Action::UnionClass(a));
                    }
                }
                let dual = match op {
                    SuperOp::VecSMin4S => SuperOp::VecSMax4S,
                    SuperOp::VecSMax4S => SuperOp::VecSMin4S,
                    SuperOp::VecUMin4S => SuperOp::VecUMax4S,
                    SuperOp::VecUMax4S => SuperOp::VecUMin4S,
                    SuperOp::VecSMin16B => SuperOp::VecSMax16B,
                    SuperOp::VecSMax16B => SuperOp::VecSMin16B,
                    SuperOp::VecUMin16B => SuperOp::VecUMax16B,
                    _ => SuperOp::VecUMin16B,
                };
                for (x, y) in [(a, b), (b, a)] {
                    let cx = self.const_v128(x);
                    for yn in self.nodes_of(y) {
                        if let ENode::Op { op: yop, args: ya, .. } = *yn {
                            let (y0, y1) = (self.find_const(ya[0]), self.find_const(ya[1]));
                            if yop == dual && (y0 == x || y1 == x) {
                                self.emit(240, iter, cfg, hits, out, cid, Action::UnionClass(x));
                            } else if yop == op {
                                // Associative NEON constant-clamp folding: `VecOp(VecOp(u, K1), K2) -> VecOp(u, op(K1, K2))`!
                                if let Some(k2) = cx {
                                    for (u, kc) in [(y0, y1), (y1, y0)] {
                                        if let Some(k1) = self.const_v128(kc) {
                                            let folded = eval_super_inst(
                                                &SuperInst::binary(op, 0, 1),
                                                &[k1, k2],
                                                SuperType::V128,
                                            );
                                            self.emit(249, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                BuildStep::ConstVec(folded.lo, folded.hi),
                                                BuildStep::Binary(op, RefId::Class(u), RefId::Temp(0)),
                                            ]));
                                        }
                                    }
                                }
                            } else if op == SuperOp::VecSMax4S
                                && yop == SuperOp::VecSub4S
                                && self.const_v128(y0) == Some(Val128::ZERO)
                                && y1 == x
                            {
                                // `VecSMax4S(x, 0 - x) == VecAbs4S(x)` (exact even for `INT32_MIN`!)
                                self.emit(248, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary(SuperOp::VecAbs4S, x)));
                            }
                        }
                    }
                }
            }
            SuperOp::VecCmEq16B | SuperOp::VecCmEq4S => {
                if a == b {
                    self.emit(241, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst_vec(u64::MAX, u64::MAX)));
                }
                // Wave 93 Rule 265 (`hashbrown` NEON tag-probe collapse):
                // `VecCmEq*(VecXor(x, y), 0) -> VecCmEq*(x, y)`, `VecCmEq*(VecSub*(x, y), 0) -> VecCmEq*(x, y)`,
                // `VecCmEq*(VecXor(x, K1), K2) -> VecCmEq*(x, K1 ^ K2)`,
                // `VecCmEq*(VecAdd*(x, K1), K2) -> VecCmEq*(x, K2 - K1)`, `VecCmEq*(VecSub*(x, K1), K2) -> VecCmEq*(x, K2 + K1)`!
                let (add_op, sub_op) = if op == SuperOp::VecCmEq16B {
                    (SuperOp::VecAdd16B, SuperOp::VecSub16B)
                } else {
                    (SuperOp::VecAdd4S, SuperOp::VecSub4S)
                };
                for (lhs, rhs) in [(a, b), (b, a)] {
                    if let Some(k2) = self.const_v128(rhs) {
                        for ln in self.nodes_of(lhs) {
                            match *ln {
                                ENode::Op { op: SuperOp::VecXor, args: la, .. } => {
                                    let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                    if k2 == Val128::ZERO {
                                        self.emit(265, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(op, l0, l1)));
                                    } else {
                                        for (u, kc) in [(l0, l1), (l1, l0)] {
                                            if let Some(k1) = self.const_v128(kc) {
                                                self.emit(265, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                    BuildStep::ConstVec(k1.lo ^ k2.lo, k1.hi ^ k2.hi),
                                                    BuildStep::Binary(op, RefId::Class(u), RefId::Temp(0)),
                                                ]));
                                            }
                                        }
                                    }
                                }
                                ENode::Op { op: lop, args: la, .. } if lop == sub_op => {
                                    let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                    if k2 == Val128::ZERO {
                                        self.emit(265, iter, cfg, hits, out, cid, Action::AddNode(ENode::binary(op, l0, l1)));
                                    } else if let Some(k1) = self.const_v128(l1) {
                                        let folded = eval_super_inst(&SuperInst::binary(add_op, 0, 1), &[k2, k1], SuperType::V128);
                                        self.emit(265, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                            BuildStep::ConstVec(folded.lo, folded.hi),
                                            BuildStep::Binary(op, RefId::Class(l0), RefId::Temp(0)),
                                        ]));
                                    }
                                }
                                ENode::Op { op: lop, args: la, .. } if lop == add_op => {
                                    let (l0, l1) = (self.find_const(la[0]), self.find_const(la[1]));
                                    for (u, kc) in [(l0, l1), (l1, l0)] {
                                        if let Some(k1) = self.const_v128(kc) {
                                            let folded = eval_super_inst(&SuperInst::binary(sub_op, 0, 1), &[k2, k1], SuperType::V128);
                                            self.emit(265, iter, cfg, hits, out, cid, Action::BuildSeq(vec![
                                                BuildStep::ConstVec(folded.lo, folded.hi),
                                                BuildStep::Binary(op, RefId::Class(u), RefId::Temp(0)),
                                            ]));
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            SuperOp::VecCmGt4S | SuperOp::VecCmGt2D => {
                if a == b {
                    self.emit(242, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst_vec(0, 0)));
                }
            }
            SuperOp::VecShl4S | SuperOp::VecUShr4S | SuperOp::VecSShr4S => {
                let s = (imm as u32) & 31;
                if s == 0 {
                    self.emit(243, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else {
                    for an in self.nodes_of(a) {
                        if let ENode::Op { op: aop, args: aa, imm: s0, .. } = *an
                            && aop == op
                        {
                            let tot = ((s0 as u32) & 31) + s;
                            if tot < 32 {
                                self.emit(243, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(op, self.find_const(aa[0]), tot as u64)));
                            } else if op == SuperOp::VecSShr4S {
                                self.emit(243, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(op, self.find_const(aa[0]), 31)));
                            } else {
                                self.emit(243, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst_vec(0, 0)));
                            }
                        }
                    }
                }
            }
            SuperOp::VecShl2D => {
                let s = (imm as u32) & 63;
                if s == 0 {
                    self.emit(244, iter, cfg, hits, out, cid, Action::UnionClass(a));
                } else {
                    for an in self.nodes_of(a) {
                        if let ENode::Op { op: SuperOp::VecShl2D, args: aa, imm: s0, .. } = *an {
                            let tot = ((s0 as u32) & 63) + s;
                            if tot < 64 {
                                self.emit(244, iter, cfg, hits, out, cid, Action::AddNode(ENode::unary_imm(SuperOp::VecShl2D, self.find_const(aa[0]), tot as u64)));
                            } else {
                                self.emit(244, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst_vec(0, 0)));
                            }
                        }
                    }
                }
            }
            SuperOp::VecPmull => {
                if ca.is_some_and(|v| v.lo == 0) || cb.is_some_and(|v| v.lo == 0) {
                    self.emit(245, iter, cfg, hits, out, cid, Action::AddNode(ENode::konst_vec(0, 0)));
                }
            }
            _ => {}
        }
    }

    // ========================================================================
    // Apple-Silicon Critical-Path Cost Extractor (DAG-Sharing Aware)
    // ========================================================================

    /// Extracts the lowest-cost valid [`SuperProg`] (`<= MAX_SUPER_OPS`) for `root` under `cost_model`.
    ///
    /// Runs Bellman-Ford fixed-point critical-path + throughput/size extraction across the e-graph,
    /// then evaluates both the Bellman-Ford DAG and top-`K` alternative root-node DAGs under the
    /// exact [`AppleCostModel::cost`] (accounting for true DAG sharing, execution-port throughput,
    /// code size, and register pressure).
    pub fn extract_best(&self, root: EClassId, cost_model: AppleCostModel) -> Option<(SuperProg, AppleCost)> {
        let root = self.find_const(root);
        let live = self.live_class_ids();

        // Step 1: Bellman-Ford fixed-point per-class `(score, lat_x10, words, best_node)`.
        // Weight combines critical-path latency + throughput/size proxy so we favor low-latency fused ARM64/NEON ops.
        #[derive(Clone, Copy)]
        struct BestChoice {
            score: u64,
            lat_x10: u32,
            words: u32,
            node: ENode,
        }
        let mut best: HashMap<EClassId, BestChoice> = HashMap::with_capacity(live.len());

        let node_step_cost = |node: &ENode, best: &HashMap<EClassId, BestChoice>| -> Option<(u64, u32, u32)> {
            match *node {
                ENode::Input(_) => Some((0, 0, 0)),
                ENode::Op { op, args, arity, imm, .. } => {
                    let ar = (arity as usize).min(3);
                    let mut max_lat = 0u32;
                    let mut sum_words = 0u32;
                    let mut sum_score = 0u64;
                    let mut seen_ch = [EClassId(u32::MAX); 3];
                    let mut n_seen = 0usize;
                    for i in 0..ar {
                        let c = self.find_const(args[i]);
                        let cb = best.get(&c)?;
                        max_lat = max_lat.max(cb.lat_x10);
                        // Don't double-count identical child operands (e.g., `AddLsl(x, x, 2)` or `Mul(x, x)`).
                        if !seen_ch[..n_seen].contains(&c) {
                            seen_ch[n_seen] = c;
                            n_seen += 1;
                            sum_words = sum_words.saturating_add(cb.words);
                            sum_score = sum_score.saturating_add(cb.score);
                        }
                    }
                    let info = AppleCostModel::op_info(op, self.ty, imm);
                    let lat = max_lat.saturating_add(info.lat_x10 as u32);
                    let words = sum_words.saturating_add(info.words as u32);
                    let own_cost = if cost_model.prefer_size {
                        (info.words as u64) * 64 + (info.lat_x10 as u64)
                    } else {
                        let uop_pen = (info.alu_uops as u64) * 2
                            + (info.mul_uops as u64) * 5
                            + (info.neon_uops as u64) * 3
                            + (info.div_uops as u64) * 60;
                        (info.lat_x10 as u64) * 10 + (info.words as u64) * 4 + uop_pen
                    };
                    // Blend critical-path latency with sub-DAG cost so wider parallel trees beat deep chains.
                    let score = if cost_model.prefer_size {
                        sum_score.saturating_add(own_cost)
                    } else {
                        (lat as u64) * 8 + sum_score / 2 + own_cost
                    };
                    Some((score, lat, words))
                }
            }
        };

        // Initialize leaves (`Input`, `Const`, `ConstVec`, `Nop`) and iterate to fixed point.
        for _ in 0..(live.len().min(64) + 8) {
            let mut changed = false;
            for &cid in &live {
                let Some(ec) = self.classes[cid.0 as usize].as_ref() else { continue };
                for &node in &ec.nodes {
                    if let Some((score, lat_x10, words)) = node_step_cost(&node, &best) {
                        let better = match best.get(&cid) {
                            None => true,
                            Some(cur) => {
                                (score, lat_x10, words, node) < (cur.score, cur.lat_x10, cur.words, cur.node)
                            }
                        };
                        if better {
                            best.insert(cid, BestChoice { score, lat_x10, words, node });
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Step 2: Materialize a cycle-free DAG from a chosen root ENode + `best` choices for descendants.
        let materialize_root = |forced_root_node: Option<ENode>| -> Option<(SuperProg, AppleCost)> {
            let mut memo: BTreeMap<EClassId, u8> = BTreeMap::new();
            let mut visiting: HashSet<EClassId> = HashSet::new();
            let mut insts: Vec<SuperInst> = Vec::new();
            let n_in = self.n_inputs;

            fn build(
                eg: &EGraph,
                cid: EClassId,
                forced: Option<ENode>,
                best: &HashMap<EClassId, BestChoice>,
                memo: &mut BTreeMap<EClassId, u8>,
                visiting: &mut HashSet<EClassId>,
                insts: &mut Vec<SuperInst>,
                n_in: u8,
            ) -> Option<u8> {
                let c = eg.find_const(cid);
                if let Some(&reg) = memo.get(&c) {
                    return Some(reg);
                }
                if !visiting.insert(c) {
                    return None;
                }
                let node = match forced {
                    Some(n) => n,
                    None => best.get(&c)?.node,
                };
                let reg = match node {
                    ENode::Input(r) => r,
                    ENode::Op { op, args, arity, imm, imm_hi } => {
                        let ar = (arity as usize).min(3);
                        let mut regs = [0u8; 3];
                        for i in 0..ar {
                            regs[i] = build(eg, args[i], None, best, memo, visiting, insts, n_in)?;
                        }
                        if insts.len() >= MAX_SUPER_OPS {
                            visiting.remove(&c);
                            return None;
                        }
                        let out_reg = (n_in as usize + insts.len()) as u8;
                        insts.push(SuperInst { op, a: regs[0], b: regs[1], c: regs[2], imm, imm_hi });
                        out_reg
                    }
                };
                visiting.remove(&c);
                memo.insert(c, reg);
                Some(reg)
            }

            let out_reg = build(
                self,
                root,
                forced_root_node,
                &best,
                &mut memo,
                &mut visiting,
                &mut insts,
                n_in,
            )?;
            let mut prog = SuperProg {
                ty: self.ty,
                n_inputs: self.n_inputs,
                insts,
                out_reg,
                live_in_types: self.live_in_types,
            };
            prog = prog.dce();
            if !prog.is_valid() {
                return None;
            }
            let cost = cost_model.cost(&prog);
            Some((prog, cost))
        };

        let mut winner = materialize_root(None);

        // Also test top-16 candidate nodes directly in the root e-class under exact `AppleCostModel::cost`
        // (catches DAG-sharing wins where two root branches reuse the same sub-expression!).
        if let Some(root_cls) = self.classes[root.0 as usize].as_ref() {
            let mut root_nodes: Vec<(u64, ENode)> = root_cls
                .nodes
                .iter()
                .filter_map(|&n| node_step_cost(&n, &best).map(|(sc, _, _)| (sc, n)))
                .collect();
            root_nodes.sort_unstable();
            for &(_, rnode) in root_nodes.iter().take(16) {
                if let Some((cand, ccost)) = materialize_root(Some(rnode)) {
                    let take = match &winner {
                        None => true,
                        Some((_, wcost)) => ccost.is_strictly_better_than(*wcost),
                    };
                    if take {
                        winner = Some((cand, ccost));
                    }
                }
            }
        }

        winner
    }

    /// Extracts up to `max_k` distinct Pareto-diverse programs from `root` (combining SPEED, SIZE, and
    /// top-16 root-class alternatives), sorted by `cost_model`, so the `MAP_JIT` hardware oracle can
    /// benchmark truly diverse ARM64/NEON schedules head-to-head on real Apple Silicon!
    pub fn extract_pareto(
        &self,
        root: EClassId,
        cost_model: AppleCostModel,
        max_k: usize,
    ) -> Vec<(SuperProg, AppleCost)> {
        if max_k == 0 {
            return Vec::new();
        }
        let root = self.find_const(root);
        let mut pool: Vec<(SuperProg, AppleCost, u64)> = Vec::new();
        let mut push_unique = |prog: SuperProg| {
            let h = prog.canonical_hash();
            if !pool.iter().any(|(_, _, eh)| *eh == h) {
                let c = cost_model.cost(&prog);
                pool.push((prog, c, h));
            }
        };

        // 1. Extract under primary model + dual (SPEED vs SIZE) to capture latency-vs-size Pareto tradeoffs!
        if let Some((p, _)) = self.extract_best(root, cost_model) {
            push_unique(p);
        }
        let dual = AppleCostModel::new(!cost_model.prefer_size);
        if let Some((p, _)) = self.extract_best(root, dual) {
            push_unique(p);
        }

        // 2. Also materialize distinct root-class nodes to diversify opcode mix for `MAP_JIT` oracle racing.
        if let Some(root_cls) = self.classes[root.0 as usize].as_ref() {
            let live = self.live_class_ids();
            let mut best_node: HashMap<EClassId, (u64, ENode)> = HashMap::with_capacity(live.len());
            for _ in 0..(live.len().min(32) + 4) {
                let mut ch = false;
                for &cid in &live {
                    let Some(ec) = self.classes[cid.0 as usize].as_ref() else { continue };
                    for &node in &ec.nodes {
                        let sc = match node {
                            ENode::Input(_) => Some(0u64),
                            ENode::Op { op, args, arity, imm, .. } => {
                                let ar = (arity as usize).min(3);
                                let mut s = 0u64;
                                let mut ok = true;
                                for i in 0..ar {
                                    if let Some(&(cs, _)) = best_node.get(&self.find_const(args[i])) {
                                        s = s.saturating_add(cs);
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }
                                if ok {
                                    let info = AppleCostModel::op_info(op, self.ty, imm);
                                    Some(s.saturating_add((info.lat_x10 as u64) * 8 + (info.words as u64) * 6))
                                } else {
                                    None
                                }
                            }
                        };
                        if let Some(score) = sc
                            && best_node.get(&cid).is_none_or(|&(cur, cn)| (score, node) < (cur, cn))
                        {
                            best_node.insert(cid, (score, node));
                            ch = true;
                        }
                    }
                }
                if !ch {
                    break;
                }
            }

            fn build_from(
                eg: &EGraph,
                cid: EClassId,
                forced: Option<ENode>,
                best_node: &HashMap<EClassId, (u64, ENode)>,
                memo: &mut BTreeMap<EClassId, u8>,
                visiting: &mut HashSet<EClassId>,
                insts: &mut Vec<SuperInst>,
                n_in: u8,
            ) -> Option<u8> {
                let c = eg.find_const(cid);
                if let Some(&r) = memo.get(&c) {
                    return Some(r);
                }
                if !visiting.insert(c) {
                    return None;
                }
                let node = match forced {
                    Some(n) => n,
                    None => best_node.get(&c)?.1,
                };
                let reg = match node {
                    ENode::Input(r) => r,
                    ENode::Op { op, args, arity, imm, imm_hi } => {
                        let ar = (arity as usize).min(3);
                        let mut regs = [0u8; 3];
                        for i in 0..ar {
                            regs[i] = build_from(eg, args[i], None, best_node, memo, visiting, insts, n_in)?;
                        }
                        if insts.len() >= MAX_SUPER_OPS {
                            visiting.remove(&c);
                            return None;
                        }
                        let out_reg = (n_in as usize + insts.len()) as u8;
                        insts.push(SuperInst { op, a: regs[0], b: regs[1], c: regs[2], imm, imm_hi });
                        out_reg
                    }
                };
                visiting.remove(&c);
                memo.insert(c, reg);
                Some(reg)
            }

            let mut rnodes: Vec<(u64, ENode)> = root_cls
                .nodes
                .iter()
                .filter_map(|&n| match n {
                    ENode::Input(_) => Some((0, n)),
                    ENode::Op { op, args, arity, imm, .. } => {
                        let ar = (arity as usize).min(3);
                        let mut s = 0u64;
                        for i in 0..ar {
                            s = s.saturating_add(best_node.get(&self.find_const(args[i]))?.0);
                        }
                        let info = AppleCostModel::op_info(op, self.ty, imm);
                        Some((s.saturating_add((info.lat_x10 as u64) * 8 + (info.words as u64) * 6), n))
                    }
                })
                .collect();
            rnodes.sort_unstable();
            for &(_, rn) in rnodes.iter().take(max_k * 3) {
                let mut memo = BTreeMap::new();
                let mut visiting = HashSet::new();
                let mut insts = Vec::new();
                if let Some(out_reg) =
                    build_from(self, root, Some(rn), &best_node, &mut memo, &mut visiting, &mut insts, self.n_inputs)
                {
                    let p = SuperProg {
                        ty: self.ty,
                        n_inputs: self.n_inputs,
                        insts,
                        out_reg,
                        live_in_types: self.live_in_types,
                    }
                    .dce();
                    if p.is_valid() {
                        push_unique(p);
                    }
                }
            }
        }

        pool.sort_by(|a, b| {
            a.1.score
                .cmp(&b.1.score)
                .then_with(|| a.1.crit_lat_x10.cmp(&b.1.crit_lat_x10))
                .then_with(|| a.1.code_bytes.cmp(&b.1.code_bytes))
                .then_with(|| a.2.cmp(&b.2))
        });
        pool.truncate(max_k);
        pool.into_iter().map(|(p, c, _)| (p, c)).collect()
    }
}

// ============================================================================
// High-Level One-Call Entrypoint for PortfolioRunner
// ============================================================================

/// Optimizes `prog` using guided e-graph equality saturation + optimistic abstract interpretation +
/// dynamic learned lemmas, returning `(best_prog, stats)`. Guaranteed to return a valid program
/// whose [`AppleCost`] is `<=` the input's cost.
pub fn optimize_prog(
    prog: &SuperProg,
    cost_model: AppleCostModel,
    cfg: &SaturationCfg,
    lemmas: &[LearnedLemma],
) -> (SuperProg, SaturationStats) {
    let mut eg = EGraph::new(prog.ty, prog.n_inputs);
    eg.add_learned_lemmas(lemmas);
    let root = eg.insert_prog(prog);
    let stats = eg.saturate(root, cfg);
    let orig_cost = cost_model.cost(prog);
    if let Some((cand, ccost)) = eg.extract_best(root, cost_model)
        && ccost.is_strictly_better_than(orig_cost)
    {
        return (cand, stats);
    }
    (prog.clone(), stats)
}

/// Like [`optimize_prog`], returning up to `max_k` distinct Pareto-optimal / cheaper variants
/// (all `<= orig_cost.score + 10%` or strictly improving `score`/`crit_lat_x10`/`words`) for
/// multi-variant `MAP_JIT` hardware oracle selection!
pub fn optimize_prog_pareto(
    prog: &SuperProg,
    cost_model: AppleCostModel,
    cfg: &SaturationCfg,
    lemmas: &[LearnedLemma],
    max_k: usize,
) -> (Vec<(SuperProg, AppleCost)>, SaturationStats) {
    let mut eg = EGraph::new(prog.ty, prog.n_inputs);
    eg.add_learned_lemmas(lemmas);
    let root = eg.insert_prog(prog);
    let stats = eg.saturate(root, cfg);
    let orig_cost = cost_model.cost(prog);
    let orig_hash = prog.canonical_hash();
    let score_cap = orig_cost.score.saturating_add(orig_cost.score / 10);
    let variants = eg
        .extract_pareto(root, cost_model, max_k.max(1))
        .into_iter()
        .filter(|(cand, ccost)| {
            cand.canonical_hash() != orig_hash
                && (ccost.is_strictly_better_than(orig_cost)
                    || (ccost.score <= score_cap
                        && (ccost.crit_lat_x10 < orig_cost.crit_lat_x10 || ccost.code_bytes < orig_cost.code_bytes)))
        })
        .collect();
    (variants, stats)
}

// ============================================================================
// Internal Rule Action Helpers & Overflow-Free Granlund-Montgomery `magicu`
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum RefId {
    Class(EClassId),
    Temp(u8),
}

#[derive(Clone, Debug)]
enum BuildStep {
    Const(u64),
    #[allow(dead_code)]
    ConstVec(u64, u64),
    #[allow(dead_code)]
    Unary(SuperOp, RefId),
    UnaryImm(SuperOp, RefId, u64),
    Binary(SuperOp, RefId, RefId),
    BinaryImm(SuperOp, RefId, RefId, u64),
    Ternary(SuperOp, RefId, RefId, RefId),
    #[allow(dead_code)]
    Bitfield(SuperOp, RefId, u32, u32),
    #[allow(dead_code)]
    Bfi(RefId, RefId, u32, u32),
}

#[derive(Clone, Debug)]
enum Action {
    UnionClass(EClassId),
    AddNode(ENode),
    BuildSeq(Vec<BuildStep>),
    Instantiate(PatNode, [Option<EClassId>; MAX_SUPER_INPUTS]),
}

/// If `mask == (1 << w) - 1` for `1 <= w <= bits`, returns `Some(w)`.
#[inline]
const fn low_mask_width(m: u64, bits: u32) -> Option<u32> {
    if m == 0 {
        return None;
    }
    if bits == 64 && m == u64::MAX {
        return Some(64);
    }
    let plus1 = m.wrapping_add(1);
    if plus1.is_power_of_two() {
        let w = plus1.trailing_zeros();
        if w >= 1 && w <= bits {
            return Some(w);
        }
    }
    None
}

/// Overflow-free Hacker's Delight `magicu(d, bits)` for exact unsigned constant division at 8/16/32/64 bits.
/// Returns `(magic, add_indicator, shift)`:
/// - `!add_indicator`: `floor(x / d) == (UMulH(x, magic) >> shift)`
/// - `add_indicator`:  `t = UMulH(x, magic); floor(x / d) == ((((x - t) >> 1) + t) >> (shift - 1))`
pub fn compute_magicu(d: u64, bits: u32) -> (u64, bool, u32) {
    debug_assert!(d >= 3 && !d.is_power_of_two());
    let mask: u128 = if bits >= 64 { u64::MAX as u128 } else { (1u128 << bits) - 1 };
    let two_w_minus_1: u128 = 1u128 << (bits - 1);
    let d128 = d as u128;

    let nc = mask - ((mask - d128 + 1) % d128);
    let mut p: u32 = bits - 1;
    let mut q1 = two_w_minus_1 / nc;
    let mut r1 = two_w_minus_1 - q1 * nc;
    let mut q2 = (two_w_minus_1 - 1) / d128;
    let mut r2 = (two_w_minus_1 - 1) - q2 * d128;
    let mut add_ind = false;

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
            if q2 >= two_w_minus_1 - 1 {
                add_ind = true;
            }
            q2 = 2 * q2 + 1;
            r2 = 2 * r2 + 1 - d128;
        } else {
            if q2 >= two_w_minus_1 {
                add_ind = true;
            }
            q2 *= 2;
            r2 = 2 * r2 + 1;
        }
        let delta = d128 - 1 - r2;
        if p >= bits && (q1 > delta || (q1 == delta && r1 != 0)) {
            break;
        }
    }

    let magic = ((q2 + 1) & mask) as u64;
    let shift = p - bits;
    (magic, add_ind, shift)
}

// ============================================================================
// Comprehensive Unit & Differential Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::{VecBank, eval_prog_cpu, matches_bank};

    fn assert_equiv_and_cheaper(orig: &SuperProg, best: &SuperProg, label: &str) {
        assert!(best.is_valid(), "{label}: extracted prog invalid: {best:?}");
        let bank = VecBank::generate_for(orig, 256, 0xE6A9_2026_0001);
        assert!(
            matches_bank(best, &bank),
            "{label}: extracted prog disagrees with orig on adversarial VecBank!\norig={orig:?}\nbest={best:?}"
        );
        let c_orig = AppleCostModel::SPEED.cost(orig);
        let c_best = AppleCostModel::SPEED.cost(best);
        assert!(
            c_best.is_strictly_better_than(c_orig),
            "{label}: expected strictly cheaper cost, got best={c_best:?} vs orig={c_orig:?}\nbest={best:?}"
        );
    }

    #[test]
    fn egraph_optimistic_known_bits_and_range_fold_dead_masks_and_cmps() {
        // `((x & 0xFF) & 0xFFFF) <u 256` -> lattice proves `(x & 0xFF)` in `[0, 255]`,
        // outer `& 0xFFFF` is eliminated, and `<u 256` folds straight to `Const(1)`!
        let orig = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0xFF),
                SuperInst::reg_imm(SuperOp::AndImm, 1, 0xFFFF),
                SuperInst::konst(256),
                SuperInst::binary(SuperOp::ICmpULt, 2, 3),
            ],
            4,
        );
        let (best, stats) = optimize_prog(&orig, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&orig, &best, "known_bits_range_fold");
        assert_eq!(best.insts, vec![SuperInst::konst(1)], "expected Const(1), stats={stats:?}");
    }

    #[test]
    fn egraph_discovers_arm64_madd_bic_ror_ubfx_bfi_and_shifted_alu() {
        // 1. `(x << 13) | (x >>u 51)` -> 1-op `RorImm(x, 51)`
        let rot = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 0, 13),
                SuperInst::reg_imm(SuperOp::LShrImm, 0, 51),
                SuperInst::binary(SuperOp::Or, 1, 2),
            ],
            3,
        );
        let (best_rot, _) = optimize_prog(&rot, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&rot, &best_rot, "rotate64");
        assert_eq!(best_rot.insts, vec![SuperInst::reg_imm(SuperOp::RorImm, 0, 51)]);

        // 2. `(x >>u 8) & 0xFF` -> 1-op `Ubfx(x, 8, 8)`
        let ubfx = SuperProg::new(
            SuperType::I32,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::LShrImm, 0, 8),
                SuperInst::reg_imm(SuperOp::AndImm, 1, 0xFF),
            ],
            2,
        );
        let (best_ubfx, _) = optimize_prog(&ubfx, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&ubfx, &best_ubfx, "ubfx32");
        assert_eq!(best_ubfx.insts, vec![SuperInst::bitfield(SuperOp::Ubfx, 0, 8, 8)]);

        // 3. `(dst & !0xFF00) | ((src & 0xFF) << 8)` -> 1-op `Bfi(dst, src, 8, 8)`!
        let bfi = SuperProg::new(
            SuperType::I32,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, !0xFF00u64 & 0xFFFF_FFFF),
                SuperInst::reg_imm(SuperOp::AndImm, 1, 0xFF),
                SuperInst::reg_imm(SuperOp::ShlImm, 3, 8),
                SuperInst::binary(SuperOp::Or, 2, 4),
            ],
            5,
        );
        let (best_bfi, _) = optimize_prog(&bfi, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&bfi, &best_bfi, "bfi32");
        assert_eq!(best_bfi.insts, vec![SuperInst::bfi(0, 1, 8, 8)]);

        // 4. `x * 5` -> 1-cycle `AddLsl(x, x, 2)` (replaces 3-cycle MUL!)
        let mul5 = SuperProg::new(
            SuperType::I64,
            1,
            vec![SuperInst::konst(5), SuperInst::binary(SuperOp::Mul, 0, 1)],
            2,
        );
        let (best_mul5, _) = optimize_prog(&mul5, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&mul5, &best_mul5, "mul5_addlsl");
        assert_eq!(best_mul5.insts, vec![SuperInst::shifted(SuperOp::AddLsl, 0, 0, 2)]);

        // 5. `a * b + c` -> 1-op `MAdd(a, b, c)`
        let madd = SuperProg::new(
            SuperType::I64,
            3,
            vec![SuperInst::binary(SuperOp::Mul, 0, 1), SuperInst::binary(SuperOp::Add, 3, 2)],
            4,
        );
        let (best_madd, _) = optimize_prog(&madd, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&madd, &best_madd, "madd64");
        assert_eq!(best_madd.insts, vec![SuperInst::ternary(SuperOp::MAdd, 0, 1, 2)]);
    }

    #[test]
    fn egraph_granlund_montgomery_fast_div_and_mod_exact_across_all_widths() {
        for ty in [SuperType::I32, SuperType::I64] {
            let mask = ty.scalar_mask();
            for d in [3u64, 5, 7, 10, 13, 100, 1000, 0xFFFF_FFFBu64 & mask] {
                if d < 3 || d.is_power_of_two() {
                    continue;
                }
                let div_prog = SuperProg::new(
                    ty,
                    1,
                    vec![SuperInst::konst(d), SuperInst::binary(SuperOp::UDiv, 0, 1)],
                    2,
                );
                let (best_div, _) = optimize_prog(&div_prog, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
                assert_equiv_and_cheaper(&div_prog, &best_div, &format!("udiv_{ty:?}_{d}"));
                assert!(
                    best_div.insts.iter().all(|i| i.op != SuperOp::UDiv),
                    "expected UDiv eliminated for d={d} at {ty:?}, got {best_div:?}"
                );
                // Check critical boundary inputs including 0, d-1, d, d+1, MAX-1, MAX!
                for x in [0, 1, d - 1, d, d + 1, d.wrapping_mul(2) & mask, mask - 1, mask] {
                    let got = eval_prog_cpu(&best_div, &[Val128::from_u64(x)]).lo;
                    let want = (x & mask) / d;
                    assert_eq!(got, want, "GM udiv mismatch for {x} / {d} at {ty:?}");
                }

                // Also test `URem(x, d)` -> `MSub(GM_div, d, x)`!
                let rem_prog = SuperProg::new(
                    ty,
                    1,
                    vec![SuperInst::konst(d), SuperInst::binary(SuperOp::URem, 0, 1)],
                    2,
                );
                let (best_rem, _) = optimize_prog(&rem_prog, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
                assert_equiv_and_cheaper(&rem_prog, &best_rem, &format!("urem_{ty:?}_{d}"));
                assert!(
                    best_rem.insts.iter().all(|i| i.op != SuperOp::URem && i.op != SuperOp::UDiv),
                    "expected URem & UDiv eliminated for d={d} at {ty:?}, got {best_rem:?}"
                );
            }
        }
    }

    #[test]
    fn egraph_discovers_branchless_abs_min_max_and_hackers_delight_gems() {
        // 1. Branchless abs: `m = x >>s 63; (x ^ m) - m` -> `Abs(x)`
        let abs64 = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AShrImm, 0, 63),
                SuperInst::binary(SuperOp::Xor, 0, 1),
                SuperInst::binary(SuperOp::Sub, 2, 1),
            ],
            3,
        );
        let (best_abs, _) = optimize_prog(&abs64, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&abs64, &best_abs, "branchless_abs64");
        assert_eq!(best_abs.insts, vec![SuperInst::unary(SuperOp::Abs, 0)]);

        // 2. Mask-hack signed min: `b ^ ((a ^ b) & -((a <s b) as i32))` (5 ops) -> 1-op `MinS(a, b)`!
        let min_s = SuperProg::new(
            SuperType::I32,
            2,
            vec![
                SuperInst::binary(SuperOp::ICmpSLt, 0, 1),
                SuperInst::unary(SuperOp::Neg, 2),
                SuperInst::binary(SuperOp::Xor, 0, 1),
                SuperInst::binary(SuperOp::And, 4, 3),
                SuperInst::binary(SuperOp::Xor, 1, 5),
            ],
            6,
        );
        let (best_min, _) = optimize_prog(&min_s, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&min_s, &best_min, "branchless_min_s");
        assert_eq!(best_min.insts, vec![SuperInst::binary(SuperOp::MinS, 0, 1)]);

        // 3. Hacker's Delight: `(a ^ b) + ((a & b) << 1)` -> `Add(a, b)`!
        let hd_add = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::Xor, 0, 1),
                SuperInst::binary(SuperOp::And, 0, 1),
                SuperInst::reg_imm(SuperOp::ShlImm, 3, 1),
                SuperInst::binary(SuperOp::Add, 2, 4),
            ],
            5,
        );
        let (best_hd, _) = optimize_prog(&hd_add, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&hd_add, &best_hd, "hackers_delight_add");
        assert_eq!(best_hd.insts, vec![SuperInst::binary(SuperOp::Add, 0, 1)]);
    }

    #[test]
    fn egraph_minotaur_neon_simd_vabs_vsmax_vbsl_and_veor3() {
        // 1. NEON `vabs.4s` from 3-op branchless sign-mask trick!
        let vabs = SuperProg::new(
            SuperType::V128,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::VecSShr4S, 0, 31),
                SuperInst::binary(SuperOp::VecXor, 0, 1),
                SuperInst::binary(SuperOp::VecSub4S, 2, 1),
            ],
            3,
        );
        let (best_vabs, _) = optimize_prog(&vabs, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&vabs, &best_vabs, "neon_vabs4s");
        assert_eq!(best_vabs.insts, vec![SuperInst::unary(SuperOp::VecAbs4S, 0)]);

        // 2. NEON `cmgt + (m & a) | (!m & b)` -> `VecSMax4S(a, b)` (5 ops -> 1 op!)
        let vsmax = SuperProg::new(
            SuperType::V128,
            2,
            vec![
                SuperInst::binary(SuperOp::VecCmGt4S, 0, 1), // r2 = mask
                SuperInst::binary(SuperOp::VecAnd, 2, 0),    // r3 = m & a
                SuperInst::unary(SuperOp::VecNot, 2),        // r4 = !m
                SuperInst::binary(SuperOp::VecAnd, 4, 1),    // r5 = !m & b
                SuperInst::binary(SuperOp::VecOr, 3, 5),     // r6 = (m & a) | (!m & b)
            ],
            6,
        );
        let (best_vsmax, _) = optimize_prog(&vsmax, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&vsmax, &best_vsmax, "neon_vsmax4s");
        assert_eq!(best_vsmax.insts, vec![SuperInst::binary(SuperOp::VecSMax4S, 0, 1)]);

        // 3. Apple Silicon 1-cycle `VecEor3(a, b, c)` from `(a ^ b) ^ c`!
        let eor3 = SuperProg::new(
            SuperType::V128,
            3,
            vec![
                SuperInst::binary(SuperOp::VecXor, 0, 1),
                SuperInst::binary(SuperOp::VecXor, 3, 2),
            ],
            4,
        );
        let (best_eor3, _) = optimize_prog(&eor3, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&eor3, &best_eor3, "neon_veor3");
        assert_eq!(best_eor3.insts, vec![SuperInst::ternary(SuperOp::VecEor3, 0, 1, 2)]);
    }

    #[test]
    fn egraph_dynamic_learned_lemma_feedback_composes_globally_inside_larger_dag() {
        // Suppose GPU/STOKE/SAT discovered a custom alien 16-bit byte-swap lemma (not a built-in E-graph rule!):
        // `lhs: ((x & 0xFF) << 8) | (x >>u 8)` == `rhs: Rev16(x)` on `I16` (1 op instead of 4 ops!).
        let lhs = SuperProg::new(
            SuperType::I16,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0xFF),
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 8),
                SuperInst::reg_imm(SuperOp::LShrImm, 0, 8),
                SuperInst::binary(SuperOp::Or, 2, 3),
            ],
            4,
        );
        let rhs = SuperProg::new(
            SuperType::I16,
            1,
            vec![SuperInst::unary(SuperOp::Rev16, 0)],
            1,
        );
        let lemma = LearnedLemma {
            name: "bswap16_to_rev16".to_string(),
            ty: SuperType::I16,
            lhs,
            rhs,
        };

        // Now embed that pattern deep inside a larger 3-input DAG:
        // `y + (((((a + b) & 0xFF) << 8) | ((a + b) >>u 8)) << 3)`!
        // With the learned lemma injected, the inner sub-DAG simplifies to `Rev16(a + b)`
        // AND then built-in Phase 4 fuses `y + (rev << 3)` into `AddLsl(y, rev, 3)` (3 ops total)!
        let big = SuperProg::new(
            SuperType::I16,
            3, // a=0, b=1, y=2
            vec![
                SuperInst::binary(SuperOp::Add, 0, 1),        // r3 = s = a + b
                SuperInst::reg_imm(SuperOp::AndImm, 3, 0xFF), // r4 = s & 0xFF
                SuperInst::reg_imm(SuperOp::ShlImm, 4, 8),    // r5 = (s & 0xFF) << 8
                SuperInst::reg_imm(SuperOp::LShrImm, 3, 8),   // r6 = s >>u 8
                SuperInst::binary(SuperOp::Or, 5, 6),         // r7 = bswap16(s)
                SuperInst::reg_imm(SuperOp::ShlImm, 7, 3),    // r8 = r7 << 3
                SuperInst::binary(SuperOp::Add, 2, 8),        // r9 = y + r8
            ],
            9,
        );

        let (best, stats) = optimize_prog(&big, AppleCostModel::SPEED, &SaturationCfg::default(), &[lemma]);
        assert!(stats.learned_lemmas_fired >= 1, "learned lemma must fire! stats={stats:?}");
        assert_equiv_and_cheaper(&big, &best, "learned_lemma_composition");
        assert!(
            best.insts.len() <= 3,
            "expected global composition (`Add` + `Rev16` + `AddLsl` = 3 ops), got {:?}",
            best.insts
        );
    }

    #[test]
    fn egraph_demanded_bits_and_lattice_eliminate_dead_high_bits_and_sat_checks() {
        // 1. `(x + (y << 8)) & 0xFF` -> `x & 0xFF` (or `Ubfx(x, 0, 8)`): `(y << 8)` has bits 0..7 known zero!
        let dead_hi = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 8),
                SuperInst::binary(SuperOp::Add, 0, 2),
                SuperInst::reg_imm(SuperOp::AndImm, 3, 0xFF),
            ],
            4,
        );
        let (best_dh, _) = optimize_prog(&dead_hi, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&dead_hi, &best_dh, "dead_hi_add_mask");
        assert_eq!(best_dh.insts.len(), 1, "expected 1-op mask/ubfx, got {:?}", best_dh.insts);

        // 2. `(x & 0xFF) << 56` at I64 -> `x << 56` (mask is 100% dead!)
        let dead_shl = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0xFF),
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 56),
            ],
            2,
        );
        let (best_shl, _) = optimize_prog(&dead_shl, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&dead_shl, &best_shl, "dead_shl_mask");
        assert_eq!(best_shl.insts, vec![SuperInst::reg_imm(SuperOp::ShlImm, 0, 56)]);

        // 3. `SatAddU(x & 0xFFFF, y & 0xFFFF)` at I32 -> plain 1-cycle `Add` (lattice proves max sum = 0x1FFFE <= u32::MAX)!
        let sat_no_ovf = SuperProg::new(
            SuperType::I32,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0xFFFF),
                SuperInst::reg_imm(SuperOp::AndImm, 1, 0xFFFF),
                SuperInst::binary(SuperOp::SatAddU, 2, 3),
            ],
            4,
        );
        let (best_sat, _) = optimize_prog(&sat_no_ovf, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&sat_no_ovf, &best_sat, "sat_addu_lattice_elim");
        assert!(
            best_sat.insts.iter().all(|i| i.op != SuperOp::SatAddU),
            "expected SatAddU eliminated by range lattice, got {:?}",
            best_sat.insts
        );
    }

    #[test]
    fn egraph_signed_pow2_div_and_neg1_div_are_exact_including_int_min() {
        for ty in [SuperType::I32, SuperType::I64] {
            let mask = ty.scalar_mask();
            let min_s = 1u64 << (ty.bits() - 1);
            for d_i64 in [-1i64, 2, 4, 8, 16] {
                let d_u64 = (d_i64 as u64) & mask;
                let prog = SuperProg::new(
                    ty,
                    1,
                    vec![SuperInst::konst(d_u64), SuperInst::binary(SuperOp::SDiv, 0, 1)],
                    2,
                );
                let (best, _) = optimize_prog(&prog, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
                assert_equiv_and_cheaper(&prog, &best, &format!("sdiv_{ty:?}_{d_i64}"));
                assert!(
                    best.insts.iter().all(|i| i.op != SuperOp::SDiv),
                    "expected SDiv eliminated for d={d_i64}, got {:?}",
                    best.insts
                );
                for x in [0u64, 1, 2, 3, 7, 15, 16, mask, mask - 1, mask - 7, min_s, min_s + 1, min_s - 1] {
                    let got = eval_prog_cpu(&best, &[Val128::from_u64(x)]).lo;
                    let want = eval_prog_cpu(&prog, &[Val128::from_u64(x)]).lo;
                    assert_eq!(got, want, "SDiv mismatch for x={x:#x} / {d_i64} at {ty:?}");
                }
            }
        }
    }

    #[test]
    fn egraph_minotaur_neon_cmeq_select_and_zero_borrow_bic_and_consensus() {
        // 1. `VecBsl(VecCmEq4S(a, b), a, b)` -> `b` (0 ops!!)!
        let cmeq_sel = SuperProg::new(
            SuperType::V128,
            2,
            vec![
                SuperInst::binary(SuperOp::VecCmEq4S, 0, 1),
                SuperInst::ternary(SuperOp::VecBsl, 2, 0, 1),
            ],
            3,
        );
        let (best_eq, _) = optimize_prog(&cmeq_sel, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&cmeq_sel, &best_eq, "neon_cmeq_bsl");
        assert!(best_eq.insts.is_empty() && best_eq.out_reg == 1);

        // 2. `VecSub4S(a, VecAnd(a, b))` -> 1-op `VecBic(a, b)`!
        let sub_and = SuperProg::new(
            SuperType::V128,
            2,
            vec![
                SuperInst::binary(SuperOp::VecAnd, 0, 1),
                SuperInst::binary(SuperOp::VecSub4S, 0, 2),
            ],
            3,
        );
        let (best_bic, _) = optimize_prog(&sub_and, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&sub_and, &best_bic, "neon_sub_and_bic");
        assert_eq!(best_bic.insts, vec![SuperInst::binary(SuperOp::VecBic, 0, 1)]);

        // 3. `VecAdd4S(VecOr(a, b), VecAnd(a, b))` -> 1-op `VecAdd4S(a, b)`!
        let hd_vadd = SuperProg::new(
            SuperType::V128,
            2,
            vec![
                SuperInst::binary(SuperOp::VecOr, 0, 1),
                SuperInst::binary(SuperOp::VecAnd, 0, 1),
                SuperInst::binary(SuperOp::VecAdd4S, 2, 3),
            ],
            4,
        );
        let (best_va, _) = optimize_prog(&hd_vadd, AppleCostModel::SPEED, &SaturationCfg::default(), &[]);
        assert_equiv_and_cheaper(&hd_vadd, &best_va, "neon_hd_vadd4s");
        assert_eq!(best_va.insts, vec![SuperInst::binary(SuperOp::VecAdd4S, 0, 1)]);
    }

    #[test]
    fn egraph_guided_backoff_bounds_deep_associative_chain_without_blowup() {
        // 8-input associative sum `(((((((x0+x1)+x2)+x3)+x4)+x5)+x6)+x7) - x3` -> must cancel `x3` cleanly
        // under node/time caps without combinatorial explosion!
        let deep = SuperProg::new(
            SuperType::I64,
            8,
            vec![
                SuperInst::binary(SuperOp::Add, 0, 1), // r8
                SuperInst::binary(SuperOp::Add, 8, 2), // r9
                SuperInst::binary(SuperOp::Add, 9, 3), // r10
                SuperInst::binary(SuperOp::Add, 10, 4), // r11
                SuperInst::binary(SuperOp::Add, 11, 5), // r12
                SuperInst::binary(SuperOp::Add, 12, 6), // r13
                SuperInst::binary(SuperOp::Add, 13, 7), // r14
                SuperInst::binary(SuperOp::Sub, 14, 7), // r15 = sum(0..7) - x7 == sum(0..6)!
            ],
            15,
        );
        let cfg = SaturationCfg::fast();
        let (best, stats) = optimize_prog(&deep, AppleCostModel::SPEED, &cfg, &[]);
        assert!(stats.final_nodes <= cfg.max_nodes + 64, "backoff must prevent blowup: {stats:?}");
        assert_equiv_and_cheaper(&deep, &best, "deep_assoc_backoff");
        assert!(best.insts.len() <= 6, "expected x7 cancelled cleanly, got {:?}", best.insts);
    }

    #[test]
    fn wave78_egraph_branchless_csel_minu_maxu_neon_and_pareto_k6() {
        let cfg = SaturationCfg::deep(100);

        // 1. Nested redundant CSel: `CSel(c, CSel(c, x, y), z) -> CSel(c, x, z)`!
        let nested_csel = SuperProg::new(
            SuperType::I64,
            4,
            vec![
                SuperInst::ternary(SuperOp::CSel, 0, 1, 2), // r4 = CSel(c, x, y)
                SuperInst::ternary(SuperOp::CSel, 0, 4, 3), // r5 = CSel(c, r4, z)
            ],
            5,
        );
        let (best_csel, _) = optimize_prog(&nested_csel, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&nested_csel, &best_csel, "nested_csel");
        assert_eq!(best_csel.insts.len(), 1);

        // 2. MinU constant-clamp folding: `MinU(MinU(x, 100), 42) -> MinU(x, 42)`!
        let clamp_u = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(100),                      // r1
                SuperInst::binary(SuperOp::MinU, 0, 1),     // r2 = MinU(x, 100)
                SuperInst::konst(42),                       // r3
                SuperInst::binary(SuperOp::MinU, 2, 3),     // r4 = MinU(r2, 42)
            ],
            4,
        );
        let (best_clamp, _) = optimize_prog(&clamp_u, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&clamp_u, &best_clamp, "minu_clamp_fold");
        assert!(best_clamp.insts.len() <= 2, "expected single MinU(x, 42), got {:?}", best_clamp.insts);

        // 3. NEON `VecMul4S(x, splat(5))` strength reduction + Pareto K=6 multi-variant extraction!
        let splat5 = (5u64 << 32) | 5u64;
        let neon_mul5 = SuperProg::new(
            SuperType::V128,
            1,
            vec![
                SuperInst::konst_vec(splat5, splat5),       // r1 = [5, 5, 5, 5]
                SuperInst::binary(SuperOp::VecMul4S, 0, 1), // r2 = x * 5
            ],
            2,
        );
        let (best_v5, _) = optimize_prog(&neon_mul5, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&neon_mul5, &best_v5, "neon_mul5");
        assert!(
            best_v5.insts.iter().any(|i| i.op == SuperOp::VecShl4S),
            "expected VecMul4S(x, 5) -> VecAdd4S(x, VecShl4S(x, 2)), got {:?}",
            best_v5.insts
        );

        // 4. NEON `VecBsl(m, x, 0) -> VecAnd(m, x)` & nested `VecBsl(m, VecBsl(m, a, b), c) -> VecBsl(m, a, c)`.
        let neon_bsl_nested = SuperProg::new(
            SuperType::V128,
            4,
            vec![
                SuperInst::ternary(SuperOp::VecBsl, 0, 1, 2),
                SuperInst::ternary(SuperOp::VecBsl, 0, 4, 3),
            ],
            5,
        );
        let (best_vbsl, _) = optimize_prog(&neon_bsl_nested, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&neon_bsl_nested, &best_vbsl, "neon_bsl_nested");
        assert_eq!(best_vbsl.insts.len(), 1);

        // 5. `optimize_prog_pareto` returns up to K=6 distinct valid variants (e.g. `x * 9` -> `AddLsl` / `Shl+Add`!).
        let mul9 = SuperProg::new(
            SuperType::I64,
            1,
            vec![SuperInst::konst(9), SuperInst::binary(SuperOp::Mul, 0, 1)],
            2,
        );
        let (pareto, _) = optimize_prog_pareto(&mul9, AppleCostModel::SPEED, &cfg, &[], 6);
        assert!(!pareto.is_empty(), "optimize_prog_pareto must find cheaper variants for x * 9");
        for (p, _) in &pareto {
            assert_equiv_and_cheaper(&mul9, p, "pareto_mul9");
        }
    }

    #[test]
    fn wave79_branchless_select_bitfield_extend_and_align_up_rules() {
        let cfg = SaturationCfg::deep(150);

        // 1. `(cond ? a + 1 : a) -> Add(a, cond)` when `cond` is a boolean comparison!
        let sel_inc = SuperProg::new(
            SuperType::I64,
            3,
            vec![
                SuperInst::binary(SuperOp::ICmpULt, 0, 1),  // r3 = (x <u y) in {0, 1}
                SuperInst::reg_imm(SuperOp::AddImm, 2, 1),  // r4 = a + 1
                SuperInst::ternary(SuperOp::CSel, 3, 4, 2), // r5 = cond ? a + 1 : a
            ],
            5,
        );
        let (best_inc, _) = optimize_prog(&sel_inc, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&sel_inc, &best_inc, "sel_bool_inc");
        assert_eq!(best_inc.insts.len(), 2, "expected ICmpULt + Add, got {:?}", best_inc.insts);

        // 2. `(cond ? a - 1 : a) -> Sub(a, cond)`!
        let sel_dec = SuperProg::new(
            SuperType::I64,
            3,
            vec![
                SuperInst::binary(SuperOp::ICmpULt, 0, 1),
                SuperInst::reg_imm(SuperOp::SubImm, 2, 1),
                SuperInst::ternary(SuperOp::CSel, 3, 4, 2),
            ],
            5,
        );
        let (best_dec, _) = optimize_prog(&sel_dec, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&sel_dec, &best_dec, "sel_bool_dec");
        assert_eq!(best_dec.insts.len(), 2, "expected ICmpULt + Sub, got {:?}", best_dec.insts);

        // 3. `(cond ? a + 8 : a) -> AddLsl(a, cond, 3)` and `(cond ? a | 4 : a) -> OrLsl(a, cond, 2)`!
        let sel_add8 = SuperProg::new(
            SuperType::I64,
            3,
            vec![
                SuperInst::binary(SuperOp::ICmpEq, 0, 1),
                SuperInst::reg_imm(SuperOp::AddImm, 2, 8),
                SuperInst::ternary(SuperOp::CSel, 3, 4, 2),
            ],
            5,
        );
        let (best_add8, _) = optimize_prog(&sel_add8, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&sel_add8, &best_add8, "sel_bool_add8");
        assert_eq!(best_add8.insts.len(), 2);

        let sel_or4 = SuperProg::new(
            SuperType::I64,
            3,
            vec![
                SuperInst::binary(SuperOp::ICmpEq, 0, 1),
                SuperInst::reg_imm(SuperOp::OrImm, 2, 4),
                SuperInst::ternary(SuperOp::CSel, 3, 4, 2),
            ],
            5,
        );
        let (best_or4, _) = optimize_prog(&sel_or4, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&sel_or4, &best_or4, "sel_bool_or4");
        assert_eq!(best_or4.insts.len(), 2);

        // 4. Nested inverted-cond select: `CSel(c, b, CSel(ICmpEq0(c), x, y)) -> CSel(c, b, x)`!
        let nested_inv = SuperProg::new(
            SuperType::I64,
            4,
            vec![
                SuperInst::unary(SuperOp::ICmpEq0, 0),      // r4 = !c
                SuperInst::ternary(SuperOp::CSel, 4, 2, 3), // r5 = !c ? x : y
                SuperInst::ternary(SuperOp::CSel, 0, 1, 5), // r6 = c ? b : r5  == c ? b : x
            ],
            6,
        );
        let (best_ninv, _) = optimize_prog(&nested_inv, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&nested_inv, &best_ninv, "nested_inv_csel");
        assert_eq!(best_ninv.insts.len(), 1);

        // 5. `(x >>u 4) << 4 -> AndImm(x, !15)` and `UDiv(x, 16) * 16 -> AndImm(x, !15)`!
        let shr_shl = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::LShrImm, 0, 4),
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 4),
            ],
            2,
        );
        let (best_ss, _) = optimize_prog(&shr_shl, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&shr_shl, &best_ss, "shr_shl_align_down");
        assert_eq!(best_ss.insts.len(), 1);

        let udiv_mul = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(16),
                SuperInst::binary(SuperOp::UDiv, 0, 1),
                SuperInst::binary(SuperOp::Mul, 2, 1),
            ],
            3,
        );
        let (best_um, _) = optimize_prog(&udiv_mul, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&udiv_mul, &best_um, "udiv_mul_pow2");
        assert_eq!(best_um.insts.len(), 1);

        // 6. `(ZExt(x, 32) << 12) >>u 4` -> `ShlImm(ZExt(x, 32), 8)` (top 4 bits known 0!)
        let shl_shr_gt = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::ZExt, 0, 32),
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 12),
                SuperInst::reg_imm(SuperOp::LShrImm, 2, 4),
            ],
            3,
        );
        let (best_gt, _) = optimize_prog(&shl_shr_gt, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&shl_shr_gt, &best_gt, "shl_gt_shr");
        assert!(best_gt.insts.len() <= 2, "expected <= 2 ops for (zext32(x) << 12) >>u 4, got {:?}", best_gt.insts);

        // 7. Sign/Zero-extend chains: `ZExt(ZExt(x, 32), 16)` & `SExt(SExt(x, 16), 32)` & `SExt(ZExt(x, 8), 32)`!
        let zext_chain = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::ZExt, 0, 32),
                SuperInst::reg_imm(SuperOp::ZExt, 1, 16),
            ],
            2,
        );
        let (best_zc, _) = optimize_prog(&zext_chain, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&zext_chain, &best_zc, "zext_chain");
        assert_eq!(best_zc.insts.len(), 1);

        let sext_chain = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::SExt, 0, 16),
                SuperInst::reg_imm(SuperOp::SExt, 1, 32),
            ],
            2,
        );
        let (best_sc, _) = optimize_prog(&sext_chain, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&sext_chain, &best_sc, "sext_chain");
        assert_eq!(best_sc.insts.len(), 1);

        let sext_zext = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::ZExt, 0, 8),
                SuperInst::reg_imm(SuperOp::SExt, 1, 32),
            ],
            2,
        );
        let (best_sz, _) = optimize_prog(&sext_zext, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&sext_zext, &best_sz, "sext_zext");
        assert_eq!(best_sz.insts.len(), 1);

        // 8. Power-of-2 align-up idempotence: `align_up(align_up(x, 16), 16) -> align_up(x, 16)`!
        let align_idem = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AddImm, 0, 15),
                SuperInst::reg_imm(SuperOp::AndImm, 1, !15u64),
                SuperInst::reg_imm(SuperOp::AddImm, 2, 15),
                SuperInst::reg_imm(SuperOp::AndImm, 3, !15u64),
            ],
            4,
        );
        let (best_ai, _) = optimize_prog(&align_idem, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&align_idem, &best_ai, "align_up_idempotent");
        assert_eq!(best_ai.insts.len(), 2);

        // 9. Split-mask reassembly & complement sub: `(x & !15) + (x & 15) -> x` and `x - (x & !15) -> x & 15`!
        let split_add = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, !15u64),
                SuperInst::reg_imm(SuperOp::AndImm, 0, 15),
                SuperInst::binary(SuperOp::Add, 1, 2),
            ],
            3,
        );
        let (best_sa, _) = optimize_prog(&split_add, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&split_add, &best_sa, "split_mask_add");
        assert_eq!(best_sa.insts.len(), 0);

        let sub_align = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, !15u64),
                SuperInst::binary(SuperOp::Sub, 0, 1),
            ],
            2,
        );
        let (best_sub, _) = optimize_prog(&sub_align, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&sub_align, &best_sub, "sub_align_to_mod");
        assert_eq!(best_sub.insts.len(), 1);
    }

    #[test]
    fn wave80_address_stride_and_reassociation_rules() {
        let cfg = SaturationCfg::deep(150);

        // 1. ALL 10 Rust struct/slice strides `{12, 20, 24, 36, 40, 48, 56, 72, 80, 96}` collapse from
        //    `Const + Mul` (4 cycles) to 2 single-cycle ALU ops (`AddLsl+ShlImm` or `ShlImm+SubLsl`, 2 cycles)!
        for &stride in &[12u64, 20, 24, 36, 40, 48, 56, 72, 80, 96] {
            let mul_k = SuperProg::new(
                SuperType::I64,
                1,
                vec![SuperInst::konst(stride), SuperInst::binary(SuperOp::Mul, 0, 1)],
                2,
            );
            let (best, _) = optimize_prog(&mul_k, AppleCostModel::SPEED, &cfg, &[]);
            assert_equiv_and_cheaper(&mul_k, &best, &format!("stride_{stride}"));
            assert!(
                !best.insts.iter().any(|i| i.op == SuperOp::Mul),
                "stride {stride} must eliminate Mul, got {:?}",
                best.insts
            );
            assert!(best.insts.len() <= 2, "stride {stride} must fit <= 2 ALU ops, got {:?}", best.insts);
        }

        // 2. `(x * 16) + (x * 8) -> x * 24 -> AddLsl(x, x, 1) << 3` (2 ops, 0 Muls!)
        let sum_strides = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(16),
                SuperInst::binary(SuperOp::Mul, 0, 1),
                SuperInst::konst(8),
                SuperInst::binary(SuperOp::Mul, 0, 3),
                SuperInst::binary(SuperOp::Add, 2, 4),
            ],
            5,
        );
        let (best_sum, _) = optimize_prog(&sum_strides, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&sum_strides, &best_sum, "sum_strides_16_8");
        assert!(best_sum.insts.len() <= 2, "expected <= 2 ops for x*16 + x*8, got {:?}", best_sum.insts);

        // 3. `((x + 1) << 3) + 16 -> (x + 3) << 3` or `(x << 3) + 24` (3 ops -> 2 ops!)
        let scaled_off = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AddImm, 0, 1),
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 3),
                SuperInst::reg_imm(SuperOp::AddImm, 2, 16),
            ],
            3,
        );
        let (best_so, _) = optimize_prog(&scaled_off, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&scaled_off, &best_so, "scaled_offset_reassoc");
        assert_eq!(best_so.insts.len(), 2);

        // 4. Constant-offset reassociation: `(x + 12) + (y + 20) -> (x + y) + 32` (3 ops -> 2 ops!)
        let const_reassoc = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AddImm, 0, 12),
                SuperInst::reg_imm(SuperOp::AddImm, 1, 20),
                SuperInst::binary(SuperOp::Add, 2, 3),
            ],
            4,
        );
        let (best_cr, _) = optimize_prog(&const_reassoc, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&const_reassoc, &best_cr, "const_offset_reassoc");
        assert_eq!(best_cr.insts.len(), 2);
    }

    #[test]
    fn wave81_signed_pow2_div_bit_tricks_carry_and_compound_range_checks() {
        let cfg = SaturationCfg::deep(150);

        // 1. Lowered 4-op signed div by 8: `((x + ((x >>s 63) & 7)) >>s 3)` -> 3-op `AShr + AddLsr + AShr`!
        let sdiv8_lowered = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AShrImm, 0, 63),
                SuperInst::reg_imm(SuperOp::AndImm, 1, 7),
                SuperInst::binary(SuperOp::Add, 0, 2),
                SuperInst::reg_imm(SuperOp::AShrImm, 3, 3),
            ],
            4,
        );
        let (best_sd8, _) = optimize_prog(&sdiv8_lowered, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&sdiv8_lowered, &best_sd8, "sdiv8_lowered");
        assert_eq!(best_sd8.insts.len(), 3);

        // 2. Lowered 4-op signed div by 2: `((x + ((x >>s 63) & 1)) >>s 1)` -> 2-op `AddLsr(x, x, 63) >>s 1`!
        let sdiv2_lowered = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AShrImm, 0, 63),
                SuperInst::reg_imm(SuperOp::AndImm, 1, 1),
                SuperInst::binary(SuperOp::Add, 0, 2),
                SuperInst::reg_imm(SuperOp::AShrImm, 3, 1),
            ],
            4,
        );
        let (best_sd2, _) = optimize_prog(&sdiv2_lowered, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&sdiv2_lowered, &best_sd2, "sdiv2_lowered");
        assert_eq!(best_sd2.insts.len(), 2);

        // 3. Bit-tricks: `x - (x & (x - 1)) -> x & -x` (3 ops -> 2 ops) and `(y & (y - 1)) -> 0` for `y = x & -x`!
        let iso_lsb = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::SubImm, 0, 1),
                SuperInst::binary(SuperOp::And, 0, 1),
                SuperInst::binary(SuperOp::Sub, 0, 2),
            ],
            3,
        );
        let (best_iso, _) = optimize_prog(&iso_lsb, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&iso_lsb, &best_iso, "iso_lsb_from_clear");
        assert_eq!(best_iso.insts.len(), 2);

        let clear_iso = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::unary(SuperOp::Neg, 0),
                SuperInst::binary(SuperOp::And, 0, 1),
                SuperInst::reg_imm(SuperOp::SubImm, 2, 1),
                SuperInst::binary(SuperOp::And, 2, 3),
            ],
            4,
        );
        let (best_ci, _) = optimize_prog(&clear_iso, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&clear_iso, &best_ci, "clear_isolated_lsb_is_zero");
        assert_eq!(best_ci.insts, vec![SuperInst::konst(0)]);

        // 4. Carry & borrow idioms: `(a + 10) <u a -> (MAX - 10) <u a` (eliminates Add!), `a <u (a - b) -> a <u b`!
        let carry_add = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(10),
                SuperInst::binary(SuperOp::Add, 0, 1),
                SuperInst::binary(SuperOp::ICmpULt, 2, 0),
            ],
            3,
        );
        let (best_carry, _) = optimize_prog(&carry_add, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&carry_add, &best_carry, "carry_add10_ult");
        assert_eq!(best_carry.insts.len(), 2);

        let borrow_sub = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::Sub, 0, 1),
                SuperInst::binary(SuperOp::ICmpULt, 0, 2),
            ],
            3,
        );
        let (best_bor, _) = optimize_prog(&borrow_sub, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&borrow_sub, &best_bor, "borrow_sub_ult");
        assert_eq!(best_bor.insts, vec![SuperInst::binary(SuperOp::ICmpULt, 0, 1)]);

        // 5. Zero-cmp collapses: `(a ^ b) == 0 -> a == b` and `(a == 0) & (b == 0) -> (a | b) == 0`!
        let xor_eq0 = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::Xor, 0, 1),
                SuperInst::unary(SuperOp::ICmpEq0, 2),
            ],
            3,
        );
        let (best_xeq, _) = optimize_prog(&xor_eq0, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&xor_eq0, &best_xeq, "xor_eq0_to_eq");
        assert_eq!(best_xeq.insts, vec![SuperInst::binary(SuperOp::ICmpEq, 0, 1)]);

        let both_zero = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::unary(SuperOp::ICmpEq0, 0),
                SuperInst::unary(SuperOp::ICmpEq0, 1),
                SuperInst::binary(SuperOp::And, 2, 3),
            ],
            4,
        );
        let (best_bz, _) = optimize_prog(&both_zero, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&both_zero, &best_bz, "both_zero_to_or_eq0");
        assert_eq!(best_bz.insts.len(), 2);

        // 6. Compound range checks (ASCII `'0'..='9'` & half-open `'a'..'z'` & signed `-10..20` & out-of-range!):
        let ascii_digit = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(b'0' as u64),             // r1 = 48
                SuperInst::binary(SuperOp::ICmpULe, 1, 0), // r2 = (48 <=u x)
                SuperInst::konst(b'9' as u64),             // r3 = 57
                SuperInst::binary(SuperOp::ICmpULe, 0, 3), // r4 = (x <=u 57)
                SuperInst::binary(SuperOp::And, 2, 4),     // r5 = (x >= '0') & (x <= '9')
            ],
            5,
        );
        let (best_dig, _) = optimize_prog(&ascii_digit, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&ascii_digit, &best_dig, "ascii_digit_range_check");
        assert!(best_dig.insts.len() <= 3, "expected `(x - 48) <=u 9`, got {:?}", best_dig.insts);

        let signed_range = SuperProg::new(
            SuperType::I32,
            1,
            vec![
                SuperInst::konst((-10i32) as u32 as u64),  // r1 = -10
                SuperInst::binary(SuperOp::ICmpSLe, 1, 0), // r2 = (-10 <=s x)
                SuperInst::konst(20),                      // r3 = 20
                SuperInst::binary(SuperOp::ICmpSLt, 0, 3), // r4 = (x <s 20)
                SuperInst::binary(SuperOp::And, 2, 4),     // r5 = (-10 <=s x) & (x <s 20)
            ],
            5,
        );
        let (best_sr, _) = optimize_prog(&signed_range, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&signed_range, &best_sr, "signed_range_check");
        assert!(best_sr.insts.len() <= 3, "expected `(x + 10) <u 30`, got {:?}", best_sr.insts);

        let out_of_range = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(b'A' as u64),
                SuperInst::binary(SuperOp::ICmpULt, 0, 1), // x < 'A'
                SuperInst::konst((b'Z' + 1) as u64),
                SuperInst::binary(SuperOp::ICmpULe, 3, 0), // x >= 'Z'+1
                SuperInst::binary(SuperOp::Or, 2, 4),
            ],
            5,
        );
        let (best_oor, _) = optimize_prog(&out_of_range, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&out_of_range, &best_oor, "disjunctive_out_of_range");
        assert!(best_oor.insts.len() <= 3, "expected `(x - 'A') >=u 26`, got {:?}", best_oor.insts);
    }

    #[test]
    fn wave82_gm_signed_div_rem_lemire_divisibility_and_neon_min_max_abs_blend() {
        let cfg = SaturationCfg::deep(150);

        // 1. Granlund-Montgomery signed division & remainder (`SDiv`/`SRem`) for common divisors!
        for &d in &[3u64, 5, 6, 7, 9, 10, 12, 13, 100] {
            let sdiv = SuperProg::new(
                SuperType::I32,
                1,
                vec![SuperInst::konst(d), SuperInst::binary(SuperOp::SDiv, 0, 1)],
                2,
            );
            let (best_div, _) = optimize_prog(&sdiv, AppleCostModel::SPEED, &cfg, &[]);
            assert_equiv_and_cheaper(&sdiv, &best_div, &format!("sdiv_{d}"));
            assert!(
                best_div.insts.iter().all(|i| i.op != SuperOp::SDiv),
                "expected SDiv eliminated for d={d}, got {:?}",
                best_div.insts
            );

            let srem = SuperProg::new(
                SuperType::I32,
                1,
                vec![SuperInst::konst(d), SuperInst::binary(SuperOp::SRem, 0, 1)],
                2,
            );
            let (best_rem, _) = optimize_prog(&srem, AppleCostModel::SPEED, &cfg, &[]);
            assert_equiv_and_cheaper(&srem, &best_rem, &format!("srem_{d}"));
            assert!(
                best_rem.insts.iter().all(|i| i.op != SuperOp::SRem && i.op != SuperOp::SDiv),
                "expected SRem/SDiv eliminated for d={d}, got {:?}",
                best_rem.insts
            );
        }

        // 2. Lemire exact-divisibility (`x % k == 0`) for odd AND even non-pow2 unsigned divisors!
        for &k in &[3u64, 5, 6, 7, 9, 10, 12, 13, 100] {
            let udiv_zero = SuperProg::new(
                SuperType::I32,
                1,
                vec![
                    SuperInst::konst(k),
                    SuperInst::binary(SuperOp::URem, 0, 1),
                    SuperInst::unary(SuperOp::ICmpEq0, 2),
                ],
                3,
            );
            let (best_uz, _) = optimize_prog(&udiv_zero, AppleCostModel::SPEED, &cfg, &[]);
            assert_equiv_and_cheaper(&udiv_zero, &best_uz, &format!("lemire_urem_{k}_eq0"));
            assert!(
                best_uz.insts.iter().all(|i| i.op != SuperOp::URem && i.op != SuperOp::UDiv),
                "expected URem eliminated by Lemire test for k={k}, got {:?}",
                best_uz.insts
            );
            assert!(
                best_uz.insts.len() <= 5,
                "expected compact Lemire divisibility for k={k}, got {:?}",
                best_uz.insts
            );
        }

        // 3. Lemire exact-divisibility for signed odd divisors (`x %s k == 0`)!
        for &k in &[3u64, 5, 7, 9, 13] {
            let sdiv_zero = SuperProg::new(
                SuperType::I32,
                1,
                vec![
                    SuperInst::konst(k),
                    SuperInst::binary(SuperOp::SRem, 0, 1),
                    SuperInst::unary(SuperOp::ICmpEq0, 2),
                ],
                3,
            );
            let (best_sz, _) = optimize_prog(&sdiv_zero, AppleCostModel::SPEED, &cfg, &[]);
            assert_equiv_and_cheaper(&sdiv_zero, &best_sz, &format!("lemire_srem_{k}_eq0"));
            assert!(
                best_sz.insts.iter().all(|i| i.op != SuperOp::SRem && i.op != SuperOp::SDiv),
                "expected SRem eliminated by signed Lemire test for k={k}, got {:?}",
                best_sz.insts
            );
            assert!(
                best_sz.insts.len() <= 5,
                "expected compact signed Lemire divisibility for k={k}, got {:?}",
                best_sz.insts
            );
        }

        // 4. 128-bit NEON min/max/abs/blend simplifications!
        // (a) `VecBsl(VecCmGt4S(x, 0), x, 0 - x) -> VecAbs4S(x)`
        let neon_abs_bsl = SuperProg::new(
            SuperType::V128,
            1,
            vec![
                SuperInst::konst_vec(0, 0),
                SuperInst::binary(SuperOp::VecCmGt4S, 0, 1),
                SuperInst::binary(SuperOp::VecSub4S, 1, 0),
                SuperInst::ternary(SuperOp::VecBsl, 2, 0, 3),
            ],
            4,
        );
        let (best_abs1, _) = optimize_prog(&neon_abs_bsl, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&neon_abs_bsl, &best_abs1, "neon_bsl_to_abs4s");
        assert_eq!(best_abs1.insts, vec![SuperInst::unary(SuperOp::VecAbs4S, 0)]);

        // (b) `VecSMax4S(x, 0 - x) -> VecAbs4S(x)` (exact even at INT32_MIN!)
        let neon_smax_abs = SuperProg::new(
            SuperType::V128,
            1,
            vec![
                SuperInst::konst_vec(0, 0),
                SuperInst::binary(SuperOp::VecSub4S, 1, 0),
                SuperInst::binary(SuperOp::VecSMax4S, 0, 2),
            ],
            3,
        );
        let (best_abs2, _) = optimize_prog(&neon_smax_abs, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&neon_smax_abs, &best_abs2, "neon_smax_neg_to_abs4s");
        assert_eq!(best_abs2.insts, vec![SuperInst::unary(SuperOp::VecAbs4S, 0)]);

        // (c) `VecAbs4S(0 - x) -> VecAbs4S(x)`
        let neon_abs_neg = SuperProg::new(
            SuperType::V128,
            1,
            vec![
                SuperInst::konst_vec(0, 0),
                SuperInst::binary(SuperOp::VecSub4S, 1, 0),
                SuperInst::unary(SuperOp::VecAbs4S, 2),
            ],
            3,
        );
        let (best_abs3, _) = optimize_prog(&neon_abs_neg, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&neon_abs_neg, &best_abs3, "neon_abs_neg_to_abs4s");
        assert_eq!(best_abs3.insts, vec![SuperInst::unary(SuperOp::VecAbs4S, 0)]);

        // (d) `VecBsl(a, a, c) -> VecOr(a, c)` & `VecBsl(a, b, a) -> VecAnd(a, b)`
        let bsl_or = SuperProg::new(
            SuperType::V128,
            2,
            vec![SuperInst::ternary(SuperOp::VecBsl, 0, 0, 1)],
            2,
        );
        let (best_bor, _) = optimize_prog(&bsl_or, AppleCostModel::SPEED, &cfg, &[]);
        assert_eq!(
            crate::synth::prove_super_equiv(&bsl_or, &best_bor, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );
        assert!(best_bor.insts.len() == 1);

        // (e) Double constant clamp fold: `VecUMin4S(VecUMin4S(x, 255), 100) -> VecUMin4S(x, 100)`!
        let splat_255 = 0x0000_00FF_0000_00FFu64;
        let splat_100 = 0x0000_0064_0000_0064u64;
        let double_clamp = SuperProg::new(
            SuperType::V128,
            1,
            vec![
                SuperInst::konst_vec(splat_255, splat_255),
                SuperInst::binary(SuperOp::VecUMin4S, 0, 1),
                SuperInst::konst_vec(splat_100, splat_100),
                SuperInst::binary(SuperOp::VecUMin4S, 2, 3),
            ],
            4,
        );
        let (best_cl, _) = optimize_prog(&double_clamp, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&double_clamp, &best_cl, "neon_double_umin_clamp");
        assert_eq!(best_cl.insts.len(), 2);
    }

    #[test]
    fn wave83_swisstable_swar_bitset_fxhash_and_branchless_sat_option_rules() {
        let cfg = SaturationCfg::deep(150);

        // 1. SwissTable SWAR dead-3-insn identity (`#2096` `#2 intern_ty`!):
        // `t0 = x & 0x8080..; t1 = t0 - (t0 >> 7); t2 = t0 | t1; t2 & 0x8080..` -> `x & 0x8080..`!
        let m80 = 0x8080_8080_8080_8080u64;
        let swar = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(m80),                           // r1 = 0x8080..
                SuperInst::binary(SuperOp::And, 0, 1),           // r2 = x & 0x8080..
                SuperInst::reg_imm(SuperOp::LShrImm, 2, 7),      // r3 = r2 >> 7
                SuperInst::binary(SuperOp::Sub, 2, 3),           // r4 = r2 - (r2 >> 7)
                SuperInst::binary(SuperOp::Or, 2, 4),            // r5 = r2 | r4
                SuperInst::binary(SuperOp::And, 5, 1),           // r6 = r5 & 0x8080..
            ],
            6,
        );
        let (best_swar, _) = optimize_prog(&swar, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&swar, &best_swar, "swisstable_swar_dead_3_insns");
        assert_eq!(
            crate::synth::prove_super_equiv(&swar, &best_swar, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );
        assert!(best_swar.insts.len() <= 2, "expected single AndImm/And for SWAR, got {:?}", best_swar.insts);

        // 2. SwissTable `h2`: `(h >>u 57) & 0x7f -> LShrImm(h, 57)`!
        let h2 = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::LShrImm, 0, 57),
                SuperInst::reg_imm(SuperOp::AndImm, 1, 0x7f),
            ],
            2,
        );
        let (best_h2, _) = optimize_prog(&h2, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&h2, &best_h2, "swisstable_h2_dead_mask");
        assert_eq!(best_h2.insts, vec![SuperInst::reg_imm(SuperOp::LShrImm, 0, 57)]);

        // 3. BitSet shift-mask elimination: `a << (i & 63) -> a << i`!
        let bitset = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 1, 63),
                SuperInst::binary(SuperOp::Shl, 0, 2),
            ],
            3,
        );
        let (best_bs, _) = optimize_prog(&bitset, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&bitset, &best_bs, "bitset_shift_mask_elim");
        assert_eq!(best_bs.insts, vec![SuperInst::binary(SuperOp::Shl, 0, 1)]);

        // 4. BitSet single-bit test: `(x & (1 << 19)) != 0 -> Ubfx(x, 19, 1)`!
        let bit_test = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 1u64 << 19),
                SuperInst::konst(0),
                SuperInst::binary(SuperOp::ICmpNe, 1, 2),
            ],
            3,
        );
        let (best_bt, _) = optimize_prog(&bit_test, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&bit_test, &best_bt, "bitset_single_bit_ubfx");
        assert_eq!(best_bt.insts.len(), 1);
        assert_eq!(best_bt.insts[0].op, SuperOp::Ubfx);

        // 5. FxHash disjoint shift-sum rotate: `(x << 5) + (x >>u 59) -> RorImm(x, 59)`!
        let fxrot = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 0, 5),
                SuperInst::reg_imm(SuperOp::LShrImm, 0, 59),
                SuperInst::binary(SuperOp::Add, 1, 2),
            ],
            3,
        );
        let (best_fx, _) = optimize_prog(&fxrot, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&fxrot, &best_fx, "fxhash_add_rotate");
        assert_eq!(best_fx.insts, vec![SuperInst::reg_imm(SuperOp::RorImm, 0, 59)]);

        // 6. `#2096` `#3 mk_args` Option/null identity `CSel(ICmpEq0(x), 0, x) -> x` AND `CSel(ICmpNe(t, 0), a, b) -> CSel(t, a, b)`!
        let eq0_self = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::unary(SuperOp::ICmpEq0, 0),
                SuperInst::konst(0),
                SuperInst::ternary(SuperOp::CSel, 1, 2, 0),
            ],
            3,
        );
        let (best_eq0, _) = optimize_prog(&eq0_self, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&eq0_self, &best_eq0, "csel_eq0_self_to_self");
        assert!(best_eq0.insts.is_empty() && best_eq0.out_reg == 0);

        let opt_tag = SuperProg::new(
            SuperType::I64,
            3,
            vec![
                SuperInst::konst(0),
                SuperInst::binary(SuperOp::ICmpNe, 0, 3),
                SuperInst::ternary(SuperOp::CSel, 4, 1, 2),
            ],
            5,
        );
        let (best_tag, _) = optimize_prog(&opt_tag, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&opt_tag, &best_tag, "option_tag_csel_ne0");
        assert_eq!(best_tag.insts, vec![SuperInst::ternary(SuperOp::CSel, 0, 1, 2)]);

        // 7. Branchless `SatAddU(a, b)` & mirrored `SatSubU(a, b)`!
        let sat_add = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::Add, 0, 1),
                SuperInst::binary(SuperOp::ICmpULt, 2, 0),
                SuperInst::konst(u64::MAX),
                SuperInst::ternary(SuperOp::CSel, 3, 4, 2),
            ],
            5,
        );
        let (best_sa, _) = optimize_prog(&sat_add, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&sat_add, &best_sa, "branchless_sat_add_u");
        assert_eq!(best_sa.insts, vec![SuperInst::binary(SuperOp::SatAddU, 0, 1)]);
        assert_eq!(
            crate::synth::prove_super_equiv(&sat_add, &best_sa, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );

        let sat_sub_mir = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::ICmpULe, 1, 0),
                SuperInst::binary(SuperOp::Sub, 0, 1),
                SuperInst::konst(0),
                SuperInst::ternary(SuperOp::CSel, 2, 3, 4),
            ],
            5,
        );
        let (best_ss, _) = optimize_prog(&sat_sub_mir, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&sat_sub_mir, &best_ss, "branchless_sat_sub_u_mirrored");
        assert_eq!(best_ss.insts, vec![SuperInst::binary(SuperOp::SatSubU, 0, 1)]);
        assert_eq!(
            crate::synth::prove_super_equiv(&sat_sub_mir, &best_ss, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );

        // 8. `#2110` SwissTable SWAR `BitMask::lowest_set_bit` (`Ctz(u | (u - (u >> 7))) >> 3 -> Ctz(u) >> 3`)
        //    and `ICmpEq0(u | (u - (u >> 7))) -> ICmpEq0(u)`!
        let swar_ctz = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(m80),                      // r1 = 0x8080..
                SuperInst::binary(SuperOp::And, 0, 1),      // r2 = x & 0x8080..
                SuperInst::reg_imm(SuperOp::LShrImm, 2, 7), // r3 = r2 >> 7
                SuperInst::binary(SuperOp::Sub, 2, 3),      // r4 = r2 - (r2 >> 7)
                SuperInst::binary(SuperOp::Or, 2, 4),       // r5 = r2 | r4
                SuperInst::unary(SuperOp::Ctz, 5),          // r6 = ctz(r5)
                SuperInst::reg_imm(SuperOp::LShrImm, 6, 3), // r7 = ctz(r5) >> 3
            ],
            7,
        );
        let (best_sc, _) = optimize_prog(&swar_ctz, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&swar_ctz, &best_sc, "swar_ctz_shr3");
        assert_eq!(
            crate::synth::prove_super_equiv(&swar_ctz, &best_sc, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );
        assert!(best_sc.insts.len() <= 4, "expected Sub+Or eliminated before Ctz>>3, got {:?}", best_sc.insts);

        let swar_eq0 = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(m80),
                SuperInst::binary(SuperOp::And, 0, 1),
                SuperInst::reg_imm(SuperOp::LShrImm, 2, 7),
                SuperInst::binary(SuperOp::Sub, 2, 3),
                SuperInst::binary(SuperOp::Or, 2, 4),
                SuperInst::unary(SuperOp::ICmpEq0, 5),
            ],
            6,
        );
        let (best_se, _) = optimize_prog(&swar_eq0, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&swar_eq0, &best_se, "swar_eq0");
        assert_eq!(
            crate::synth::prove_super_equiv(&swar_eq0, &best_se, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );
        assert!(best_se.insts.len() <= 3, "expected Sub+Or eliminated before ICmpEq0, got {:?}", best_se.insts);
    }

    #[test]
    fn wave85_ptridx_stride_and_ubfx_bitfield_rules() {
        let cfg = SaturationCfg::deep(120);

        // 1. `PtrIdx(base, i << 1, 2) -> AddLsl(base, i, 3)` (1 single `ldr [base, i, lsl #3]`!)
        let ptr_shl = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 1),
                SuperInst::shifted(SuperOp::AddLsl, 0, 2, 2),
            ],
            3,
        );
        let (best_ps, _) = optimize_prog(&ptr_shl, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&ptr_shl, &best_ps, "ptridx_shl_fuse");
        assert_eq!(best_ps.insts, vec![SuperInst::shifted(SuperOp::AddLsl, 0, 1, 3)]);
        assert_eq!(
            crate::synth::prove_super_equiv(&ptr_shl, &best_ps, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );

        // 2. `PtrIdx(base + 8, i + 2, 3) -> AddImm(AddLsl(base, i, 3), 24)` (merges 2 offsets into 1!)
        let ptr_off = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AddImm, 0, 8),
                SuperInst::reg_imm(SuperOp::AddImm, 1, 2),
                SuperInst::shifted(SuperOp::AddLsl, 2, 3, 3),
            ],
            4,
        );
        let (best_po, _) = optimize_prog(&ptr_off, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&ptr_off, &best_po, "ptridx_offset_hoist");
        assert_eq!(best_po.insts.len(), 2, "expected 2-op AddLsl+AddImm(24), got {:?}", best_po.insts);
        assert_eq!(
            crate::synth::prove_super_equiv(&ptr_off, &best_po, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );

        // 3. `Ubfx(x, 4, 12) & 0xFF -> Ubfx(x, 4, 8)` & `Ubfx(x, 4, 12) >>u 4 -> Ubfx(x, 8, 8)`!
        let ubfx_mask = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::bitfield(SuperOp::Ubfx, 0, 4, 12),
                SuperInst::reg_imm(SuperOp::AndImm, 1, 0xFF),
            ],
            2,
        );
        let (best_um, _) = optimize_prog(&ubfx_mask, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&ubfx_mask, &best_um, "ubfx_and_narrow");
        assert_eq!(best_um.insts, vec![SuperInst::bitfield(SuperOp::Ubfx, 0, 4, 8)]);

        let ubfx_shr = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::bitfield(SuperOp::Ubfx, 0, 4, 12),
                SuperInst::reg_imm(SuperOp::LShrImm, 1, 4),
            ],
            2,
        );
        let (best_us, _) = optimize_prog(&ubfx_shr, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&ubfx_shr, &best_us, "ubfx_shr_narrow");
        assert_eq!(best_us.insts, vec![SuperInst::bitfield(SuperOp::Ubfx, 0, 8, 8)]);
    }

    #[test]
    fn wave87_csinc_csinv_csneg_and_bittest_rules() {
        let cfg = SaturationCfg::deep(120);

        // 1. `(x & 0x10) == 0x10 -> Ubfx(x, 4, 1)` (1-insn bitfield extract vs `and + cmp + cset`!)
        let bt_eq = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0x10),
                SuperInst::konst(0x10),
                SuperInst::binary(SuperOp::ICmpEq, 1, 2),
            ],
            3,
        );
        let (best_bt, _) = optimize_prog(&bt_eq, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&bt_eq, &best_bt, "bittest_eq_bit");
        assert_eq!(best_bt.insts, vec![SuperInst::bitfield(SuperOp::Ubfx, 0, 4, 1)]);
        assert_eq!(
            crate::synth::prove_super_equiv(&bt_eq, &best_bt, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );

        // 2. `CSInc(ICmpNe(c, 0), a, b) -> CSInc(c, a, b)` (kills redundant compare against 0!)
        let csinc_ne = SuperProg::new(
            SuperType::I64,
            3,
            vec![
                SuperInst::konst(0),
                SuperInst::binary(SuperOp::ICmpNe, 0, 3),
                SuperInst::ternary(SuperOp::CSInc, 4, 1, 2),
            ],
            5,
        );
        let (best_ci, _) = optimize_prog(&csinc_ne, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&csinc_ne, &best_ci, "csinc_strip_ne0");
        assert_eq!(best_ci.insts, vec![SuperInst::ternary(SuperOp::CSInc, 0, 1, 2)]);
        assert_eq!(
            crate::synth::prove_super_equiv(&csinc_ne, &best_ci, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );

        // 3. `CSel(c, a, !b) -> CSInv(c, a, b)` and `CSel(c, a, -b) -> CSNeg(c, a, b)`
        let csinv_p = SuperProg::new(
            SuperType::I64,
            3,
            vec![SuperInst::unary(SuperOp::Not, 2), SuperInst::ternary(SuperOp::CSel, 0, 1, 3)],
            4,
        );
        let (best_inv, _) = optimize_prog(&csinv_p, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&csinv_p, &best_inv, "csel_not_to_csinv");
        assert_eq!(best_inv.insts, vec![SuperInst::ternary(SuperOp::CSInv, 0, 1, 2)]);

        let csneg_p = SuperProg::new(
            SuperType::I64,
            3,
            vec![SuperInst::unary(SuperOp::Neg, 2), SuperInst::ternary(SuperOp::CSel, 0, 1, 3)],
            4,
        );
        let (best_neg, _) = optimize_prog(&csneg_p, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&csneg_p, &best_neg, "csel_neg_to_csneg");
        assert_eq!(best_neg.insts, vec![SuperInst::ternary(SuperOp::CSNeg, 0, 1, 2)]);
    }

    #[test]
    fn wave88_madd_shifted_alu_bitfield_and_icmp_select_rules() {
        let cfg = SaturationCfg::deep(120);

        // 1. `MAdd(a, -b, c) -> MSub(a, b, c)` (eliminates `Neg`! Verified on 64-bit + formal SAT proof on 8-bit!)
        let madd_neg = SuperProg::new(
            SuperType::I64,
            3,
            vec![SuperInst::unary(SuperOp::Neg, 1), SuperInst::ternary(SuperOp::MAdd, 0, 3, 2)],
            4,
        );
        let (best_mn, _) = optimize_prog(&madd_neg, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&madd_neg, &best_mn, "madd_neg_to_msub");
        assert_eq!(best_mn.insts, vec![SuperInst::ternary(SuperOp::MSub, 0, 1, 2)]);
        let madd_neg8 = SuperProg::new(
            SuperType::I8,
            3,
            vec![SuperInst::unary(SuperOp::Neg, 1), SuperInst::ternary(SuperOp::MAdd, 0, 3, 2)],
            4,
        );
        let (best_mn8, _) = optimize_prog(&madd_neg8, AppleCostModel::SPEED, &cfg, &[]);
        assert_eq!(best_mn8.insts, vec![SuperInst::ternary(SuperOp::MSub, 0, 1, 2)]);
        assert_eq!(
            crate::synth::prove_super_equiv(&madd_neg8, &best_mn8, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );

        // 2. `AddLsl(a, -b, 3) -> SubLsl(a, b, 3)` and `AddLsr(a, LShrImm(b, 2), 3) -> AddLsr(a, b, 5)`
        let addlsl_neg = SuperProg::new(
            SuperType::I64,
            2,
            vec![SuperInst::unary(SuperOp::Neg, 1), SuperInst::shifted(SuperOp::AddLsl, 0, 2, 3)],
            3,
        );
        let (best_al, _) = optimize_prog(&addlsl_neg, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&addlsl_neg, &best_al, "addlsl_neg_to_sublsl");
        assert_eq!(best_al.insts, vec![SuperInst::shifted(SuperOp::SubLsl, 0, 1, 3)]);

        let addlsr_merge = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::LShrImm, 1, 2),
                SuperInst::shifted(SuperOp::AddLsr, 0, 2, 3),
            ],
            3,
        );
        let (best_lsr, _) = optimize_prog(&addlsr_merge, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&addlsr_merge, &best_lsr, "addlsr_shift_merge");
        assert_eq!(best_lsr.insts, vec![SuperInst::shifted(SuperOp::AddLsr, 0, 1, 5)]);

        // 3. Nested `Ubfx(Ubfx(x, 8, 16), 4, 8) -> Ubfx(x, 12, 8)` and `Sbfx(AShrImm(x, 4), 4, 8) -> Sbfx(x, 8, 8)`
        let ubfx_nest = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::bitfield(SuperOp::Ubfx, 0, 8, 16),
                SuperInst::bitfield(SuperOp::Ubfx, 1, 4, 8),
            ],
            2,
        );
        let (best_un, _) = optimize_prog(&ubfx_nest, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&ubfx_nest, &best_un, "ubfx_nested_merge");
        assert_eq!(best_un.insts, vec![SuperInst::bitfield(SuperOp::Ubfx, 0, 12, 8)]);

        let sbfx_ashr = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AShrImm, 0, 4),
                SuperInst::bitfield(SuperOp::Sbfx, 1, 4, 8),
            ],
            2,
        );
        let (best_sb, _) = optimize_prog(&sbfx_ashr, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&sbfx_ashr, &best_sb, "sbfx_ashr_merge");
        assert_eq!(best_sb.insts, vec![SuperInst::bitfield(SuperOp::Sbfx, 0, 8, 8)]);

        // 4. 2-input `ICmp` / `CSel` fusion: `(x + 5) == 12 -> x == 7` and `(x == y) ? x : y -> y`!
        let icmp_add = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::AddImm, 0, 5),
                SuperInst::konst(12),
                SuperInst::binary(SuperOp::ICmpEq, 1, 2),
            ],
            3,
        );
        let (best_ia, _) = optimize_prog(&icmp_add, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&icmp_add, &best_ia, "icmp_eq_addimm_fold");
        assert_eq!(
            crate::synth::prove_super_equiv(&icmp_add, &best_ia, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );

        let csel_eq = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::ICmpEq, 0, 1),
                SuperInst::ternary(SuperOp::CSel, 2, 0, 1),
            ],
            3,
        );
        let (best_ce, _) = optimize_prog(&csel_eq, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&csel_eq, &best_ce, "csel_icmp_eq_identity");
        assert!(best_ce.insts.is_empty() && best_ce.out_reg == 1);
    }

    #[test]
    fn wave93_neon_hashbrown_probe_and_slice_iter_stride_rules() {
        let cfg = SaturationCfg::deep(120);

        // 1. Rule 265 (`hashbrown` NEON tag match): `VecCmEq16B(VecXor(ctrl, h2), 0) -> VecCmEq16B(ctrl, h2)`!
        let neon_tag = SuperProg::new(
            SuperType::V128,
            2,
            vec![
                SuperInst::binary(SuperOp::VecXor, 0, 1),
                SuperInst::konst_vec(0, 0),
                SuperInst::binary(SuperOp::VecCmEq16B, 2, 3),
            ],
            4,
        );
        let (best_nt, _) = optimize_prog(&neon_tag, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&neon_tag, &best_nt, "neon_cmeq16b_xor_zero");
        assert_eq!(best_nt.insts, vec![SuperInst::binary(SuperOp::VecCmEq16B, 0, 1)]);
        assert_eq!(
            crate::synth::prove_super_equiv(&neon_tag, &best_nt, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );

        // 2. Rule 266 & 267 (`hashbrown` NEON sign-bit mask): `VecAnd(VecXor(x, 0x7F..), 0x80..) -> VecAnd(x, 0x80..)`
        //    and `VecBsl(m, VecAnd(m, x), VecBic(y, m)) -> VecBsl(m, x, y)`!
        let neon_dead_xor = SuperProg::new(
            SuperType::V128,
            1,
            vec![
                SuperInst::konst_vec(0x7F7F_7F7F_7F7F_7F7F, 0x7F7F_7F7F_7F7F_7F7F),
                SuperInst::binary(SuperOp::VecXor, 0, 1),
                SuperInst::konst_vec(0x8080_8080_8080_8080, 0x8080_8080_8080_8080),
                SuperInst::binary(SuperOp::VecAnd, 2, 3),
            ],
            4,
        );
        let (best_dx, _) = optimize_prog(&neon_dead_xor, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&neon_dead_xor, &best_dx, "neon_dead_xor_before_mask");
        assert_eq!(best_dx.insts.len(), 2, "must eliminate dead VecXor: {:?}", best_dx.insts);
        assert_eq!(
            crate::synth::prove_super_equiv(&neon_dead_xor, &best_dx, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );

        let neon_bsl_clean = SuperProg::new(
            SuperType::V128,
            3,
            vec![
                SuperInst::binary(SuperOp::VecAnd, 0, 1),
                SuperInst::binary(SuperOp::VecBic, 2, 0),
                SuperInst::ternary(SuperOp::VecBsl, 0, 3, 4),
            ],
            5,
        );
        let (best_bsl, _) = optimize_prog(&neon_bsl_clean, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&neon_bsl_clean, &best_bsl, "neon_bsl_strip_redundant_masks");
        assert_eq!(best_bsl.insts, vec![SuperInst::ternary(SuperOp::VecBsl, 0, 1, 2)]);
        assert_eq!(
            crate::synth::prove_super_equiv(&neon_bsl_clean, &best_bsl, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );

        // 3. Rule 268 (`hashbrown` modular `bucket_mask`): `((pos & 0x3F) + stride) & 0x3F -> (pos + stride) & 0x3F`!
        let probe_mod = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0x3F),
                SuperInst::binary(SuperOp::Add, 2, 1),
                SuperInst::reg_imm(SuperOp::AndImm, 3, 0x3F),
            ],
            4,
        );
        let (best_pm, _) = optimize_prog(&probe_mod, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&probe_mod, &best_pm, "hashbrown_modular_bucket_mask");
        assert!(best_pm.insts.len() <= 2, "must strip redundant inner bucket mask: {:?}", best_pm.insts);
        assert_eq!(
            crate::synth::prove_super_equiv(&probe_mod, &best_pm, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );

        // 4. Rule 269 (`slice::Iter` pointer diff): `AddLsl(p, i, 3) - p -> ShlImm(i, 3)`!
        let ptr_diff = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::shifted(SuperOp::AddLsl, 0, 1, 3),
                SuperInst::binary(SuperOp::Sub, 2, 0),
            ],
            3,
        );
        let (best_pd, _) = optimize_prog(&ptr_diff, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&ptr_diff, &best_pd, "slice_iter_addlsl_sub_base");
        assert_eq!(best_pd.insts, vec![SuperInst::reg_imm(SuperOp::ShlImm, 1, 3)]);
        assert_eq!(
            crate::synth::prove_super_equiv(&ptr_diff, &best_pd, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );

        // 5. Rule 270 (mirrored `slice::Iter` stride advance): `CSel(ICmpEq(p, end), p, p + 8) -> AddLsl(p, ICmpNe(p, end), 3)`!
        let iter_step = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::ICmpEq, 0, 1),
                SuperInst::reg_imm(SuperOp::AddImm, 0, 8),
                SuperInst::ternary(SuperOp::CSel, 2, 0, 3),
            ],
            4,
        );
        let (best_is, _) = optimize_prog(&iter_step, AppleCostModel::SPEED, &cfg, &[]);
        assert_equiv_and_cheaper(&iter_step, &best_is, "slice_iter_mirrored_csel_addlsl");
        assert_eq!(best_is.insts.len(), 2, "must collapse 3-op CSel into ICmpNe + AddLsl: {:?}", best_is.insts);
        assert_eq!(
            crate::synth::prove_super_equiv(&iter_step, &best_is, crate::DEFAULT_CONFLICT_BUDGET),
            crate::synth::SuperProveResult::Proven
        );
    }
}
