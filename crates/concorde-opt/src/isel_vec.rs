//! NEON selection for the `Vec*` instructions of [`crate::ir`].
//!
//! Most NEON instructions are one word with three register fields, so instead of one machine instruction each they share
//! four shapes ([`MInst::Neon1`], [`MInst::Neon2`], [`MInst::NeonAcc`], [`MInst::VecMovi`]) that carry the word with its
//! register fields zero. Accumulating forms (`mla`, `smlal`, `uadalp`, `uaddw`, `usra`, `bic`, ..) are fused here from
//! the plain operations.

use crate::ir::{Inst, IntUnOp, Ty, Val, VecBinOp, VecElem, VecRedOp, VecUnOp};
use crate::isel::{MInst, RegClass, SelCx, VReg};

/// `size` field (bits 22-23) of an integer lane type.
const fn size(elem: VecElem) -> u32 {
    (elem.scalar_ty().log2() as u32) << 22
}

/// `sz` bit (22) of a floating-point lane type.
const fn fsize(elem: VecElem) -> u32 {
    (matches!(elem, VecElem::F64) as u32) << 22
}

/// `immh:immb` field of a right shift by `n` of `elem` lanes (`1 <= n <= elem.bits()`).
const fn shr_imm(elem: VecElem, n: u8) -> u32 {
    debug_assert!(n > 0 && (n as u32) <= elem.bits());
    (2 * elem.bits() - n as u32) << 16
}

const HI: u32 = 0x4000_0000; // Q: the instruction reads the high halves (`smull2`, ..)
const UNSIGNED: u32 = 0x2000_0000; // U

/// The three-register word of `op`, for the operations [`MInst::VecBin`] does not cover.
fn bin_word(elem: VecElem, op: VecBinOp) -> Option<u32> {
    use VecBinOp as B;
    let f = elem.is_float();
    Some(match op {
        B::CmGeS if f => 0x6E20_E400 | fsize(elem),
        B::CmGeS => 0x4E20_3C00 | size(elem),
        B::CmGeU => 0x6E20_3C00 | size(elem),
        B::AddP if f => 0x6E20_D400 | fsize(elem),
        B::AddP => 0x4E20_BC00 | size(elem),
        B::MulWideLoS => 0x0E20_C000 | size(elem),
        B::MulWideLoU => 0x0E20_C000 | size(elem) | UNSIGNED,
        B::MulWideHiS => 0x0E20_C000 | size(elem) | HI,
        B::MulWideHiU => 0x0E20_C000 | size(elem) | HI | UNSIGNED,
        B::ZipLo => 0x4E00_3800 | size(elem),
        B::ZipHi => 0x4E00_7800 | size(elem),
        B::UnzipEven => 0x4E00_1800 | size(elem),
        B::UnzipOdd => 0x4E00_5800 | size(elem),
        B::AbsDiffS => 0x4E20_7400 | size(elem),
        B::AbsDiffU => 0x6E20_7400 | size(elem),
        B::AddSatS => 0x4E20_0C00 | size(elem),
        B::AddSatU => 0x6E20_0C00 | size(elem),
        B::SubSatS => 0x4E20_2C00 | size(elem),
        B::SubSatU => 0x6E20_2C00 | size(elem),
        B::AvgU => 0x6E20_1400 | size(elem),
        _ => return None,
    })
}

/// The two-register word of `op`, for the operations [`MInst::VecUn`] does not cover.
fn un_word(elem: VecElem, op: VecUnOp) -> Option<u32> {
    use VecUnOp as U;
    let xtl = 0x0F00_A400 | (elem.bits() << 16);
    Some(match op {
        U::ExtLoS => xtl,
        U::ExtLoU => xtl | UNSIGNED,
        U::ExtHiS => xtl | HI,
        U::ExtHiU => xtl | HI | UNSIGNED,
        U::FExtLo => 0x0E61_7800,
        U::FExtHi => 0x4E61_7800,
        U::Popcnt => 0x4E20_5800,
        U::AddPairsWideS => 0x4E20_2800 | size(elem),
        U::AddPairsWideU => 0x6E20_2800 | size(elem),
        U::FSqrt => 0x6EA1_F800 | fsize(elem),
        U::Clz => 0x6E20_4800 | size(elem),
        U::Bswap => match elem {
            VecElem::I16 => 0x4E20_1800, // rev16 .16b
            VecElem::I32 => 0x6E20_0800, // rev32 .16b
            VecElem::I64 => 0x4E20_0800, // rev64 .16b
            _ => return None,
        },
        U::IntToFltS => 0x4E21_D800 | fsize_of_int(elem),
        U::IntToFltU => 0x6E21_D800 | fsize_of_int(elem),
        U::FltToIntS => 0x4EA1_B800 | fsize(elem),
        U::FltToIntU => 0x6EA1_B800 | fsize(elem),
        _ => return None,
    })
}

const fn fsize_of_int(elem: VecElem) -> u32 {
    (matches!(elem, VecElem::I64) as u32) << 22
}

/// `movi`/`mvni`/`fmov` that makes the vector constant `hi:lo` in one instruction.
pub fn movi_word(lo: u64, hi: u64) -> Option<u32> {
    if lo != hi {
        return None;
    }
    let imm8 = |b: u32| ((b >> 5) << 16) | ((b & 31) << 5);
    let b0 = lo as u8;
    if lo == u64::from_ne_bytes([b0; 8]) {
        return Some(0x4F00_E400 | imm8(b0 as u32)); // movi v.16b
    }
    // Every byte 00 or FF: movi v.2d.
    let bytes = lo.to_le_bytes();
    if bytes.iter().all(|&b| b == 0 || b == 0xFF) {
        let m = (0..8).fold(0u32, |m, i| m | ((bytes[i] as u32 & 1) << i));
        return Some(0x6F00_E400 | imm8(m));
    }
    let w = lo as u32;
    if lo >> 32 == w as u64 {
        for (v, inv) in [(w, 0), (!w, UNSIGNED)] {
            // One non-zero byte of each 16-bit or 32-bit lane.
            if v >> 16 == v & 0xFFFF {
                for sh in 0..2 {
                    if v & 0xFFFF & !(0xFF << (8 * sh)) == 0 {
                        return Some(0x4F00_8400 | inv | (sh << 13) | imm8((v >> (8 * sh)) & 0xFF));
                    }
                }
            }
            for sh in 0..4 {
                if v & !(0xFF << (8 * sh)) == 0 {
                    return Some(0x4F00_0400 | inv | (sh << 13) | imm8(v >> (8 * sh)));
                }
            }
        }
        // fmov v.4s: sign, exponent bits NOT(b):bbbbb:cd, 4 fraction bits.
        let exp = (w >> 25) & 0x3F;
        if w & 0x7FFFF == 0 && (exp == 0x1F || exp == 0x20) {
            return Some(0x4F00_F400 | imm8(((w >> 24) & 0x80) | ((exp & 1) << 6) | ((w >> 19) & 0x3F)));
        }
    }
    // fmov v.2d
    let exp = (lo >> 54) & 0x1FF;
    if lo & 0xFFFF_FFFF_FFFF == 0 && (exp == 0xFF || exp == 0x100) {
        let i = ((lo >> 56) & 0x80) as u32 | (((exp & 1) as u32) << 6) | ((lo >> 48) & 0x3F) as u32;
        return Some(0x6F00_F400 | imm8(i));
    }
    None
}

/// An accumulating instruction for `Add`/`Sub`/`And`/`Or`(`acc`, `inst`).
enum Fuse {
    /// `word acc, a, b` with `acc` as input and output.
    Acc(u32, Val, Option<Val>),
    /// `word dst, acc, a`.
    Two(u32, Val),
}

/// The instruction that computes `op(acc, inst)` in one step (lanes of `elem`), if there is one.
fn fuse(elem: VecElem, op: VecBinOp, inst: &Inst) -> Option<Fuse> {
    let wide = |e: VecElem| e.widen() == Some(elem);
    let (add, sub) = (op == VecBinOp::Add, op == VecBinOp::Sub);
    match *inst {
        Inst::VecBin { elem: e, op: VecBinOp::Mul, lhs, rhs, .. } if e == elem && e != VecElem::I64 && (add || sub) => {
            Some(Fuse::Acc(0x4E20_9400 | size(e) | if sub { UNSIGNED } else { 0 }, lhs, Some(rhs)))
        }
        Inst::VecBin { elem: e, op: m, lhs, rhs, .. } if wide(e) && (add || sub) => {
            let q = match m {
                VecBinOp::MulWideLoS => 0,
                VecBinOp::MulWideLoU => UNSIGNED,
                VecBinOp::MulWideHiS => HI,
                VecBinOp::MulWideHiU => HI | UNSIGNED,
                _ => return None,
            };
            Some(Fuse::Acc(0x0E20_8000 | size(e) | q | if sub { 0x2000 } else { 0 }, lhs, Some(rhs)))
        }
        Inst::VecUn { elem: e, op: u, src, .. } if wide(e) && (add || sub) => {
            let w = 0x0E20_1000 | size(e) | if sub { 0x2000 } else { 0 }; // saddw / ssubw
            Some(match u {
                VecUnOp::ExtLoS => Fuse::Two(w, src),
                VecUnOp::ExtLoU => Fuse::Two(w | UNSIGNED, src),
                VecUnOp::ExtHiS => Fuse::Two(w | HI, src),
                VecUnOp::ExtHiU => Fuse::Two(w | HI | UNSIGNED, src),
                VecUnOp::AddPairsWideS if add => Fuse::Acc(0x4E20_6800 | size(e), src, None),
                VecUnOp::AddPairsWideU if add => Fuse::Acc(0x6E20_6800 | size(e), src, None),
                _ => return None,
            })
        }
        Inst::VecUn { elem: e, op: u, src, .. } if e == elem && add => match u {
            VecUnOp::SShrImm(n) if n > 0 && (n as u32) < e.bits() => {
                Some(Fuse::Acc(0x4F00_1400 | shr_imm(e, n), src, None))
            }
            VecUnOp::UShrImm(n) if n > 0 && (n as u32) < e.bits() => {
                Some(Fuse::Acc(0x6F00_1400 | shr_imm(e, n), src, None))
            }
            _ => None,
        },
        Inst::VecUn { op: VecUnOp::Not, src, .. } if op == VecBinOp::And => Some(Fuse::Two(0x4E60_1C00, src)),
        Inst::VecUn { op: VecUnOp::Not, src, .. } if op == VecBinOp::Or => Some(Fuse::Two(0x4EE0_1C00, src)),
        _ => None,
    }
}

impl SelCx<'_> {
    /// Marks the operand of a vector operation that [`SelCx::select_vec`] merges into it.
    pub(crate) fn premark_vec(&mut self, bi: usize, inst: &Inst) {
        let block = &self.f.blocks[bi];
        let (elem, op, lhs, rhs) = match *inst {
            Inst::VecBin { elem, op, lhs, rhs, .. } => (elem, op, lhs, rhs),
            Inst::VecSplat { dst, elem, src } if elem.is_float() && self.const_bits(src).is_none() => {
                // Multiplications take their factor from a lane.
                let (Some((_, di)), uses) = (self.def_loc[dst.index()], self.use_cnt[dst.index()] as usize) else {
                    return;
                };
                let is_factor = |i: &&Inst| match **i {
                    Inst::VecBin { elem: e, op: VecBinOp::FMul, lhs, rhs, .. } if e == elem => {
                        let other = if lhs == dst { rhs } else { lhs };
                        (lhs == dst) != (rhs == dst) && !self.is_splat(other)
                    }
                    _ => false,
                };
                if (1..=4).contains(&uses) && block.insts[di + 1..].iter().filter(is_factor).take(uses).count() == uses
                {
                    self.mark_fused(bi, di);
                    // Also fuse single-use `VecExtract` into `fmul.4s/2d v_d, v_m, v_vec[lane]`.
                    if let Some(ei) = self.single_use_in_block(src, bi)
                        && let Inst::VecExtract { elem: e2, lane, .. } = block.insts[ei]
                        && e2 == elem
                        && ((elem == VecElem::F32 && lane < 4) || (elem == VecElem::F64 && lane < 2))
                    {
                        self.mark_fused(bi, ei);
                    }
                }
                return;
            }
            Inst::VecLow { dst, elem, val } if elem.is_float() => {
                // A load can write the vector register itself: then there is nothing left to do here.
                if let Some(li) = self.single_use_in_block(val, bi)
                    && matches!(block.insts[li], Inst::Load { .. } | Inst::LoadIdx { .. } | Inst::SlotLoad { .. })
                {
                    self.val_vreg[val.index()] = self.val_vreg[dst.index()];
                }
                return;
            }
            Inst::VecInsert { elem, vec, lane: 1, .. } if elem.is_float() => {
                // Two scalars side by side are one `zip1`.
                if let Some(di) = self.single_use_in_block(vec, bi)
                    && matches!(block.insts[di], Inst::VecLow { elem: e, .. } if e == elem)
                {
                    self.mark_fused(bi, di);
                }
                return;
            }
            _ => return,
        };
        if op == VecBinOp::Or
            && let (Some(l), Some(r)) = (self.single_use_in_block(lhs, bi), self.single_use_in_block(rhs, bi))
            && is_shift_pair(elem, &block.insts[l], &block.insts[r])
        {
            // The right shift merges into `sri`.
            let is_shr = matches!(block.insts[l], Inst::VecUn { op: VecUnOp::UShrImm(_), .. });
            self.mark_fused(bi, if is_shr { l } else { r });
            return;
        }
        if let Some((_, const_side)) = self.match_vec_cmp_zero(elem, op, lhs, rhs)
            && let Some(di) = self.single_use_in_block(const_side, bi)
        {
            self.mark_fused(bi, di);
            return;
        }
        for (v, may) in [(rhs, true), (lhs, op != VecBinOp::Sub)] {
            if may
                && let Some(di) = self.single_use_in_block(v, bi)
                && fuse(elem, op, &block.insts[di]).is_some()
            {
                self.mark_fused(bi, di);
                return;
            }
        }
    }

    /// A floating-point store of lane 0 stores the low end of the vector register.
    pub(crate) fn premark_lane_store(&mut self, bi: usize, val: Val) {
        if let Some(di) = self.single_use_in_block(val, bi)
            && let Inst::VecExtract { elem, vec, lane: 0, .. } = self.f.blocks[bi].insts[di]
            && elem.is_float()
        {
            self.val_vreg[val.index()] = self.val_vreg[vec.index()];
            self.mark_fused(bi, di);
        }
    }

    fn is_splat(&self, v: Val) -> bool {
        self.def_loc[v.index()].is_some_and(|(b, i)| matches!(self.f.blocks[b].insts[i], Inst::VecSplat { .. }))
    }

    fn fused_def(&self, v: Val, bi: usize) -> Option<&Inst> {
        let (b, i) = self.def_loc[v.index()]?;
        (b == bi && self.fused[b][i]).then(|| &self.f.blocks[b].insts[i])
    }

    /// The value of an integer or floating-point constant, as bits.
    fn const_bits(&self, v: Val) -> Option<u64> {
        let (b, i) = self.def_loc[v.index()]?;
        match self.f.blocks[b].insts[i] {
            Inst::Const { ty, val, .. } => Some(val & ty.mask_u64()),
            _ => None,
        }
    }

    /// Returns `(lo, hi)` if `v` is a constant 128-bit vector (`VecConst` or `VecSplat` of a constant).
    fn const_vec_bits(&self, v: Val) -> Option<(u64, u64)> {
        let (b, i) = self.def_loc[v.index()]?;
        match self.f.blocks[b].insts[i] {
            Inst::VecConst { lo, hi, .. } => Some((lo, hi)),
            Inst::VecSplat { elem, src, .. } => {
                let c = self.const_bits(src)?;
                let bits = elem.bits();
                let lane = c & (u64::MAX >> (64 - bits));
                let w = (0..64 / bits).fold(0u64, |acc, k| acc | (lane << (k * bits)));
                Some((w, w))
            }
            _ => None,
        }
    }

    /// Matches integer vector comparisons that collapse into a single 1-operand NEON compare-against-zero
    /// (`cmlt`/`cmge`/`cmeq`/`cmgt`/`cmle #0`), eliminating the `movi` constant register entirely!
    /// Returns `(neon1_word, const_operand_val)` where the other operand is the dynamic input vector.
    fn match_vec_cmp_zero(&self, elem: VecElem, op: VecBinOp, lhs: Val, rhs: Val) -> Option<(u32, Val)> {
        if elem.is_float() {
            return None;
        }
        let bits = elem.bits();
        let sign_bit = 1u64 << (bits - 1);
        let splat_eq = |v: Val, lane: u64| -> bool {
            let Some((lo, hi)) = self.const_vec_bits(v) else { return false };
            let w = (0..64 / bits).fold(0u64, |acc, k| acc | (lane << (k * bits)));
            lo == w && hi == w
        };
        let sz = size(elem);
        let (cmlt0, cmge0, cmeq0, cmgt0, cmle0) =
            (0x4E20_A800 | sz, 0x6E20_8800 | sz, 0x4E20_9800 | sz, 0x4E20_8800 | sz, 0x6E20_9800 | sz);
        match op {
            // `u >= sign_bit` or `u > sign_bit - 1` <=> signed `< 0` (`cmlt #0`)
            VecBinOp::CmGeU if splat_eq(rhs, sign_bit) => Some((cmlt0, rhs)),
            VecBinOp::CmGtU if splat_eq(rhs, sign_bit - 1) => Some((cmlt0, rhs)),
            // `sign_bit - 1 >= u` or `sign_bit > u` <=> unsigned `< sign_bit` <=> signed `>= 0` (`cmge #0`)
            VecBinOp::CmGeU if splat_eq(lhs, sign_bit - 1) => Some((cmge0, lhs)),
            VecBinOp::CmGtU if splat_eq(lhs, sign_bit) => Some((cmge0, lhs)),
            VecBinOp::CmLtS if splat_eq(rhs, 0) => Some((cmlt0, rhs)),
            VecBinOp::CmGtS if splat_eq(lhs, 0) => Some((cmlt0, lhs)),
            VecBinOp::CmGeS if splat_eq(rhs, 0) => Some((cmge0, rhs)),
            VecBinOp::CmGtS if splat_eq(rhs, 0) => Some((cmgt0, rhs)),
            VecBinOp::CmLtS if splat_eq(lhs, 0) => Some((cmgt0, lhs)),
            VecBinOp::CmGeS if splat_eq(lhs, 0) => Some((cmle0, lhs)),
            VecBinOp::CmEq if splat_eq(rhs, 0) => Some((cmeq0, rhs)),
            VecBinOp::CmEq if splat_eq(lhs, 0) => Some((cmeq0, lhs)),
            _ => None,
        }
    }

    fn vec_const(&mut self, dst: VReg, lo: u64, hi: u64, out: &mut Vec<MInst>) {
        if let Some(word) = movi_word(lo, hi) {
            out.push(MInst::VecMovi { dst, word });
            return;
        }
        let a = self.mf.new_vreg(RegClass::Gpr);
        out.push(MInst::MovImm { dst: a, is64: true, val: lo });
        if lo == hi {
            out.push(MInst::VecSplat { dst, elem: VecElem::I64, src: a });
            return;
        }
        let both = self.mf.new_vreg(RegClass::Vec);
        out.push(MInst::VecSplat { dst: both, elem: VecElem::I64, src: a });
        let b = self.mf.new_vreg(RegClass::Gpr);
        out.push(MInst::MovImm { dst: b, is64: true, val: hi });
        out.push(MInst::VecInsert { dst, elem: VecElem::I64, vec: both, lane: 1, val: b });
    }

    /// Selects a `Vec*` instruction other than loads and stores. `None`: NEON has no such operation.
    /// The number of set bits of an `I32` or `I64`: bits per byte, then the sum of the bytes.
    pub(crate) fn select_popcnt(&mut self, dst: VReg, src: VReg, ty: Ty, out: &mut Vec<MInst>) {
        let (x, n, sum) =
            (self.mf.new_vreg(RegClass::Fpr), self.mf.new_vreg(RegClass::Fpr), self.mf.new_vreg(RegClass::Fpr));
        out.push(MInst::FMovGpr { dst: x, src, is64: ty.is_64(), to_fpr: true });
        out.push(MInst::Neon1 { dst: n, src: x, word: 0x0E20_5800 }); // cnt .8b
        out.push(MInst::Neon1 { dst: sum, src: n, word: 0x0E31_B800 }); // addv b, .8b
        out.push(MInst::FMovGpr { dst, src: sum, is64: false, to_fpr: false });
    }

    pub(crate) fn select_vec(&mut self, bi: usize, inst: &Inst, out: &mut Vec<MInst>) -> Option<()> {
        match *inst {
            Inst::VecConst { dst, lo, hi } => {
                let dst = self.vreg(dst);
                self.vec_const(dst, lo, hi, out);
            }
            Inst::VecSplat { dst, elem, src } => {
                if let Some(c) = self.const_bits(src) {
                    let bits = elem.bits();
                    let lane = c & (u64::MAX >> (64 - bits));
                    let v = (0..64 / bits).fold(0u64, |v, i| v | (lane << (i * bits)));
                    if let Some(word) = movi_word(v, v) {
                        out.push(MInst::VecMovi { dst: self.vreg(dst), word });
                        return Some(());
                    }
                }
                out.push(MInst::VecSplat { dst: self.vreg(dst), elem, src: self.vreg(src) });
            }
            Inst::VecBin { dst, elem, op, lhs, rhs } => self.select_vec_bin(bi, dst, elem, op, lhs, rhs, out)?,
            Inst::VecUn { dst, elem, op, src } => {
                let (dst, src) = (self.vreg(dst), self.vreg(src));
                match op {
                    VecUnOp::Abs | VecUnOp::Neg | VecUnOp::Not | VecUnOp::ShlImm(_) => {
                        out.push(MInst::VecUn { dst, elem, op, src });
                    }
                    // A shift by 0 has no encoding.
                    VecUnOp::SShrImm(0) | VecUnOp::UShrImm(0) => {
                        out.push(MInst::Mov { dst, src, class: RegClass::Vec })
                    }
                    VecUnOp::SShrImm(_) | VecUnOp::UShrImm(_) => out.push(MInst::VecUn { dst, elem, op, src }),
                    VecUnOp::Reverse => {
                        let swap = 0x6E00_4000; // ext v.16b, #8
                        if elem.bits() == 64 {
                            out.push(MInst::Neon2 { dst, lhs: src, rhs: src, word: swap });
                        } else {
                            let t = self.mf.new_vreg(RegClass::Vec);
                            let word = 0x4E20_0800 | size(elem.to_int()); // rev64
                            out.push(MInst::Neon1 { dst: t, src, word });
                            out.push(MInst::Neon2 { dst, lhs: t, rhs: t, word: swap });
                        }
                    }
                    _ => out.push(MInst::Neon1 { dst, src, word: un_word(elem, op)? }),
                }
            }
            Inst::VecBsl { dst, mask, tval, fval } => out.push(MInst::VecBsl {
                dst: self.vreg(dst),
                mask: self.vreg(mask),
                tval: self.vreg(tval),
                fval: self.vreg(fval),
            }),
            Inst::VecExtract { dst, elem, vec, lane, .. } => {
                out.push(MInst::VecExtract { dst: self.vreg(dst), elem, vec: self.vreg(vec), lane });
            }
            Inst::VecLow { dst, elem, val } => {
                let (dst, src) = (self.vreg(dst), self.vreg(val));
                if !elem.is_float() {
                    out.push(MInst::FMovGpr { dst, src, is64: elem.bits() == 64, to_fpr: true });
                } else if dst != src {
                    out.push(MInst::Mov { dst, src, class: RegClass::Fpr });
                }
            }
            // Lane 1 of two is the first lane of the other operand of `zip1`.
            Inst::VecInsert { dst, elem: VecElem::F64, vec, lane: 1, val } => {
                let lhs = match self.fused_def(vec, bi) {
                    Some(&Inst::VecLow { val, .. }) => val,
                    _ => vec,
                };
                let word = 0x4EC0_3800; // zip1 .2d
                out.push(MInst::Neon2 { dst: self.vreg(dst), lhs: self.vreg(lhs), rhs: self.vreg(val), word });
            }
            Inst::VecInsert { dst, elem: VecElem::F32, vec, lane: 1, val } if self.fused_def(vec, bi).is_some() => {
                let Some(&Inst::VecLow { val: low, .. }) = self.fused_def(vec, bi) else { return None };
                let word = 0x0E80_3800; // zip1 .2s
                out.push(MInst::Neon2 { dst: self.vreg(dst), lhs: self.vreg(low), rhs: self.vreg(val), word });
            }
            Inst::VecInsert { dst, elem, vec, lane, val } => {
                out.push(MInst::VecInsert {
                    dst: self.vreg(dst),
                    elem,
                    vec: self.vreg(vec),
                    lane,
                    val: self.vreg(val),
                });
            }
            Inst::VecReduceAdd { dst, elem, vec, .. } => {
                out.push(MInst::VecReduceAdd { dst: self.vreg(dst), elem, vec: self.vreg(vec) });
            }
            Inst::VecReduce { dst, elem, op, vec } => {
                if elem.bits() == 64 || elem.is_float() {
                    return None;
                }
                let word = match op {
                    VecRedOp::MaxS => 0x4E30_A800,
                    VecRedOp::MaxU => 0x6E30_A800,
                    VecRedOp::MinS => 0x4E31_A800,
                    VecRedOp::MinU => 0x6E31_A800,
                };
                let t = self.mf.new_vreg(RegClass::Fpr);
                out.push(MInst::Neon1 { dst: t, src: self.vreg(vec), word: word | size(elem) });
                out.push(MInst::FMovGpr { dst: self.vreg(dst), src: t, is64: false, to_fpr: false });
            }
            Inst::VecAnyTrue { dst, vec } => {
                let (v, t) = (self.vreg(vec), self.mf.new_vreg(RegClass::Fpr));
                out.push(MInst::Neon2 { dst: t, lhs: v, rhs: v, word: 0x6EA0_A400 }); // umaxp .4s
                out.push(MInst::FMovGpr { dst: self.vreg(dst), src: t, is64: true, to_fpr: false });
            }
            Inst::VecFirstTrue { dst, elem, mask } => {
                // Four bits per byte in a register, then the number of trailing zeros.
                let (t, g) = (self.mf.new_vreg(RegClass::Fpr), self.mf.new_vreg(RegClass::Gpr));
                let (r, z) = (self.mf.new_vreg(RegClass::Gpr), self.mf.new_vreg(RegClass::Gpr));
                out.push(MInst::Neon1 { dst: t, src: self.vreg(mask), word: 0x0F0C_8400 }); // shrn .8b, #4
                out.push(MInst::FMovGpr { dst: g, src: t, is64: true, to_fpr: false });
                let un = |dst, op, src| MInst::IntUn { dst, is64: true, op, src, bswap_16: false };
                out.push(un(r, IntUnOp::Rbit, g));
                out.push(un(z, IntUnOp::Clz, r));
                let amt = 2 + elem.scalar_ty().log2();
                out.push(MInst::ShiftImm { dst: self.vreg(dst), is64: true, kind: 1, lhs: z, amt });
            }
            Inst::VecExt { dst, lo, hi, amt } => out.push(MInst::Neon2 {
                dst: self.vreg(dst),
                lhs: self.vreg(lo),
                rhs: self.vreg(hi),
                word: 0x6E00_0000 | ((amt as u32 & 15) << 11),
            }),
            Inst::VecTbl { dst, table, idx } => out.push(MInst::Neon2 {
                dst: self.vreg(dst),
                lhs: self.vreg(table),
                rhs: self.vreg(idx),
                word: 0x4E00_0000,
            }),
            _ => return None,
        }
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn select_vec_bin(
        &mut self,
        bi: usize,
        dst: Val,
        elem: VecElem,
        op: VecBinOp,
        lhs: Val,
        rhs: Val,
        out: &mut Vec<MInst>,
    ) -> Option<()> {
        let d = self.vreg(dst);
        if let Some((word, const_side)) = self.match_vec_cmp_zero(elem, op, lhs, rhs) {
            let src = if const_side == rhs { lhs } else { rhs };
            out.push(MInst::Neon1 { dst: d, src: self.vreg(src), word });
            return Some(());
        }
        for (v, acc) in [(rhs, lhs), (lhs, rhs)] {
            let Some(inst) = self.fused_def(v, bi) else { continue };
            if let Inst::VecSplat { src, .. } = *inst {
                let (rhs_v, word) = if let Some(&Inst::VecExtract { elem: e2, vec: src_vec, lane, .. }) =
                    self.fused_def(src, bi)
                    && e2 == elem
                    && ((elem == VecElem::F32 && lane < 4) || (elem == VecElem::F64 && lane < 2))
                {
                    let idx_bits = if elem == VecElem::F32 {
                        (((lane as u32) & 1) << 21) | ((((lane as u32) >> 1) & 1) << 11)
                    } else {
                        ((lane as u32) & 1) << 11
                    };
                    (self.vreg(src_vec), 0x4F80_9000 | fsize(elem) | idx_bits)
                } else {
                    (self.vreg(src), 0x4F80_9000 | fsize(elem)) // fmul by element 0
                };
                out.push(MInst::Neon2 { dst: d, lhs: self.vreg(acc), rhs: rhs_v, word });
                return Some(());
            }
            let acc = self.vreg(acc);
            if op == VecBinOp::Or
                && let Inst::VecUn { op: VecUnOp::UShrImm(n), src, .. } = *inst
            {
                // `acc` holds the left shift, whose low bits are clear: `sri` inserts the right shift there.
                let word = 0x6F00_4400 | shr_imm(elem, n);
                out.push(MInst::NeonAcc { dst: d, acc, lhs: self.vreg(src), rhs: VReg::INVALID, word });
                return Some(());
            }
            match fuse(elem, op, inst)? {
                Fuse::Acc(word, a, b) => {
                    let rhs = b.map_or(VReg::INVALID, |b| self.vreg(b));
                    out.push(MInst::NeonAcc { dst: d, acc, lhs: self.vreg(a), rhs, word });
                }
                Fuse::Two(word, a) => out.push(MInst::Neon2 { dst: d, lhs: acc, rhs: self.vreg(a), word }),
            }
            return Some(());
        }
        let (a, b) = (self.vreg(lhs), self.vreg(rhs));
        match op {
            VecBinOp::Mul | VecBinOp::MinS | VecBinOp::MaxS | VecBinOp::MinU | VecBinOp::MaxU
                if elem == VecElem::I64 =>
            {
                return None;
            }
            VecBinOp::AvgU if elem == VecElem::I64 || elem.is_float() => return None,
            VecBinOp::MaddUbs | VecBinOp::MaddWd | VecBinOp::MulHiU => return None,
            VecBinOp::Shl | VecBinOp::LShr | VecBinOp::AShr => {
                // `ushl`/`sshl` read a signed amount from the low byte of each lane; negative is a right shift.
                let masked = self.mf.new_vreg(RegClass::Vec);
                let m = self.mf.new_vreg(RegClass::Vec);
                let lane = (elem.bits() - 1) as u64;
                let c = (0..64 / elem.bits()).fold(0u64, |v, i| v | (lane << (i * elem.bits())));
                self.vec_const(m, c, c, out);
                out.push(MInst::VecBin { dst: masked, elem, op: VecBinOp::And, lhs: b, rhs: m });
                let amt = if op == VecBinOp::Shl {
                    masked
                } else {
                    let n = self.mf.new_vreg(RegClass::Vec);
                    out.push(MInst::VecUn { dst: n, elem, op: VecUnOp::Neg, src: masked });
                    n
                };
                let word = if op == VecBinOp::AShr { 0x4E20_4400 } else { 0x6E20_4400 } | size(elem);
                out.push(MInst::Neon2 { dst: d, lhs: a, rhs: amt, word });
            }
            VecBinOp::FNarrow => {
                let lo = self.mf.new_vreg(RegClass::Vec);
                out.push(MInst::Neon1 { dst: lo, src: a, word: 0x0E61_6800 }); // fcvtn .2s, .2d
                out.push(MInst::NeonAcc { dst: d, acc: lo, lhs: b, rhs: VReg::INVALID, word: 0x4E61_6800 });
            }
            _ => match bin_word(elem, op) {
                Some(word) => out.push(MInst::Neon2 { dst: d, lhs: a, rhs: b, word }),
                None => out.push(MInst::VecBin { dst: d, elem, op, lhs: a, rhs: b }),
            },
        }
        Some(())
    }
}

/// A left and a right shift whose amounts add up to the lane's bits.
fn is_shift_pair(elem: VecElem, a: &Inst, b: &Inst) -> bool {
    let (l, r) = if matches!(a, Inst::VecUn { op: VecUnOp::ShlImm(_), .. }) { (a, b) } else { (b, a) };
    match (l, r) {
        (
            &Inst::VecUn { elem: e, op: VecUnOp::ShlImm(x), .. },
            &Inst::VecUn { elem: g, op: VecUnOp::UShrImm(y), .. },
        ) => e == elem && g == elem && y > 0 && (y as u32) < elem.bits() && x as u32 + y as u32 == elem.bits(),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuse_rejects_out_of_range_right_shift_immediates() {
        for elem in [VecElem::I8, VecElem::I16, VecElem::I32, VecElem::I64] {
            let bits = elem.bits() as u8;
            for op in [VecUnOp::SShrImm(bits), VecUnOp::SShrImm(bits + 1), VecUnOp::UShrImm(bits), VecUnOp::UShrImm(0)] {
                let inst = Inst::VecUn { dst: Val(1), elem, op, src: Val(0) };
                assert!(fuse(elem, VecBinOp::Add, &inst).is_none(), "must reject {op:?} on {elem:?}");
            }
            let ok = Inst::VecUn { dst: Val(1), elem, op: VecUnOp::SShrImm(bits - 1), src: Val(0) };
            assert!(fuse(elem, VecBinOp::Add, &ok).is_some(), "must allow max valid shift on {elem:?}");
        }
    }

    #[test]
    fn wave134_isel_vec_cmp_zero_fuses_cmlt_cmge_cmeq_zero_movi() {
        use crate::ir::{AbiReg, SsaFn, Terminator};
        let mut f = SsaFn::new(0, "t".into());
        let bb0 = f.new_block();
        let v_in = f.new_val(Ty::V128);
        let v_80 = f.new_val(Ty::V128);
        let v_ge = f.new_val(Ty::V128);
        let v_z = f.new_val(Ty::V128);
        let v_eq = f.new_val(Ty::V128);
        f.params.push((AbiReg::Fpr(0), Ty::V128, v_in));
        f.blocks[bb0.index()].insts = vec![
            Inst::Param { dst: v_in, ty: Ty::V128, reg: AbiReg::Fpr(0) },
            Inst::VecConst { dst: v_80, lo: 0x8080_8080_8080_8080, hi: 0x8080_8080_8080_8080 },
            Inst::VecBin { dst: v_ge, elem: VecElem::I8, op: VecBinOp::CmGeU, lhs: v_in, rhs: v_80 },
            Inst::VecConst { dst: v_z, lo: 0, hi: 0 },
            Inst::VecBin { dst: v_eq, elem: VecElem::I32, op: VecBinOp::CmEq, lhs: v_ge, rhs: v_z },
        ];
        f.blocks[bb0.index()].term = Terminator::Ret(vec![(AbiReg::Fpr(0), Ty::V128, v_eq)]);

        let mf = crate::isel::select_fn(&f).expect("isel vec cmp zero");
        let ins = &mf.blocks[0].insts;
        assert!(
            !ins.iter().any(|i| matches!(i, MInst::VecMovi { .. })),
            "CmGeU #0x80 and CmEq #0 must fuse away both VecMovi constants: {ins:?}"
        );
        assert!(
            ins.iter().any(|i| matches!(i, MInst::Neon1 { word: 0x4E20_A800, .. })),
            "CmGeU(I8, 0x80) must emit cmlt.16b #0 (0x4E20_A800): {ins:?}"
        );
        assert!(
            ins.iter().any(|i| matches!(i, MInst::Neon1 { word: 0x4EA0_9800, .. })),
            "CmEq(I32, 0) must emit cmeq.4s #0 (0x4EA0_9800): {ins:?}"
        );
    }
}
