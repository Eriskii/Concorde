//! Wegman-Zadeck Sparse Conditional Constant Propagation (SCCP) + CFG simplification.
//!
//! Propagates constants across SSA values and conditional branches simultaneously, folds
//! constant branches/switches to unconditional jumps, removes unreachable blocks, eliminates
//! trivial `Phi` nodes, threads empty jump trampolines, and merges single-predecessor chains.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use concorde_codegen::ir::{ModuleBuf, RelocTarget};
use concorde_codegen::opcodes::{OP_CALL, OP_FUNCADDR, OP_GLOBALADDR, OP_TAILCALL};
use crate::attrs::FnAttrs;
use crate::inline::{compute_canon_of, compute_fn_op_ranges};
use crate::ir::{
    AbiReg, Block, BlockId, CallTarget, DomTree, FCmpOp, FltBinOp, FltUnOp, GlobalKind, ICmpOp, Inst, IntBinOp,
    IntUnOp, OvfOp, SsaFn, Terminator, Ty, Val,
};
use concorde_cpu::{FxMap, FxSet, shared_pool};

/// Sign-extends the low `ty.bits()` bits of `v` to `i64`.
#[inline]
pub(crate) fn sext_i64(ty: Ty, v: u64) -> i64 {
    match ty {
        Ty::I8 => (v as u8 as i8) as i64,
        Ty::I16 => (v as u16 as i16) as i64,
        Ty::I32 => (v as u32 as i32) as i64,
        _ => v as i64,
    }
}

/// Evaluates an integer binary op on constants of type `ty`. Returns `None` for trapping div/rem or `I128`.
pub(crate) fn fold_int_bin(ty: Ty, op: IntBinOp, lhs: u64, rhs: u64) -> Option<u64> {
    if !ty.is_scalar_gpr() {
        return None;
    }
    let mask = ty.mask_u64();
    let bits = ty.bits();
    let a = lhs & mask;
    let b = rhs & mask;
    let sh = (b as u32) & (bits - 1);
    let res = match op {
        IntBinOp::Add => a.wrapping_add(b),
        IntBinOp::Sub => a.wrapping_sub(b),
        IntBinOp::Mul => a.wrapping_mul(b),
        IntBinOp::UDiv => {
            if b == 0 {
                return None;
            }
            a / b
        }
        IntBinOp::URem => {
            if b == 0 {
                return None;
            }
            a % b
        }
        IntBinOp::SDiv => {
            let sa = sext_i64(ty, a);
            let sb = sext_i64(ty, b);
            let min = match ty {
                Ty::I8 => i8::MIN as i64,
                Ty::I16 => i16::MIN as i64,
                Ty::I32 => i32::MIN as i64,
                _ => i64::MIN,
            };
            if sb == 0 || (sa == min && sb == -1) {
                return None;
            }
            sa.wrapping_div(sb) as u64
        }
        IntBinOp::SRem => {
            let sa = sext_i64(ty, a);
            let sb = sext_i64(ty, b);
            let min = match ty {
                Ty::I8 => i8::MIN as i64,
                Ty::I16 => i16::MIN as i64,
                Ty::I32 => i32::MIN as i64,
                _ => i64::MIN,
            };
            if sb == 0 || (sa == min && sb == -1) {
                return None;
            }
            sa.wrapping_rem(sb) as u64
        }
        IntBinOp::And => a & b,
        IntBinOp::Or => a | b,
        IntBinOp::Xor => a ^ b,
        IntBinOp::Shl => a.wrapping_shl(sh),
        IntBinOp::LShr => a.wrapping_shr(sh),
        IntBinOp::AShr => (sext_i64(ty, a).wrapping_shr(sh)) as u64,
        IntBinOp::MulHU => match ty {
            Ty::I32 => ((a as u32) as u64 * (b as u32) as u64) >> 32,
            Ty::I64 | Ty::Ptr => (((a as u128) * (b as u128)) >> 64) as u64,
            _ => return None,
        },
        IntBinOp::MulHS => match ty {
            Ty::I32 => ((((a as u32 as i32) as i64) * ((b as u32 as i32) as i64)) >> 32) as u32 as u64,
            Ty::I64 | Ty::Ptr => ((((a as i64) as i128) * ((b as i64) as i128)) >> 64) as u64,
            _ => return None,
        },
        IntBinOp::Ror => match ty {
            Ty::I8 => (a as u8).rotate_right(sh) as u64,
            Ty::I16 => (a as u16).rotate_right(sh) as u64,
            Ty::I32 => (a as u32).rotate_right(sh) as u64,
            _ => a.rotate_right(sh),
        },
    };
    Some(res & mask)
}

/// Evaluates an integer unary op on a constant of type `ty`.
pub(crate) fn fold_int_un(ty: Ty, op: IntUnOp, src: u64) -> Option<u64> {
    if !ty.is_scalar_gpr() {
        return None;
    }
    let mask = ty.mask_u64();
    let a = src & mask;
    let res = match op {
        IntUnOp::Neg => a.wrapping_neg(),
        IntUnOp::Not => !a,
        IntUnOp::Clz => match ty {
            Ty::I8 => (a as u8).leading_zeros() as u64,
            Ty::I16 => (a as u16).leading_zeros() as u64,
            Ty::I32 => (a as u32).leading_zeros() as u64,
            _ => a.leading_zeros() as u64,
        },
        IntUnOp::Rbit => match ty {
            Ty::I8 => (a as u8).reverse_bits() as u64,
            Ty::I16 => (a as u16).reverse_bits() as u64,
            Ty::I32 => (a as u32).reverse_bits() as u64,
            _ => a.reverse_bits(),
        },
        IntUnOp::Bswap => match ty {
            Ty::I8 => a,
            Ty::I16 => (a as u16).swap_bytes() as u64,
            Ty::I32 => (a as u32).swap_bytes() as u64,
            _ => a.swap_bytes(),
        },
        IntUnOp::Popcnt => a.count_ones() as u64,
    };
    Some(res & mask)
}

/// Evaluates an integer comparison on constants of type `ty`, returning `0` or `1`.
pub(crate) fn fold_icmp(ty: Ty, op: ICmpOp, lhs: u64, rhs: u64) -> Option<u64> {
    if !ty.is_scalar_gpr() {
        return None;
    }
    let mask = ty.mask_u64();
    let a = lhs & mask;
    let b = rhs & mask;
    let sa = sext_i64(ty, a);
    let sb = sext_i64(ty, b);
    let r = match op {
        ICmpOp::Eq => a == b,
        ICmpOp::Ne => a != b,
        ICmpOp::ULt => a < b,
        ICmpOp::ULe => a <= b,
        ICmpOp::UGt => a > b,
        ICmpOp::UGe => a >= b,
        ICmpOp::SLt => sa < sb,
        ICmpOp::SLe => sa <= sb,
        ICmpOp::SGt => sa > sb,
        ICmpOp::SGe => sa >= sb,
    };
    Some(u64::from(r))
}

/// Evaluates an overflow-checked integer op on constants of type `ty`, returning `(wrapped_val, ovf_0_or_1)`.
pub(crate) fn fold_int_ovf(ty: Ty, op: OvfOp, lhs: u64, rhs: u64) -> Option<(u64, u64)> {
    let mask = ty.mask_u64();
    let a = lhs & mask;
    let b = rhs & mask;
    macro_rules! ovf_w {
        ($u:ty, $s:ty) => {{
            let (v, o) = match op {
                OvfOp::AddU => {
                    let (v, o) = (a as $u).overflowing_add(b as $u);
                    (v as u64, o)
                }
                OvfOp::SubU => {
                    let (v, o) = (a as $u).overflowing_sub(b as $u);
                    (v as u64, o)
                }
                OvfOp::MulU => {
                    let (v, o) = (a as $u).overflowing_mul(b as $u);
                    (v as u64, o)
                }
                OvfOp::AddS => {
                    let (v, o) = (a as $s).overflowing_add(b as $s);
                    ((v as $u) as u64, o)
                }
                OvfOp::SubS => {
                    let (v, o) = (a as $s).overflowing_sub(b as $s);
                    ((v as $u) as u64, o)
                }
                OvfOp::MulS => {
                    let (v, o) = (a as $s).overflowing_mul(b as $s);
                    ((v as $u) as u64, o)
                }
            };
            Some((v & mask, u64::from(o)))
        }};
    }
    match ty {
        Ty::I8 => ovf_w!(u8, i8),
        Ty::I16 => ovf_w!(u16, i16),
        Ty::I32 => ovf_w!(u32, i32),
        Ty::I64 | Ty::Ptr => ovf_w!(u64, i64),
        _ => None,
    }
}

pub(crate) fn fold_flt_bin(ty: Ty, op: FltBinOp, lhs: u64, rhs: u64) -> Option<u64> {
    match ty {
        Ty::F32 => {
            let a = f32::from_bits(lhs as u32);
            let b = f32::from_bits(rhs as u32);
            let r = match op {
                FltBinOp::FAdd => a + b,
                FltBinOp::FSub => a - b,
                FltBinOp::FMul => a * b,
                FltBinOp::FDiv => a / b,
            };
            Some(r.to_bits() as u64)
        }
        Ty::F64 => {
            let a = f64::from_bits(lhs);
            let b = f64::from_bits(rhs);
            let r = match op {
                FltBinOp::FAdd => a + b,
                FltBinOp::FSub => a - b,
                FltBinOp::FMul => a * b,
                FltBinOp::FDiv => a / b,
            };
            Some(r.to_bits())
        }
        _ => None,
    }
}

pub(crate) fn fold_flt_un(ty: Ty, op: FltUnOp, src: u64) -> Option<u64> {
    match ty {
        Ty::F32 => {
            let a = f32::from_bits(src as u32);
            let r = match op {
                FltUnOp::FNeg => -a,
                FltUnOp::FSqrt => a.sqrt(),
            };
            Some(r.to_bits() as u64)
        }
        Ty::F64 => {
            let a = f64::from_bits(src);
            let r = match op {
                FltUnOp::FNeg => -a,
                FltUnOp::FSqrt => a.sqrt(),
            };
            Some(r.to_bits())
        }
        _ => None,
    }
}

pub(crate) fn fold_fcmp(ty: Ty, op: FCmpOp, lhs: u64, rhs: u64) -> Option<u64> {
    let r = match ty {
        Ty::F32 => {
            let a = f32::from_bits(lhs as u32);
            let b = f32::from_bits(rhs as u32);
            match op {
                FCmpOp::Eq => a == b,
                FCmpOp::Ne => a != b,
                FCmpOp::Lt => a < b,
                FCmpOp::Le => a <= b,
                FCmpOp::Gt => a > b,
                FCmpOp::Ge => a >= b,
            }
        }
        Ty::F64 => {
            let a = f64::from_bits(lhs);
            let b = f64::from_bits(rhs);
            match op {
                FCmpOp::Eq => a == b,
                FCmpOp::Ne => a != b,
                FCmpOp::Lt => a < b,
                FCmpOp::Le => a <= b,
                FCmpOp::Gt => a > b,
                FCmpOp::Ge => a >= b,
            }
        }
        _ => return None,
    };
    Some(u64::from(r))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Lat {
    Top,
    Const(u64),
    /// Known function pointer (`Inst::GlobalAddr { kind: GlobalKind::Func(fid) }` or immutable vtable method load).
    FuncAddr(u32),
    /// Known static data pointer (`Inst::GlobalAddr { kind: GlobalKind::Data(off) } + const_off`) for vtable lookup.
    DataAddr(u32),
    /// Known immutable `.rodata` pointer (`Inst::GlobalAddr { kind: GlobalKind::Rodata(off) } + const_off`).
    RodataAddr(u32),
    Overdefined,
}

impl Lat {
    #[inline]
    fn meet(self, other: Lat) -> Lat {
        match (self, other) {
            (Lat::Top, x) | (x, Lat::Top) => x,
            (Lat::Const(a), Lat::Const(b)) if a == b => Lat::Const(a),
            (Lat::FuncAddr(a), Lat::FuncAddr(b)) if a == b => Lat::FuncAddr(a),
            (Lat::DataAddr(a), Lat::DataAddr(b)) if a == b => Lat::DataAddr(a),
            (Lat::RodataAddr(a), Lat::RodataAddr(b)) if a == b => Lat::RodataAddr(a),
            _ => Lat::Overdefined,
        }
    }

    #[inline]
    fn is_nonnull_sym(self) -> bool {
        matches!(self, Lat::FuncAddr(_) | Lat::DataAddr(_) | Lat::RodataAddr(_))
    }
}

/// Reads an immutable little-endian scalar constant of type `ty` at `base + off` from `ModuleBuf::rodata`.
/// `ModuleBuf::rodata` never carries relocations (`m.relocs` applies exclusively to `m.data`).
#[inline]
fn load_rodata_const(rodata: &[u8], base: u32, off: i64, ty: Ty) -> Option<u64> {
    let addr = (base as i64).checked_add(off).and_then(|v| usize::try_from(v).ok())?;
    match ty {
        Ty::I8 => rodata.get(addr).copied().map(u64::from),
        Ty::I16 => {
            let s = rodata.get(addr..addr.checked_add(2)?)?;
            Some(u16::from_le_bytes([s[0], s[1]]) as u64)
        }
        Ty::I32 | Ty::F32 => {
            let s = rodata.get(addr..addr.checked_add(4)?)?;
            Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as u64)
        }
        Ty::I64 | Ty::Ptr | Ty::F64 => {
            let s = rodata.get(addr..addr.checked_add(8)?)?;
            Some(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
        }
        _ => None,
    }
}

fn func_of(m: &ModuleBuf, r: &concorde_codegen::ir::Reloc) -> Option<u32> {
    match r.target {
        RelocTarget::Func(fid) if r.addend == 0 && (fid.0 as usize) < m.n_funcs => Some(fid.0),
        _ => None,
    }
}

/// Builds a read-only map `data_byte_off -> FuncId` for immutable Rust vtable method slots (`slot >= 3`)
/// recorded in `m.vtable_method_relocs` and backed by an unambiguous `RelocTarget::Func` with `addend == 0`.
pub(crate) fn build_vtable_fn_map(m: &ModuleBuf) -> FxMap<u32, u32> {
    let mut out = FxMap::default();
    if m.vtable_method_relocs.is_empty() || m.relocs.is_empty() {
        return out;
    }
    let mut func_reloc_at: FxMap<u32, Option<u32>> = FxMap::default();
    func_reloc_at.reserve(m.relocs.len());
    for r in &m.relocs {
        let entry = func_of(m, r);
        func_reloc_at
            .entry(r.at)
            .and_modify(|prev| {
                if *prev != entry {
                    *prev = None;
                }
            })
            .or_insert(entry);
    }
    out.reserve(m.vtable_method_relocs.len());
    for &(at, _meth) in &m.vtable_method_relocs {
        if let Some(Some(fid)) = func_reloc_at.get(&at).copied() {
            out.insert(at, fid);
        }
    }
    out
}

/// Site referencing a value in the SSA def-use worklist.
#[derive(Clone, Copy)]
enum UseSite {
    Phi(u32, u32),  // (block, phi_idx)
    Inst(u32, u32), // (block, inst_idx)
    Term(u32),      // (block)
}

/// Whole-program read-only byte-range view of `ModuleBuf::data` proven immutable across ALL functions (lifted &
/// unlifted), relocations, and data exports. Every `[lo, hi)` interval in `ro_ranges` has ZERO relocations, ZERO
/// exports, ZERO `RelocTarget::Data` pointers, and ZERO escaping/writing uses anywhere in the closed program.
pub(crate) struct ReadOnlyData<'a> {
    data: &'a [u8],
    ro_ranges: Vec<(u32, u32)>,
    /// The items those are in, whole: also with the addresses in them.
    ro_items: Vec<(u32, u32)>,
    /// Places in those items that hold the address of a function, and which, in order: `const F: fn() = ..`.
    fn_slots: Vec<(u32, u32)>,
}

/// Owned [`ReadOnlyData`] tables detached from `&m.data` so post-inline passes (e.g. `I-07`/`I-09c`)
/// can append new globals to `m.data` in O(1) without rescanning or folding newly appended mutable bytes!
pub(crate) struct ReadOnlyDataParts {
    ro_ranges: Vec<(u32, u32)>,
    ro_items: Vec<(u32, u32)>,
    fn_slots: Vec<(u32, u32)>,
}

impl ReadOnlyDataParts {
    #[inline]
    pub(crate) fn bind(self, data: &[u8]) -> ReadOnlyData<'_> {
        ReadOnlyData { data, ro_ranges: self.ro_ranges, ro_items: self.ro_items, fn_slots: self.fn_slots }
    }
}

impl<'a> ReadOnlyData<'a> {
    #[inline]
    pub(crate) fn into_parts(self) -> ReadOnlyDataParts {
        ReadOnlyDataParts { ro_ranges: self.ro_ranges, ro_items: self.ro_items, fn_slots: self.fn_slots }
    }

    #[cfg(test)]
    pub(crate) fn analyze(m: &'a ModuleBuf, fns: &[Option<SsaFn>], fn_attrs: Option<&[FnAttrs]>) -> Self {
        let fn_ranges = compute_fn_op_ranges(m);
        Self::analyze_with_ranges(m, fns, fn_attrs, &fn_ranges)
    }

    pub(crate) fn analyze_with_ranges(
        m: &'a ModuleBuf,
        fns: &[Option<SsaFn>],
        fn_attrs: Option<&[FnAttrs]>,
        fn_ranges: &[(u32, u32)],
    ) -> Self {
        let data = m.data.as_slice();
        let data_len = data.len();
        if data_len == 0 || m.n_funcs == 0 {
            return Self { data, ro_ranges: Vec::new(), ro_items: Vec::new(), fn_slots: Vec::new() };
        }
        let Ok(data_len_u32) = u32::try_from(data_len) else {
            return Self { data, ro_ranges: Vec::new(), ro_items: Vec::new(), fn_slots: Vec::new() };
        };

        let n_funcs = m.n_funcs.min(fns.len());
        let ops = m.ops.as_slice();

        // 1. Establish sorted non-overlapping `m.data` object boundaries (`(offset, len)`).
        let valid_data_items = !m.data_items.is_empty()
            && m.data_items.windows(2).all(|w| w[0].0.saturating_add(w[0].1) <= w[1].0)
            && m.data_items
                .last()
                .is_some_and(|&(o, l)| o.saturating_add(l) <= data_len_u32);

        let synth_items: Vec<(u32, u32)>;
        let items: &[(u32, u32)] = if valid_data_items {
            &m.data_items
        } else {
            let mut offs: Vec<u32> = Vec::new();
            for f in fns[..n_funcs].iter().flatten() {
                for b in &f.blocks {
                    for inst in &b.insts {
                        if let Inst::GlobalAddr { kind: GlobalKind::Data(off), .. } = *inst
                            && off < data_len_u32
                        {
                            offs.push(off);
                        }
                    }
                }
            }
            for (fid, f_opt) in fns[..n_funcs].iter().enumerate() {
                if f_opt.is_none()
                    && let Some(&(st, en)) = fn_ranges.get(fid)
                    && en > st
                {
                    for op in &ops[st as usize..en as usize] {
                        if op.code == OP_GLOBALADDR && (op.flags & 7) == 0 && op.a < data_len_u32 {
                            offs.push(op.a);
                        }
                    }
                }
            }
            for &(_, off) in &m.data_exports {
                if off < data_len_u32 {
                    offs.push(off);
                }
            }
            if let Some((_, off)) = m.personality
                && off < data_len_u32
            {
                offs.push(off);
            }
            for r in m.relocs.iter().chain(m.tdata_relocs.iter()) {
                if let RelocTarget::Data(off) = r.target
                    && off < data_len_u32
                {
                    offs.push(off);
                }
            }
            if offs.is_empty() {
                return Self { data, ro_ranges: Vec::new(), ro_items: Vec::new(), fn_slots: Vec::new() };
            }
            offs.sort_unstable();
            offs.dedup();
            synth_items = offs
                .iter()
                .enumerate()
                .map(|(i, &o)| {
                    let end = offs.get(i + 1).copied().unwrap_or(data_len_u32);
                    (o, end.saturating_sub(o))
                })
                .collect();
            &synth_items
        };

        let find_item = |off: u32| -> Option<usize> {
            let i = items.partition_point(|&(o, _)| o <= off);
            if i == 0 {
                return None;
            }
            let (o, l) = items[i - 1];
            if off < o.saturating_add(l) { Some(i - 1) } else { None }
        };

        let is_immut_item = |lo: u32, len: u32| -> bool {
            if m.immut_data_items.is_empty() || len == 0 {
                return false;
            }
            let hi = lo.saturating_add(len);
            let p = m.immut_data_items.partition_point(|&(io, _)| io <= lo);
            p > 0 && {
                let (io, ilen) = m.immut_data_items[p - 1];
                hi <= io.saturating_add(ilen)
            }
        };
        let immut_item: Vec<bool> = items.iter().map(|&(lo, len)| is_immut_item(lo, len)).collect();

        let mutable: Vec<AtomicBool> = (0..items.len()).map(|_| AtomicBool::new(false)).collect();
        let abort_all = AtomicBool::new(false);
        let mark_mut_off = |off: u32, force: bool| {
            if let Some(idx) = find_item(off) {
                if force || !immut_item[idx] {
                    mutable[idx].store(true, Ordering::Relaxed);
                }
            } else {
                abort_all.store(true, Ordering::Relaxed);
            }
        };

        // 2. Mark exported data symbols, personality slot, and any non-`immut_data_items` `RelocTarget::Data` targets mutable.
        for &(_, off) in &m.data_exports {
            mark_mut_off(off, true);
        }
        if let Some((_, off)) = m.personality {
            mark_mut_off(off, true);
        }
        for r in m.relocs.iter().chain(m.tdata_relocs.iter()) {
            if let RelocTarget::Data(off) = r.target {
                mark_mut_off(off, false);
                if r.addend != 0
                    && let Some(adj) = off.checked_add(r.addend)
                    && adj < data_len_u32
                {
                    mark_mut_off(adj, false);
                }
            }
        }
        if abort_all.load(Ordering::Relaxed) && m.immut_data_items.is_empty() {
            return Self { data, ro_ranges: Vec::new(), ro_items: Vec::new(), fn_slots: Vec::new() };
        }

        // 3. Parallel scan across ALL lifted & unlifted functions in the closed program.
        let fn_ranges_ref: &[(u32, u32)] = &fn_ranges;
        let mutable_ref: &[AtomicBool] = &mutable;
        let immut_ref: &[bool] = &immut_item;
        let abort_ref = &abort_all;
        shared_pool().for_each_claimed(n_funcs, 32, |fid| {
            if abort_ref.load(Ordering::Relaxed) {
                return;
            }
            let Some(f) = fns[fid].as_ref() else {
                // Unlifted fallback function: conservatively mark every referenced non-immutable `Data` item mutable.
                if let Some(&(st, en)) = fn_ranges_ref.get(fid)
                    && en > st
                {
                    for op in &ops[st as usize..en as usize] {
                        if op.code == OP_GLOBALADDR && (op.flags & 7) == 0 {
                            if let Some(idx) = find_item(op.a) {
                                if !immut_ref[idx] {
                                    mutable_ref[idx].store(true, Ordering::Relaxed);
                                }
                            } else {
                                abort_ref.store(true, Ordering::Relaxed);
                                return;
                            }
                        }
                    }
                }
                return;
            };

            // Fast skip: ~90% of functions have zero `GlobalKind::Data` references!
            let mut roots: Vec<(Val, u32)> = Vec::new();
            for b in &f.blocks {
                for inst in &b.insts {
                    if let Inst::GlobalAddr { dst, kind: GlobalKind::Data(off) } = *inst {
                        roots.push((dst, off));
                    }
                }
            }
            if roots.is_empty() {
                return;
            }

            // Build intra-function def-use lists once per function that references `GlobalKind::Data`.
            let nv = f.val_ty.len();
            let mut uses: Vec<Vec<UseSite>> = vec![Vec::new(); nv];
            for (bi, b) in f.blocks.iter().enumerate() {
                let b32 = bi as u32;
                for (pi, phi) in b.phis.iter().enumerate() {
                    for &(_, v) in &phi.args {
                        if v.is_valid() {
                            uses[v.index()].push(UseSite::Phi(b32, pi as u32));
                        }
                    }
                }
                for (ii, inst) in b.insts.iter().enumerate() {
                    inst.for_each_use(|v| {
                        if v.is_valid() {
                            uses[v.index()].push(UseSite::Inst(b32, ii as u32));
                        }
                    });
                }
                b.term.for_each_use(|v| {
                    if v.is_valid() {
                        uses[v.index()].push(UseSite::Term(b32));
                    }
                });
            }

            let mut queue: Vec<Val> = Vec::with_capacity(8);
            let mut visited: FxSet<u32> = FxSet::default();
            for (root_val, off) in roots {
                let item_idx = find_item(off);
                if let Some(idx) = item_idx
                    && (immut_ref[idx] || mutable_ref[idx].load(Ordering::Relaxed))
                {
                    continue;
                }
                queue.clear();
                visited.clear();
                queue.push(root_val);
                visited.insert(root_val.0);
                let mut escaped = false;

                while let Some(cur) = queue.pop() {
                    for &site in &uses[cur.index()] {
                        match site {
                            UseSite::Phi(b, pi) => {
                                let d = f.blocks[b as usize].phis[pi as usize].dst;
                                if d.is_valid() && visited.insert(d.0) {
                                    queue.push(d);
                                }
                            }
                            UseSite::Inst(b, ii) => match &f.blocks[b as usize].insts[ii as usize] {
                                Inst::Copy { dst, .. }
                                | Inst::Bitcast { dst, .. }
                                | Inst::IntBinImm { dst, op: IntBinOp::Add | IntBinOp::Sub, .. }
                                | Inst::IntBin { dst, op: IntBinOp::Add | IntBinOp::Sub, .. } => {
                                    if dst.is_valid() && visited.insert(dst.0) {
                                        queue.push(*dst);
                                    }
                                }
                                Inst::PtrIdx { dst, base, idx, .. } if *base == cur && *idx != cur => {
                                    if dst.is_valid() && visited.insert(dst.0) {
                                        queue.push(*dst);
                                    }
                                }
                                Inst::Select { dst, cond, tval, fval, .. } => {
                                    if *tval == cur || *fval == cur {
                                        if dst.is_valid() && visited.insert(dst.0) {
                                            queue.push(*dst);
                                        }
                                    } else if *cond != cur {
                                        escaped = true;
                                        break;
                                    }
                                }
                                Inst::Load { ptr, .. } | Inst::VecLoad { ptr, .. } if *ptr == cur => {}
                                Inst::LoadIdx { base, idx, .. } if *base == cur && *idx != cur => {}
                                Inst::MemCpy { dst, src, .. } if *src == cur && *dst != cur => {}
                                Inst::ICmp { .. } | Inst::ICmpImm { .. } => {}
                                Inst::Call(ci) => {
                                    let is_ro_direct = matches!(
                                        ci.target,
                                        CallTarget::Direct(cid)
                                            if fn_attrs
                                                .and_then(|a| a.get(cid as usize))
                                                .is_some_and(|a| a.is_readonly() || a.is_nomem())
                                    );
                                    if is_ro_direct {
                                        for &(_, _, rv) in &ci.rets {
                                            if rv.is_valid() && visited.insert(rv.0) {
                                                queue.push(rv);
                                            }
                                        }
                                    } else {
                                        escaped = true;
                                        break;
                                    }
                                }
                                _ => {
                                    escaped = true;
                                    break;
                                }
                            },
                            UseSite::Term(b) => match f.blocks[b as usize].term {
                                Terminator::BrICmp { .. } | Terminator::BrICmpImm { .. } => {}
                                _ => {
                                    escaped = true;
                                    break;
                                }
                            },
                        }
                    }
                    if escaped {
                        break;
                    }
                }

                if escaped {
                    if let Some(idx) = item_idx {
                        mutable_ref[idx].store(true, Ordering::Relaxed);
                    } else {
                        abort_ref.store(true, Ordering::Relaxed);
                        return;
                    }
                }
            }
        });

        let aborted = abort_all.load(Ordering::Relaxed);
        if aborted && m.immut_data_items.is_empty() {
            return Self { data, ro_ranges: Vec::new(), ro_items: Vec::new(), fn_slots: Vec::new() };
        }

        // 4. Carve out every 8-byte `m.relocs` slot `[r.at .. r.at + 8)` from immutable items.
        let mut slots: Vec<(u32, Option<u32>)> = m.relocs.iter().map(|r| (r.at, func_of(m, r))).collect();
        slots.sort_unstable();
        slots.dedup();
        let mut fn_slots: Vec<(u32, u32)> = Vec::new();
        let mut reloc_ats: Vec<u32> = m.relocs.iter().map(|r| r.at).collect();
        reloc_ats.sort_unstable();
        reloc_ats.dedup();

        let mut ro_ranges: Vec<(u32, u32)> = Vec::new();
        let mut ro_items: Vec<(u32, u32)> = Vec::new();
        for (i, &(lo, len)) in items.iter().enumerate() {
            if len == 0 || mutable[i].load(Ordering::Relaxed) || (aborted && !immut_item[i]) {
                continue;
            }
            let hi = lo.saturating_add(len).min(data_len_u32);
            if hi <= lo {
                continue;
            }
            ro_items.push((lo, hi));
            for s in slots.partition_point(|x| x.0 < lo)..slots.partition_point(|x| x.0.saturating_add(8) <= hi) {
                let alone = |t: Option<&(u32, Option<u32>)>| t.is_none_or(|t| t.0.abs_diff(slots[s].0) >= 8);
                if let (at, Some(fid)) = slots[s]
                    && alone(slots.get(s + 1))
                    && alone(s.checked_sub(1).and_then(|p| slots.get(p)))
                {
                    fn_slots.push((at, fid));
                }
            }
            let mut cur = lo;
            let mut ri = reloc_ats.partition_point(|&a| a.saturating_add(8) <= lo);
            while ri < reloc_ats.len() && reloc_ats[ri] < hi {
                let r_lo = reloc_ats[ri];
                let r_hi = r_lo.saturating_add(8);
                if cur < r_lo {
                    ro_ranges.push((cur, r_lo));
                }
                cur = cur.max(r_hi);
                ri += 1;
            }
            if cur < hi {
                ro_ranges.push((cur, hi));
            }
        }

        Self { data, ro_ranges, ro_items, fn_slots }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.ro_ranges.is_empty() && self.fn_slots.is_empty()
    }

    /// Whether nothing ever writes the `len` bytes from `base + off` on, all in one item.
    pub(crate) fn never_written(&self, base: u32, off: i64, len: i64) -> bool {
        if len < 0 {
            return false;
        }
        let Some(lo) = (base as i64).checked_add(off) else { return false };
        let Some(hi) = lo.checked_add(len) else { return false };
        let k = self.ro_items.partition_point(|i| i.0 as i64 <= lo);
        k > 0 && hi <= self.ro_items[k - 1].1 as i64
    }

    /// Whether the entire `m.data` item containing `base` is proven never written anywhere in the module.
    #[inline]
    pub(crate) fn item_never_written(&self, base: u32) -> bool {
        let k = self.ro_items.partition_point(|i| i.0 <= base);
        k > 0 && base < self.ro_items[k - 1].1
    }

    /// The function whose address `base + off` holds, always.
    fn load_fn(&self, base: u32, off: i64) -> Option<u32> {
        let at = u32::try_from((base as i64).checked_add(off)?).ok()?;
        self.fn_slots.binary_search_by_key(&at, |s| s.0).ok().map(|i| self.fn_slots[i].1)
    }

    /// Reads an immutable little-endian scalar constant of type `ty` at `base + off` iff the ENTIRE byte range
    /// `[addr .. addr + ty.bytes())` falls strictly inside one proven read-only, relocation-free `m.data` interval.
    #[inline]
    pub(crate) fn load_const(&self, base: u32, off: i64, ty: Ty) -> Option<u64> {
        if self.ro_ranges.is_empty() {
            return None;
        }
        let sz = match ty {
            Ty::I8 => 1u32,
            Ty::I16 => 2,
            Ty::I32 | Ty::F32 => 4,
            Ty::I64 | Ty::Ptr | Ty::F64 => 8,
            _ => return None,
        };
        let addr = (base as i64).checked_add(off).and_then(|v| u32::try_from(v).ok())?;
        let end = addr.checked_add(sz)?;
        let idx = self.ro_ranges.partition_point(|&(lo, _)| lo <= addr);
        if idx == 0 {
            return None;
        }
        let (lo, hi) = self.ro_ranges[idx - 1];
        if addr < lo || end > hi {
            return None;
        }
        load_rodata_const(self.data, addr, 0, ty)
    }
}

/// Runs Wegman-Zadeck SCCP + devirtualization + CFG simplification on `f`. Returns `true` if `f` changed.
pub fn run(f: &mut SsaFn) -> bool {
    run_with_all_data(f, None, None, None)
}


/// Runs Wegman-Zadeck SCCP + direct & immutable-vtable devirtualization + immutable `.rodata` constant load folding
/// + CFG simplification on `f`.
pub fn run_with_module_data(
    f: &mut SsaFn,
    vtable_fns: Option<&FxMap<u32, u32>>,
    rodata: Option<&[u8]>,
) -> bool {
    run_with_all_data(f, vtable_fns, rodata, None)
}

/// Runs Wegman-Zadeck SCCP + direct/vtable devirtualization + immutable `.rodata` & proven read-only `.data` constant
/// load folding + CFG simplification on `f`.
pub(crate) fn run_with_all_data(f: &mut SsaFn, vtable_fns: Option<&FxMap<u32, u32>>, rodata: Option<&[u8]>, ro_data: Option<&ReadOnlyData<'_>>) -> bool {
    crate::check::pass(f, "sccp", |f| run_with_all_data_pass(f, vtable_fns, rodata, ro_data))
}

fn run_with_all_data_pass(f: &mut SsaFn, vtable_fns: Option<&FxMap<u32, u32>>, rodata: Option<&[u8]>, ro_data: Option<&ReadOnlyData<'_>>) -> bool {
    if f.blocks.is_empty() {
        return false;
    }
    let mut changed = false;
    changed |= simplify_i128_halves(f);
    changed |= run_sccp(f, vtable_fns, rodata, ro_data);
    changed |= simplify_cfg(f);
    if fold_dom_deref_nonnull_branches(f) {
        changed = true;
        simplify_cfg(f);
        if fold_dom_deref_nonnull_branches(f) {
            simplify_cfg(f);
        }
    }
    changed
}

/// Wave 127 (`FTLC #4` / `#3145`): Thread-local reusable scratch buffers for [`run_sccp`].
/// Eliminates all 9 per-function heap allocations across 236k `rustc` functions while capping retained
/// buffer capacity so giant outlier functions never pin RSS!
#[derive(Default)]
struct SccpScratch {
    use_off: Vec<u32>,
    use_buf: Vec<UseSite>,
    cursor: Vec<u32>,
    lat: Vec<Lat>,
    exec_block: Vec<bool>,
    exec_edges: FxSet<(u32, u32)>,
    cfg_wl: Vec<(u32, u32)>,
    ssa_wl: Vec<u32>,
    new_consts: Vec<(usize, Val, Ty, u64)>,
}

impl SccpScratch {
    fn shrink_if_huge(&mut self) {
        const CAP: usize = 16_384;
        if self.use_off.capacity() > CAP {
            self.use_off = Vec::new();
        }
        if self.use_buf.capacity() > CAP * 2 {
            self.use_buf = Vec::new();
        }
        if self.cursor.capacity() > CAP {
            self.cursor = Vec::new();
        }
        if self.lat.capacity() > CAP {
            self.lat = Vec::new();
        }
        if self.exec_block.capacity() > CAP {
            self.exec_block = Vec::new();
        }
        if self.exec_edges.capacity() > CAP {
            self.exec_edges = FxSet::default();
        }
        if self.cfg_wl.capacity() > CAP {
            self.cfg_wl = Vec::new();
        }
        if self.ssa_wl.capacity() > CAP {
            self.ssa_wl = Vec::new();
        }
        if self.new_consts.capacity() > CAP {
            self.new_consts = Vec::new();
        }
    }
}

thread_local! {
    static SCCP_SCRATCH: std::cell::RefCell<SccpScratch> = std::cell::RefCell::new(SccpScratch::default());
}

fn run_sccp(
    f: &mut SsaFn,
    vtable_fns: Option<&FxMap<u32, u32>>,
    rodata: Option<&[u8]>,
    ro_data: Option<&ReadOnlyData<'_>>,
) -> bool {
    let nb = f.blocks.len();
    let nv = f.val_ty.len();
    if nb == 0 || nv == 0 {
        return false;
    }
    SCCP_SCRATCH.with(|cell| {
        if let Ok(mut sc) = cell.try_borrow_mut() {
            let ch = run_sccp_with_scratch(f, vtable_fns, rodata, ro_data, &mut sc);
            sc.shrink_if_huge();
            ch
        } else {
            let mut sc = SccpScratch::default();
            run_sccp_with_scratch(f, vtable_fns, rodata, ro_data, &mut sc)
        }
    })
}

fn run_sccp_with_scratch(
    f: &mut SsaFn,
    vtable_fns: Option<&FxMap<u32, u32>>,
    rodata: Option<&[u8]>,
    ro_data: Option<&ReadOnlyData<'_>>,
    sc: &mut SccpScratch,
) -> bool {
    let nb = f.blocks.len();
    let nv = f.val_ty.len();
    let single_acyclic = nb == 1
        && f.blocks[0].phis.is_empty()
        && matches!(
            f.blocks[0].term,
            Terminator::Ret(_) | Terminator::TailCall { .. } | Terminator::Trap | Terminator::Unreachable
        )
        && !f.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, Inst::Call(ci) if ci.lpad.is_some()));

    // Wave 126/127: Build flat 2-pass CSR use-lists inside reusable thread-local `SccpScratch`
    // (skipped completely on single-block acyclic functions where 1 forward pass is exact!).
    let use_off = &mut sc.use_off;
    let use_buf = &mut sc.use_buf;
    if !single_acyclic {
        use_off.clear();
        use_off.resize(nv + 1, 0);
        for b in &f.blocks {
            for phi in &b.phis {
                for &(_, v) in &phi.args {
                    if v.is_valid() {
                        use_off[v.index() + 1] += 1;
                    }
                }
            }
            for inst in &b.insts {
                inst.for_each_use(|v| {
                    if v.is_valid() {
                        use_off[v.index() + 1] += 1;
                    }
                });
            }
            b.term.for_each_use(|v| {
                if v.is_valid() {
                    use_off[v.index() + 1] += 1;
                }
            });
        }
        for i in 1..=nv {
            use_off[i] += use_off[i - 1];
        }
        let total_uses = use_off[nv] as usize;
        use_buf.clear();
        use_buf.resize(total_uses, UseSite::Term(0));
        let cursor = &mut sc.cursor;
        cursor.clear();
        cursor.extend_from_slice(&use_off[..nv]);
        for (bi, b) in f.blocks.iter().enumerate() {
            let b32 = bi as u32;
            for (pi, phi) in b.phis.iter().enumerate() {
                let site = UseSite::Phi(b32, pi as u32);
                for &(_, v) in &phi.args {
                    if v.is_valid() {
                        let pos = cursor[v.index()] as usize;
                        use_buf[pos] = site;
                        cursor[v.index()] = (pos + 1) as u32;
                    }
                }
            }
            for (ii, inst) in b.insts.iter().enumerate() {
                let site = UseSite::Inst(b32, ii as u32);
                inst.for_each_use(|v| {
                    if v.is_valid() {
                        let pos = cursor[v.index()] as usize;
                        use_buf[pos] = site;
                        cursor[v.index()] = (pos + 1) as u32;
                    }
                });
            }
            let tsite = UseSite::Term(b32);
            b.term.for_each_use(|v| {
                if v.is_valid() {
                    let pos = cursor[v.index()] as usize;
                    use_buf[pos] = tsite;
                    cursor[v.index()] = (pos + 1) as u32;
                }
            });
        }
    }

    let lat = &mut sc.lat;
    lat.clear();
    lat.resize(nv, Lat::Top);
    let exec_block = &mut sc.exec_block;
    exec_block.clear();
    exec_block.resize(nb, false);
    let exec_edges = &mut sc.exec_edges;
    exec_edges.clear();
    let cfg_wl = &mut sc.cfg_wl;
    cfg_wl.clear();
    let ssa_wl = &mut sc.ssa_wl;
    ssa_wl.clear();

    // Seed entry block (synthetic predecessor `u32::MAX -> 0`).
    cfg_wl.push((u32::MAX, 0));

    let set_lat = |v: Val, new_l: Lat, lat: &mut [Lat], ssa_wl: &mut Vec<u32>| {
        if !v.is_valid() {
            return;
        }
        let i = v.index();
        let merged = lat[i].meet(new_l);
        if merged != lat[i] {
            lat[i] = merged;
            ssa_wl.push(v.0);
        }
    };

    let mark_edge = |src: u32, dst: u32, exec_edges: &mut FxSet<(u32, u32)>, cfg_wl: &mut Vec<(u32, u32)>| {
        if exec_edges.insert((src, dst)) {
            cfg_wl.push((src, dst));
        }
    };

    let eval_phi = |f: &SsaFn,
                    bi: usize,
                    pi: usize,
                    lat: &mut [Lat],
                    exec_edges: &FxSet<(u32, u32)>,
                    ssa_wl: &mut Vec<u32>| {
        let phi = &f.blocks[bi].phis[pi];
        let mut acc = Lat::Top;
        for &(pred, v) in &phi.args {
            if exec_edges.contains(&(pred.0, bi as u32)) {
                acc = acc.meet(lat[v.index()]);
            }
        }
        set_lat(phi.dst, acc, lat, ssa_wl);
    };

    let eval_inst = |f: &SsaFn,
                     bi: usize,
                     ii: usize,
                     lat: &mut [Lat],
                     exec_edges: &mut FxSet<(u32, u32)>,
                     cfg_wl: &mut Vec<(u32, u32)>,
                     ssa_wl: &mut Vec<u32>| {
        let inst = &f.blocks[bi].insts[ii];
        match *inst {
            Inst::Const { dst, ty, val } => set_lat(dst, Lat::Const(val & ty.mask_u64()), lat, ssa_wl),
            Inst::GlobalAddr { dst, kind } => {
                let l = match kind {
                    GlobalKind::Func(fid) => Lat::FuncAddr(fid),
                    GlobalKind::Data(off) => Lat::DataAddr(off),
                    GlobalKind::Rodata(off) => Lat::RodataAddr(off),
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::Copy { dst, ty, src } => {
                let l = match lat[src.index()] {
                    Lat::Const(c) => Lat::Const(c & ty.mask_u64()),
                    Lat::FuncAddr(fid) if matches!(ty, Ty::Ptr | Ty::I64) => Lat::FuncAddr(fid),
                    Lat::DataAddr(off) if matches!(ty, Ty::Ptr | Ty::I64) => Lat::DataAddr(off),
                    Lat::RodataAddr(off) if matches!(ty, Ty::Ptr | Ty::I64) => Lat::RodataAddr(off),
                    Lat::Top => Lat::Top,
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::IntBin { dst, ty, op, lhs, rhs } => {
                let l = match (lat[lhs.index()], lat[rhs.index()]) {
                    (Lat::Top, _) | (_, Lat::Top) => {
                        // Absorbing constants: `x & 0 == 0`, `x * 0 == 0`, `x | !0 == !0` only if both non-top;
                        // stay conservative (Top) until inputs arrive.
                        Lat::Top
                    }
                    (Lat::Const(a), Lat::Const(b)) => {
                        fold_int_bin(ty, op, a, b).map_or(Lat::Overdefined, Lat::Const)
                    }
                    (Lat::DataAddr(off), Lat::Const(c)) | (Lat::Const(c), Lat::DataAddr(off))
                        if op == IntBinOp::Add && matches!(ty, Ty::Ptr | Ty::I64) =>
                    {
                        (off as i64)
                            .checked_add(c as i64)
                            .and_then(|v| u32::try_from(v).ok())
                            .map_or(Lat::Overdefined, Lat::DataAddr)
                    }
                    (Lat::DataAddr(off), Lat::Const(c))
                        if op == IntBinOp::Sub && matches!(ty, Ty::Ptr | Ty::I64) =>
                    {
                        (off as i64)
                            .checked_sub(c as i64)
                            .and_then(|v| u32::try_from(v).ok())
                            .map_or(Lat::Overdefined, Lat::DataAddr)
                    }
                    (Lat::DataAddr(a), Lat::DataAddr(b))
                        if op == IntBinOp::Sub && matches!(ty, Ty::Ptr | Ty::I64) =>
                    {
                        Lat::Const((a as i64).wrapping_sub(b as i64) as u64 & ty.mask_u64())
                    }
                    (Lat::RodataAddr(off), Lat::Const(c)) | (Lat::Const(c), Lat::RodataAddr(off))
                        if op == IntBinOp::Add && matches!(ty, Ty::Ptr | Ty::I64) =>
                    {
                        (off as i64)
                            .checked_add(c as i64)
                            .and_then(|v| u32::try_from(v).ok())
                            .map_or(Lat::Overdefined, Lat::RodataAddr)
                    }
                    (Lat::RodataAddr(off), Lat::Const(c))
                        if op == IntBinOp::Sub && matches!(ty, Ty::Ptr | Ty::I64) =>
                    {
                        (off as i64)
                            .checked_sub(c as i64)
                            .and_then(|v| u32::try_from(v).ok())
                            .map_or(Lat::Overdefined, Lat::RodataAddr)
                    }
                    (Lat::RodataAddr(a), Lat::RodataAddr(b))
                        if op == IntBinOp::Sub && matches!(ty, Ty::Ptr | Ty::I64) =>
                    {
                        Lat::Const((a as i64).wrapping_sub(b as i64) as u64 & ty.mask_u64())
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::IntBinImm { dst, ty, op, lhs, imm } => {
                let l = match lat[lhs.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(a) => fold_int_bin(ty, op, a, imm).map_or(Lat::Overdefined, Lat::Const),
                    Lat::DataAddr(off) if matches!(op, IntBinOp::Add | IntBinOp::Sub) && matches!(ty, Ty::Ptr | Ty::I64) => {
                        let sum = if op == IntBinOp::Add {
                            (off as i64).checked_add(imm as i64)
                        } else {
                            (off as i64).checked_sub(imm as i64)
                        };
                        sum.and_then(|v| u32::try_from(v).ok()).map_or(Lat::Overdefined, Lat::DataAddr)
                    }
                    Lat::RodataAddr(off) if matches!(op, IntBinOp::Add | IntBinOp::Sub) && matches!(ty, Ty::Ptr | Ty::I64) => {
                        let sum = if op == IntBinOp::Add {
                            (off as i64).checked_add(imm as i64)
                        } else {
                            (off as i64).checked_sub(imm as i64)
                        };
                        sum.and_then(|v| u32::try_from(v).ok()).map_or(Lat::Overdefined, Lat::RodataAddr)
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::IntUn { dst, ty, op, src } => {
                let l = match lat[src.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(a) => fold_int_un(ty, op, a).map_or(Lat::Overdefined, Lat::Const),
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::FltBin { dst, ty, op, lhs, rhs } => {
                let l = match (lat[lhs.index()], lat[rhs.index()]) {
                    (Lat::Top, _) | (_, Lat::Top) => Lat::Top,
                    (Lat::Const(a), Lat::Const(b)) => {
                        fold_flt_bin(ty, op, a, b).map_or(Lat::Overdefined, Lat::Const)
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::FltUn { dst, ty, op, src } => {
                let l = match lat[src.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(a) => fold_flt_un(ty, op, a).map_or(Lat::Overdefined, Lat::Const),
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub } => {
                let l = match (lat[lhs.index()], lat[rhs.index()], lat[acc.index()]) {
                    (Lat::Top, _, _) | (_, Lat::Top, _) | (_, _, Lat::Top) => Lat::Top,
                    (Lat::Const(a), Lat::Const(b), Lat::Const(c)) => {
                        if ty.is_scalar_gpr() {
                            let prod = a.wrapping_mul(b);
                            let r = if is_sub { c.wrapping_sub(prod) } else { c.wrapping_add(prod) };
                            Lat::Const(r & ty.mask_u64())
                        } else if ty == Ty::F32 {
                            let (fa, fb, fc) = (f32::from_bits(a as u32), f32::from_bits(b as u32), f32::from_bits(c as u32));
                            let r = if is_sub { (-fa).mul_add(fb, fc) } else { fa.mul_add(fb, fc) };
                            Lat::Const(r.to_bits() as u64)
                        } else if ty == Ty::F64 {
                            let (fa, fb, fc) = (f64::from_bits(a), f64::from_bits(b), f64::from_bits(c));
                            let r = if is_sub { (-fa).mul_add(fb, fc) } else { fa.mul_add(fb, fc) };
                            Lat::Const(r.to_bits())
                        } else {
                            Lat::Overdefined
                        }
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::ICmp { dst, ty, op, lhs, rhs } => {
                let l = match (lat[lhs.index()], lat[rhs.index()]) {
                    (Lat::Top, _) | (_, Lat::Top) => Lat::Top,
                    (Lat::Const(a), Lat::Const(b)) => {
                        fold_icmp(ty, op, a, b).map_or(Lat::Overdefined, Lat::Const)
                    }
                    // Reflexive `a == b` ONLY for `RodataAddr`/`DataAddr`/`FuncAddr`: distinct offsets/FuncIds can
                    // alias at runtime via raw-vs-canonicalized ICF (`sccp.rs:351` vs `lift.rs:1540`) or post-opt
                    // `merge_rodata` / `strip::compact_data` / `native::fold_identical_native_fns` (`#3408`/`#3409`)!
                    (Lat::RodataAddr(a), Lat::RodataAddr(b))
                    | (Lat::DataAddr(a), Lat::DataAddr(b))
                    | (Lat::FuncAddr(a), Lat::FuncAddr(b))
                        if a == b && matches!(op, ICmpOp::Eq | ICmpOp::Ne) && matches!(ty, Ty::Ptr | Ty::I64) =>
                    {
                        Lat::Const(u64::from(op == ICmpOp::Eq))
                    }
                    (s, Lat::Const(0))
                        if (s.is_nonnull_sym() || (!matches!(s, Lat::Top | Lat::Const(_)) && f.nonnull.contains(lhs)))
                            && matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                            && matches!(ty, Ty::Ptr | Ty::I64) =>
                    {
                        Lat::Const(u64::from(op == ICmpOp::Ne))
                    }
                    (Lat::Const(0), s)
                        if (s.is_nonnull_sym() || (!matches!(s, Lat::Top | Lat::Const(_)) && f.nonnull.contains(rhs)))
                            && matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                            && matches!(ty, Ty::Ptr | Ty::I64) =>
                    {
                        Lat::Const(u64::from(op == ICmpOp::Ne))
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                let l = match lat[lhs.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(a) => fold_icmp(ty, op, a, imm).map_or(Lat::Overdefined, Lat::Const),
                    s if (s.is_nonnull_sym() || f.nonnull.contains(lhs))
                        && imm == 0
                        && matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                        && matches!(ty, Ty::Ptr | Ty::I64) =>
                    {
                        Lat::Const(u64::from(op == ICmpOp::Ne))
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::FCmp { dst, ty, op, lhs, rhs } => {
                let l = match (lat[lhs.index()], lat[rhs.index()]) {
                    (Lat::Top, _) | (_, Lat::Top) => Lat::Top,
                    (Lat::Const(a), Lat::Const(b)) => {
                        fold_fcmp(ty, op, a, b).map_or(Lat::Overdefined, Lat::Const)
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::Select { dst, ty, cond, tval, fval } => {
                let l = match lat[cond.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(c) => {
                        let pick = if (c & 0xFF) != 0 { lat[tval.index()] } else { lat[fval.index()] };
                        match pick {
                            Lat::Const(v) => Lat::Const(v & ty.mask_u64()),
                            Lat::FuncAddr(fid) if matches!(ty, Ty::Ptr | Ty::I64) => Lat::FuncAddr(fid),
                            Lat::DataAddr(off) if matches!(ty, Ty::Ptr | Ty::I64) => Lat::DataAddr(off),
                            Lat::RodataAddr(off) if matches!(ty, Ty::Ptr | Ty::I64) => Lat::RodataAddr(off),
                            Lat::Top => Lat::Top,
                            _ => Lat::Overdefined,
                        }
                    }
                    _ => lat[tval.index()].meet(lat[fval.index()]),
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::ZExt { dst, dst_ty, src_ty, src } => {
                let l = match lat[src.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(v) if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                        Lat::Const((v & src_ty.mask_u64()) & dst_ty.mask_u64())
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::SExt { dst, dst_ty, src_ty, src } => {
                let l = match lat[src.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(v) if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                        Lat::Const((sext_i64(src_ty, v) as u64) & dst_ty.mask_u64())
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::Trunc { dst, dst_ty, src_ty, src } => {
                let l = match lat[src.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(v) if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                        Lat::Const(v & dst_ty.mask_u64())
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::Bitcast { dst, dst_ty, src } => {
                let l = match lat[src.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(v) if dst_ty != Ty::I128 && dst_ty != Ty::V128 => {
                        Lat::Const(v & dst_ty.mask_u64())
                    }
                    Lat::FuncAddr(fid) if matches!(dst_ty, Ty::Ptr | Ty::I64) => Lat::FuncAddr(fid),
                    Lat::DataAddr(off) if matches!(dst_ty, Ty::Ptr | Ty::I64) => Lat::DataAddr(off),
                    Lat::RodataAddr(off) if matches!(dst_ty, Ty::Ptr | Ty::I64) => Lat::RodataAddr(off),
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::PtrIdx { dst, base, idx, scale } => {
                let l = match (lat[base.index()], lat[idx.index()]) {
                    (Lat::Top, _) | (_, Lat::Top) => Lat::Top,
                    (Lat::DataAddr(off), Lat::Const(i)) if scale <= 4 => (i as i64)
                        .checked_mul(1i64 << scale)
                        .and_then(|d| (off as i64).checked_add(d))
                        .and_then(|v| u32::try_from(v).ok())
                        .map_or(Lat::Overdefined, Lat::DataAddr),
                    (Lat::RodataAddr(off), Lat::Const(i)) if scale <= 4 => (i as i64)
                        .checked_mul(1i64 << scale)
                        .and_then(|d| (off as i64).checked_add(d))
                        .and_then(|v| u32::try_from(v).ok())
                        .map_or(Lat::Overdefined, Lat::RodataAddr),
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::Load { dst, ty, ptr, off } => {
                let l = match lat[ptr.index()] {
                    Lat::Top => Lat::Top,
                    Lat::DataAddr(base) => {
                        if matches!(ty, Ty::Ptr | Ty::I64)
                            && let Some(vt) = vtable_fns
                            && let Some(slot_off) = (base as i64).checked_add(off as i64).and_then(|v| u32::try_from(v).ok())
                            && let Some(&fid) = vt.get(&slot_off)
                        {
                            Lat::FuncAddr(fid)
                        } else if matches!(ty, Ty::Ptr | Ty::I64)
                            && let Some(fid) = ro_data.and_then(|ro| ro.load_fn(base, off as i64))
                        {
                            Lat::FuncAddr(fid)
                        } else if let Some(val) = ro_data.and_then(|ro| ro.load_const(base, off as i64, ty)) {
                            Lat::Const(val)
                        } else {
                            Lat::Overdefined
                        }
                    }
                    Lat::RodataAddr(base) => rodata
                        .and_then(|ro| load_rodata_const(ro, base, off as i64, ty))
                        .map_or(Lat::Overdefined, Lat::Const),
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::LoadIdx { dst, ty, base, idx, scale } => {
                let l = match (lat[base.index()], lat[idx.index()]) {
                    (Lat::Top, _) | (_, Lat::Top) => Lat::Top,
                    (Lat::RodataAddr(b_off), Lat::Const(i)) if scale <= 4 => (i as i64)
                        .checked_mul(1i64 << scale)
                        .and_then(|disp| rodata.and_then(|ro| load_rodata_const(ro, b_off, disp, ty)))
                        .map_or(Lat::Overdefined, Lat::Const),
                    (Lat::DataAddr(b_off), Lat::Const(i)) if scale <= 4 => {
                        if let Some(disp) = (i as i64).checked_mul(1i64 << scale) {
                            if matches!(ty, Ty::Ptr | Ty::I64)
                                && let Some(vt) = vtable_fns
                                && let Some(slot_off) = (b_off as i64).checked_add(disp).and_then(|v| u32::try_from(v).ok())
                                && let Some(&fid) = vt.get(&slot_off)
                            {
                                Lat::FuncAddr(fid)
                            } else if matches!(ty, Ty::Ptr | Ty::I64)
                                && let Some(fid) = ro_data.and_then(|ro| ro.load_fn(b_off, disp))
                            {
                                Lat::FuncAddr(fid)
                            } else if let Some(val) = ro_data.and_then(|ro| ro.load_const(b_off, disp, ty)) {
                                Lat::Const(val)
                            } else {
                                Lat::Overdefined
                            }
                        } else {
                            Lat::Overdefined
                        }
                    }
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::FpExt { dst, src } => {
                let l = match lat[src.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(v) => Lat::Const((f32::from_bits(v as u32) as f64).to_bits()),
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::FpTrunc { dst, src } => {
                let l = match lat[src.index()] {
                    Lat::Top => Lat::Top,
                    Lat::Const(v) => Lat::Const((f64::from_bits(v) as f32).to_bits() as u64),
                    _ => Lat::Overdefined,
                };
                set_lat(dst, l, lat, ssa_wl);
            }
            Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
                match (lat[lhs.index()], lat[rhs.index()]) {
                    (Lat::Top, _) | (_, Lat::Top) => {}
                    (Lat::Const(a), Lat::Const(b)) => {
                        if let Some((v, o)) = fold_int_ovf(ty, op, a, b) {
                            set_lat(dst_val, Lat::Const(v), lat, ssa_wl);
                            set_lat(dst_ovf, Lat::Const(o), lat, ssa_wl);
                        } else {
                            set_lat(dst_val, Lat::Overdefined, lat, ssa_wl);
                            set_lat(dst_ovf, Lat::Overdefined, lat, ssa_wl);
                        }
                    }
                    _ => {
                        set_lat(dst_val, Lat::Overdefined, lat, ssa_wl);
                        set_lat(dst_ovf, Lat::Overdefined, lat, ssa_wl);
                    }
                }
            }
            Inst::Call(ref ci) => {
                for &(_, _, v) in &ci.rets {
                    set_lat(v, Lat::Overdefined, lat, ssa_wl);
                }
                if let Some(lp) = ci.lpad {
                    mark_edge(bi as u32, lp.0, exec_edges, cfg_wl);
                }
            }
            _ => {
                inst.for_each_def(|d| set_lat(d, Lat::Overdefined, lat, ssa_wl));
            }
        }
    };

    let eval_term = |f: &SsaFn,
                     bi: usize,
                     lat: &[Lat],
                     exec_edges: &mut FxSet<(u32, u32)>,
                     cfg_wl: &mut Vec<(u32, u32)>| {
        let src = bi as u32;
        match &f.blocks[bi].term {
            Terminator::Jump(t) => mark_edge(src, t.0, exec_edges, cfg_wl),
            Terminator::BrIf { cond, then_bb, else_bb } => match lat[cond.index()] {
                Lat::Top => {}
                Lat::Const(c) => {
                    let target = if (c & 0xFF) != 0 { then_bb.0 } else { else_bb.0 };
                    mark_edge(src, target, exec_edges, cfg_wl);
                }
                _ => {
                    mark_edge(src, then_bb.0, exec_edges, cfg_wl);
                    mark_edge(src, else_bb.0, exec_edges, cfg_wl);
                }
            },
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                match (lat[lhs.index()], lat[rhs.index()]) {
                    (Lat::Top, _) | (_, Lat::Top) => {}
                    (Lat::Const(a), Lat::Const(b)) => {
                        if let Some(c) = fold_icmp(*ty, *op, a, b) {
                            let target = if c != 0 { then_bb.0 } else { else_bb.0 };
                            mark_edge(src, target, exec_edges, cfg_wl);
                        } else {
                            mark_edge(src, then_bb.0, exec_edges, cfg_wl);
                            mark_edge(src, else_bb.0, exec_edges, cfg_wl);
                        }
                    }
                    (Lat::RodataAddr(a), Lat::RodataAddr(b))
                    | (Lat::DataAddr(a), Lat::DataAddr(b))
                    | (Lat::FuncAddr(a), Lat::FuncAddr(b))
                        if a == b && matches!(*op, ICmpOp::Eq | ICmpOp::Ne) && matches!(*ty, Ty::Ptr | Ty::I64) =>
                    {
                        let taken = *op == ICmpOp::Eq;
                        mark_edge(src, if taken { then_bb.0 } else { else_bb.0 }, exec_edges, cfg_wl);
                    }
                    _ => {
                        mark_edge(src, then_bb.0, exec_edges, cfg_wl);
                        mark_edge(src, else_bb.0, exec_edges, cfg_wl);
                    }
                }
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => match lat[lhs.index()] {
                Lat::Top => {}
                Lat::Const(a) => {
                    if let Some(c) = fold_icmp(*ty, *op, a, *imm) {
                        let target = if c != 0 { then_bb.0 } else { else_bb.0 };
                        mark_edge(src, target, exec_edges, cfg_wl);
                    } else {
                        mark_edge(src, then_bb.0, exec_edges, cfg_wl);
                        mark_edge(src, else_bb.0, exec_edges, cfg_wl);
                    }
                }
                s if (s.is_nonnull_sym() || f.nonnull.contains(*lhs))
                    && *imm == 0
                    && matches!(*op, ICmpOp::Eq | ICmpOp::Ne)
                    && matches!(*ty, Ty::Ptr | Ty::I64) =>
                {
                    let target = if *op == ICmpOp::Ne { then_bb.0 } else { else_bb.0 };
                    mark_edge(src, target, exec_edges, cfg_wl);
                }
                _ => {
                    mark_edge(src, then_bb.0, exec_edges, cfg_wl);
                    mark_edge(src, else_bb.0, exec_edges, cfg_wl);
                }
            },
            Terminator::Switch { val, ty, default, cases } => match lat[val.index()] {
                Lat::Top => {}
                Lat::Const(c) => {
                    let k = c & ty.mask_u64();
                    let target = cases.iter().find(|&&(cv, _)| (cv & ty.mask_u64()) == k).map_or(default.0, |&(_, b)| b.0);
                    mark_edge(src, target, exec_edges, cfg_wl);
                }
                _ => {
                    mark_edge(src, default.0, exec_edges, cfg_wl);
                    for &(_, b) in cases {
                        mark_edge(src, b.0, exec_edges, cfg_wl);
                    }
                }
            },
            Terminator::Ret(_) | Terminator::TailCall { .. } | Terminator::Trap | Terminator::Unreachable => {}
        }
    };

    if single_acyclic {
        exec_block[0] = true;
        for ii in 0..f.blocks[0].insts.len() {
            eval_inst(f, 0, ii, lat, exec_edges, cfg_wl, ssa_wl);
        }
    } else {
        // Main Wegman-Zadeck worklist loop.
        while !cfg_wl.is_empty() || !ssa_wl.is_empty() {
            while let Some((_, dst)) = cfg_wl.pop() {
                let bi = dst as usize;
                let first = !exec_block[bi];
                exec_block[bi] = true;
                for pi in 0..f.blocks[bi].phis.len() {
                    eval_phi(f, bi, pi, lat, exec_edges, ssa_wl);
                }
                if first {
                    for ii in 0..f.blocks[bi].insts.len() {
                        eval_inst(f, bi, ii, lat, exec_edges, cfg_wl, ssa_wl);
                    }
                    eval_term(f, bi, lat, exec_edges, cfg_wl);
                }
            }
            while let Some(v) = ssa_wl.pop() {
                let start = use_off[v as usize] as usize;
                let end = use_off[v as usize + 1] as usize;
                for &site in &use_buf[start..end] {
                    match site {
                        UseSite::Phi(b, pi) if exec_block[b as usize] => {
                            let d = f.blocks[b as usize].phis[pi as usize].dst;
                            if lat[d.index()] != Lat::Overdefined {
                                eval_phi(f, b as usize, pi as usize, lat, exec_edges, ssa_wl);
                            }
                        }
                        UseSite::Inst(b, ii) if exec_block[b as usize] => {
                            let inst = &f.blocks[b as usize].insts[ii as usize];
                            if inst.dst().is_some_and(|d| lat[d.index()] == Lat::Overdefined) {
                                continue;
                            }
                            eval_inst(f, b as usize, ii as usize, lat, exec_edges, cfg_wl, ssa_wl);
                        }
                        UseSite::Term(b) if exec_block[b as usize] => {
                            eval_term(f, b as usize, lat, exec_edges, cfg_wl);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // Materialize folded constants & simplify constant terminators.
    let mut changed = false;
    let new_consts = &mut sc.new_consts;
    new_consts.clear();
    for bi in 0..nb {
        if !exec_block[bi] {
            continue;
        }
        // Replace constant Phis with `Const` instructions at the top of the block.
        if !f.blocks[bi].phis.is_empty() {
            let mut keep_phis = Vec::with_capacity(f.blocks[bi].phis.len());
            let old_phis = std::mem::take(&mut f.blocks[bi].phis);
            for mut phi in old_phis {
                if let Lat::Const(c) = lat[phi.dst.index()]
                    && phi.ty != Ty::I128
                    && phi.ty != Ty::V128
                {
                    new_consts.push((bi, phi.dst, phi.ty, c));
                    changed = true;
                } else {
                    let before = phi.args.len();
                    phi.args.retain(|&(p, _)| exec_edges.contains(&(p.0, bi as u32)));
                    if phi.args.len() != before {
                        changed = true;
                    }
                    keep_phis.push(phi);
                }
            }
            f.blocks[bi].phis = keep_phis;
        }

        // Replace pure constant-valued instructions with `Inst::Const`, materialize constant `Inst::IntOvf`,
        // and devirtualize indirect calls whose callee resolved to a known `Lat::FuncAddr(fid)`.
        for inst in &mut f.blocks[bi].insts {
            if let Inst::Call(ci) = inst {
                if let CallTarget::Indirect(callee) = ci.target
                    && let Lat::FuncAddr(fid) = lat[callee.index()]
                {
                    ci.target = CallTarget::Direct(fid);
                    changed = true;
                }
                continue;
            }
            if let Inst::IntOvf { dst_val, dst_ovf, ty, .. } = *inst
                && let (Lat::Const(v), Lat::Const(o)) = (lat[dst_val.index()], lat[dst_ovf.index()])
                && ty != Ty::I128
                && ty != Ty::V128
            {
                *inst = Inst::Const { dst: dst_val, ty, val: v & ty.mask_u64() };
                new_consts.push((bi, dst_ovf, Ty::I8, o & 1));
                changed = true;
                continue;
            }
            if inst.has_side_effects() {
                continue;
            }
            if matches!(inst, Inst::Const { .. } | Inst::Const128 { .. }) {
                continue;
            }
            if let Inst::Load { dst, .. } | Inst::LoadIdx { dst, .. } = *inst
                && let Lat::FuncAddr(fid) = lat[dst.index()]
                && f.val_ty[dst.index()] == Ty::Ptr
            {
                *inst = Inst::GlobalAddr { dst, kind: GlobalKind::Func(fid) };
                changed = true;
                continue;
            }
            if let Some(dst) = inst.dst()
                && let Lat::Const(c) = lat[dst.index()]
            {
                let ty = f.val_ty[dst.index()];
                if ty != Ty::I128 && ty != Ty::V128 {
                    *inst = Inst::Const { dst, ty, val: c & ty.mask_u64() };
                    changed = true;
                }
            }
        }

        // Devirtualize indirect tail calls (`Terminator::TailCall { target: Indirect(callee) }` -> `Direct(fid)`).
        if let Terminator::TailCall { target, .. } = &mut f.blocks[bi].term
            && let CallTarget::Indirect(callee) = *target
            && let Lat::FuncAddr(fid) = lat[callee.index()]
        {
            *target = CallTarget::Direct(fid);
            changed = true;
        }

        // Fold constant conditional branches / switches into `Jump`.
        let new_term = match &f.blocks[bi].term {
            Terminator::BrIf { cond, then_bb, else_bb } => match lat[cond.index()] {
                Lat::Const(c) => Some(Terminator::Jump(if (c & 0xFF) != 0 { *then_bb } else { *else_bb })),
                _ if then_bb == else_bb => Some(Terminator::Jump(*then_bb)),
                _ => None,
            },
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                if then_bb == else_bb {
                    Some(Terminator::Jump(*then_bb))
                } else if let (Lat::Const(a), Lat::Const(b)) = (lat[lhs.index()], lat[rhs.index()]) {
                    fold_icmp(*ty, *op, a, b).map(|c| Terminator::Jump(if c != 0 { *then_bb } else { *else_bb }))
                } else if matches!(*op, ICmpOp::Eq | ICmpOp::Ne)
                    && matches!(*ty, Ty::Ptr | Ty::I64)
                    && matches!(
                        (lat[lhs.index()], lat[rhs.index()]),
                        (Lat::RodataAddr(a), Lat::RodataAddr(b))
                            | (Lat::DataAddr(a), Lat::DataAddr(b))
                            | (Lat::FuncAddr(a), Lat::FuncAddr(b))
                            if a == b
                    )
                {
                    let taken = *op == ICmpOp::Eq;
                    Some(Terminator::Jump(if taken { *then_bb } else { *else_bb }))
                } else {
                    None
                }
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                if then_bb == else_bb {
                    Some(Terminator::Jump(*then_bb))
                } else if let Lat::Const(a) = lat[lhs.index()] {
                    fold_icmp(*ty, *op, a, *imm).map(|c| Terminator::Jump(if c != 0 { *then_bb } else { *else_bb }))
                } else if (lat[lhs.index()].is_nonnull_sym()
                    || (!matches!(lat[lhs.index()], Lat::Top | Lat::Const(_)) && f.nonnull.contains(*lhs)))
                    && *imm == 0
                    && matches!(*op, ICmpOp::Eq | ICmpOp::Ne)
                    && matches!(*ty, Ty::Ptr | Ty::I64)
                {
                    Some(Terminator::Jump(if *op == ICmpOp::Ne { *then_bb } else { *else_bb }))
                } else {
                    None
                }
            }
            Terminator::Switch { val, ty, default, cases } => match lat[val.index()] {
                Lat::Const(c) => {
                    let k = c & ty.mask_u64();
                    let target = cases.iter().find(|&&(cv, _)| (cv & ty.mask_u64()) == k).map_or(*default, |&(_, b)| b);
                    Some(Terminator::Jump(target))
                }
                _ if cases.is_empty() || cases.iter().all(|&(_, b)| b == *default) => Some(Terminator::Jump(*default)),
                _ => None,
            },
            _ => None,
        };
        if let Some(t) = new_term {
            f.blocks[bi].term = t;
            changed = true;
        }
    }

    // Insert hoisted Phi-turned-Const instructions after any leading entry/lpad `Inst::Param` instructions.
    for &(bi, dst, ty, val) in new_consts.iter() {
        let pos = f.blocks[bi].insts.iter().take_while(|i| matches!(i, Inst::Param { .. })).count();
        f.blocks[bi].insts.insert(pos, Inst::Const { dst, ty, val });
    }

    if exec_block.iter().any(|&e| !e) {
        changed = true;
    }

    changed
}

/// Applies global value substitution `repl` (path-compressed) to all phis, instructions, and terminators in `f`.
pub(crate) fn apply_val_replacements(f: &mut SsaFn, repl: &mut [Val]) -> bool {
    let mut any = false;
    fn resolve(v: Val, repl: &mut [Val]) -> Val {
        if !v.is_valid() {
            return v;
        }
        let mut cur = v;
        let mut steps = 0;
        // (However long the chain is: the values in between are gone. A loop that is unrolled 40 times makes long ones.)
        while repl[cur.index()] != cur && steps < repl.len() {
            cur = repl[cur.index()];
            steps += 1;
        }
        let mut x = v;
        while repl[x.index()] != cur && steps > 0 {
            let next = repl[x.index()];
            repl[x.index()] = cur;
            x = next;
            steps -= 1;
        }
        cur
    }
    for b in &mut f.blocks {
        for phi in &mut b.phis {
            for (_, v) in &mut phi.args {
                let r = resolve(*v, repl);
                if r != *v {
                    *v = r;
                    any = true;
                }
            }
        }
        for inst in &mut b.insts {
            inst.remap_uses(|v| {
                let r = resolve(*v, repl);
                if r != *v {
                    *v = r;
                    any = true;
                }
            });
        }
        b.term.remap_uses(|v| {
            let r = resolve(*v, repl);
            if r != *v {
                *v = r;
                any = true;
            }
        });
    }
    any
}

/// Eliminates trivial `Phi`s, removes unreachable blocks, threads empty trampolines, merges single-pred chains,
/// and compacts `f.blocks` densely.
pub(crate) fn simplify_cfg(f: &mut SsaFn) -> bool {
    if f.blocks.len() <= 1 && f.blocks.first().is_none_or(|b| b.phis.is_empty()) {
        return false;
    }
    let mut changed = false;
    for _ in 0..8 {
        let mut round = false;
        round |= compact_unreachable_blocks(f);
        round |= simplify_trivial_phis(f);
        round |= thread_empty_jumps(f);
        round |= drop_empty_blocks(f);
        round |= thread_phi_const_branches(f);
        round |= merge_single_pred_blocks(f);
        round |= fold_icmp_chain_to_switch(f);
        round |= dedup_switch_arms(f);
        if !round {
            break;
        }
        changed = true;
    }
    changed
}

/// Removes unreachable blocks, trims dead predecessors from `Phi`s, and compacts `BlockId`s densely.
pub(crate) fn compact_unreachable_blocks(f: &mut SsaFn) -> bool {
    let nb = f.blocks.len();
    if nb == 0 {
        return false;
    }
    if nb == 1 && f.blocks[0].phis.is_empty() {
        return false;
    }
    let rpo = f.rpo();
    let mut reach = vec![false; nb];
    let mut any_reach_phi = false;
    for &b in &rpo {
        let bi = b.index();
        reach[bi] = true;
        if !f.blocks[bi].phis.is_empty() {
            any_reach_phi = true;
        }
    }
    let mut changed = false;

    // Prune phi args whose predecessor is not an actual reachable predecessor of the block.
    if any_reach_phi {
        let preds = f.preds();
        for &b in &rpo {
            let bi = b.index();
            if f.blocks[bi].phis.is_empty() {
                continue;
            }
            let ps = &preds[bi];
            for phi in &mut f.blocks[bi].phis {
                let before = phi.args.len();
                phi.args.retain(|&(p, _)| reach[p.index()] && ps.contains(&p));
                if phi.args.len() != before {
                    changed = true;
                }
            }
        }
    }

    if rpo.len() == nb {
        return changed;
    }

    // Compact blocks, keeping entry at index 0 and preserving relative order of reachable blocks.
    let mut map = vec![BlockId::INVALID; nb];
    let mut new_blocks = Vec::with_capacity(rpo.len());
    let old_blocks = std::mem::take(&mut f.blocks);
    for (old_i, blk) in old_blocks.into_iter().enumerate() {
        if reach[old_i] {
            map[old_i] = BlockId(new_blocks.len() as u32);
            new_blocks.push(blk);
        }
    }
    for blk in &mut new_blocks {
        for phi in &mut blk.phis {
            for (p, _) in &mut phi.args {
                *p = map[p.index()];
            }
        }
        for inst in &mut blk.insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = &mut ci.lpad
            {
                *lp = map[lp.index()];
            }
        }
        blk.term.remap_succs(|s| *s = map[s.index()]);
    }
    f.blocks = new_blocks;
    true
}

/// Eliminates `Phi` nodes where every incoming argument (ignoring self-references) is the same value `v`.
pub(crate) fn simplify_trivial_phis(f: &mut SsaFn) -> bool {
    if !f.blocks.iter().any(|b| !b.phis.is_empty()) {
        return false;
    }
    let nv = f.val_ty.len();
    let mut repl: Vec<Val> = (0..nv as u32).map(Val).collect();
    let mut any = false;
    for b in &mut f.blocks {
        let old = std::mem::take(&mut b.phis);
        let mut keep = Vec::with_capacity(old.len());
        for phi in old {
            let mut unique: Option<Val> = None;
            let mut multi = false;
            for &(_, v) in &phi.args {
                if v == phi.dst {
                    continue;
                }
                match unique {
                    None => unique = Some(v),
                    Some(u) if u == v => {}
                    Some(_) => {
                        multi = true;
                        break;
                    }
                }
            }
            if !multi && let Some(u) = unique {
                repl[phi.dst.index()] = u;
                any = true;
            } else {
                keep.push(phi);
            }
        }
        b.phis = keep;
    }
    if any {
        apply_val_replacements(f, &mut repl);
    }
    any
}

fn collect_lpad_targets(f: &SsaFn) -> Vec<bool> {
    let mut is_lpad = vec![false; f.blocks.len()];
    for b in &f.blocks {
        for inst in &b.insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
            {
                is_lpad[lp.index()] = true;
            }
        }
    }
    is_lpad
}

/// Threads edges through empty unconditional-jump blocks `P -> T -> S` when `S` has no `Phi`s (safe & fast).
fn thread_empty_jumps(f: &mut SsaFn) -> bool {
    let nb = f.blocks.len();
    if nb <= 1
        || !f.blocks[1..]
            .iter()
            .any(|b| b.phis.is_empty() && b.insts.is_empty() && matches!(b.term, Terminator::Jump(_)))
    {
        return false;
    }
    let is_lpad = collect_lpad_targets(f);
    let mut target: Vec<Option<BlockId>> = vec![None; nb];
    for bi in 1..nb {
        let b = &f.blocks[bi];
        if !is_lpad[bi] && b.phis.is_empty() && b.insts.is_empty() && let Terminator::Jump(succ) = b.term {
            if succ.index() != bi && f.blocks[succ.index()].phis.is_empty() {
                target[bi] = Some(succ);
            }
        }
    }
    let mut changed = false;
    for b in &mut f.blocks {
        b.term.remap_succs(|s| {
            let mut cur = *s;
            let mut steps = 0;
            while let Some(next) = target[cur.index()] {
                cur = next;
                steps += 1;
                if steps > 16 {
                    break;
                }
            }
            if cur != *s {
                *s = cur;
                changed = true;
            }
        });
    }
    changed
}

/// Takes out blocks `T` that only lead on to an `S` with phis: the edges `P -> T` lead to `S`, unless `P` does already
/// (`S` could not tell its two edges apart). Instruction selection splits an edge that needs copies.
fn drop_empty_blocks(f: &mut SsaFn) -> bool {
    let empty = |b: &Block| b.phis.is_empty() && b.insts.is_empty() && matches!(b.term, Terminator::Jump(_));
    if !f.blocks[1..].iter().any(empty) {
        return false;
    }
    let mut preds = f.preds();
    let is_lpad = collect_lpad_targets(f);
    let mut changed = false;
    for t in 1..f.blocks.len() {
        let Terminator::Jump(s) = f.blocks[t].term else { continue };
        let si = s.index();
        if !empty(&f.blocks[t])
            || si == t
            || is_lpad[t]
            || is_lpad[si]
            || f.blocks[si].phis.is_empty()
            || preds[t].is_empty()
            || preds[t].iter().any(|p| p.index() == t || preds[si].contains(p))
        {
            continue;
        }
        let from = std::mem::take(&mut preds[t]);
        for p in &from {
            f.blocks[p.index()].term.remap_succs(|x| *x = if x.index() == t { s } else { *x });
        }
        for phi in &mut f.blocks[si].phis {
            if let Some(at) = phi.args.iter().position(|a| a.0.index() == t) {
                let v = phi.args.remove(at).1;
                phi.args.extend(from.iter().map(|&p| (p, v)));
            }
        }
        preds[si].retain(|p| p.index() != t);
        preds[si].extend(from);
        f.blocks[t].term = Terminator::Unreachable;
        changed = true;
    }
    changed
}

/// Merges `A -> B` when `A` terminates in `Jump(B)`, `B != ENTRY`, `B` has `A` as its sole predecessor,
/// `B != A`, and `B` is not a landing pad target.
fn merge_single_pred_blocks(f: &mut SsaFn) -> bool {
    let nb = f.blocks.len();
    if nb <= 1
        || !f
            .blocks
            .iter()
            .enumerate()
            .any(|(ai, b)| matches!(b.term, Terminator::Jump(t) if t.index() != 0 && t.index() != ai))
    {
        return false;
    }
    let preds = f.preds();
    let is_lpad = collect_lpad_targets(f);
    let mut merged_into = vec![false; nb];
    let mut repl: Vec<Val> = Vec::new();
    let mut has_repl = false;
    let mut changed = false;

    for ai in 0..nb {
        if merged_into[ai] {
            continue;
        }
        let Terminator::Jump(b_id) = f.blocks[ai].term else { continue };
        let bi = b_id.index();
        if bi == 0 || bi == ai || merged_into[bi] || is_lpad[bi] {
            continue;
        }
        if preds[bi].len() != 1 || preds[bi][0].index() != ai {
            continue;
        }
        // A call that can unwind must never be merged with a successor block (`SsaFn::cut_after_unwinding_calls`
        // and landing-pad Phi predecessor uniqueness require checking the entire `insts` slice, not just `.last()`!).
        if f.blocks[ai].insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.lpad.is_some())) {
            continue;
        }

        // Resolve `B`'s single-pred Phis.
        let b_phis = std::mem::take(&mut f.blocks[bi].phis);
        for phi in b_phis {
            if let Some(&(_, v)) = phi.args.first() {
                if repl.is_empty() {
                    repl = (0..f.val_ty.len() as u32).map(Val).collect();
                }
                repl[phi.dst.index()] = v;
                has_repl = true;
            }
        }
        let b_insts = std::mem::take(&mut f.blocks[bi].insts);
        let b_term = std::mem::replace(&mut f.blocks[bi].term, Terminator::Unreachable);
        let mut b_succs = Vec::new();
        for inst in &b_insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
            {
                b_succs.push(lp);
            }
        }
        b_term.for_each_succ(|s| b_succs.push(s));

        f.blocks[ai].insts.extend(b_insts);
        f.blocks[ai].term = b_term;
        merged_into[bi] = true;

        // Update incoming Phi predecessor labels from `B` to `A` in `B`'s successors.
        for s in b_succs {
            for phi in &mut f.blocks[s.index()].phis {
                for (p, _) in &mut phi.args {
                    if *p == b_id {
                        *p = BlockId(ai as u32);
                    }
                }
            }
        }
        changed = true;
    }

    if has_repl {
        apply_val_replacements(f, &mut repl);
    }
    if changed {
        compact_unreachable_blocks(f);
    }
    changed
}

/// Wave 124: O(N) `I128` `(lo64, hi64)` half-value algebraic & constant simplification (`foldhash` / `Hash128` / `u128`!).
/// Collapses `ZExt(I128, x) -> LShr/Shl 64 -> Or -> Trunc(I64)` pack/unpack chains straight to `x` or `0` (and folds
/// resulting `I64` `Xor`/`Or`/`Add` with `0` in the same sweep) with zero overhead on non-`I128` functions!
fn simplify_i128_halves(f: &mut SsaFn) -> bool {
    let nv = f.val_ty.len();
    if nv == 0 || !f.val_ty.iter().any(|&t| t == Ty::I128) {
        return false;
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Half64 {
        Unknown,
        Const(u64),
        Val(Val),
    }

    #[inline]
    fn combine_bit_half(op: IntBinOp, a: Half64, b: Half64) -> Half64 {
        match op {
            IntBinOp::Or => match (a, b) {
                (Half64::Const(0), x) | (x, Half64::Const(0)) => x,
                (Half64::Const(u64::MAX), _) | (_, Half64::Const(u64::MAX)) => Half64::Const(u64::MAX),
                (Half64::Const(x), Half64::Const(y)) => Half64::Const(x | y),
                (Half64::Val(x), Half64::Val(y)) if x == y => Half64::Val(x),
                _ => Half64::Unknown,
            },
            IntBinOp::Xor => match (a, b) {
                (Half64::Const(0), x) | (x, Half64::Const(0)) => x,
                (Half64::Const(x), Half64::Const(y)) => Half64::Const(x ^ y),
                (Half64::Val(x), Half64::Val(y)) if x == y => Half64::Const(0),
                _ => Half64::Unknown,
            },
            IntBinOp::And => match (a, b) {
                (Half64::Const(0), _) | (_, Half64::Const(0)) => Half64::Const(0),
                (Half64::Const(u64::MAX), x) | (x, Half64::Const(u64::MAX)) => x,
                (Half64::Const(x), Half64::Const(y)) => Half64::Const(x & y),
                (Half64::Val(x), Half64::Val(y)) if x == y => Half64::Val(x),
                _ => Half64::Unknown,
            },
            _ => Half64::Unknown,
        }
    }

    #[inline]
    fn combine_add_no_carry(a: Half64, b: Half64) -> Half64 {
        match (a, b) {
            (Half64::Const(0), x) | (x, Half64::Const(0)) => x,
            (Half64::Const(x), Half64::Const(y)) => Half64::Const(x.wrapping_add(y)),
            _ => Half64::Unknown,
        }
    }

    #[inline]
    fn resolve_v(mut v: Val, repl: &[Val]) -> Val {
        for _ in 0..16 {
            let n = repl[v.index()];
            if n == v {
                break;
            }
            v = n;
        }
        v
    }

    let rpo = f.rpo();
    let mut i64_const: Vec<Option<u64>> = vec![None; nv];
    let mut halves: Vec<(Half64, Half64)> = vec![(Half64::Unknown, Half64::Unknown); nv];
    let mut repl: Vec<Val> = (0..nv as u32).map(Val).collect();
    let mut any_repl = false;
    let mut changed = false;

    for &b in &rpo {
        let insts = &mut f.blocks[b.index()].insts;
        for inst in insts.iter_mut() {
            match *inst {
                Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => {
                    i64_const[dst.index()] = Some(val & ty.mask_u64());
                }
                Inst::Const128 { dst, lo, hi } => {
                    halves[dst.index()] = (Half64::Const(lo), Half64::Const(hi));
                }
                Inst::Bitcast { dst, dst_ty: Ty::I64 | Ty::Ptr, src } => {
                    let s = resolve_v(src, &repl);
                    if let Some(c) = i64_const[s.index()] {
                        i64_const[dst.index()] = Some(c);
                    }
                }
                Inst::ZExt { dst, dst_ty: Ty::I128, src_ty, src } if src_ty.is_scalar_gpr() => {
                    let s = resolve_v(src, &repl);
                    let lo = if let Some(c) = i64_const[s.index()] {
                        Half64::Const(c & src_ty.mask_u64())
                    } else if src_ty != Ty::I128 {
                        Half64::Val(s)
                    } else {
                        Half64::Unknown
                    };
                    halves[dst.index()] = (lo, Half64::Const(0));
                }
                Inst::IntBinImm { dst, ty: Ty::I128, op, lhs, imm } => {
                    let (l0, l1) = halves[lhs.index()];
                    let sh = (imm & 127) as u32;
                    halves[dst.index()] = match op {
                        IntBinOp::LShr => match sh {
                            0 => (l0, l1),
                            64 => (l1, Half64::Const(0)),
                            65..=127 => (
                                match l1 {
                                    Half64::Const(c) => Half64::Const(c >> (sh - 64)),
                                    _ => Half64::Unknown,
                                },
                                Half64::Const(0),
                            ),
                            _ => (
                                match (l0, l1) {
                                    (Half64::Const(a), Half64::Const(b)) => Half64::Const((a >> sh) | (b << (64 - sh))),
                                    _ => Half64::Unknown,
                                },
                                match l1 {
                                    Half64::Const(b) => Half64::Const(b >> sh),
                                    _ => Half64::Unknown,
                                },
                            ),
                        },
                        IntBinOp::Shl => match sh {
                            0 => (l0, l1),
                            64 => (Half64::Const(0), l0),
                            65..=127 => (
                                Half64::Const(0),
                                match l0 {
                                    Half64::Const(c) => Half64::Const(c << (sh - 64)),
                                    _ => Half64::Unknown,
                                },
                            ),
                            _ => (
                                match l0 {
                                    Half64::Const(a) => Half64::Const(a << sh),
                                    _ => Half64::Unknown,
                                },
                                match (l0, l1) {
                                    (Half64::Const(a), Half64::Const(b)) => Half64::Const((b << sh) | (a >> (64 - sh))),
                                    _ => Half64::Unknown,
                                },
                            ),
                        },
                        IntBinOp::Or | IntBinOp::Xor => (combine_bit_half(op, l0, Half64::Const(imm)), l1),
                        IntBinOp::And => (combine_bit_half(IntBinOp::And, l0, Half64::Const(imm)), Half64::Const(0)),
                        IntBinOp::Add if imm == 0 => (l0, l1),
                        IntBinOp::Add if l0 == Half64::Const(0) => (Half64::Const(imm), l1),
                        _ => (Half64::Unknown, Half64::Unknown),
                    };
                }
                Inst::IntBin { dst, ty: Ty::I128, op, lhs, rhs } => {
                    let ((a0, a1), (b0, b1)) = (halves[lhs.index()], halves[rhs.index()]);
                    halves[dst.index()] = match op {
                        IntBinOp::Or | IntBinOp::Xor | IntBinOp::And => {
                            (combine_bit_half(op, a0, b0), combine_bit_half(op, a1, b1))
                        }
                        IntBinOp::Add if a0 == Half64::Const(0) => (b0, combine_add_no_carry(a1, b1)),
                        IntBinOp::Add if b0 == Half64::Const(0) => (a0, combine_add_no_carry(a1, b1)),
                        _ => (Half64::Unknown, Half64::Unknown),
                    };
                }
                Inst::Trunc { dst, dst_ty, src_ty: Ty::I128, src } if dst_ty.is_scalar_gpr() => {
                    match halves[src.index()].0 {
                        Half64::Const(c) => {
                            let v = c & dst_ty.mask_u64();
                            *inst = Inst::Const { dst, ty: dst_ty, val: v };
                            i64_const[dst.index()] = Some(v);
                            changed = true;
                        }
                        Half64::Val(v) => {
                            let r = resolve_v(v, &repl);
                            let r_ty = f.val_ty[r.index()];
                            if r_ty == dst_ty && r != dst {
                                repl[dst.index()] = r;
                                any_repl = true;
                                changed = true;
                            } else if dst_ty.bits() < r_ty.bits() && r_ty.is_scalar_gpr() && r_ty != Ty::I128 {
                                *inst = Inst::Trunc { dst, dst_ty, src_ty: r_ty, src: r };
                                changed = true;
                            } else if dst_ty.bits() > r_ty.bits() && r_ty.is_scalar_gpr() && r_ty != Ty::I128 {
                                *inst = Inst::ZExt { dst, dst_ty, src_ty: r_ty, src: r };
                                changed = true;
                            }
                        }
                        _ => {}
                    }
                }
                Inst::ICmp { dst, ty: Ty::I128, op: op @ (ICmpOp::Eq | ICmpOp::Ne), lhs, rhs } => {
                    let ((a0, a1), (b0, b1)) = (halves[lhs.index()], halves[rhs.index()]);
                    let folded_bool = match (a1, b1) {
                        (Half64::Const(h1), Half64::Const(h2)) if h1 != h2 => Some(op == ICmpOp::Ne),
                        _ if a1 == b1 && a1 != Half64::Unknown => match (a0, b0) {
                            (Half64::Const(c1), Half64::Const(c2)) => {
                                Some(if op == ICmpOp::Eq { c1 == c2 } else { c1 != c2 })
                            }
                            (Half64::Val(v), Half64::Const(c)) | (Half64::Const(c), Half64::Val(v)) => {
                                let r = resolve_v(v, &repl);
                                let r_ty = f.val_ty[r.index()];
                                if r_ty.is_scalar_gpr() && r_ty != Ty::I128 {
                                    if c > r_ty.mask_u64() {
                                        Some(op == ICmpOp::Ne)
                                    } else {
                                        *inst = Inst::ICmpImm { dst, ty: r_ty, op, lhs: r, imm: c };
                                        changed = true;
                                        None
                                    }
                                } else {
                                    None
                                }
                            }
                            (Half64::Val(v1), Half64::Val(v2)) => {
                                let (r1, r2) = (resolve_v(v1, &repl), resolve_v(v2, &repl));
                                let r1_ty = f.val_ty[r1.index()];
                                if r1 == r2 {
                                    Some(op == ICmpOp::Eq)
                                } else if r1_ty == f.val_ty[r2.index()] && r1_ty.is_scalar_gpr() && r1_ty != Ty::I128 {
                                    *inst = Inst::ICmp { dst, ty: r1_ty, op, lhs: r1, rhs: r2 };
                                    changed = true;
                                    None
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(res) = folded_bool {
                        *inst = Inst::Const { dst, ty: Ty::I8, val: u64::from(res) };
                        i64_const[dst.index()] = Some(u64::from(res));
                        changed = true;
                    }
                }
                Inst::IntBin { dst, ty: Ty::I64, op: IntBinOp::Or | IntBinOp::Xor | IntBinOp::Add, lhs, rhs } => {
                    let l = resolve_v(lhs, &repl);
                    let r = resolve_v(rhs, &repl);
                    if i64_const[l.index()] == Some(0) && r != dst {
                        repl[dst.index()] = r;
                        i64_const[dst.index()] = i64_const[r.index()];
                        any_repl = true;
                        changed = true;
                    } else if i64_const[r.index()] == Some(0) && l != dst {
                        repl[dst.index()] = l;
                        i64_const[dst.index()] = i64_const[l.index()];
                        any_repl = true;
                        changed = true;
                    }
                }
                _ => {}
            }
        }
        // Wave 135: Narrow `BrICmp(I128, Eq|Ne)` when both high halves are equal (e.g. `Option<V128>`/`Result<V128>`
        // enum discriminants with `hi == 0` in `uuid-simd` & `base64-simd`!).
        if let Terminator::BrICmp { ty: Ty::I128, op: op @ (ICmpOp::Eq | ICmpOp::Ne), lhs, rhs, then_bb, else_bb } =
            f.blocks[b.index()].term
        {
            let ((a0, a1), (b0, b1)) = (halves[lhs.index()], halves[rhs.index()]);
            let new_term = match (a1, b1) {
                (Half64::Const(h1), Half64::Const(h2)) if h1 != h2 => {
                    Some(Terminator::Jump(if op == ICmpOp::Ne { then_bb } else { else_bb }))
                }
                _ if a1 == b1 && a1 != Half64::Unknown => match (a0, b0) {
                    (Half64::Const(c1), Half64::Const(c2)) => {
                        let taken = if op == ICmpOp::Eq { c1 == c2 } else { c1 != c2 };
                        Some(Terminator::Jump(if taken { then_bb } else { else_bb }))
                    }
                    (Half64::Val(v), Half64::Const(c)) | (Half64::Const(c), Half64::Val(v)) => {
                        let r = resolve_v(v, &repl);
                        let r_ty = f.val_ty[r.index()];
                        if r_ty.is_scalar_gpr() && r_ty != Ty::I128 {
                            if c > r_ty.mask_u64() {
                                Some(Terminator::Jump(if op == ICmpOp::Ne { then_bb } else { else_bb }))
                            } else {
                                Some(Terminator::BrICmpImm { ty: r_ty, op, lhs: r, imm: c, then_bb, else_bb })
                            }
                        } else {
                            None
                        }
                    }
                    (Half64::Val(v1), Half64::Val(v2)) => {
                        let (r1, r2) = (resolve_v(v1, &repl), resolve_v(v2, &repl));
                        let r1_ty = f.val_ty[r1.index()];
                        if r1 == r2 {
                            Some(Terminator::Jump(if op == ICmpOp::Eq { then_bb } else { else_bb }))
                        } else if r1_ty == f.val_ty[r2.index()] && r1_ty.is_scalar_gpr() && r1_ty != Ty::I128 {
                            Some(Terminator::BrICmp { ty: r1_ty, op, lhs: r1, rhs: r2, then_bb, else_bb })
                        } else {
                            None
                        }
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some(nt) = new_term {
                f.blocks[b.index()].term = nt;
                changed = true;
            }
        }
    }

    if any_repl {
        apply_val_replacements(f, &mut repl);
    }
    changed
}

/// Wave 124: Phi-edge constant/nonnull jump-threading for tiny pure join blocks (e.g. `Option<NonNull<T>>` /
/// `Option<&T>` / `HashMap::get`: `bb31 (NULL) -> bb34 (phi == 0 -> bb37)` threads straight to `bb31 -> bb37`,
/// turning `bb34` into a single-predecessor hit block dominated by `bb29`!).
fn thread_phi_const_branches(f: &mut SsaFn) -> bool {
    let nb = f.blocks.len();
    if nb < 3 {
        return false;
    }
    let has_cand = f.blocks[1..].iter().any(|b| {
        !b.phis.is_empty()
            && b.insts.len() <= 2
            && matches!(b.term, Terminator::BrICmpImm { .. } | Terminator::BrIf { .. } | Terminator::Switch { .. })
    });
    if !has_cand {
        return false;
    }

    let is_lpad = collect_lpad_targets(f);
    let (dom, preds) = DomTree::compute_with_preds(f);
    let nv = f.val_ty.len();
    let mut consts: Vec<Option<u64>> = vec![None; nv];
    for &b in &dom.rpo {
        for inst in &f.blocks[b.index()].insts {
            match *inst {
                Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => {
                    consts[dst.index()] = Some(val & ty.mask_u64());
                }
                Inst::Bitcast { dst, dst_ty, src } if dst_ty.is_scalar_gpr() => {
                    if let Some(c) = consts[src.index()] {
                        consts[dst.index()] = Some(c & dst_ty.mask_u64());
                    }
                }
                _ => {}
            }
        }
    }

    // Lazily build exact use-block lists only if we find at least one threadable `(P, J, T)` edge!
    // Each entry: `(block_idx, is_phi_pred_block_opt)` where `Some(pred_bb)` for a Phi arg `(pred_bb, v)`, `None` otherwise.
    let mut use_locs: Option<Vec<Vec<(usize, Option<BlockId>)>>> = None;
    let mut touched = vec![false; nb];
    let mut changed = false;

    for ji in 1..nb {
        let j_id = BlockId(ji as u32);
        if touched[ji] || is_lpad[ji] || !dom.is_reachable(j_id) || preds[ji].len() < 2 {
            continue;
        }
        let jb = &f.blocks[ji];
        if jb.phis.is_empty() || jb.insts.len() > 2 {
            continue;
        }
        if !jb.insts.iter().all(|i| {
            matches!(
                i,
                Inst::Bitcast { .. } | Inst::ZExt { .. } | Inst::SExt { .. } | Inst::Trunc { .. } | Inst::ICmpImm { .. }
            )
        }) {
            continue;
        }
        // Never thread loop headers (`J` dominates one of its predecessors).
        if preds[ji].iter().any(|&p| dom.dominates(j_id, p)) {
            continue;
        }
        let two_way_succs: Option<(BlockId, BlockId)> = match jb.term {
            Terminator::BrICmpImm { then_bb, else_bb, .. } | Terminator::BrIf { then_bb, else_bb, .. }
                if then_bb != else_bb =>
            {
                Some((then_bb, else_bb))
            }
            Terminator::Switch { .. } => None,
            _ => continue,
        };

        // Evaluate `J`'s terminator for each predecessor `p` using `p`'s incoming phi values!
        let mut chosen: Option<(BlockId, BlockId, Vec<(Val, Val)>)> = None;
        for &p in &preds[ji] {
            let pi = p.index();
            if touched[pi] || is_lpad[pi] || pi == ji || !dom.is_reachable(p) {
                continue;
            }
            #[derive(Clone, Copy)]
            enum EvalV {
                Const(u64),
                NonNull,
                Unknown,
            }
            let mut phi_map: Vec<(Val, Val)> = Vec::with_capacity(jb.phis.len());
            let mut env: Vec<(Val, EvalV)> = Vec::with_capacity(jb.phis.len() + jb.insts.len());
            let mut phi_ok = true;
            for phi in &jb.phis {
                let Some(&(_, av)) = phi.args.iter().find(|&&(pb, _)| pb == p) else {
                    phi_ok = false;
                    break;
                };
                phi_map.push((phi.dst, av));
                let ev = if let Some(c) = consts[av.index()] {
                    EvalV::Const(c)
                } else if f.nonnull.contains(av) {
                    EvalV::NonNull
                } else {
                    EvalV::Unknown
                };
                env.push((phi.dst, ev));
            }
            if !phi_ok {
                continue;
            }
            let lookup = |v: Val, env: &[(Val, EvalV)]| -> EvalV {
                if let Some(&(_, ev)) = env.iter().find(|&&(k, _)| k == v) {
                    ev
                } else if let Some(c) = consts[v.index()] {
                    EvalV::Const(c)
                } else if f.nonnull.contains(v) {
                    EvalV::NonNull
                } else {
                    EvalV::Unknown
                }
            };
            for inst in &jb.insts {
                let (dst, ev) = match *inst {
                    Inst::Bitcast { dst, dst_ty, src } => {
                        let ev = match lookup(src, &env) {
                            EvalV::Const(c) if dst_ty.is_scalar_gpr() => EvalV::Const(c & dst_ty.mask_u64()),
                            EvalV::NonNull if matches!(dst_ty, Ty::Ptr | Ty::I64) => EvalV::NonNull,
                            _ => EvalV::Unknown,
                        };
                        (dst, ev)
                    }
                    Inst::ZExt { dst, dst_ty, src_ty, src } => {
                        let ev = match lookup(src, &env) {
                            EvalV::Const(c) if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                                EvalV::Const((c & src_ty.mask_u64()) & dst_ty.mask_u64())
                            }
                            _ => EvalV::Unknown,
                        };
                        (dst, ev)
                    }
                    Inst::SExt { dst, dst_ty, src_ty, src } => {
                        let ev = match lookup(src, &env) {
                            EvalV::Const(c) if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                                EvalV::Const((sext_i64(src_ty, c) as u64) & dst_ty.mask_u64())
                            }
                            _ => EvalV::Unknown,
                        };
                        (dst, ev)
                    }
                    Inst::Trunc { dst, dst_ty, src_ty, src } => {
                        let ev = match lookup(src, &env) {
                            EvalV::Const(c) if dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr() => {
                                EvalV::Const(c & dst_ty.mask_u64())
                            }
                            _ => EvalV::Unknown,
                        };
                        (dst, ev)
                    }
                    Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                        let ev = match lookup(lhs, &env) {
                            EvalV::Const(c) => fold_icmp(ty, op, c, imm).map_or(EvalV::Unknown, EvalV::Const),
                            EvalV::NonNull
                                if imm == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) && matches!(ty, Ty::Ptr | Ty::I64) =>
                            {
                                EvalV::Const(u64::from(op == ICmpOp::Ne))
                            }
                            _ => EvalV::Unknown,
                        };
                        (dst, ev)
                    }
                    _ => unreachable!(),
                };
                env.push((dst, ev));
            }

            let target = match jb.term {
                Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => match lookup(lhs, &env) {
                    EvalV::Const(c) => fold_icmp(ty, op, c, imm).map(|r| if r != 0 { then_bb } else { else_bb }),
                    EvalV::NonNull
                        if imm == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) && matches!(ty, Ty::Ptr | Ty::I64) =>
                    {
                        Some(if op == ICmpOp::Ne { then_bb } else { else_bb })
                    }
                    _ => None,
                },
                Terminator::BrIf { cond, then_bb, else_bb } => match lookup(cond, &env) {
                    EvalV::Const(c) => Some(if (c & 0xFF) != 0 { then_bb } else { else_bb }),
                    _ => None,
                },
                Terminator::Switch { val, ty, default, ref cases } => match lookup(val, &env) {
                    EvalV::Const(c) => {
                        let k = c & ty.mask_u64();
                        Some(cases.iter().find(|&&(cv, _)| (cv & ty.mask_u64()) == k).map_or(default, |&(_, b)| b))
                    }
                    _ => None,
                },
                _ => None,
            };

            let Some(t) = target else { continue };
            let ti = t.index();
            if ti == ji || is_lpad[ti] || touched[ti] || preds[ti].contains(&p) {
                continue;
            }
            // Check `T`'s phis: any arg `(J, v)` where `v` is defined in `J` must be a `J` phi (not a `J` inst).
            let mut t_phis_ok = true;
            for tphi in &f.blocks[ti].phis {
                if let Some(&(_, v)) = tphi.args.iter().find(|&&(pb, _)| pb == j_id) {
                    if jb.insts.iter().any(|inst| inst.dst() == Some(v)) {
                        t_phis_ok = false;
                        break;
                    }
                } else {
                    t_phis_ok = false;
                    break;
                }
            }
            if !t_phis_ok {
                continue;
            }

            // Build exact use-locs lazily and verify EVERY use of EVERY value defined in `J` stays dominated by `J`!
            let locs = use_locs.get_or_insert_with(|| {
                let mut u: Vec<Vec<(usize, Option<BlockId>)>> = vec![Vec::new(); nv];
                for (bi, blk) in f.blocks.iter().enumerate() {
                    if !dom.is_reachable(BlockId(bi as u32)) {
                        continue;
                    }
                    for phi in &blk.phis {
                        for &(pb, v) in &phi.args {
                            if v.is_valid() {
                                u[v.index()].push((bi, Some(pb)));
                            }
                        }
                    }
                    for inst in &blk.insts {
                        inst.for_each_use(|v| {
                            if v.is_valid() {
                                u[v.index()].push((bi, None));
                            }
                        });
                    }
                    blk.term.for_each_use(|v| {
                        if v.is_valid() {
                            u[v.index()].push((bi, None));
                        }
                    });
                }
                u
            });

            // Exclusive non-`T` successor of `J` (only when 2-way branch, `o != bb0`, and `preds[other] == [J]`!).
            let excl_other = two_way_succs.and_then(|(a, b)| {
                let o = if a == t { b } else { a };
                (o != t && o.index() != 0 && preds[o.index()].len() == 1 && preds[o.index()][0] == j_id).then_some(o)
            });
            let mut dom_ok = true;
            let check_def = |d: Val| -> bool {
                for &(ubi, phi_pred) in &locs[d.index()] {
                    if ubi == ji {
                        continue;
                    }
                    if let Some(pp) = phi_pred {
                        if pp == j_id && ubi == ti {
                            // Handled directly by appending `(p, subst(d))` to `T`'s phi!
                            continue;
                        }
                        if let Some(o) = excl_other
                            && ((pp == j_id && ubi == o.index()) || dom.dominates(o, pp))
                        {
                            continue;
                        }
                        return false;
                    }
                    if let Some(o) = excl_other
                        && dom.dominates(o, BlockId(ubi as u32))
                    {
                        continue;
                    }
                    return false;
                }
                true
            };
            for phi in &jb.phis {
                if !check_def(phi.dst) {
                    dom_ok = false;
                    break;
                }
            }
            if dom_ok {
                for inst in &jb.insts {
                    if let Some(d) = inst.dst()
                        && !check_def(d)
                    {
                        dom_ok = false;
                        break;
                    }
                }
            }
            if dom_ok {
                chosen = Some((p, t, phi_map));
                break;
            }
        }

        if let Some((p, t, phi_map)) = chosen {
            let pi = p.index();
            let ti = t.index();
            f.blocks[pi].term.remap_succs(|s| {
                if *s == j_id {
                    *s = t;
                }
            });
            for phi in &mut f.blocks[ji].phis {
                phi.args.retain(|&(pb, _)| pb != p);
            }
            for tphi in &mut f.blocks[ti].phis {
                if let Some(&(_, v)) = tphi.args.iter().find(|&&(pb, _)| pb == j_id) {
                    let sub = phi_map.iter().find(|&&(pd, _)| pd == v).map_or(v, |&(_, av)| av);
                    tphi.args.push((p, sub));
                }
            }
            touched[pi] = true;
            touched[ji] = true;
            touched[ti] = true;
            if let Some((a, b)) = two_way_succs {
                touched[a.index()] = true;
                touched[b.index()] = true;
            }
            changed = true;
        }
    }

    changed
}

/// Wave 124: Dominator-tree O(N) dereferenced-pointer & non-zero-edge `nonnull` folding!
/// Wave 124 + Wave 125: Single-pass iterative `DomTree` DFS with scoped undo-stacks proving:
/// 1. Post-deref & sole-pred non-zero edge `Ptr|I64` nonnull facts (`Option<NonNull<T>>`, `hashbrown` hits).
/// 2. Dominated integer equality substitution (`if d1 == d2` -> substitute `d2 -> d1`, collapsing `#[derive(PartialEq)]`
///    niche-discriminant `(d1 ^ k) | (d2 ^ k)` linear chains into `BrICmpImm(Eq, d1, k)` -> `Terminator::Switch`!).
fn fold_dom_deref_nonnull_branches(f: &mut SsaFn) -> bool {
    let nb = f.blocks.len();
    let nv = f.val_ty.len();
    if nb == 0 || nv == 0 {
        return false;
    }
    let is_int_eq_ty = |ty: Ty| matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64);

    // Fast early exit: skip functions with no `Ptr|I64` zero/eq checks, integer eq branches, or bool branches.
    let mut has_zero_check = false;
    let mut has_int_eq_branch = false;
    let mut has_ptr_eq = false;
    let mut has_bool_branch = false;
    for b in &f.blocks {
        match b.term {
            Terminator::BrICmpImm { ty: Ty::Ptr | Ty::I64, op: ICmpOp::Eq | ICmpOp::Ne, imm: 0, .. } => {
                has_zero_check = true;
                has_bool_branch = true;
            }
            Terminator::BrICmpImm { ty, op: ICmpOp::Eq | ICmpOp::Ne, imm: 0 | 1, .. } if is_int_eq_ty(ty) => {
                has_bool_branch = true;
            }
            Terminator::BrIf { .. } => {
                has_bool_branch = true;
            }
            Terminator::BrICmp { ty: Ty::Ptr, op: ICmpOp::Eq | ICmpOp::Ne, .. } => {
                has_ptr_eq = true;
            }
            Terminator::BrICmp { ty, op: ICmpOp::Eq | ICmpOp::Ne, .. } if is_int_eq_ty(ty) => {
                has_int_eq_branch = true;
            }
            _ => {}
        }
        for inst in &b.insts {
            match *inst {
                Inst::ICmpImm { ty: Ty::Ptr | Ty::I64, op: ICmpOp::Eq | ICmpOp::Ne, imm: 0, .. } => {
                    has_zero_check = true;
                }
                Inst::ICmp { ty: Ty::Ptr, op: ICmpOp::Eq | ICmpOp::Ne, .. } => {
                    has_ptr_eq = true;
                }
                Inst::ICmp { ty, op: ICmpOp::Eq | ICmpOp::Ne, .. } if is_int_eq_ty(ty) => {
                    has_int_eq_branch = true;
                }
                _ => {}
            }
        }
        if has_zero_check && has_int_eq_branch && has_ptr_eq && has_bool_branch {
            break;
        }
    }
    if !has_zero_check && !has_int_eq_branch && !has_ptr_eq && !has_bool_branch {
        return false;
    }

    let (dom, preds) = DomTree::compute_with_preds(f);
    let track_base_off = has_zero_check || has_int_eq_branch || has_ptr_eq;
    let mut bc_src: Vec<Val> = if track_base_off { vec![Val::INVALID; nv] } else { Vec::new() };
    let mut base_off: Vec<Option<(Val, i64)>> = if track_base_off { vec![None; nv] } else { Vec::new() };

    let mut const_val: Vec<Option<u64>> = if has_int_eq_branch { vec![None; nv] } else { Vec::new() };
    let mut icmp_def: Vec<Option<(Ty, ICmpOp, Val, Val)>> =
        if has_int_eq_branch { vec![None; nv] } else { Vec::new() };
    let mut icmp_imm_def: Vec<Option<(Ty, ICmpOp, Val, u64)>> =
        if has_int_eq_branch { vec![None; nv] } else { Vec::new() };
    let mut xor_imm_def: Vec<Option<(Ty, Val, u64)>> = if has_int_eq_branch { vec![None; nv] } else { Vec::new() };
    let mut zext_src: Vec<Option<Val>> = if has_int_eq_branch { vec![None; nv] } else { Vec::new() };
    // `(ty, cond, raw_val, fallback_const)` for `Select(cond, raw_val, Const(k))` (niche-discriminant pattern).
    let mut select_const_def: Vec<Option<(Ty, Val, Val, u64)>> =
        if has_int_eq_branch { vec![None; nv] } else { Vec::new() };
    // Wave 135: Dominated bool01 (`ICmp`/`FCmp`/`IntOvf`) + `Select(cond, tval, fval)` substitution on
    // sole-pred `cond == 0 / != 0` branch edges (kills dead `Option<V128>`/`Result<V128>` `csel` + 2nd tag check!).
    let mut is_bool01: Vec<bool> = if has_bool_branch { vec![false; nv] } else { Vec::new() };
    let mut select_by_cond: FxMap<Val, Vec<(Val, Val, Val)>> = FxMap::default();

    let strip_bc = |mut v: Val, bc: &[Val]| -> Val {
        for _ in 0..8 {
            if !v.is_valid() {
                break;
            }
            let s = bc[v.index()];
            if !s.is_valid() || s == v {
                break;
            }
            v = s;
        }
        v
    };

    for &b in &dom.rpo {
        for inst in &f.blocks[b.index()].insts {
            if track_base_off {
                match *inst {
                    Inst::Bitcast { dst, dst_ty: Ty::Ptr | Ty::I64, src }
                        if matches!(f.val_ty(src), Ty::Ptr | Ty::I64) =>
                    {
                        bc_src[dst.index()] = strip_bc(src, &bc_src);
                    }
                    Inst::IntBinImm {
                        dst,
                        ty: Ty::Ptr | Ty::I64,
                        op: op @ (IntBinOp::Add | IntBinOp::Sub),
                        lhs,
                        imm,
                    } => {
                        let delta =
                            if op == IntBinOp::Add { Some(imm as i64) } else { (imm as i64).checked_neg() };
                        if let Some(d) = delta
                            && (-4096..=4096).contains(&d)
                        {
                            let l = strip_bc(lhs, &bc_src);
                            if let Some((root, d0)) = base_off[l.index()] {
                                let sum = d0 + d;
                                if (-4096..=4096).contains(&sum) {
                                    base_off[dst.index()] = Some((root, sum));
                                }
                            } else {
                                base_off[dst.index()] = Some((l, d));
                            }
                        }
                    }
                    _ => {}
                }
            }
            if has_int_eq_branch {
                match *inst {
                    Inst::Const { dst, ty, val } if is_int_eq_ty(ty) => {
                        const_val[dst.index()] = Some(val & ty.mask_u64());
                    }
                    Inst::ICmp { dst, ty, op, lhs, rhs } if is_int_eq_ty(ty) => {
                        icmp_def[dst.index()] = Some((ty, op, lhs, rhs));
                    }
                    Inst::ICmpImm { dst, ty, op, lhs, imm } if is_int_eq_ty(ty) => {
                        icmp_imm_def[dst.index()] = Some((ty, op, lhs, imm & ty.mask_u64()));
                    }
                    Inst::IntBinImm { dst, ty, op: IntBinOp::Xor, lhs, imm } if is_int_eq_ty(ty) => {
                        xor_imm_def[dst.index()] = Some((ty, lhs, imm & ty.mask_u64()));
                    }
                    Inst::ZExt { dst, dst_ty, src_ty, src } if is_int_eq_ty(dst_ty) && is_int_eq_ty(src_ty) => {
                        zext_src[dst.index()] = Some(src);
                    }
                    Inst::Select { dst, ty, cond, tval, fval } if is_int_eq_ty(ty) => {
                        if let Some(k) = const_val[fval.index()] {
                            select_const_def[dst.index()] = Some((ty, cond, tval, k));
                        }
                    }
                    _ => {}
                }
            }
            if has_bool_branch {
                match *inst {
                    Inst::ICmp { dst, .. } | Inst::ICmpImm { dst, .. } | Inst::FCmp { dst, .. } => {
                        is_bool01[dst.index()] = true;
                    }
                    Inst::IntOvf { dst_ovf, .. } if dst_ovf.is_valid() => {
                        is_bool01[dst_ovf.index()] = true;
                    }
                    Inst::ZExt { dst, src, .. } if is_bool01[src.index()] => {
                        is_bool01[dst.index()] = true;
                    }
                    Inst::Select { dst, cond, tval, fval, .. }
                        if dst.is_valid() && cond.is_valid() && tval.is_valid() && fval.is_valid() =>
                    {
                        select_by_cond.entry(cond).or_default().push((dst, tval, fval));
                    }
                    _ => {}
                }
            }
        }
    }

    let is_proven_nonnull = |v: Val, active: &FxSet<(Val, i64)>, bc: &[Val], bo: &[Option<(Val, i64)>]| -> bool {
        let p = strip_bc(v, bc);
        if active.contains(&(p, 0)) {
            return true;
        }
        if let Some((root, d)) = bo[p.index()]
            && active.contains(&(root, d))
        {
            return true;
        }
        false
    };

    let mut active: FxSet<(Val, i64)> = FxSet::default();
    let mut undo: Vec<(Val, i64)> = Vec::new();
    let push_nn = |key: (Val, i64), active: &mut FxSet<(Val, i64)>, undo: &mut Vec<(Val, i64)>| {
        if active.insert(key) {
            undo.push(key);
        }
    };

    // Scoped integer-equality map (`from -> to`), plus niche-discriminant `Select` equivalence records.
    let mut eq_map: FxMap<Val, Val> = FxMap::default();
    let mut eq_undo: Vec<(Val, Option<Val>)> = Vec::new();
    let mut bool_known: FxMap<Val, bool> = FxMap::default();
    let mut bool_undo: Vec<(Val, Option<bool>)> = Vec::new();
    // `(cond_b, raw_b, fallback_k, canon_d1)` when `Select(cond_a, raw_a, K) == Select(cond_b, raw_b, K)` (`canon_d1`).
    let mut sel_xor_eqs: Vec<(Val, Val, u64, Val)> = Vec::new();
    // `(raw_a_narrow, raw_b_narrow, max_m, fallback_k, canon_d1)` for `ULe(raw, max_m)` niche pairs.
    let mut niche_pairs: Vec<(Val, Val, u64, u64, Val)> = Vec::new();

    let resolve_eq = |mut v: Val, eq: &FxMap<Val, Val>| -> Val {
        for _ in 0..16 {
            if let Some(&next) = eq.get(&v)
                && next != v
            {
                v = next;
            } else {
                break;
            }
        }
        v
    };
    let push_eq = |from: Val,
                   to: Val,
                   val_ty: &[Ty],
                   eq: &mut FxMap<Val, Val>,
                   undo: &mut Vec<(Val, Option<Val>)>| {
        let f_v = resolve_eq(from, eq);
        let t_v = resolve_eq(to, eq);
        if f_v != t_v && val_ty[f_v.index()] == val_ty[t_v.index()] {
            let prev = eq.insert(f_v, t_v);
            undo.push((f_v, prev));
        }
    };

    enum Step {
        Enter(BlockId),
        Leave(usize, usize, usize, usize, usize),
    }

    let mut stack: Vec<Step> = Vec::with_capacity(nb * 2);
    stack.push(Step::Enter(BlockId(0)));
    let mut changed = false;

    while let Some(step) = stack.pop() {
        match step {
            Step::Leave(nn_mark, eq_mark, bool_mark, sel_mark, niche_mark) => {
                while undo.len() > nn_mark {
                    let k = undo.pop().unwrap();
                    active.remove(&k);
                }
                while eq_undo.len() > eq_mark {
                    let (k, prev) = eq_undo.pop().unwrap();
                    if let Some(old) = prev {
                        eq_map.insert(k, old);
                    } else {
                        eq_map.remove(&k);
                    }
                }
                while bool_undo.len() > bool_mark {
                    let (k, prev) = bool_undo.pop().unwrap();
                    if let Some(old) = prev {
                        bool_known.insert(k, old);
                    } else {
                        bool_known.remove(&k);
                    }
                }
                sel_xor_eqs.truncate(sel_mark);
                niche_pairs.truncate(niche_mark);
            }
            Step::Enter(b) => {
                let bi = b.index();
                let nn_mark = undo.len();
                let eq_mark = eq_undo.len();
                let bool_mark = bool_undo.len();
                let sel_mark = sel_xor_eqs.len();
                let niche_mark = niche_pairs.len();
                stack.push(Step::Leave(nn_mark, eq_mark, bool_mark, sel_mark, niche_mark));

                // Sole-predecessor branch edge facts (`preds[b] == [p]`):
                // Soundness: entry block `bb0` always has the implicit function-entry edge (not in `preds[0]`),
                // so a loop backedge `p -> bb0` NEVER dominates `bb0` (`tokio::runtime::task::id::Id::next`!).
                if bi != 0 && preds[bi].len() == 1 && preds[bi][0] != b {
                    let p = preds[bi][0];
                    if has_zero_check
                        && let Terminator::BrICmpImm {
                            ty: Ty::Ptr | Ty::I64,
                            op,
                            lhs,
                            imm: 0,
                            then_bb,
                            else_bb,
                        } = f.blocks[p.index()].term
                        && then_bb != else_bb
                        && ((op == ICmpOp::Ne && then_bb == b) || (op == ICmpOp::Eq && else_bb == b))
                    {
                        let lp = strip_bc(lhs, &bc_src);
                        push_nn((lp, 0), &mut active, &mut undo);
                        if let Some((root, d)) = base_off[lp.index()] {
                            push_nn((root, d), &mut active, &mut undo);
                        }
                    }

                    if has_bool_branch {
                        let bool_edge: Option<(Val, bool)> = match f.blocks[p.index()].term {
                            Terminator::BrIf { cond, then_bb, else_bb } if then_bb != else_bb => {
                                Some((cond, then_bb == b))
                            }
                            Terminator::BrICmpImm {
                                ty,
                                op: op @ (ICmpOp::Eq | ICmpOp::Ne),
                                lhs,
                                imm: 0,
                                then_bb,
                                else_bb,
                            } if (is_int_eq_ty(ty) || ty == Ty::Ptr)
                                && f.val_ty[lhs.index()] == ty
                                && then_bb != else_bb =>
                            {
                                let is_zero = (op == ICmpOp::Eq && then_bb == b) || (op == ICmpOp::Ne && else_bb == b);
                                Some((lhs, !is_zero))
                            }
                            Terminator::BrICmpImm {
                                ty,
                                op: op @ (ICmpOp::Eq | ICmpOp::Ne),
                                lhs,
                                imm: 1,
                                then_bb,
                                else_bb,
                            } if is_int_eq_ty(ty)
                                && f.val_ty[lhs.index()] == ty
                                && then_bb != else_bb
                                && is_bool01[lhs.index()] =>
                            {
                                let is_one = (op == ICmpOp::Eq && then_bb == b) || (op == ICmpOp::Ne && else_bb == b);
                                Some((lhs, is_one))
                            }
                            _ => None,
                        };
                        if let Some((raw_cond, known_true)) = bool_edge {
                            let cond = resolve_eq(raw_cond, &eq_map);
                            let prev = bool_known.insert(cond, known_true);
                            bool_undo.push((cond, prev));
                            if let Some(sels) = select_by_cond.get(&cond) {
                                for &(sdst, tval, fval) in sels {
                                    let chosen = if known_true { tval } else { fval };
                                    push_eq(sdst, chosen, &f.val_ty, &mut eq_map, &mut eq_undo);
                                }
                            }
                        }
                    }

                    if has_int_eq_branch {
                        let eq_edge: Option<(Ty, Val, Val)> = match f.blocks[p.index()].term {
                            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb }
                                if is_int_eq_ty(ty)
                                    && then_bb != else_bb
                                    && ((op == ICmpOp::Eq && then_bb == b) || (op == ICmpOp::Ne && else_bb == b)) =>
                            {
                                Some((ty, lhs, rhs))
                            }
                            Terminator::BrIf { cond, then_bb, else_bb } if then_bb != else_bb => {
                                if let Some((ty, op, lhs, rhs)) = icmp_def[cond.index()]
                                    && ((op == ICmpOp::Eq && then_bb == b) || (op == ICmpOp::Ne && else_bb == b))
                                {
                                    Some((ty, lhs, rhs))
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        if let Some((_ty, raw_lhs, raw_rhs)) = eq_edge {
                            let lhs = resolve_eq(raw_lhs, &eq_map);
                            let rhs = resolve_eq(raw_rhs, &eq_map);
                            if lhs != rhs && f.val_ty[lhs.index()] == f.val_ty[rhs.index()] {
                                push_eq(rhs, lhs, &f.val_ty, &mut eq_map, &mut eq_undo);
                                // Check niche-discriminant `Select(c_a, raw_a, K) == Select(c_b, raw_b, K)` pattern!
                                if let (
                                    Some((sty1, c_a, raw_a, k_a)),
                                    Some((sty2, c_b, raw_b, k_b)),
                                ) = (select_const_def[lhs.index()], select_const_def[rhs.index()])
                                    && sty1 == sty2
                                    && k_a == k_b
                                {
                                    sel_xor_eqs.push((c_b, raw_b, k_a, lhs));
                                    sel_xor_eqs.push((c_a, raw_a, k_a, lhs));
                                    if let (
                                        Some((rty1, ICmpOp::ULe, r_a, max_a)),
                                        Some((rty2, ICmpOp::ULe, r_b, max_b)),
                                    ) = (icmp_imm_def[c_a.index()], icmp_imm_def[c_b.index()])
                                        && rty1 == rty2
                                        && max_a == max_b
                                    {
                                        let a_unw = zext_src[raw_a.index()].unwrap_or(raw_a);
                                        let b_unw = zext_src[raw_b.index()].unwrap_or(raw_b);
                                        let ra_unw = zext_src[r_a.index()].unwrap_or(r_a);
                                        let rb_unw = zext_src[r_b.index()].unwrap_or(r_b);
                                        if a_unw == ra_unw && b_unw == rb_unw {
                                            niche_pairs.push((raw_a, raw_b, max_a, k_a, lhs));
                                            if a_unw != raw_a || b_unw != raw_b {
                                                niche_pairs.push((a_unw, b_unw, max_a, k_a, lhs));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Remap `Phi` args in `b` using active dominated equalities (every pred of `b` is dominated by the
                // sole-pred equality guard!).
                if !eq_map.is_empty() {
                    for phi in &mut f.blocks[bi].phis {
                        for (_, v) in &mut phi.args {
                            let r = resolve_eq(*v, &eq_map);
                            if r != *v {
                                *v = r;
                                changed = true;
                            }
                        }
                    }
                }

                // Local niche-pair `Or(Xor(raw_a, k), Xor(raw_b, k))` records within block `b` for terminator rewrite.
                let mut local_niche_or: Vec<(Val, Val, u64)> = Vec::new();

                for inst in &mut f.blocks[bi].insts {
                    if !eq_map.is_empty() {
                        inst.remap_uses(|v| {
                            let r = resolve_eq(*v, &eq_map);
                            if r != *v {
                                *v = r;
                                changed = true;
                            }
                        });
                    }

                    if has_zero_check {
                        match *inst {
                            Inst::ICmpImm {
                                dst,
                                ty: Ty::Ptr | Ty::I64,
                                op: op @ (ICmpOp::Eq | ICmpOp::Ne),
                                lhs,
                                imm: 0,
                            } if is_proven_nonnull(lhs, &active, &bc_src, &base_off) => {
                                let dty = f.val_ty[dst.index()];
                                *inst = Inst::Const { dst, ty: dty, val: u64::from(op == ICmpOp::Ne) };
                                changed = true;
                                continue;
                            }
                            Inst::Load { ptr, off, .. }
                            | Inst::Store { ptr, off, .. }
                            | Inst::VecLoad { ptr, off, .. }
                            | Inst::VecStore { ptr, off, .. } => {
                                let o = off as i64;
                                if (-4096..=4096).contains(&o) {
                                    let p = strip_bc(ptr, &bc_src);
                                    push_nn((p, 0), &mut active, &mut undo);
                                    if o != 0 {
                                        push_nn((p, o), &mut active, &mut undo);
                                    }
                                    if let Some((root, d)) = base_off[p.index()] {
                                        let tot = d + o;
                                        if (-4096..=4096).contains(&tot) {
                                            push_nn((root, tot), &mut active, &mut undo);
                                            push_nn((root, 0), &mut active, &mut undo);
                                        }
                                    }
                                }
                            }
                            Inst::AtomicLoad { ptr, .. }
                            | Inst::AtomicStore { ptr, .. }
                            | Inst::AtomicRmw { ptr, .. }
                            | Inst::AtomicCas { ptr, .. } => {
                                let p = strip_bc(ptr, &bc_src);
                                push_nn((p, 0), &mut active, &mut undo);
                                if let Some((root, d)) = base_off[p.index()] {
                                    push_nn((root, d), &mut active, &mut undo);
                                    push_nn((root, 0), &mut active, &mut undo);
                                }
                            }
                            _ => {}
                        }
                    }

                    if has_int_eq_branch && !eq_map.is_empty() {
                        match *inst {
                            // `Select(c_a|c_b, raw_a|raw_b, K)` where `Select(c_a, raw_a, K) == Select(c_b, raw_b, K) == d1` -> `d1`,
                            // AND `Select(c_a|c_b, raw_a|raw_b ^ K, 0)` -> `d1 ^ K`!
                            Inst::Select { dst, ty, cond, tval, fval }
                                if !sel_xor_eqs.is_empty() && is_int_eq_ty(ty) =>
                            {
                                if let Some(fk) = const_val[fval.index()] {
                                    if fk == 0
                                        && let Some((xty, xbase, xk)) = xor_imm_def[tval.index()]
                                        && xty == ty
                                        && let Some(&(_, _, _, d1)) = sel_xor_eqs.iter().find(|&&(cb, rb, k, d1)| {
                                            cb == cond && rb == xbase && k == xk && f.val_ty[d1.index()] == ty
                                        })
                                    {
                                        *inst = Inst::IntBinImm { dst, ty, op: IntBinOp::Xor, lhs: d1, imm: xk };
                                        xor_imm_def[dst.index()] = Some((ty, d1, xk));
                                        changed = true;
                                    } else if let Some(&(_, _, _, d1)) = sel_xor_eqs.iter().find(|&&(cb, rb, k, d1)| {
                                        cb == cond && rb == tval && k == fk && f.val_ty[d1.index()] == ty
                                    }) {
                                        push_eq(dst, d1, &f.val_ty, &mut eq_map, &mut eq_undo);
                                        changed = true;
                                    }
                                }
                            }
                            // `(x ^ k1) ^ k2` -> `x ^ (k1 ^ k2)` (or `x` when `k1 == k2`)!
                            Inst::IntBinImm { dst, ty, op: IntBinOp::Xor, lhs, imm } if is_int_eq_ty(ty) => {
                                let imm_m = imm & ty.mask_u64();
                                if let Some((xty, xbase, k1)) = xor_imm_def[lhs.index()]
                                    && xty == ty
                                {
                                    let comb = (k1 ^ imm_m) & ty.mask_u64();
                                    if comb == 0 {
                                        push_eq(dst, xbase, &f.val_ty, &mut eq_map, &mut eq_undo);
                                        changed = true;
                                    } else {
                                        *inst = Inst::IntBinImm { dst, ty, op: IntBinOp::Xor, lhs: xbase, imm: comb };
                                        xor_imm_def[dst.index()] = Some((ty, xbase, comb));
                                        changed = true;
                                    }
                                } else {
                                    xor_imm_def[dst.index()] = Some((ty, lhs, imm_m));
                                }
                            }
                            Inst::ICmpImm { dst, ty, op, lhs, imm } if is_int_eq_ty(ty) => {
                                icmp_imm_def[dst.index()] = Some((ty, op, lhs, imm & ty.mask_u64()));
                            }
                            Inst::IntBin { dst, ty, op: op @ (IntBinOp::Or | IntBinOp::And), lhs, rhs }
                                if is_int_eq_ty(ty) =>
                            {
                                if lhs == rhs {
                                    push_eq(dst, lhs, &f.val_ty, &mut eq_map, &mut eq_undo);
                                    changed = true;
                                } else if xor_imm_def[lhs.index()].is_some()
                                    && xor_imm_def[lhs.index()] == xor_imm_def[rhs.index()]
                                {
                                    push_eq(dst, lhs, &f.val_ty, &mut eq_map, &mut eq_undo);
                                    changed = true;
                                } else if icmp_imm_def[lhs.index()].is_some()
                                    && icmp_imm_def[lhs.index()] == icmp_imm_def[rhs.index()]
                                {
                                    push_eq(dst, lhs, &f.val_ty, &mut eq_map, &mut eq_undo);
                                    changed = true;
                                } else if op == IntBinOp::Or
                                    && !niche_pairs.is_empty()
                                {
                                    // Unwrap `ZExt(Xor(x, k))` as well as direct `Xor(x, k)` for mixed `I32`/`I64` Arm 0
                                    // (`eor w10, w10, #2; eor x9, x11, #2; orr x9, x10, x9` in `TyKind::eq`!).
                                    let unwrap_xor = |v: Val| -> Option<(Val, u64)> {
                                        if let Some((_, xb, xk)) = xor_imm_def[v.index()] {
                                            return Some((xb, xk));
                                        }
                                        if let Some(zs) = zext_src[v.index()]
                                            && let Some((_, xb, xk)) = xor_imm_def[zs.index()]
                                        {
                                            return Some((xb, xk));
                                        }
                                        None
                                    };
                                    if let (Some((x1, k1)), Some((x2, k2))) = (unwrap_xor(lhs), unwrap_xor(rhs))
                                        && k1 == k2
                                        && let Some(&(_, _, _, _, d1)) = niche_pairs.iter().find(
                                            |&&(ra, rb, max_m, k_niche, d1)| {
                                                k1 <= max_m
                                                    && k1 != k_niche
                                                    && ((x1 == ra && x2 == rb)
                                                        || (x1 == rb && x2 == ra)
                                                        || ((x1 == ra || x1 == rb) && x2 == d1)
                                                        || ((x2 == ra || x2 == rb) && x1 == d1))
                                            },
                                        )
                                    {
                                        if f.val_ty[d1.index()] == ty {
                                            *inst = Inst::IntBinImm { dst, ty, op: IntBinOp::Xor, lhs: d1, imm: k1 };
                                            xor_imm_def[dst.index()] = Some((ty, d1, k1));
                                            changed = true;
                                        } else {
                                            local_niche_or.push((dst, d1, k1));
                                        }
                                    }
                                }
                            }
                            Inst::IntBin { dst, ty, op: IntBinOp::Xor | IntBinOp::Sub, lhs, rhs }
                                if is_int_eq_ty(ty) && lhs == rhs =>
                            {
                                *inst = Inst::Const { dst, ty, val: 0 };
                                const_val[dst.index()] = Some(0);
                                changed = true;
                            }
                            Inst::ICmp { dst, ty, op, lhs, rhs } if is_int_eq_ty(ty) && lhs == rhs => {
                                let res = matches!(
                                    op,
                                    ICmpOp::Eq | ICmpOp::SLe | ICmpOp::SGe | ICmpOp::ULe | ICmpOp::UGe
                                );
                                *inst = Inst::Const { dst, ty: Ty::I8, val: u64::from(res) };
                                const_val[dst.index()] = Some(u64::from(res));
                                changed = true;
                            }
                            Inst::ICmp { dst, ty: Ty::Ptr | Ty::I64, op: op @ (ICmpOp::Eq | ICmpOp::Ne), lhs, rhs }
                                if track_base_off =>
                            {
                                let (ls, rs) = (strip_bc(lhs, &bc_src), strip_bc(rhs, &bc_src));
                                let (b1, o1) = base_off[ls.index()].unwrap_or((ls, 0));
                                let (b2, o2) = base_off[rs.index()].unwrap_or((rs, 0));
                                if b1 == b2 {
                                    let res = if op == ICmpOp::Eq { o1 == o2 } else { o1 != o2 };
                                    *inst = Inst::Const { dst, ty: Ty::I8, val: u64::from(res) };
                                    const_val[dst.index()] = Some(u64::from(res));
                                    changed = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }

                if !eq_map.is_empty() {
                    f.blocks[bi].term.remap_uses(|v| {
                        let r = resolve_eq(*v, &eq_map);
                        if r != *v {
                            *v = r;
                            changed = true;
                        }
                    });
                }

                let mut term_folded = false;
                if track_base_off
                    && let Terminator::BrICmp {
                        ty: Ty::Ptr | Ty::I64,
                        op: op @ (ICmpOp::Eq | ICmpOp::Ne),
                        lhs,
                        rhs,
                        then_bb,
                        else_bb,
                    } = f.blocks[bi].term
                {
                    let (ls, rs) = (strip_bc(lhs, &bc_src), strip_bc(rhs, &bc_src));
                    let (b1, o1) = base_off[ls.index()].unwrap_or((ls, 0));
                    let (b2, o2) = base_off[rs.index()].unwrap_or((rs, 0));
                    if b1 == b2 {
                        let taken = if op == ICmpOp::Eq { o1 == o2 } else { o1 != o2 };
                        f.blocks[bi].term = Terminator::Jump(if taken { then_bb } else { else_bb });
                        changed = true;
                        term_folded = true;
                    }
                }
                if !term_folded && !bool_known.is_empty() {
                    match f.blocks[bi].term {
                        Terminator::BrIf { cond, then_bb, else_bb } => {
                            if let Some(&k) = bool_known.get(&cond) {
                                f.blocks[bi].term = Terminator::Jump(if k { then_bb } else { else_bb });
                                changed = true;
                                term_folded = true;
                            }
                        }
                        Terminator::BrICmpImm {
                            ty,
                            op: op @ (ICmpOp::Eq | ICmpOp::Ne),
                            lhs,
                            imm,
                            then_bb,
                            else_bb,
                        } if (is_int_eq_ty(ty) || ty == Ty::Ptr) && f.val_ty[lhs.index()] == ty => {
                            let mask = ty.mask_u64();
                            let imm_m = imm & mask;
                            if let Some(&k) = bool_known.get(&lhs) {
                                let taken = if !k {
                                    Some(if op == ICmpOp::Eq { imm_m == 0 } else { imm_m != 0 })
                                } else if imm_m == 0 {
                                    Some(op == ICmpOp::Ne)
                                } else if is_bool01[lhs.index()] {
                                    Some(if op == ICmpOp::Eq { imm_m == 1 } else { imm_m != 1 })
                                } else {
                                    None
                                };
                                if let Some(t) = taken {
                                    f.blocks[bi].term = Terminator::Jump(if t { then_bb } else { else_bb });
                                    changed = true;
                                    term_folded = true;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if !term_folded
                    && has_zero_check
                    && let Terminator::BrICmpImm {
                        ty: Ty::Ptr | Ty::I64,
                        op: op @ (ICmpOp::Eq | ICmpOp::Ne),
                        lhs,
                        imm: 0,
                        then_bb,
                        else_bb,
                    } = f.blocks[bi].term
                    && is_proven_nonnull(lhs, &active, &bc_src, &base_off)
                {
                    f.blocks[bi].term = Terminator::Jump(if op == ICmpOp::Ne { then_bb } else { else_bb });
                    changed = true;
                } else if !term_folded && has_int_eq_branch && !eq_map.is_empty() {
                    match f.blocks[bi].term {
                        Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb }
                            if is_int_eq_ty(ty) && lhs == rhs =>
                        {
                            let taken = matches!(
                                op,
                                ICmpOp::Eq | ICmpOp::SLe | ICmpOp::SGe | ICmpOp::ULe | ICmpOp::UGe
                            );
                            f.blocks[bi].term = Terminator::Jump(if taken { then_bb } else { else_bb });
                            changed = true;
                        }
                        Terminator::BrICmpImm { ty, op: op @ (ICmpOp::Eq | ICmpOp::Ne), lhs, imm: 0, then_bb, else_bb }
                            if is_int_eq_ty(ty) =>
                        {
                            if let Some((xty, xbase, xk)) = xor_imm_def[lhs.index()]
                                && xty == ty
                            {
                                f.blocks[bi].term =
                                    Terminator::BrICmpImm { ty, op, lhs: xbase, imm: xk, then_bb, else_bb };
                                changed = true;
                            } else if let Some(&(_, d1, k1)) = local_niche_or.iter().find(|&&(o, _, _)| o == lhs) {
                                let d1_ty = f.val_ty[d1.index()];
                                f.blocks[bi].term =
                                    Terminator::BrICmpImm { ty: d1_ty, op, lhs: d1, imm: k1, then_bb, else_bb };
                                changed = true;
                            }
                        }
                        Terminator::BrIf { cond, then_bb, else_bb } => {
                            if let Some((cty, cop, base, k)) = icmp_imm_def[cond.index()] {
                                f.blocks[bi].term =
                                    Terminator::BrICmpImm { ty: cty, op: cop, lhs: base, imm: k, then_bb, else_bb };
                                changed = true;
                            }
                        }
                        _ => {}
                    }
                }

                for &child in dom.children[bi].iter().rev() {
                    stack.push(Step::Enter(child));
                }
            }
        }
    }

    changed
}

/// Wave 125: Collapses linear `if x == k0 { ... } else if x == k1 { ... } ...` (`BrICmpImm(Eq|Ne)`) decision chains
/// with `>= 4` distinct cases on the same scalar value `x` into a single `Terminator::Switch` so `isel.rs` emits an
/// `O(1)` PC-relative jump table instead of `O(N)` sequential branches (`TyKind::eq`: `713 -> ~150` insns!).
fn fold_icmp_chain_to_switch(f: &mut SsaFn) -> bool {
    let nb = f.blocks.len();
    if nb < 5 {
        return false;
    }
    let eq_br_cnt = f
        .blocks
        .iter()
        .filter(|b| {
            matches!(
                b.term,
                Terminator::BrICmpImm { ty, op: ICmpOp::Eq | ICmpOp::Ne, then_bb, else_bb, .. }
                    if ty.is_scalar_gpr() && ty != Ty::I128 && then_bb != else_bb
            )
        })
        .count();
    if eq_br_cnt < 4 {
        return false;
    }

    let preds = f.preds();
    let is_lpad = collect_lpad_targets(f);
    let nv = f.val_ty.len();
    let mut def_blk = vec![u32::MAX; nv];
    for (bi, b) in f.blocks.iter().enumerate() {
        for phi in &b.phis {
            def_blk[phi.dst.index()] = bi as u32;
        }
        for inst in &b.insts {
            inst.for_each_def(|d| def_blk[d.index()] = bi as u32);
        }
    }
    let mut ext_uses = vec![0u32; nv];
    for (bi, b) in f.blocks.iter().enumerate() {
        let cur_b = bi as u32;
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                if v.is_valid() && def_blk[v.index()] != cur_b {
                    ext_uses[v.index()] = ext_uses[v.index()].saturating_add(1);
                }
            }
        }
        for inst in &b.insts {
            inst.for_each_use(|v| {
                if v.is_valid() && def_blk[v.index()] != cur_b {
                    ext_uses[v.index()] = ext_uses[v.index()].saturating_add(1);
                }
            });
        }
        b.term.for_each_use(|v| {
            if v.is_valid() && def_blk[v.index()] != cur_b {
                ext_uses[v.index()] = ext_uses[v.index()].saturating_add(1);
            }
        });
    }

    let is_pure_dead_chain_blk = |bi: usize, f: &SsaFn, ext_uses: &[u32]| -> bool {
        let b = &f.blocks[bi];
        if !b.phis.is_empty() {
            return false;
        }
        for inst in &b.insts {
            if inst.has_side_effects()
                || matches!(
                    inst,
                    Inst::Load { .. }
                        | Inst::LoadIdx { .. }
                        | Inst::SlotLoad { .. }
                        | Inst::VecLoad { .. }
                        | Inst::AtomicLoad { .. }
                        | Inst::Param { .. }
                )
            {
                return false;
            }
            let mut has_ext = false;
            inst.for_each_def(|d| {
                if ext_uses[d.index()] != 0 {
                    has_ext = true;
                }
            });
            if has_ext {
                return false;
            }
        }
        true
    };

    let mut absorbed = vec![false; nb];
    let mut changed = false;

    for b0i in 0..nb {
        if absorbed[b0i] {
            continue;
        }
        let b0 = BlockId(b0i as u32);
        let Terminator::BrICmpImm { ty, op, lhs: val, imm: k0, then_bb, else_bb } = f.blocks[b0i].term else {
            continue;
        };
        if !ty.is_scalar_gpr() || ty == Ty::I128 || !matches!(op, ICmpOp::Eq | ICmpOp::Ne) || then_bb == else_bb {
            continue;
        }
        let mask = ty.mask_u64();
        let (eq0, mut cur) = if op == ICmpOp::Eq { (then_bb, else_bb) } else { (else_bb, then_bb) };

        let mut cases: Vec<(u64, BlockId)> = vec![(k0 & mask, eq0)];
        let mut seen_keys: FxSet<u64> = FxSet::default();
        seen_keys.insert(k0 & mask);
        let mut chain_blks: Vec<BlockId> = Vec::new();
        let mut chain_set: FxSet<BlockId> = FxSet::default();
        chain_set.insert(b0);
        let mut phi_targets: FxSet<BlockId> = FxSet::default();
        if !f.blocks[eq0.index()].phis.is_empty() {
            phi_targets.insert(eq0);
        }
        let mut phi_remaps: Vec<(BlockId, BlockId)> = Vec::new();
        let mut prev = b0;

        while chain_blks.len() < 256 {
            let ci = cur.index();
            if ci == 0 || absorbed[ci] || is_lpad[ci] || chain_set.contains(&cur) {
                break;
            }
            if preds[ci].len() != 1 || preds[ci][0] != prev {
                break;
            }
            if !is_pure_dead_chain_blk(ci, f, &ext_uses) {
                break;
            }
            match f.blocks[ci].term.clone() {
                Terminator::BrICmpImm {
                    ty: t2,
                    op: op2 @ (ICmpOp::Eq | ICmpOp::Ne),
                    lhs: v2,
                    imm: ki,
                    then_bb: tb,
                    else_bb: eb,
                } if t2 == ty && v2 == val && tb != eb => {
                    let (eq_i, ne_i) = if op2 == ICmpOp::Eq { (tb, eb) } else { (eb, tb) };
                    let key = ki & mask;
                    let is_dup = seen_keys.contains(&key);
                    if !is_dup && !f.blocks[eq_i.index()].phis.is_empty() {
                        if phi_targets.contains(&eq_i) || preds[eq_i.index()].contains(&b0) {
                            break;
                        }
                        phi_targets.insert(eq_i);
                        phi_remaps.push((eq_i, cur));
                    }
                    chain_set.insert(cur);
                    chain_blks.push(cur);
                    if !is_dup {
                        seen_keys.insert(key);
                        cases.push((key, eq_i));
                    }
                    prev = cur;
                    cur = ne_i;
                }
                Terminator::Switch { ty: t2, val: v2, default: sw_def, cases: sw_cases }
                    if t2 == ty && v2 == val =>
                {
                    let mut ok = true;
                    let mut local_targets: FxSet<BlockId> = FxSet::default();
                    let mut local_remaps: Vec<(BlockId, BlockId)> = Vec::new();
                    let check_t = |t: BlockId,
                                   phi_targets: &FxSet<BlockId>,
                                   local_targets: &mut FxSet<BlockId>,
                                   local_remaps: &mut Vec<(BlockId, BlockId)>|
                     -> bool {
                        if f.blocks[t.index()].phis.is_empty() {
                            return true;
                        }
                        if phi_targets.contains(&t) || local_targets.contains(&t) || preds[t.index()].contains(&b0) {
                            return false;
                        }
                        local_targets.insert(t);
                        local_remaps.push((t, cur));
                        true
                    };
                    if !check_t(sw_def, &phi_targets, &mut local_targets, &mut local_remaps) {
                        ok = false;
                    }
                    if ok {
                        for &(ck, cb) in &sw_cases {
                            if !seen_keys.contains(&(ck & mask))
                                && !check_t(cb, &phi_targets, &mut local_targets, &mut local_remaps)
                            {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if !ok {
                        break;
                    }
                    chain_set.insert(cur);
                    chain_blks.push(cur);
                    phi_targets.extend(local_targets);
                    phi_remaps.extend(local_remaps);
                    for (ck, cb) in sw_cases {
                        let key = ck & mask;
                        if seen_keys.insert(key) {
                            cases.push((key, cb));
                        }
                    }
                    prev = cur;
                    cur = sw_def;
                    break;
                }
                _ => break,
            }
        }

        // Check `default = cur` for Phi-edge collision with `b0` or any case arm.
        let mut default_bb = cur;
        if !chain_blks.is_empty() && !f.blocks[default_bb.index()].phis.is_empty() {
            if phi_targets.contains(&default_bb) || preds[default_bb.index()].contains(&b0) {
                // Roll back the last absorbed block so `default_bb` becomes that empty decision block (0 phis!).
                let last = chain_blks.pop().unwrap();
                cases.pop();
                phi_remaps.retain(|&(_, old_p)| old_p != last);
                default_bb = last;
            } else {
                phi_remaps.push((default_bb, prev));
            }
        }

        if cases.len() < 4 || chain_blks.is_empty() {
            continue;
        }

        f.blocks[b0i].term = Terminator::Switch { val, ty, default: default_bb, cases };
        for (target_bb, old_pred) in phi_remaps {
            for phi in &mut f.blocks[target_bb.index()].phis {
                for (p, _) in &mut phi.args {
                    if *p == old_pred {
                        *p = b0;
                    }
                }
            }
        }
        for cb in chain_blks {
            absorbed[cb.index()] = true;
            f.blocks[cb.index()].insts.clear();
            f.blocks[cb.index()].term = Terminator::Unreachable;
        }
        changed = true;
    }

    if changed {
        compact_unreachable_blocks(f);
    }
    changed
}

/// Wave 126 (`#3611` / `#3560` #7): Deduplicates structurally identical leaf `Switch` arm bodies (both 1-block `Ret` /
/// `Jump` arms AND 2-block `BrICmp -> (Ret, Ret)` `#[derive(PartialEq)]` arms!), collapsing `TyKind::eq`'s 15+
/// byte-identical variant bodies (`524 -> ~160` insns!) and shrinking `__text` I-cache footprint across `rustc-main`.
fn dedup_switch_arms(f: &mut SsaFn) -> bool {
    let has_big_switch = f
        .blocks
        .iter()
        .any(|b| matches!(&b.term, Terminator::Switch { cases, .. } if cases.len() >= 4));
    if !has_big_switch {
        return false;
    }

    let is_lpad = collect_lpad_targets(f);
    let nv = f.val_ty.len();
    let mut def_blk = vec![u32::MAX; nv];
    for (bi, b) in f.blocks.iter().enumerate() {
        for phi in &b.phis {
            def_blk[phi.dst.index()] = bi as u32;
        }
        for inst in &b.insts {
            inst.for_each_def(|d| def_blk[d.index()] = bi as u32);
        }
    }
    let mut ext_uses = vec![0u32; nv];
    for (bi, b) in f.blocks.iter().enumerate() {
        let cur_b = bi as u32;
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                if v.is_valid() && def_blk[v.index()] != cur_b {
                    ext_uses[v.index()] = ext_uses[v.index()].saturating_add(1);
                }
            }
        }
        for inst in &b.insts {
            inst.for_each_use(|v| {
                if v.is_valid() && def_blk[v.index()] != cur_b {
                    ext_uses[v.index()] = ext_uses[v.index()].saturating_add(1);
                }
            });
        }
        b.term.for_each_use(|v| {
            if v.is_valid() && def_blk[v.index()] != cur_b {
                ext_uses[v.index()] = ext_uses[v.index()].saturating_add(1);
            }
        });
    }

    let norm_ty = |ty: Ty| -> Ty {
        if ty == Ty::Ptr { Ty::I64 } else { ty }
    };

    let mut const_map: Vec<Option<(u8, u64)>> = vec![None; nv];
    for b in &f.blocks {
        for inst in &b.insts {
            if let Inst::Const { dst, ty, val } = *inst {
                const_map[dst.index()] = Some((norm_ty(ty) as u8, val));
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    enum NormVal {
        Local(u16),
        Const(u8, u64),
        Ext(u32),
    }

    #[derive(Clone, PartialEq, Eq, Hash)]
    enum NormInst {
        Load(Ty, NormVal, i32),
        LoadIdx(Ty, NormVal, NormVal, u8),
        ICmp(Ty, ICmpOp, NormVal, NormVal),
        ICmpImm(Ty, ICmpOp, NormVal, u64),
        IntBin(Ty, IntBinOp, NormVal, NormVal),
        IntBinImm(Ty, IntBinOp, NormVal, u64),
        IntUn(Ty, IntUnOp, NormVal),
        ZExt(Ty, Ty, NormVal),
        SExt(Ty, Ty, NormVal),
        Trunc(Ty, Ty, NormVal),
        Bitcast(Ty, NormVal),
        Select(Ty, NormVal, NormVal, NormVal),
    }

    #[derive(Clone, PartialEq, Eq, Hash)]
    enum LeafTermSig {
        Ret(Vec<(AbiReg, Ty, NormVal)>),
        Jump(u32, Vec<NormVal>),
    }

    #[derive(Clone, PartialEq, Eq, Hash)]
    struct LeafBlockSig {
        insts: Vec<NormInst>,
        term: LeafTermSig,
    }

    #[derive(Clone, PartialEq, Eq, Hash)]
    enum EdgeTargetSig {
        Leaf(LeafBlockSig),
        ToPhiBlock(u32, Vec<NormVal>),
        SubArm(Box<ArmSig>),
    }

    #[derive(Clone, PartialEq, Eq, Hash)]
    enum ArmSig {
        Leaf(LeafBlockSig),
        BrIf {
            head_insts: Vec<NormInst>,
            cond: NormVal,
            then_sig: EdgeTargetSig,
            else_sig: EdgeTargetSig,
        },
        BrICmp {
            head_insts: Vec<NormInst>,
            ty: Ty,
            op: ICmpOp,
            lhs: NormVal,
            rhs: NormVal,
            then_sig: EdgeTargetSig,
            else_sig: EdgeTargetSig,
        },
        BrICmpImm {
            head_insts: Vec<NormInst>,
            ty: Ty,
            op: ICmpOp,
            lhs: NormVal,
            imm: u64,
            then_sig: EdgeTargetSig,
            else_sig: EdgeTargetSig,
        },
    }

    let norm_val = |v: Val, locals: &FxMap<Val, NormVal>| -> NormVal {
        if let Some(&nv) = locals.get(&v) {
            nv
        } else if let Some((cty, cval)) = const_map[v.index()] {
            NormVal::Const(cty, cval)
        } else {
            NormVal::Ext(v.0)
        }
    };

    // Collect normalized phi arguments passed along edge `from_bb -> succ_bb`, returning `None` if any phi
    // lacks an entry for `from_bb` (should never happen in valid SSA).
    let encode_succ_phis = |from_bb: BlockId, succ_bb: BlockId, f: &SsaFn, locals: &FxMap<Val, NormVal>| -> Option<Vec<NormVal>> {
        let sb = &f.blocks[succ_bb.index()];
        let mut out = Vec::with_capacity(sb.phis.len());
        for phi in &sb.phis {
            let v = phi.args.iter().find_map(|&(p, v)| (p == from_bb).then_some(v))?;
            out.push(norm_val(v, locals));
        }
        Some(out)
    };

    let encode_insts = |b: &Block,
                        bb: BlockId,
                        phi_succ: Option<BlockId>,
                        f: &SsaFn,
                        locals: &mut FxMap<Val, NormVal>,
                        next_local: &mut u16,
                        check_ext: bool|
     -> Option<Vec<NormInst>> {
        if b.insts.len() > 16 {
            return None;
        }
        let mut out = Vec::with_capacity(b.insts.len());
        for inst in &b.insts {
            let (dst, alias_opt, ni_opt) = match *inst {
                Inst::Const { dst, ty, val } => (dst, Some(NormVal::Const(norm_ty(ty) as u8, val)), None),
                Inst::Copy { dst, src, .. } => (dst, Some(norm_val(src, locals)), None),
                Inst::Bitcast { dst, dst_ty, src }
                    if norm_ty(dst_ty) == norm_ty(f.val_ty[src.index()]) =>
                {
                    (dst, Some(norm_val(src, locals)), None)
                }
                Inst::Bitcast { dst, dst_ty, src } => {
                    (dst, None, Some(NormInst::Bitcast(norm_ty(dst_ty), norm_val(src, locals))))
                }
                Inst::Load { dst, ty, ptr, off } => {
                    (dst, None, Some(NormInst::Load(norm_ty(ty), norm_val(ptr, locals), off)))
                }
                Inst::LoadIdx { dst, ty, base, idx, scale } => (
                    dst,
                    None,
                    Some(NormInst::LoadIdx(norm_ty(ty), norm_val(base, locals), norm_val(idx, locals), scale)),
                ),
                Inst::ICmp { dst, ty, op, lhs, rhs } => {
                    let (mut nl, mut nr) = (norm_val(lhs, locals), norm_val(rhs, locals));
                    if matches!(op, ICmpOp::Eq | ICmpOp::Ne) && nl > nr {
                        std::mem::swap(&mut nl, &mut nr);
                    }
                    (dst, None, Some(NormInst::ICmp(norm_ty(ty), op, nl, nr)))
                }
                Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                    (dst, None, Some(NormInst::ICmpImm(norm_ty(ty), op, norm_val(lhs, locals), imm)))
                }
                Inst::IntBin { dst, ty, op, lhs, rhs } => (
                    dst,
                    None,
                    Some(NormInst::IntBin(norm_ty(ty), op, norm_val(lhs, locals), norm_val(rhs, locals))),
                ),
                Inst::IntBinImm { dst, ty, op, lhs, imm } => (
                    dst,
                    None,
                    Some(NormInst::IntBinImm(norm_ty(ty), op, norm_val(lhs, locals), imm)),
                ),
                Inst::IntUn { dst, ty, op, src } => {
                    (dst, None, Some(NormInst::IntUn(norm_ty(ty), op, norm_val(src, locals))))
                }
                Inst::ZExt { dst, dst_ty, src_ty, src } => {
                    (dst, None, Some(NormInst::ZExt(norm_ty(dst_ty), norm_ty(src_ty), norm_val(src, locals))))
                }
                Inst::SExt { dst, dst_ty, src_ty, src } => {
                    (dst, None, Some(NormInst::SExt(norm_ty(dst_ty), norm_ty(src_ty), norm_val(src, locals))))
                }
                Inst::Trunc { dst, dst_ty, src_ty, src } => {
                    (dst, None, Some(NormInst::Trunc(norm_ty(dst_ty), norm_ty(src_ty), norm_val(src, locals))))
                }
                Inst::Select { dst, ty, cond, tval, fval } => (
                    dst,
                    None,
                    Some(NormInst::Select(
                        norm_ty(ty),
                        norm_val(cond, locals),
                        norm_val(tval, locals),
                        norm_val(fval, locals),
                    )),
                ),
                _ => return None,
            };
            if check_ext && ext_uses[dst.index()] != 0 {
                // Allow a local def to feed ONLY phi incoming edges `(bb, dst)` in `phi_succ`!
                let allowed = phi_succ.map_or(0u32, |sb| {
                    f.blocks[sb.index()]
                        .phis
                        .iter()
                        .flat_map(|phi| phi.args.iter())
                        .filter(|&&(p, v)| p == bb && v == dst)
                        .count() as u32
                });
                if ext_uses[dst.index()] != allowed {
                    return None;
                }
            }
            if let Some(alias) = alias_opt {
                locals.insert(dst, alias);
            } else if let Some(ni) = ni_opt {
                let id = *next_local;
                *next_local += 1;
                locals.insert(dst, NormVal::Local(id));
                out.push(ni);
            }
        }
        Some(out)
    };

    let encode_leaf = |bb: BlockId, f: &SsaFn, base_locals: &FxMap<Val, NormVal>, base_next: u16| -> Option<LeafBlockSig> {
        let bi = bb.index();
        if bi == 0 || is_lpad[bi] || !f.blocks[bi].phis.is_empty() {
            return None;
        }
        let b = &f.blocks[bi];
        let phi_succ = match b.term {
            Terminator::Jump(succ) if succ != bb => Some(succ),
            _ => None,
        };
        let mut locals = base_locals.clone();
        let mut next_local = base_next;
        let insts = encode_insts(b, bb, phi_succ, f, &mut locals, &mut next_local, true)?;
        let term = match &b.term {
            Terminator::Ret(rets) => {
                let mut nr = Vec::with_capacity(rets.len());
                for &(reg, ty, v) in rets {
                    nr.push((reg, norm_ty(ty), norm_val(v, &locals)));
                }
                LeafTermSig::Ret(nr)
            }
            Terminator::Jump(succ) if *succ != bb => {
                let phi_args = encode_succ_phis(bb, *succ, f, &locals)?;
                LeafTermSig::Jump(succ.0, phi_args)
            }
            _ => return None,
        };
        Some(LeafBlockSig { insts, term })
    };

    let head_defs_contained = |b: &Block, bb: BlockId, then_bb: BlockId, else_bb: BlockId, f: &SsaFn| -> bool {
        for inst in &b.insts {
            let mut ok = true;
            inst.for_each_def(|d| {
                if ext_uses[d.index()] != 0 {
                    // Only allow external uses via `(bb, d)` phi edges into `then_bb`/`else_bb`!
                    let mut allowed = 0u32;
                    for sb in [then_bb, else_bb] {
                        for phi in &f.blocks[sb.index()].phis {
                            for &(p, v) in &phi.args {
                                if p == bb && v == d {
                                    allowed += 1;
                                }
                            }
                        }
                    }
                    if ext_uses[d.index()] != allowed {
                        ok = false;
                    }
                }
            });
            if !ok {
                return false;
            }
        }
        true
    };

    #[allow(clippy::too_many_arguments)]
    fn encode_edge_target_rec(
        from_bb: BlockId,
        target_bb: BlockId,
        f: &SsaFn,
        locals: &FxMap<Val, NormVal>,
        next_local: u16,
        depth: u8,
        encode_leaf: &dyn Fn(BlockId, &SsaFn, &FxMap<Val, NormVal>, u16) -> Option<LeafBlockSig>,
        encode_succ_phis: &dyn Fn(BlockId, BlockId, &SsaFn, &FxMap<Val, NormVal>) -> Option<Vec<NormVal>>,
        encode_arm_fn: &dyn Fn(BlockId, &SsaFn, u8) -> Option<ArmSig>,
    ) -> Option<EdgeTargetSig> {
        if !f.blocks[target_bb.index()].phis.is_empty() {
            let phi_args = encode_succ_phis(from_bb, target_bb, f, locals)?;
            return Some(EdgeTargetSig::ToPhiBlock(target_bb.0, phi_args));
        }
        if let Some(leaf) = encode_leaf(target_bb, f, locals, next_local) {
            // Normalize pure trampoline blocks (`[Const/Copy/Bitcast*], Jump(succ)`) to `ToPhiBlock(succ, phi_args)`
            // so `else_bb -> bb_false_trampoline -> bb_ret` matches a direct edge `else_bb -> bb_ret`!
            if leaf.insts.is_empty()
                && let LeafTermSig::Jump(succ_id, phi_args) = leaf.term
            {
                return Some(EdgeTargetSig::ToPhiBlock(succ_id, phi_args));
            }
            return Some(EdgeTargetSig::Leaf(leaf));
        }
        if depth > 0 && target_bb != from_bb {
            return encode_arm_fn(target_bb, f, depth - 1).map(|sub| EdgeTargetSig::SubArm(Box::new(sub)));
        }
        None
    }

    let encode_arm_ref = |bb: BlockId, f: &SsaFn, depth: u8, self_rec: &dyn Fn(BlockId, &SsaFn, u8) -> Option<ArmSig>| -> Option<ArmSig> {
        let bi = bb.index();
        if bi == 0 || is_lpad[bi] || !f.blocks[bi].phis.is_empty() {
            return None;
        }
        let b = &f.blocks[bi];
        match b.term {
            Terminator::Ret(_) | Terminator::Jump(_) => {
                let empty = FxMap::default();
                encode_leaf(bb, f, &empty, 0).map(ArmSig::Leaf)
            }
            Terminator::BrIf { cond, then_bb, else_bb } if then_bb != bb && else_bb != bb => {
                let mut locals = FxMap::default();
                let mut next_local = 0u16;
                let head_insts = encode_insts(b, bb, None, f, &mut locals, &mut next_local, false)?;
                if !head_defs_contained(b, bb, then_bb, else_bb, f) {
                    return None;
                }
                let then_sig = encode_edge_target_rec(bb, then_bb, f, &locals, next_local, depth, &encode_leaf, &encode_succ_phis, self_rec)?;
                let else_sig = encode_edge_target_rec(bb, else_bb, f, &locals, next_local, depth, &encode_leaf, &encode_succ_phis, self_rec)?;
                Some(ArmSig::BrIf { head_insts, cond: norm_val(cond, &locals), then_sig, else_sig })
            }
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } if then_bb != bb && else_bb != bb => {
                let mut locals = FxMap::default();
                let mut next_local = 0u16;
                let head_insts = encode_insts(b, bb, None, f, &mut locals, &mut next_local, false)?;
                if !head_defs_contained(b, bb, then_bb, else_bb, f) {
                    return None;
                }
                let mut then_sig = encode_edge_target_rec(bb, then_bb, f, &locals, next_local, depth, &encode_leaf, &encode_succ_phis, self_rec)?;
                let mut else_sig = encode_edge_target_rec(bb, else_bb, f, &locals, next_local, depth, &encode_leaf, &encode_succ_phis, self_rec)?;
                let mut norm_op = op;
                if norm_op == ICmpOp::Ne {
                    norm_op = ICmpOp::Eq;
                    std::mem::swap(&mut then_sig, &mut else_sig);
                }
                let (mut nl, mut nr) = (norm_val(lhs, &locals), norm_val(rhs, &locals));
                if norm_op == ICmpOp::Eq && nl > nr {
                    std::mem::swap(&mut nl, &mut nr);
                }
                Some(ArmSig::BrICmp {
                    head_insts,
                    ty: norm_ty(ty),
                    op: norm_op,
                    lhs: nl,
                    rhs: nr,
                    then_sig,
                    else_sig,
                })
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } if then_bb != bb && else_bb != bb => {
                let mut locals = FxMap::default();
                let mut next_local = 0u16;
                let head_insts = encode_insts(b, bb, None, f, &mut locals, &mut next_local, false)?;
                if !head_defs_contained(b, bb, then_bb, else_bb, f) {
                    return None;
                }
                let mut then_sig = encode_edge_target_rec(bb, then_bb, f, &locals, next_local, depth, &encode_leaf, &encode_succ_phis, self_rec)?;
                let mut else_sig = encode_edge_target_rec(bb, else_bb, f, &locals, next_local, depth, &encode_leaf, &encode_succ_phis, self_rec)?;
                let mut norm_op = op;
                if norm_op == ICmpOp::Ne {
                    norm_op = ICmpOp::Eq;
                    std::mem::swap(&mut then_sig, &mut else_sig);
                }
                Some(ArmSig::BrICmpImm {
                    head_insts,
                    ty: norm_ty(ty),
                    op: norm_op,
                    lhs: norm_val(lhs, &locals),
                    imm,
                    then_sig,
                    else_sig,
                })
            }
            _ => None,
        }
    };
    let encode_arm_d0 = |bb: BlockId, f: &SsaFn, _d: u8| -> Option<ArmSig> {
        encode_arm_ref(bb, f, 0, &|_, _, _| None)
    };
    let encode_arm = |bb: BlockId, f: &SsaFn| -> Option<ArmSig> {
        encode_arm_ref(bb, f, 1, &encode_arm_d0)
    };

    let mut changed = false;
    for bi in 0..f.blocks.len() {
        let Terminator::Switch { default, ref cases, .. } = f.blocks[bi].term else {
            continue;
        };
        if cases.len() < 4 {
            continue;
        }
        let mut seen: FxMap<ArmSig, BlockId> = FxMap::default();
        let mut remaps: FxMap<BlockId, BlockId> = FxMap::default();
        // Record `default` first if it qualifies so cases matching `default` collapse cleanly!
        let mut candidates: Vec<BlockId> = Vec::with_capacity(cases.len() + 1);
        candidates.push(default);
        for &(_, tb) in cases {
            candidates.push(tb);
        }
        for tb in candidates {
            if remaps.contains_key(&tb) {
                continue;
            }
            if let Some(sig) = encode_arm(tb, f) {
                if let Some(&canon) = seen.get(&sig) {
                    if canon != tb {
                        remaps.insert(tb, canon);
                    }
                } else {
                    seen.insert(sig, tb);
                }
            }
        }
        if !remaps.is_empty() {
            if let Terminator::Switch { default, cases, .. } = &mut f.blocks[bi].term {
                if let Some(&canon) = remaps.get(default) {
                    *default = canon;
                    changed = true;
                }
                for (_, tb) in cases.iter_mut() {
                    if let Some(&canon) = remaps.get(tb) {
                        *tb = canon;
                        changed = true;
                    }
                }
            }
        }
    }

    if changed {
        compact_unreachable_blocks(f);
    }
    changed
}

/// Wave 109 (`#2546` §4): Interprocedural Unsigned Value-Range `[lo..=hi]` + Known-Bits `(z0, o1)` domain.
///
/// Invariants for scalar integer/pointer types of width `bits` (`mask = ty.mask_u64()`):
/// - `lo <= hi <= mask`: every dynamic unsigned value `v & mask` satisfies `lo <= v <= hi`.
/// - `z0`: bit `i` is `1` iff bit `i` of `v` is guaranteed `0` (all bits above `ty.bits()` are guaranteed `0`).
/// - `o1`: bit `i` is `1` iff bit `i` of `v` is guaranteed `1` (`o1 & !mask == 0`).
/// - `z0 & o1 == 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IpBitsRange {
    lo: u64,
    hi: u64,
    z0: u64,
    o1: u64,
}

impl IpBitsRange {
    const OVERDEFINED: Self = Self { lo: 0, hi: u64::MAX, z0: 0, o1: 0 };

    #[inline]
    fn any(mask: u64) -> Self {
        Self { lo: 0, hi: mask, z0: !mask, o1: 0 }
    }

    #[inline]
    fn constant(c: u64, mask: u64) -> Self {
        let v = c & mask;
        Self { lo: v, hi: v, z0: !v, o1: v }
    }

    #[inline]
    fn nonnull(mask: u64) -> Self {
        Self::from_raw(1, mask, !mask, 0, mask)
    }

    #[inline]
    fn bool01() -> Self {
        Self { lo: 0, hi: 1, z0: !1u64, o1: 0 }
    }

    #[inline]
    fn from_raw(mut lo: u64, mut hi: u64, mut z0: u64, mut o1: u64, mask: u64) -> Self {
        z0 |= !mask;
        o1 &= mask;
        if (z0 & o1) != 0 {
            return Self::any(mask);
        }
        lo = lo.max(o1);
        hi = hi.min(!z0).min(mask);
        if lo > hi {
            return Self::any(mask);
        }
        let diff = lo ^ hi;
        if diff == 0 {
            o1 = lo;
            z0 = !lo;
        } else {
            let lz = diff.leading_zeros();
            if lz > 0 {
                let pm = !0u64 << (64 - lz);
                o1 |= lo & pm;
                z0 |= (!lo) & pm;
            }
        }
        if (z0 & o1) != 0 {
            return Self::any(mask);
        }
        Self { lo, hi, z0, o1 }
    }

    #[inline]
    fn is_overdefined(self, mask: u64) -> bool {
        self.lo == 0 && self.hi >= mask && (self.z0 & mask) == 0 && self.o1 == 0
    }

    #[inline]
    fn is_const(self) -> Option<u64> {
        (self.lo == self.hi).then_some(self.lo)
    }

    #[inline]
    fn is_nonnull(self) -> bool {
        self.lo >= 1 || self.o1 != 0
    }

    #[inline]
    fn is_bool01(self) -> bool {
        self.hi <= 1
    }

    #[inline]
    fn meet(self, other: Self, mask: u64) -> Self {
        Self::from_raw(self.lo.min(other.lo), self.hi.max(other.hi), self.z0 & other.z0, self.o1 & other.o1, mask)
    }

    #[inline]
    fn intersect(self, other: Self, mask: u64) -> Option<Self> {
        let z0 = self.z0 | other.z0 | !mask;
        let o1 = (self.o1 | other.o1) & mask;
        if (z0 & o1) != 0 {
            return None;
        }
        let lo = self.lo.max(other.lo).max(o1);
        let hi = self.hi.min(other.hi).min(!z0).min(mask);
        if lo > hi {
            return None;
        }
        Some(Self::from_raw(lo, hi, z0, o1, mask))
    }

    #[inline]
    fn truncate_to(self, ty: Ty) -> Self {
        if !ty.is_scalar_gpr() {
            return Self::OVERDEFINED;
        }
        let mask = ty.mask_u64();
        let z0 = (self.z0 & mask) | !mask;
        let o1 = self.o1 & mask;
        let (lo, hi) = if self.hi <= mask { (self.lo, self.hi) } else { (0, mask) };
        Self::from_raw(lo, hi, z0, o1, mask)
    }

    #[inline]
    fn zext_to(self, src_ty: Ty, dst_ty: Ty) -> Self {
        if !src_ty.is_scalar_gpr() || !dst_ty.is_scalar_gpr() {
            return Self::OVERDEFINED;
        }
        let sm = src_ty.mask_u64();
        let dm = dst_ty.mask_u64();
        let t = self.truncate_to(src_ty);
        Self::from_raw(t.lo, t.hi, (t.z0 & sm) | !sm, t.o1 & sm, dm)
    }

    #[inline]
    fn contains_const(self, c: u64, mask: u64) -> bool {
        let v = c & mask;
        v >= self.lo && v <= self.hi && (v & self.z0) == 0 && ((!v) & self.o1) == 0
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IpKind {
    Unreached,
    Global(GlobalKind),
    Int(IpBitsRange),
}

impl IpKind {
    #[inline]
    fn bits_range(self, mask: u64) -> IpBitsRange {
        match self {
            IpKind::Unreached => IpBitsRange::any(mask),
            IpKind::Global(_) => IpBitsRange::nonnull(mask),
            IpKind::Int(br) => IpBitsRange::from_raw(br.lo, br.hi, br.z0, br.o1, mask),
        }
    }

    #[inline]
    fn meet(self, other: Self, mask: u64) -> Self {
        match (self, other) {
            (IpKind::Unreached, x) | (x, IpKind::Unreached) => x,
            (IpKind::Global(a), IpKind::Global(b)) => {
                if a == b {
                    IpKind::Global(a)
                } else {
                    IpKind::Int(IpBitsRange::nonnull(mask))
                }
            }
            (a, b) => IpKind::Int(a.bits_range(mask).meet(b.bits_range(mask), mask)),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct IpSlot {
    kind: IpKind,
    min_bytes: u8,
}

impl IpSlot {
    const UNREACHED: Self = Self { kind: IpKind::Unreached, min_bytes: u8::MAX };
    const OVERDEFINED: Self = Self { kind: IpKind::Int(IpBitsRange::OVERDEFINED), min_bytes: 0 };

    #[inline]
    fn meet(self, other: Self) -> Self {
        if self.kind == IpKind::Unreached {
            return other;
        }
        if other.kind == IpKind::Unreached {
            return self;
        }
        let min_bytes = self.min_bytes.min(other.min_bytes);
        if min_bytes == 0 {
            return Self::OVERDEFINED;
        }
        let mask = match min_bytes {
            1 => 0xFFu64,
            2 => 0xFFFFu64,
            4 => 0xFFFF_FFFFu64,
            _ => u64::MAX,
        };
        Self { kind: self.kind.meet(other.kind, mask), min_bytes }
    }

    #[inline]
    fn for_ty(self, ty: Ty) -> Option<IpKind> {
        if !ty.is_scalar_gpr() || self.kind == IpKind::Unreached || (ty.bytes() as u8) > self.min_bytes {
            return None;
        }
        match self.kind {
            IpKind::Unreached => None,
            IpKind::Global(k) if ty == Ty::Ptr => Some(IpKind::Global(k)),
            IpKind::Global(_) => Some(IpKind::Int(IpBitsRange::nonnull(ty.mask_u64()))),
            IpKind::Int(br) => Some(IpKind::Int(br.truncate_to(ty))),
        }
    }
}

#[inline]
fn invert_icmp_op(op: ICmpOp) -> ICmpOp {
    match op {
        ICmpOp::Eq => ICmpOp::Ne,
        ICmpOp::Ne => ICmpOp::Eq,
        ICmpOp::ULt => ICmpOp::UGe,
        ICmpOp::ULe => ICmpOp::UGt,
        ICmpOp::UGt => ICmpOp::ULe,
        ICmpOp::UGe => ICmpOp::ULt,
        ICmpOp::SLt => ICmpOp::SGe,
        ICmpOp::SLe => ICmpOp::SGt,
        ICmpOp::SGt => ICmpOp::SLe,
        ICmpOp::SGe => ICmpOp::SLt,
    }
}

fn eval_icmp_ranges(ty: Ty, op: ICmpOp, a: IpBitsRange, b: IpBitsRange) -> Option<bool> {
    if !ty.is_scalar_gpr() {
        return None;
    }
    let a = a.truncate_to(ty);
    let b = b.truncate_to(ty);
    match op {
        ICmpOp::Eq => {
            if a.lo == a.hi && b.lo == b.hi {
                Some(a.lo == b.lo)
            } else if a.hi < b.lo || b.hi < a.lo || (a.o1 & b.z0) != 0 || (a.z0 & b.o1) != 0 {
                Some(false)
            } else {
                None
            }
        }
        ICmpOp::Ne => eval_icmp_ranges(ty, ICmpOp::Eq, a, b).map(|v| !v),
        ICmpOp::ULt => {
            if a.hi < b.lo {
                Some(true)
            } else if a.lo >= b.hi {
                Some(false)
            } else {
                None
            }
        }
        ICmpOp::ULe => {
            if a.hi <= b.lo {
                Some(true)
            } else if a.lo > b.hi {
                Some(false)
            } else {
                None
            }
        }
        ICmpOp::UGt => eval_icmp_ranges(ty, ICmpOp::ULt, b, a),
        ICmpOp::UGe => eval_icmp_ranges(ty, ICmpOp::ULe, b, a),
        ICmpOp::SLt | ICmpOp::SLe | ICmpOp::SGt | ICmpOp::SGe => {
            let sign_bit = 1u64 << (ty.bits() - 1);
            let a_pos = (a.z0 & sign_bit) != 0;
            let a_neg = (a.o1 & sign_bit) != 0;
            let b_pos = (b.z0 & sign_bit) != 0;
            let b_neg = (b.o1 & sign_bit) != 0;
            if (a_pos && b_pos) || (a_neg && b_neg) {
                let uop = match op {
                    ICmpOp::SLt => ICmpOp::ULt,
                    ICmpOp::SLe => ICmpOp::ULe,
                    ICmpOp::SGt => ICmpOp::UGt,
                    _ => ICmpOp::UGe,
                };
                eval_icmp_ranges(ty, uop, a, b)
            } else if a_neg && b_pos {
                Some(matches!(op, ICmpOp::SLt | ICmpOp::SLe))
            } else if a_pos && b_neg {
                Some(matches!(op, ICmpOp::SGt | ICmpOp::SGe))
            } else {
                None
            }
        }
    }
}

fn refine_by_icmp_imm(ty: Ty, op: ICmpOp, cur: IpBitsRange, imm: u64) -> Option<IpBitsRange> {
    if !ty.is_scalar_gpr() {
        return None;
    }
    let mask = ty.mask_u64();
    let sign_bit = 1u64 << (ty.bits() - 1);
    let c = imm & mask;
    let cur = cur.truncate_to(ty);
    let constraint = match op {
        ICmpOp::Eq => IpBitsRange::constant(c, mask),
        ICmpOp::Ne if c == 0 => IpBitsRange::nonnull(mask),
        ICmpOp::Ne if c == mask && mask > 0 => IpBitsRange::from_raw(0, mask - 1, !mask, 0, mask),
        ICmpOp::ULt => {
            if c == 0 {
                return None;
            }
            IpBitsRange::from_raw(0, c - 1, !mask, 0, mask)
        }
        ICmpOp::ULe => IpBitsRange::from_raw(0, c, !mask, 0, mask),
        ICmpOp::UGt => {
            if c >= mask {
                return None;
            }
            IpBitsRange::from_raw(c + 1, mask, !mask, 0, mask)
        }
        ICmpOp::UGe => IpBitsRange::from_raw(c, mask, !mask, 0, mask),
        ICmpOp::SLt if (c & sign_bit) == 0 && (cur.z0 & sign_bit) != 0 && c > 0 => {
            IpBitsRange::from_raw(0, c - 1, !mask, 0, mask)
        }
        ICmpOp::SLe if (c & sign_bit) == 0 && (cur.z0 & sign_bit) != 0 => {
            IpBitsRange::from_raw(0, c, !mask, 0, mask)
        }
        ICmpOp::SGe if c == 0 => IpBitsRange::from_raw(0, sign_bit - 1, sign_bit | !mask, 0, mask),
        ICmpOp::SGt if c == 0 && sign_bit > 1 => IpBitsRange::from_raw(1, sign_bit - 1, sign_bit | !mask, 0, mask),
        _ => return None,
    };
    cur.intersect(constraint, mask)
}

fn eval_int_bin_range(ty: Ty, op: IntBinOp, a: IpBitsRange, b: IpBitsRange) -> IpBitsRange {
    if !ty.is_scalar_gpr() {
        return IpBitsRange::OVERDEFINED;
    }
    let mask = ty.mask_u64();
    let bits = ty.bits();
    let a = a.truncate_to(ty);
    let b = b.truncate_to(ty);
    if let (Some(ca), Some(cb)) = (a.is_const(), b.is_const())
        && let Some(res) = fold_int_bin(ty, op, ca, cb)
    {
        return IpBitsRange::constant(res, mask);
    }
    match op {
        IntBinOp::And => {
            let z0 = a.z0 | b.z0 | !mask;
            let o1 = (a.o1 & b.o1) & mask;
            let hi = a.hi.min(b.hi).min(!z0);
            IpBitsRange::from_raw(o1, hi, z0, o1, mask)
        }
        IntBinOp::Or => {
            let z0 = (a.z0 & b.z0) | !mask;
            let o1 = (a.o1 | b.o1) & mask;
            let lo = a.lo.max(b.lo).max(o1);
            let hi = a.hi.saturating_add(b.hi).min(!z0).min(mask);
            IpBitsRange::from_raw(lo, hi, z0, o1, mask)
        }
        IntBinOp::Xor => {
            let z0 = ((a.z0 & b.z0) | (a.o1 & b.o1)) | !mask;
            let o1 = ((a.z0 & b.o1) | (a.o1 & b.z0)) & mask;
            IpBitsRange::from_raw(o1, (!z0) & mask, z0, o1, mask)
        }
        IntBinOp::Add => {
            let (lo, hi) = if (a.hi as u128) + (b.hi as u128) <= mask as u128 {
                (a.lo + b.lo, a.hi + b.hi)
            } else {
                (0, mask)
            };
            let tz = a.z0.trailing_ones().min(b.z0.trailing_ones()).min(bits);
            let low_z = if tz == 0 { 0 } else if tz >= 64 { u64::MAX } else { (1u64 << tz) - 1 };
            // Carry-free add (`(!a.z0 & !b.z0) == 0`) equals bitwise OR.
            if (((!a.z0) & (!b.z0)) & mask) == 0 {
                let z0 = (a.z0 & b.z0) | !mask;
                let o1 = (a.o1 | b.o1) & mask;
                IpBitsRange::from_raw(lo.max(o1), hi.min(!z0), z0, o1, mask)
            } else {
                IpBitsRange::from_raw(lo, hi, low_z | !mask, 0, mask)
            }
        }
        IntBinOp::Sub => {
            let (lo, hi) = if a.lo >= b.hi { (a.lo - b.hi, a.hi - b.lo) } else { (0, mask) };
            let tz = a.z0.trailing_ones().min(b.z0.trailing_ones()).min(bits);
            let low_z = if tz == 0 { 0 } else if tz >= 64 { u64::MAX } else { (1u64 << tz) - 1 };
            IpBitsRange::from_raw(lo, hi, low_z | !mask, 0, mask)
        }
        IntBinOp::Mul => {
            let (lo, hi) = if (a.hi as u128) * (b.hi as u128) <= mask as u128 {
                (a.lo * b.lo, a.hi * b.hi)
            } else {
                (0, mask)
            };
            let tz = a.z0.trailing_ones().saturating_add(b.z0.trailing_ones()).min(bits);
            let low_z = if tz == 0 { 0 } else if tz >= 64 { u64::MAX } else { (1u64 << tz) - 1 };
            IpBitsRange::from_raw(lo, hi, low_z | !mask, 0, mask)
        }
        IntBinOp::Shl => {
            if let Some(sh) = b.is_const() {
                let s = (sh as u32) & (bits - 1);
                if s == 0 {
                    return a;
                }
                let low_z = (1u64 << s) - 1;
                let z0 = ((a.z0 << s) | low_z) | !mask;
                let o1 = (a.o1 << s) & mask;
                let (lo, hi) = if ((a.hi as u128) << s) <= mask as u128 {
                    (a.lo << s, a.hi << s)
                } else {
                    (o1, (!z0) & mask)
                };
                IpBitsRange::from_raw(lo, hi, z0, o1, mask)
            } else {
                IpBitsRange::any(mask)
            }
        }
        IntBinOp::LShr => {
            if let Some(sh) = b.is_const() {
                let s = (sh as u32) & (bits - 1);
                if s == 0 {
                    return a;
                }
                let z0 = ((a.z0 & mask) >> s) | !(mask >> s);
                let o1 = (a.o1 & mask) >> s;
                IpBitsRange::from_raw(a.lo >> s, a.hi >> s, z0, o1, mask)
            } else {
                IpBitsRange::from_raw(0, a.hi, !mask, 0, mask)
            }
        }
        IntBinOp::AShr => {
            let sign_bit = 1u64 << (bits - 1);
            if (a.z0 & sign_bit) != 0 {
                eval_int_bin_range(ty, IntBinOp::LShr, a, b)
            } else {
                IpBitsRange::any(mask)
            }
        }
        IntBinOp::URem => {
            if b.hi > 0 {
                IpBitsRange::from_raw(0, a.hi.min(b.hi - 1), !mask, 0, mask)
            } else {
                IpBitsRange::any(mask)
            }
        }
        IntBinOp::UDiv => {
            if b.lo >= 1 {
                IpBitsRange::from_raw(a.lo / b.hi, a.hi / b.lo, !mask, 0, mask)
            } else {
                IpBitsRange::from_raw(0, a.hi, !mask, 0, mask)
            }
        }
        _ => IpBitsRange::any(mask),
    }
}

/// Computes sound per-`Val` `IpKind` + per-block single-pred edge refinements in 1–2 linear RPO passes.
/// Starting every unknown value at `ANY(ty)` and refining downward guarantees a sound post-fixpoint
/// even on reducible/irreducible loops!
fn analyze_fn_ip_vals(
    f: &SsaFn,
    param_facts: Option<&[IpSlot; 8]>,
    ret_facts: Option<(&[[IpSlot; 8]], &[u32])>,
) -> (Vec<IpKind>, Vec<Option<(Val, IpBitsRange)>>) {
    let nb = f.blocks.len();
    let nv = f.val_ty.len();
    let mut vals: Vec<IpKind> = (0..nv)
        .map(|v| {
            let ty = f.val_ty[v];
            if ty.is_scalar_gpr() {
                IpKind::Int(IpBitsRange::any(ty.mask_u64()))
            } else {
                IpKind::Int(IpBitsRange::OVERDEFINED)
            }
        })
        .collect();
    let mut edge_fact: Vec<Option<(Val, IpBitsRange)>> = vec![None; nb];
    if nb == 0 {
        return (vals, edge_fact);
    }

    // Iterative RPO traversal from entry block 0.
    let mut visited = vec![false; nb];
    let mut post = Vec::with_capacity(nb);
    let mut stack: Vec<(usize, bool)> = Vec::with_capacity(nb);
    stack.push((0, false));
    visited[0] = true;
    while let Some((bi, expanded)) = stack.pop() {
        if expanded {
            post.push(bi);
            continue;
        }
        stack.push((bi, true));
        for inst in &f.blocks[bi].insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
            {
                let li = lp.index();
                if li < nb && !visited[li] {
                    visited[li] = true;
                    stack.push((li, false));
                }
            }
        }
        f.blocks[bi].term.for_each_succ(|s| {
            let si = s.index();
            if si < nb && !visited[si] {
                visited[si] = true;
                stack.push((si, false));
            }
        });
    }
    post.reverse();
    let rpo = post;
    let preds = f.preds();
    let has_phis = rpo.iter().any(|&bi| !f.blocks[bi].phis.is_empty());
    let n_passes = if has_phis { 2 } else { 1 };

    let apply_meta = |v: Val, kind: IpKind| -> IpKind {
        let ty = f.val_ty[v.index()];
        if !ty.is_scalar_gpr() {
            return kind;
        }
        let mask = ty.mask_u64();
        let mut br = match kind {
            IpKind::Global(g) => return IpKind::Global(g),
            IpKind::Unreached => IpBitsRange::any(mask),
            IpKind::Int(b) => b.truncate_to(ty),
        };
        if matches!(ty, Ty::Ptr | Ty::I64)
            && f.nonnull.contains(v)
            && let Some(n) = br.intersect(IpBitsRange::nonnull(mask), mask)
        {
            br = n;
        }
        if f.ret_bool_vals.contains(v)
            && let Some(n) = br.intersect(IpBitsRange::bool01(), mask)
        {
            br = n;
        }
        IpKind::Int(br)
    };

    for _pass in 0..n_passes {
        for &bi in &rpo {
            // Compute single-predecessor edge refinement for block `bi`.
            edge_fact[bi] = None;
            if bi != 0 && preds[bi].len() == 1 {
                let pi = preds[bi][0].index();
                let b_id = BlockId(bi as u32);
                match &f.blocks[pi].term {
                    Terminator::Jump(t) if *t == b_id => {
                        edge_fact[bi] = edge_fact[pi];
                    }
                    Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb }
                        if then_bb != else_bb && (*then_bb == b_id || *else_bb == b_id) =>
                    {
                        if lhs.is_valid() && f.val_ty[lhs.index()] == *ty {
                            let eff_op = if *then_bb == b_id { *op } else { invert_icmp_op(*op) };
                            let base = match edge_fact[pi] {
                                Some((ev, ebr)) if ev == *lhs => ebr,
                                _ => vals[lhs.index()].bits_range(ty.mask_u64()),
                            };
                            if let Some(refd) = refine_by_icmp_imm(*ty, eff_op, base, *imm) {
                                edge_fact[bi] = Some((*lhs, refd));
                            }
                        }
                    }
                    Terminator::BrIf { cond, then_bb, else_bb }
                        if then_bb != else_bb && (*then_bb == b_id || *else_bb == b_id) =>
                    {
                        if cond.is_valid() && f.val_ty[cond.index()] == Ty::I8 {
                            if *else_bb == b_id {
                                edge_fact[bi] = Some((*cond, IpBitsRange::constant(0, 0xFF)));
                            } else {
                                let base = match edge_fact[pi] {
                                    Some((ev, ebr)) if ev == *cond => ebr,
                                    _ => vals[cond.index()].bits_range(0xFF),
                                };
                                let nz = IpBitsRange::from_raw(1, 0xFF, !0xFF, 0, 0xFF);
                                if let Some(refd) = base.intersect(nz, 0xFF) {
                                    edge_fact[bi] = Some((*cond, refd));
                                }
                            }
                        }
                    }
                    Terminator::Switch { ty, val, default, cases }
                        if val.is_valid() && f.val_ty[val.index()] == *ty && ty.is_scalar_gpr() =>
                    {
                        let mask = ty.mask_u64();
                        if *default != b_id {
                            let mut acc: Option<IpBitsRange> = None;
                            for &(cv, tb) in cases {
                                if tb == b_id {
                                    let cbr = IpBitsRange::constant(cv, mask);
                                    acc = Some(match acc {
                                        None => cbr,
                                        Some(prev) => prev.meet(cbr, mask),
                                    });
                                }
                            }
                            if let Some(refd) = acc {
                                edge_fact[bi] = Some((*val, refd));
                            }
                        } else if !cases.iter().any(|&(_, tb)| tb == b_id) {
                            let base = match edge_fact[pi] {
                                Some((ev, ebr)) if ev == *val => ebr,
                                _ => vals[val.index()].bits_range(mask),
                            };
                            let mut lo = base.lo;
                            let mut hi = base.hi;
                            for _ in 0..8 {
                                let prev = (lo, hi);
                                if lo < hi && cases.iter().any(|&(cv, _)| (cv & mask) == lo) {
                                    lo = lo.saturating_add(1);
                                }
                                if hi > lo && cases.iter().any(|&(cv, _)| (cv & mask) == hi) {
                                    hi = hi.saturating_sub(1);
                                }
                                if (lo, hi) == prev {
                                    break;
                                }
                            }
                            if (lo != base.lo || hi != base.hi)
                                && let Some(refd) = base.intersect(IpBitsRange::from_raw(lo, hi, !mask, 0, mask), mask)
                            {
                                edge_fact[bi] = Some((*val, refd));
                            }
                        }
                    }
                    _ => {}
                }
            }

            let lookup_br = |v: Val, at_bi: usize, vals: &[IpKind], ef: &[Option<(Val, IpBitsRange)>]| -> IpBitsRange {
                if !v.is_valid() {
                    return IpBitsRange::OVERDEFINED;
                }
                let ty = f.val_ty[v.index()];
                if !ty.is_scalar_gpr() {
                    return IpBitsRange::OVERDEFINED;
                }
                let mask = ty.mask_u64();
                let base = vals[v.index()].bits_range(mask);
                if let Some((ev, ebr)) = ef[at_bi]
                    && ev == v
                    && let Some(inter) = base.intersect(ebr, mask)
                {
                    return inter;
                }
                base
            };

            let lookup_kind = |v: Val, at_bi: usize, vals: &[IpKind], ef: &[Option<(Val, IpBitsRange)>]| -> IpKind {
                if !v.is_valid() {
                    return IpKind::Int(IpBitsRange::OVERDEFINED);
                }
                let k = vals[v.index()];
                if matches!(k, IpKind::Global(_)) {
                    return k;
                }
                let ty = f.val_ty[v.index()];
                if !ty.is_scalar_gpr() {
                    return k;
                }
                IpKind::Int(lookup_br(v, at_bi, vals, ef))
            };

            // Evaluate Phis (meet over ALL incoming edges).
            for phi in &f.blocks[bi].phis {
                if !phi.ty.is_scalar_gpr() || phi.args.is_empty() {
                    continue;
                }
                let mask = phi.ty.mask_u64();
                let mut acc = IpKind::Unreached;
                for &(pred, v) in &phi.args {
                    let arg_k = lookup_kind(v, pred.index(), &vals, &edge_fact);
                    acc = acc.meet(arg_k, mask);
                }
                if acc != IpKind::Unreached {
                    vals[phi.dst.index()] = apply_meta(phi.dst, acc);
                }
            }

            // Evaluate instructions.
            for inst in &f.blocks[bi].insts {
                match *inst {
                    Inst::Param { dst, ty, reg: AbiReg::Gpr(r) } => {
                        let k = if let Some(pf) = param_facts
                            && (r as usize) < 8
                            && let Some(sk) = pf[r as usize].for_ty(ty)
                        {
                            sk
                        } else if ty.is_scalar_gpr() {
                            IpKind::Int(IpBitsRange::any(ty.mask_u64()))
                        } else {
                            IpKind::Int(IpBitsRange::OVERDEFINED)
                        };
                        vals[dst.index()] = apply_meta(dst, k);
                    }
                    Inst::Const { dst, ty, val } if ty.is_scalar_gpr() => {
                        vals[dst.index()] = IpKind::Int(IpBitsRange::constant(val, ty.mask_u64()));
                    }
                    Inst::GlobalAddr { dst, kind } => {
                        vals[dst.index()] = IpKind::Global(kind);
                    }
                    Inst::StackAddr { dst, .. } => {
                        vals[dst.index()] = IpKind::Int(IpBitsRange::nonnull(u64::MAX));
                    }
                    Inst::ICmp { dst, ty, op, lhs, rhs } => {
                        let a = lookup_br(lhs, bi, &vals, &edge_fact);
                        let b = lookup_br(rhs, bi, &vals, &edge_fact);
                        let br = match eval_icmp_ranges(ty, op, a, b) {
                            Some(res) => IpBitsRange::constant(u64::from(res), f.val_ty[dst.index()].mask_u64()),
                            None => IpBitsRange::bool01(),
                        };
                        vals[dst.index()] = IpKind::Int(br);
                    }
                    Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                        let a = lookup_br(lhs, bi, &vals, &edge_fact);
                        let b = IpBitsRange::constant(imm, ty.mask_u64());
                        let br = match eval_icmp_ranges(ty, op, a, b) {
                            Some(res) => IpBitsRange::constant(u64::from(res), f.val_ty[dst.index()].mask_u64()),
                            None => IpBitsRange::bool01(),
                        };
                        vals[dst.index()] = IpKind::Int(br);
                    }
                    Inst::FCmp { dst, .. } => {
                        vals[dst.index()] = IpKind::Int(IpBitsRange::bool01());
                    }
                    Inst::Copy { dst, ty, src } if ty.is_scalar_gpr() => {
                        let sk = lookup_kind(src, bi, &vals, &edge_fact);
                        let k = match sk {
                            IpKind::Global(g) if matches!(ty, Ty::Ptr | Ty::I64) => IpKind::Global(g),
                            _ => IpKind::Int(sk.bits_range(ty.mask_u64()).truncate_to(ty)),
                        };
                        vals[dst.index()] = apply_meta(dst, k);
                    }
                    Inst::Bitcast { dst, dst_ty, src }
                        if dst_ty.is_scalar_gpr()
                            && f.val_ty[src.index()].is_scalar_gpr()
                            && dst_ty.bits() == f.val_ty[src.index()].bits() =>
                    {
                        let sk = lookup_kind(src, bi, &vals, &edge_fact);
                        let k = match sk {
                            IpKind::Global(g) if matches!(dst_ty, Ty::Ptr | Ty::I64) => IpKind::Global(g),
                            _ => IpKind::Int(sk.bits_range(dst_ty.mask_u64()).truncate_to(dst_ty)),
                        };
                        vals[dst.index()] = apply_meta(dst, k);
                    }
                    Inst::ZExt { dst, dst_ty, src_ty, src } if src_ty.is_scalar_gpr() && dst_ty.is_scalar_gpr() => {
                        let sbr = lookup_br(src, bi, &vals, &edge_fact);
                        vals[dst.index()] = apply_meta(dst, IpKind::Int(sbr.zext_to(src_ty, dst_ty)));
                    }
                    Inst::Trunc { dst, dst_ty, src_ty, src } if src_ty.is_scalar_gpr() && dst_ty.is_scalar_gpr() => {
                        let sbr = lookup_br(src, bi, &vals, &edge_fact);
                        vals[dst.index()] = apply_meta(dst, IpKind::Int(sbr.truncate_to(dst_ty)));
                    }
                    Inst::IntBin { dst, ty, op, lhs, rhs } if ty.is_scalar_gpr() => {
                        let a = lookup_br(lhs, bi, &vals, &edge_fact);
                        let b = lookup_br(rhs, bi, &vals, &edge_fact);
                        vals[dst.index()] = apply_meta(dst, IpKind::Int(eval_int_bin_range(ty, op, a, b)));
                    }
                    Inst::IntBinImm { dst, ty, op, lhs, imm } if ty.is_scalar_gpr() => {
                        let a = lookup_br(lhs, bi, &vals, &edge_fact);
                        let b = IpBitsRange::constant(imm, ty.mask_u64());
                        vals[dst.index()] = apply_meta(dst, IpKind::Int(eval_int_bin_range(ty, op, a, b)));
                    }
                    Inst::IntUn { dst, ty, op, src } if ty.is_scalar_gpr() => {
                        let mask = ty.mask_u64();
                        let a = lookup_br(src, bi, &vals, &edge_fact).truncate_to(ty);
                        let br = if let Some(ca) = a.is_const()
                            && let Some(res) = fold_int_un(ty, op, ca)
                        {
                            IpBitsRange::constant(res, mask)
                        } else {
                            match op {
                                IntUnOp::Not => {
                                    IpBitsRange::from_raw(mask - a.hi, mask - a.lo, a.o1 | !mask, a.z0 & mask, mask)
                                }
                                IntUnOp::Clz | IntUnOp::Popcnt => {
                                    IpBitsRange::from_raw(0, ty.bits() as u64, !mask, 0, mask)
                                }
                                _ => IpBitsRange::any(mask),
                            }
                        };
                        vals[dst.index()] = apply_meta(dst, IpKind::Int(br));
                    }
                    Inst::Select { dst, ty, cond, tval, fval } if ty.is_scalar_gpr() => {
                        let mask = ty.mask_u64();
                        let cbr = lookup_br(cond, bi, &vals, &edge_fact);
                        let k = if let Some(cc) = cbr.is_const() {
                            if (cc & 0xFF) != 0 {
                                lookup_kind(tval, bi, &vals, &edge_fact)
                            } else {
                                lookup_kind(fval, bi, &vals, &edge_fact)
                            }
                        } else {
                            let tk = lookup_kind(tval, bi, &vals, &edge_fact);
                            let fk = lookup_kind(fval, bi, &vals, &edge_fact);
                            tk.meet(fk, mask)
                        };
                        vals[dst.index()] = apply_meta(dst, k);
                    }
                    Inst::Call(ref ci) => {
                        for &(reg, rty, dst) in &ci.rets {
                            let mut k = if rty.is_scalar_gpr() {
                                IpKind::Int(IpBitsRange::any(rty.mask_u64()))
                            } else {
                                IpKind::Int(IpBitsRange::OVERDEFINED)
                            };
                            if let Some((ret_ref, canon_ref)) = ret_facts
                                && let CallTarget::Direct(raw_c) = ci.target
                                && let AbiReg::Gpr(r) = reg
                                && (r as usize) < 8
                                && (raw_c as usize) < canon_ref.len()
                            {
                                let cid = canon_ref[raw_c as usize] as usize;
                                if cid < ret_ref.len()
                                    && let Some(sk) = ret_ref[cid][r as usize].for_ty(rty)
                                {
                                    k = sk;
                                }
                            }
                            vals[dst.index()] = apply_meta(dst, k);
                        }
                    }
                    _ => {
                        if let Some(dst) = inst.dst() {
                            vals[dst.index()] = apply_meta(dst, vals[dst.index()]);
                        }
                    }
                }
            }
        }
    }

    (vals, edge_fact)
}

/// Wave 106+109 (`#2453` §2, `#2546` §4): Whole-Program Interprocedural Constant, GlobalAddr, Unsigned Value-Range
/// `[lo..=hi]`, & Known-Bits `(known_zero, known_one)` Propagation (`IPSCCP`).
/// Operates over the closed whole-program SSA call graph (respecting `strip_plan` ICF canonicalization, exports,
/// `entry_func`, personality/init hooks, relocations, `GlobalKind::Func`, `OP_FUNCADDR`, and unlifted callers):
/// - Propagates uniform constants, `GlobalAddr`s (devirtualizing fn-ptrs/vtables across non-inlined internal
///   boundaries!), `nonnull`, `bool01`, unsigned `[lo..=hi]` ranges, and known-zero/known-one bitmasks into
///   internal callees' `Param`s (keeping `Inst::Param` & `f.params` intact for ABI/isel soundness!).
/// - Propagates uniform constants, `GlobalAddr`s, `nonnull`, `bool01`, ranges, and known-bits returns out of EVERY
///   lifted callee to all direct callers, folding proven bounds checks, tag checks, redundant masks/shifts/rems,
///   and unreachable `Switch` arms across call boundaries, iterating up to `max_iters` rounds with parallel
///   `sccp::run_with_all_data` on modified functions.
pub(crate) fn run_ipsccp(
    fns: &mut [Option<SsaFn>],
    m: &ModuleBuf,
    fn_ranges_hint: Option<&[(u32, u32)]>,
    vtable_fns: Option<&FxMap<u32, u32>>,
    rodata: Option<&[u8]>,
    ro_data: Option<&ReadOnlyData<'_>>,
    max_iters: usize,
) -> usize {
    let n = fns.len();
    if n == 0 || max_iters == 0 {
        return 0;
    }

    struct DisjointMut<T>(*mut T);
    // SAFETY: Each parallel worker claims disjoint `fid` indices.
    unsafe impl<T: Send> Sync for DisjointMut<T> {}
    impl<T> DisjointMut<T> {
        #[inline]
        unsafe fn get_mut(&self, i: usize) -> &mut T {
            unsafe { &mut *self.0.add(i) }
        }
    }

    let canon_of = compute_canon_of(m, fns);
    let owned_ranges: Vec<(u32, u32)>;
    let fn_ranges: &[(u32, u32)] = match fn_ranges_hint {
        Some(r) => r,
        None => {
            owned_ranges = compute_fn_op_ranges(m);
            &owned_ranges
        }
    };

    // 1. Identify every function that could be called indirectly, externally, or from unlifted code.
    let addr_taken: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
    let mark_addr = |raw: u32| {
        if (raw as usize) < n {
            let c = canon_of[raw as usize] as usize;
            if c < n {
                addr_taken[c].store(true, Ordering::Relaxed);
            }
            addr_taken[raw as usize].store(true, Ordering::Relaxed);
        }
    };
    mark_addr(m.entry_func);
    for &(_, fid) in &m.exports {
        mark_addr(fid);
    }
    if let Some((pfid, _)) = m.personality {
        mark_addr(pfid.0);
    }
    for rel in m.relocs.iter().chain(m.tdata_relocs.iter()) {
        if let RelocTarget::Func(fid) = rel.target {
            mark_addr(fid.0);
        }
    }

    let ops = m.ops.as_slice();
    let fns_ref: &[Option<SsaFn>] = fns;
    shared_pool().for_each_claimed(n, 32, |fid| {
        if let Some(f) = fns_ref[fid].as_ref() {
            if f.is_exported {
                let c = canon_of[fid] as usize;
                addr_taken[fid].store(true, Ordering::Relaxed);
                if c < n {
                    addr_taken[c].store(true, Ordering::Relaxed);
                }
            }
            for b in &f.blocks {
                for inst in &b.insts {
                    match *inst {
                        Inst::ParamAddr { .. } => {
                            let c = canon_of[fid] as usize;
                            addr_taken[fid].store(true, Ordering::Relaxed);
                            if c < n {
                                addr_taken[c].store(true, Ordering::Relaxed);
                            }
                        }
                        Inst::GlobalAddr { kind: GlobalKind::Func(raw_c), .. } => {
                            if (raw_c as usize) < n {
                                let c = canon_of[raw_c as usize] as usize;
                                if c < n {
                                    addr_taken[c].store(true, Ordering::Relaxed);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        } else if let Some(&(st, en)) = fn_ranges.get(fid)
            && en > st
        {
            for op in &ops[st as usize..en as usize] {
                if matches!(op.code, OP_CALL | OP_TAILCALL | OP_FUNCADDR) {
                    let raw_c = op.a as usize;
                    if raw_c < n {
                        let c = canon_of[raw_c] as usize;
                        if c < n {
                            addr_taken[c].store(true, Ordering::Relaxed);
                        }
                    }
                }
            }
        }
    });
    let addr_plain: Vec<bool> = addr_taken.iter().map(|a| a.load(Ordering::Relaxed)).collect();

    let mut total_propagated = 0usize;
    let canon_ref: &[u32] = &canon_of;
    let addr_ref: &[bool] = &addr_plain;
    // Carry interprocedural arg/return facts across iterations so multi-hop ranges refine monotonically!
    let mut prev_arg_lats: Vec<[IpSlot; 8]> = vec![[IpSlot::OVERDEFINED; 8]; n];
    let mut prev_ret_lats: Vec<[IpSlot; 8]> = vec![[IpSlot::OVERDEFINED; 8]; n];
    let mut prev_has_callers: Vec<bool> = vec![false; n];

    for _iter in 0..max_iters {
        // Phase A (parallel): compute per-function return lattice AND collect direct call-site arg facts
        // (using both intra-procedural bits/ranges and previous-iteration interprocedural facts!).
        let mut ret_lats: Vec<[IpSlot; 8]> = vec![[IpSlot::UNREACHED; 8]; n];
        let mut per_fn_calls: Vec<Vec<(u32, [IpSlot; 8])>> = vec![Vec::new(); n];
        let ret_raw = DisjointMut(ret_lats.as_mut_ptr());
        let calls_raw = DisjointMut(per_fn_calls.as_mut_ptr());
        let fns_ro: &[Option<SsaFn>] = fns;
        let prev_arg_ref: &[[IpSlot; 8]] = &prev_arg_lats;
        let prev_ret_ref: &[[IpSlot; 8]] = &prev_ret_lats;
        let prev_callers_ref: &[bool] = &prev_has_callers;

        shared_pool().for_each_claimed(n, 32, |fid| {
            let Some(f) = fns_ro[fid].as_ref() else { return };
            if f.blocks.is_empty() {
                return;
            }
            let pf = if !addr_ref[fid] && prev_callers_ref[fid] && canon_ref[fid] as usize == fid {
                Some(&prev_arg_ref[fid])
            } else {
                None
            };
            let (vals, edge_fact) = analyze_fn_ip_vals(f, pf, Some((prev_ret_ref, canon_ref)));
            let mut my_ret = [IpSlot::UNREACHED; 8];
            let mut has_tail = false;
            let mut my_calls: Vec<(u32, [IpSlot; 8])> = Vec::new();

            let val_slot_at = |v: Val, ty: Ty, bi: usize| -> IpSlot {
                if !ty.is_scalar_gpr() || !v.is_valid() || v.index() >= vals.len() {
                    return IpSlot::OVERDEFINED;
                }
                let mb = ty.bytes().min(8) as u8;
                let k = vals[v.index()];
                if let IpKind::Global(g) = k
                    && ty == Ty::Ptr
                {
                    return IpSlot { kind: IpKind::Global(g), min_bytes: mb };
                }
                let mask = ty.mask_u64();
                let mut br = k.bits_range(mask).truncate_to(ty);
                if let Some((ev, ebr)) = edge_fact[bi]
                    && ev == v
                    && let Some(inter) = br.intersect(ebr.truncate_to(ty), mask)
                {
                    br = inter;
                }
                IpSlot { kind: IpKind::Int(br), min_bytes: mb }
            };

            let mut record_call_args = |raw_c: u32, args: &[(AbiReg, Ty, Val)], bi: usize| {
                if (raw_c as usize) >= n {
                    return;
                }
                let cid = canon_ref[raw_c as usize];
                if (cid as usize) >= n || addr_ref[cid as usize] || fns_ro[cid as usize].is_none() {
                    return;
                }
                let mut slot = [IpSlot::OVERDEFINED; 8];
                for &(reg, ty, v) in args {
                    if let AbiReg::Gpr(r) = reg
                        && r < 8
                    {
                        slot[r as usize] = val_slot_at(v, ty, bi);
                    }
                }
                my_calls.push((cid, slot));
            };

            for (bi, b) in f.blocks.iter().enumerate() {
                for inst in &b.insts {
                    if let Inst::Call(ci) = inst
                        && let CallTarget::Direct(raw_c) = ci.target
                    {
                        record_call_args(raw_c, &ci.args, bi);
                    }
                }
                match &b.term {
                    Terminator::Ret(rets) => {
                        let mut seen = [false; 8];
                        for &(reg, ty, v) in rets {
                            if let AbiReg::Gpr(r) = reg
                                && r < 8
                            {
                                seen[r as usize] = true;
                                my_ret[r as usize] = my_ret[r as usize].meet(val_slot_at(v, ty, bi));
                            }
                        }
                        for r in 0..8 {
                            if !seen[r] {
                                my_ret[r] = IpSlot::OVERDEFINED;
                            }
                        }
                    }
                    Terminator::TailCall { target, args } => {
                        has_tail = true;
                        if let CallTarget::Direct(raw_c) = *target {
                            record_call_args(raw_c, args, bi);
                        }
                    }
                    _ => {}
                }
            }
            if has_tail {
                my_ret = [IpSlot::OVERDEFINED; 8];
            }
            // SAFETY: disjoint `fid`.
            unsafe {
                *ret_raw.get_mut(fid) = my_ret;
                *calls_raw.get_mut(fid) = my_calls;
            }
        });

        // Phase B (serial O(E) merge): merge all incoming call-site args per internal callee.
        let mut arg_lats: Vec<[IpSlot; 8]> = vec![[IpSlot::UNREACHED; 8]; n];
        let mut has_callers = vec![false; n];
        for calls in &per_fn_calls {
            for &(cid, ref slots) in calls {
                let ci = cid as usize;
                has_callers[ci] = true;
                for r in 0..8 {
                    arg_lats[ci][r] = arg_lats[ci][r].meet(slots[r]);
                }
            }
        }
        drop(per_fn_calls);

        // Phase C (parallel): materialize proved Arg + Ret constants/globals/nonnull/bool01, fold
        // range/known-bits branches/masks/shifts/switches, & run local SCCP!
        let ret_ref: &[[IpSlot; 8]] = &ret_lats;
        let arg_ref: &[[IpSlot; 8]] = &arg_lats;
        let has_callers_ref: &[bool] = &has_callers;
        let fns_mut = DisjointMut(fns.as_mut_ptr());
        let iter_const_mods = AtomicUsize::new(0);
        let iter_any_mods = AtomicUsize::new(0);

        shared_pool().for_each_claimed(n, 16, |fid| {
            // SAFETY: disjoint `fid`.
            let Some(f) = (unsafe { fns_mut.get_mut(fid) }).as_mut() else { return };
            if f.blocks.is_empty() || !crate::check::allows(fid as u32, "ipsccp") {
                return;
            }
            let mut val_uses = vec![0u32; f.val_ty.len()];
            for b in &f.blocks {
                for p in &b.phis {
                    for &(_, v) in &p.args {
                        if v.is_valid() {
                            val_uses[v.index()] = val_uses[v.index()].saturating_add(1);
                        }
                    }
                }
                for inst in &b.insts {
                    inst.for_each_use(|v| {
                        if v.is_valid() {
                            val_uses[v.index()] = val_uses[v.index()].saturating_add(1);
                        }
                    });
                }
                b.term.for_each_use(|v| {
                    if v.is_valid() {
                        val_uses[v.index()] = val_uses[v.index()].saturating_add(1);
                    }
                });
            }

            let mut repl: Vec<Val> = (0..f.val_ty.len() as u32).map(Val).collect();
            let mut const_rewrites = 0usize;
            let mut meta_rewrites = 0usize;
            let mut has_ip_range_fact = false;
            let is_internal_callee = !addr_ref[fid] && has_callers_ref[fid] && canon_ref[fid] as usize == fid;

            // 1. Entry `Param` specialization (only for closed-world internal non-addr-taken functions).
            // Emit each materialized `Const`/`GlobalAddr` IMMEDIATELY after its own `Inst::Param` (`#2632`:
            // entry blocks may interleave `SlotStore`s between `Inst::Param`s, so deferring to `last_param_idx`
            // would create a use-before-def!).
            if is_internal_callee {
                let old = std::mem::take(&mut f.blocks[0].insts);
                let mut new_i = Vec::with_capacity(old.len() + 8);
                for inst in old {
                    let mut post_inst: Option<Inst> = None;
                    if let Inst::Param { dst, ty, reg: AbiReg::Gpr(r) } = inst
                        && (r as usize) < 8
                        && val_uses[dst.index()] > 0
                        && let Some(sk) = arg_ref[fid][r as usize].for_ty(ty)
                    {
                        match sk {
                            IpKind::Global(kind) if ty == Ty::Ptr => {
                                let nv = f.new_val(Ty::Ptr);
                                repl.push(nv);
                                repl[dst.index()] = nv;
                                post_inst = Some(Inst::GlobalAddr { dst: nv, kind });
                                const_rewrites += 1;
                            }
                            IpKind::Int(br) => {
                                if let Some(c) = br.is_const() {
                                    let nv = f.new_val(ty);
                                    repl.push(nv);
                                    repl[dst.index()] = nv;
                                    post_inst = Some(Inst::Const { dst: nv, ty, val: c & ty.mask_u64() });
                                    const_rewrites += 1;
                                } else {
                                    if br.is_nonnull() && matches!(ty, Ty::Ptr | Ty::I64) && !f.nonnull.contains(dst) {
                                        f.nonnull.insert(dst);
                                        meta_rewrites += 1;
                                    }
                                    // Note: NEVER insert `Inst::Param` into `f.ret_bool_vals` (`#2557`)!
                                    // `isel::arg_reg` omits `uxtb` on direct-call narrow (`I8`/`I16`/`I32`) args so
                                    // upper register bits may be dirty (`Trunc((y << 8) | b)`). `IpBitsRange` still
                                    // folds all SSA comparisons/masks on `Param`s safely!
                                    if !br.is_overdefined(ty.mask_u64()) {
                                        has_ip_range_fact = true;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    new_i.push(inst);
                    if let Some(pi) = post_inst {
                        new_i.push(pi);
                    }
                }
                f.blocks[0].insts = new_i;
            }

            // 2. Direct `Call` return specialization.
            let nb = f.blocks.len();
            for bi in 0..nb {
                let has_dir_call = f.blocks[bi].insts.iter().any(|i| {
                    matches!(i, Inst::Call(ci) if matches!(ci.target, CallTarget::Direct(_)) && !ci.rets.is_empty())
                });
                if !has_dir_call {
                    continue;
                }
                let old = std::mem::take(&mut f.blocks[bi].insts);
                let mut new_i = Vec::with_capacity(old.len());
                for inst in old {
                    let mut post_inserts: Vec<Inst> = Vec::new();
                    if let Inst::Call(ref ci) = inst
                        && let CallTarget::Direct(raw_c) = ci.target
                        && (raw_c as usize) < n
                    {
                        let cid = canon_ref[raw_c as usize] as usize;
                        if cid < n {
                            for &(reg, rty, dst) in &ci.rets {
                                if let AbiReg::Gpr(r) = reg
                                    && (r as usize) < 8
                                    && dst.index() < val_uses.len()
                                    && val_uses[dst.index()] > 0
                                    && let Some(sk) = ret_ref[cid][r as usize].for_ty(rty)
                                {
                                    match sk {
                                        IpKind::Global(kind) if rty == Ty::Ptr => {
                                            let nv = f.new_val(Ty::Ptr);
                                            repl.push(nv);
                                            repl[dst.index()] = nv;
                                            post_inserts.push(Inst::GlobalAddr { dst: nv, kind });
                                            const_rewrites += 1;
                                        }
                                        IpKind::Int(br) => {
                                            if let Some(c) = br.is_const() {
                                                let nv = f.new_val(rty);
                                                repl.push(nv);
                                                repl[dst.index()] = nv;
                                                post_inserts.push(Inst::Const {
                                                    dst: nv,
                                                    ty: rty,
                                                    val: c & rty.mask_u64(),
                                                });
                                                const_rewrites += 1;
                                            } else {
                                                if br.is_nonnull()
                                                    && matches!(rty, Ty::Ptr | Ty::I64)
                                                    && !f.nonnull.contains(dst)
                                                {
                                                    f.nonnull.insert(dst);
                                                    meta_rewrites += 1;
                                                }
                                                if br.is_bool01()
                                                    && matches!(rty, Ty::I8 | Ty::I64)
                                                    && !f.ret_bool_vals.contains(dst)
                                                {
                                                    f.ret_bool_vals.insert(dst);
                                                    meta_rewrites += 1;
                                                }
                                                if !br.is_overdefined(rty.mask_u64()) {
                                                    has_ip_range_fact = true;
                                                }
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                    new_i.push(inst);
                    if !post_inserts.is_empty() {
                        new_i.extend(post_inserts);
                    }
                }
                f.blocks[bi].insts = new_i;
            }

            if const_rewrites > 0 {
                apply_val_replacements(f, &mut repl);
            }

            // 3. Wave 109: Interprocedural range & known-bits folding of branches, comparisons,
            // redundant bitmasks/shifts/remainders, and impossible Switch arms!
            if has_ip_range_fact {
                let pf = if is_internal_callee { Some(&arg_ref[fid]) } else { None };
                let (vals, edge_fact) = analyze_fn_ip_vals(f, pf, Some((ret_ref, canon_ref)));
                let br_at = |v: Val, bi: usize, ty: Ty| -> IpBitsRange {
                    if !v.is_valid() || v.index() >= vals.len() || !ty.is_scalar_gpr() {
                        return IpBitsRange::OVERDEFINED;
                    }
                    let mask = ty.mask_u64();
                    let mut br = vals[v.index()].bits_range(mask).truncate_to(ty);
                    if let Some((ev, ebr)) = edge_fact[bi]
                        && ev == v
                        && let Some(inter) = br.intersect(ebr.truncate_to(ty), mask)
                    {
                        br = inter;
                    }
                    br
                };

                let mut pruned_edges: Vec<(BlockId, BlockId)> = Vec::new();
                for bi in 0..f.blocks.len() {
                    for ii in 0..f.blocks[bi].insts.len() {
                        let inst = f.blocks[bi].insts[ii].clone();
                        match inst {
                            Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                                let a = br_at(lhs, bi, ty);
                                let b = IpBitsRange::constant(imm, ty.mask_u64());
                                if let Some(res) = eval_icmp_ranges(ty, op, a, b) {
                                    f.blocks[bi].insts[ii] =
                                        Inst::Const { dst, ty: f.val_ty[dst.index()], val: u64::from(res) };
                                    const_rewrites += 1;
                                }
                            }
                            Inst::ICmp { dst, ty, op, lhs, rhs } => {
                                let a = br_at(lhs, bi, ty);
                                let b = br_at(rhs, bi, ty);
                                if let Some(res) = eval_icmp_ranges(ty, op, a, b) {
                                    f.blocks[bi].insts[ii] =
                                        Inst::Const { dst, ty: f.val_ty[dst.index()], val: u64::from(res) };
                                    const_rewrites += 1;
                                }
                            }
                            Inst::IntBinImm { dst, ty, op, lhs, imm } if ty.is_scalar_gpr() => {
                                let lbr = br_at(lhs, bi, ty);
                                let mask = ty.mask_u64();
                                let m = imm & mask;
                                match op {
                                    IntBinOp::And => {
                                        if (m & (lbr.z0 | lbr.o1)) == m {
                                            f.blocks[bi].insts[ii] = Inst::Const { dst, ty, val: m & lbr.o1 };
                                            const_rewrites += 1;
                                        } else if ((lbr.z0 | m) & mask) == mask && f.val_ty[lhs.index()] == ty {
                                            f.blocks[bi].insts[ii] = Inst::Copy { dst, ty, src: lhs };
                                            const_rewrites += 1;
                                        }
                                    }
                                    IntBinOp::Or => {
                                        let free = (!m) & mask;
                                        if (free & (lbr.z0 | lbr.o1)) == free {
                                            f.blocks[bi].insts[ii] =
                                                Inst::Const { dst, ty, val: (lbr.o1 | m) & mask };
                                            const_rewrites += 1;
                                        } else if (m & lbr.o1) == m && f.val_ty[lhs.index()] == ty {
                                            f.blocks[bi].insts[ii] = Inst::Copy { dst, ty, src: lhs };
                                            const_rewrites += 1;
                                        }
                                    }
                                    IntBinOp::LShr => {
                                        let s = (imm as u32) & (ty.bits() - 1);
                                        if s > 0 && (lbr.hi >> s) == 0 {
                                            f.blocks[bi].insts[ii] = Inst::Const { dst, ty, val: 0 };
                                            const_rewrites += 1;
                                        }
                                    }
                                    IntBinOp::URem => {
                                        if m != 0 && lbr.hi < m && f.val_ty[lhs.index()] == ty {
                                            f.blocks[bi].insts[ii] = Inst::Copy { dst, ty, src: lhs };
                                            const_rewrites += 1;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            Inst::ZExt { dst, dst_ty, src_ty, src }
                                if src_ty.is_scalar_gpr() && dst_ty.is_scalar_gpr() =>
                            {
                                if let Some(c) = br_at(src, bi, src_ty).is_const() {
                                    f.blocks[bi].insts[ii] =
                                        Inst::Const { dst, ty: dst_ty, val: c & dst_ty.mask_u64() };
                                    const_rewrites += 1;
                                }
                            }
                            Inst::Select { dst, ty, cond, tval, fval } => {
                                if tval == fval {
                                    f.blocks[bi].insts[ii] = Inst::Copy { dst, ty, src: tval };
                                    const_rewrites += 1;
                                } else {
                                    let cbr = br_at(cond, bi, Ty::I8);
                                    if cbr.is_const() == Some(0) {
                                        f.blocks[bi].insts[ii] = Inst::Copy { dst, ty, src: fval };
                                        const_rewrites += 1;
                                    } else if cbr.is_nonnull() {
                                        f.blocks[bi].insts[ii] = Inst::Copy { dst, ty, src: tval };
                                        const_rewrites += 1;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }

                    let src_bb = BlockId(bi as u32);
                    match f.blocks[bi].term.clone() {
                        Terminator::BrIf { cond, then_bb, else_bb } => {
                            let cbr = br_at(cond, bi, Ty::I8);
                            let decided = if cbr.is_const() == Some(0) {
                                Some((else_bb, then_bb))
                            } else if cbr.is_nonnull() {
                                Some((then_bb, else_bb))
                            } else {
                                None
                            };
                            if let Some((live, dead)) = decided {
                                f.blocks[bi].term = Terminator::Jump(live);
                                if dead != live {
                                    pruned_edges.push((src_bb, dead));
                                }
                                const_rewrites += 1;
                            }
                        }
                        Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                            let a = br_at(lhs, bi, ty);
                            let b = IpBitsRange::constant(imm, ty.mask_u64());
                            if let Some(res) = eval_icmp_ranges(ty, op, a, b) {
                                let (live, dead) = if res { (then_bb, else_bb) } else { (else_bb, then_bb) };
                                f.blocks[bi].term = Terminator::Jump(live);
                                if dead != live {
                                    pruned_edges.push((src_bb, dead));
                                }
                                const_rewrites += 1;
                            }
                        }
                        Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                            let a = br_at(lhs, bi, ty);
                            let b = br_at(rhs, bi, ty);
                            if let Some(res) = eval_icmp_ranges(ty, op, a, b) {
                                let (live, dead) = if res { (then_bb, else_bb) } else { (else_bb, then_bb) };
                                f.blocks[bi].term = Terminator::Jump(live);
                                if dead != live {
                                    pruned_edges.push((src_bb, dead));
                                }
                                const_rewrites += 1;
                            }
                        }
                        Terminator::Switch { ty, val, default, cases } if ty.is_scalar_gpr() => {
                            let vbr = br_at(val, bi, ty);
                            let mask = ty.mask_u64();
                            if let Some(c) = vbr.is_const() {
                                let target = cases
                                    .iter()
                                    .find(|&&(cv, _)| (cv & mask) == c)
                                    .map_or(default, |&(_, tb)| tb);
                                let mut old_targets: Vec<BlockId> = Vec::with_capacity(cases.len() + 1);
                                old_targets.push(default);
                                for &(_, tb) in &cases {
                                    if !old_targets.contains(&tb) {
                                        old_targets.push(tb);
                                    }
                                }
                                for ot in old_targets {
                                    if ot != target {
                                        pruned_edges.push((src_bb, ot));
                                    }
                                }
                                f.blocks[bi].term = Terminator::Jump(target);
                                const_rewrites += 1;
                            } else {
                                let mut kept = Vec::with_capacity(cases.len());
                                let mut old_targets: Vec<BlockId> = Vec::with_capacity(cases.len() + 1);
                                old_targets.push(default);
                                for &(cv, tb) in &cases {
                                    if !old_targets.contains(&tb) {
                                        old_targets.push(tb);
                                    }
                                    if vbr.contains_const(cv, mask) {
                                        kept.push((cv, tb));
                                    }
                                }
                                let mut new_default = default;
                                let mut exhaustive_default_dead = false;
                                if !kept.is_empty() && vbr.hi.saturating_sub(vbr.lo) <= 64 {
                                    let all_covered = (vbr.lo..=vbr.hi).all(|k| {
                                        !vbr.contains_const(k, mask)
                                            || kept.iter().any(|&(cv, _)| (cv & mask) == k)
                                    });
                                    if all_covered {
                                        let (_, last_bb) = kept.pop().unwrap();
                                        new_default = last_bb;
                                        exhaustive_default_dead = true;
                                    }
                                }
                                let changed_switch =
                                    kept.len() != cases.len() || exhaustive_default_dead || kept.len() <= 1;
                                if changed_switch {
                                    let new_term = if kept.is_empty()
                                        || kept.iter().all(|&(_, tb)| tb == new_default)
                                    {
                                        Terminator::Jump(new_default)
                                    } else if kept.len() == 1 {
                                        let (k, tb) = kept[0];
                                        Terminator::BrICmpImm {
                                            ty,
                                            op: ICmpOp::Eq,
                                            lhs: val,
                                            imm: k,
                                            then_bb: tb,
                                            else_bb: new_default,
                                        }
                                    } else {
                                        Terminator::Switch { ty, val, default: new_default, cases: kept }
                                    };
                                    let still_live = |bb: BlockId| -> bool {
                                        match &new_term {
                                            Terminator::Jump(t) => *t == bb,
                                            Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                                                *then_bb == bb || *else_bb == bb
                                            }
                                            Terminator::Switch { default, cases, .. } => {
                                                *default == bb || cases.iter().any(|&(_, tb)| tb == bb)
                                            }
                                            _ => true,
                                        }
                                    };
                                    for ot in old_targets {
                                        if !still_live(ot) {
                                            pruned_edges.push((src_bb, ot));
                                        }
                                    }
                                    f.blocks[bi].term = new_term;
                                    const_rewrites += 1;
                                }
                            }
                        }
                        _ => {}
                    }
                }

                for (src_bb, dead_bb) in pruned_edges {
                    let has_lpad_to = f.blocks[src_bb.index()]
                        .insts
                        .iter()
                        .any(|i| matches!(i, Inst::Call(ci) if ci.lpad == Some(dead_bb)));
                    if !has_lpad_to {
                        for phi in &mut f.blocks[dead_bb.index()].phis {
                            phi.args.retain(|&(p, _)| p != src_bb);
                        }
                    }
                }
            }

            if const_rewrites > 0 {
                run_with_all_data(f, vtable_fns, rodata, ro_data);
                iter_const_mods.fetch_add(const_rewrites, Ordering::Relaxed);
                iter_any_mods.fetch_add(const_rewrites + meta_rewrites, Ordering::Relaxed);
            } else if meta_rewrites > 0 {
                iter_any_mods.fetch_add(meta_rewrites, Ordering::Relaxed);
            }
        });

        let c_mods = iter_const_mods.load(Ordering::Relaxed);
        let a_mods = iter_any_mods.load(Ordering::Relaxed);
        total_propagated += a_mods;
        let lattice_changed = arg_lats != prev_arg_lats || ret_lats != prev_ret_lats || has_callers != prev_has_callers;
        prev_arg_lats = arg_lats;
        prev_ret_lats = ret_lats;
        prev_has_callers = has_callers;
        if c_mods == 0 && !lattice_changed {
            break;
        }
    }

    // Wave 127 (`#3640` / `#3641` / `#3643`): Do NOT run `expand_hot_dynamic_memcpy` inside pre-inline
    // `run_ipsccp` (`lib.rs:751`/`840` run BEFORE Round-2/3 inlining, which cloned the 4-block diamond into
    // thousands of callers across `rustc-main`, adding `+490 KB` `__text`, `+1.27M` `__text_cold`, and `-0.09` IPC!).
    let _ = m;

    total_propagated
}



#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Phi;

    /// A hundred phis with one way in, one behind the other, last first: what a loop leaves that was unrolled a hundred
    /// times and hands a value through.
    #[test]
    fn a_long_chain_of_replaced_values() {
        let mut f = SsaFn::new(0, "chain".into());
        let blocks: Vec<BlockId> = (0..=101).map(|_| f.new_block()).collect();
        let vals: Vec<Val> = (0..=101).map(|_| f.new_val(Ty::I64)).collect();
        let reg = crate::ir::AbiReg::Gpr(0);
        f.blocks[0].insts.push(Inst::Param { dst: vals[0], ty: Ty::I64, reg });
        for i in 1..=101 {
            let args = vec![(blocks[i - 1], vals[i - 1])];
            f.blocks[i].phis.push(Phi { dst: vals[i], ty: Ty::I64, args });
            f.blocks[i - 1].term = Terminator::Jump(blocks[i]);
        }
        f.blocks[101].term = Terminator::Ret(vec![(reg, Ty::I64, vals[101])]);
        let mut repl: Vec<Val> = (0..=101).map(|i: u32| Val(i.saturating_sub(1))).collect();
        let mut g = f.clone();
        assert!(apply_val_replacements(&mut g, &mut repl));
        assert!(matches!(&g.blocks[101].term, Terminator::Ret(r) if r[0].2 == vals[0]));
        run(&mut f);
        assert_eq!(f.verify(), Ok(()));
        assert!(matches!(&f.blocks[0].term, Terminator::Ret(r) if r[0].2 == vals[0]));
    }

    #[test]
    fn sccp_folds_constant_branch_and_merges_cfg() {
        let mut f = SsaFn::new(0, "const_br".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let b3 = f.new_block();
        let c1 = f.new_val(Ty::I64);
        let c2 = f.new_val(Ty::I64);
        let sum = f.new_val(Ty::I64);
        let cmp = f.new_val(Ty::I8);
        let v1 = f.new_val(Ty::I64);
        let v2 = f.new_val(Ty::I64);
        let p = f.new_val(Ty::I64);

        f.blocks[b0.index()].insts = vec![
            Inst::Const { dst: c1, ty: Ty::I64, val: 10 },
            Inst::Const { dst: c2, ty: Ty::I64, val: 20 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: c1, rhs: c2 },
            Inst::ICmpImm { dst: cmp, ty: Ty::I64, op: ICmpOp::Eq, lhs: sum, imm: 30 },
        ];
        f.blocks[b0.index()].term = Terminator::BrIf { cond: cmp, then_bb: b1, else_bb: b2 };

        f.blocks[b1.index()].insts = vec![Inst::Const { dst: v1, ty: Ty::I64, val: 77 }];
        f.blocks[b1.index()].term = Terminator::Jump(b3);

        f.blocks[b2.index()].insts = vec![Inst::Const { dst: v2, ty: Ty::I64, val: 99 }];
        f.blocks[b2.index()].term = Terminator::Jump(b3);

        f.blocks[b3.index()].phis = vec![Phi { dst: p, ty: Ty::I64, args: vec![(b1, v1), (b2, v2)] }];
        f.blocks[b3.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, p)]);

        assert!(run(&mut f));
        assert!(f.verify().is_ok());
        // Everything folds down to 1 single block returning constant 77!
        assert_eq!(f.blocks.len(), 1);
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::Const { dst, val: 77, .. } if *dst == p)));
    }

    #[test]
    fn sccp_preserves_trapping_div_by_zero_and_min_div_neg1() {
        let mut f = SsaFn::new(0, "trap_div".into());
        let b0 = f.new_block();
        let a = f.new_val(Ty::I64);
        let z = f.new_val(Ty::I64);
        let q = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Const { dst: a, ty: Ty::I64, val: i64::MIN as u64 },
            Inst::Const { dst: z, ty: Ty::I64, val: (-1i64) as u64 },
            Inst::IntBin { dst: q, ty: Ty::I64, op: IntBinOp::SDiv, lhs: a, rhs: z },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, q)]);

        run(&mut f);
        assert!(f.verify().is_ok());
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBin { op: IntBinOp::SDiv, .. })),
            "trapping MIN / -1 must NOT be constant-folded"
        );
    }

    #[test]
    fn sccp_folds_constant_switch_to_jump() {
        let mut f = SsaFn::new(0, "const_sw".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let b3 = f.new_block();
        let k = f.new_val(Ty::I64);
        let v1 = f.new_val(Ty::I64);
        let v2 = f.new_val(Ty::I64);
        let v3 = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts = vec![Inst::Const { dst: k, ty: Ty::I64, val: 2 }];
        f.blocks[b0.index()].term = Terminator::Switch {
            ty: Ty::I64,
            val: k,
            default: b3,
            cases: vec![(1, b1), (2, b2)],
        };
        f.blocks[b1.index()].insts = vec![Inst::Const { dst: v1, ty: Ty::I64, val: 10 }];
        f.blocks[b1.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, v1)]);
        f.blocks[b2.index()].insts = vec![Inst::Const { dst: v2, ty: Ty::I64, val: 20 }];
        f.blocks[b2.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, v2)]);
        f.blocks[b3.index()].insts = vec![Inst::Const { dst: v3, ty: Ty::I64, val: 30 }];
        f.blocks[b3.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, v3)]);

        assert!(run(&mut f));
        assert!(f.verify().is_ok());
        assert_eq!(f.blocks.len(), 1);
        assert!(f.blocks[0].insts.iter().any(|i| matches!(i, Inst::Const { val: 20, .. })));
    }

    #[test]
    fn sccp_materializes_constant_int_ovf_into_consts() {
        let mut f = SsaFn::new(0, "const_ovf".into());
        let b0 = f.new_block();
        let a = f.new_val(Ty::I64);
        let one = f.new_val(Ty::I64);
        let x = f.new_val(Ty::I64);
        let v = f.new_val(Ty::I64);
        let ovf = f.new_val(Ty::I8);
        let sel = f.new_val(Ty::I64);
        f.params = vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, x)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: crate::ir::AbiReg::Gpr(0) },
            Inst::Const { dst: a, ty: Ty::I64, val: i64::MAX as u64 },
            Inst::Const { dst: one, ty: Ty::I64, val: 1 },
            Inst::IntOvf { dst_val: v, dst_ovf: ovf, ty: Ty::I64, op: OvfOp::AddS, lhs: a, rhs: one },
            Inst::Select { dst: sel, ty: Ty::I64, cond: ovf, tval: v, fval: x },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, sel)]);

        assert!(run(&mut f));
        assert!(f.verify().is_ok());
        assert!(
            !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntOvf { .. })),
            "constant IntOvf must be materialized into Inst::Const!"
        );
        assert!(
            f.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::Const { dst, val, .. } if *dst == sel && *val == (i64::MIN as u64))),
            "Select on constant IntOvf ovf=1 must fold to wrapped i64::MIN!"
        );
    }

    #[test]
    fn wave74_sccp_folds_immutable_rodata_layout_loads_and_dead_panic() {
        // Simulates Rust `const LAYOUT: Layout = Layout { align: 8, size: 24 }` in `.rodata`!
        let mut rodata = Vec::new();
        rodata.extend_from_slice(&8u64.to_le_bytes()); // offset 0: align = 8
        rodata.extend_from_slice(&24u64.to_le_bytes()); // offset 8: size = 24
        rodata.extend_from_slice(&0x1234_5678u32.to_le_bytes()); // offset 16: extra u32

        let mut f = SsaFn::new(0, "rodata_layout".into());
        let b0 = f.new_block();
        let b_panic = f.new_block();
        let b_ok = f.new_block();

        let p_ro = f.new_val(Ty::Ptr);
        let align = f.new_val(Ty::I64);
        let size = f.new_val(Ty::I64);
        let idx2 = f.new_val(Ty::I64);
        let extra = f.new_val(Ty::I32);
        let extra64 = f.new_val(Ty::I64);
        let align_m1 = f.new_val(Ty::I64);
        let rounded_sum = f.new_val(Ty::I64);
        let inv_mask = f.new_val(Ty::I64);
        let aligned_sz = f.new_val(Ty::I64);
        let total = f.new_val(Ty::I64);

        f.blocks[b0.index()].insts = vec![
            Inst::GlobalAddr { dst: p_ro, kind: GlobalKind::Rodata(0) },
            Inst::Load { dst: align, ty: Ty::I64, ptr: p_ro, off: 0 },
            Inst::Load { dst: size, ty: Ty::I64, ptr: p_ro, off: 8 },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: size,
            imm: 0,
            then_bb: b_panic,
            else_bb: b_ok,
        };
        f.blocks[b_panic.index()].term = Terminator::Trap;
        f.blocks[b_ok.index()].insts = vec![
            Inst::IntBinImm { dst: align_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: align, imm: 1 },
            Inst::IntBin { dst: rounded_sum, ty: Ty::I64, op: IntBinOp::Add, lhs: size, rhs: align_m1 },
            Inst::IntUn { dst: inv_mask, ty: Ty::I64, op: IntUnOp::Not, src: align_m1 },
            Inst::IntBin { dst: aligned_sz, ty: Ty::I64, op: IntBinOp::And, lhs: rounded_sum, rhs: inv_mask },
            Inst::Const { dst: idx2, ty: Ty::I64, val: 4 },
            Inst::LoadIdx { dst: extra, ty: Ty::I32, base: p_ro, idx: idx2, scale: 2 },
            Inst::ZExt { dst: extra64, dst_ty: Ty::I64, src_ty: Ty::I32, src: extra },
            Inst::IntBin { dst: total, ty: Ty::I64, op: IntBinOp::Add, lhs: aligned_sz, rhs: extra64 },
        ];
        f.blocks[b_ok.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, total)]);

        assert!(run_with_module_data(&mut f, None, Some(&rodata)));
        assert!(f.verify().is_ok());
        assert_eq!(f.blocks.len(), 1, "dead size==0 panic block must be deleted!");
        assert!(
            !f.blocks[0].insts.iter().any(|i| matches!(i, Inst::Load { .. } | Inst::LoadIdx { .. })),
            "all immutable .rodata loads must fold to constants: {:?}",
            f.blocks[0].insts
        );
        assert!(
            f.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::Const { dst, val, .. } if *dst == total && *val == 24 + 0x1234_5678)),
            "folded total must equal 24 + 0x1234_5678: {:?}",
            f.blocks[0].insts
        );
    }

    #[test]
    fn wave75_readonly_data_folds_const_layout_and_preserves_mutable_and_relocated_statics() {
        use concorde_codegen::ir::{Caps, FuncId, Reloc};
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 2, blocks: 4 }).expect("ModuleBuf");
        m.n_funcs = 2;
        m.names = vec!["_reader".into(), "_writer".into()];

        // Item 0 (off 0, 16B): immutable `const LAYOUT = { align: 8, size: 24 }` in `m.data`!
        let mut data = Vec::new();
        data.extend_from_slice(&8u64.to_le_bytes());
        data.extend_from_slice(&24u64.to_le_bytes());
        // Item 1 (off 16, 8B): mutable static `COUNTER = 10` (written by `_writer`!)
        data.extend_from_slice(&10u64.to_le_bytes());
        // Item 2 (off 24, 16B): read-only static `{ fn_ptr_reloc @24, len: 42 @32 }`
        data.extend_from_slice(&0u64.to_le_bytes());
        data.extend_from_slice(&42u64.to_le_bytes());
        m.data = data;
        m.data_items = vec![(0, 16), (16, 8), (24, 16)];
        m.relocs.push(Reloc { at: 24, target: RelocTarget::Func(FuncId(0)), addend: 0 });

        // fn 0 (`_reader`): loads Layout(0, 8), checks size == 0 -> Trap, loads COUNTER(16), loads reloc_slot(24) & len(32).
        let mut f0 = SsaFn::new(0, "_reader".into());
        let b0 = f0.new_block();
        let b_trap = f0.new_block();
        let b_ok = f0.new_block();
        let p_lay = f0.new_val(Ty::Ptr);
        let p_cnt = f0.new_val(Ty::Ptr);
        let p_st = f0.new_val(Ty::Ptr);
        let align = f0.new_val(Ty::I64);
        let size = f0.new_val(Ty::I64);
        let cnt = f0.new_val(Ty::I64);
        let fn_ptr = f0.new_val(Ty::I64);
        let st_len = f0.new_val(Ty::I64);
        let s1 = f0.new_val(Ty::I64);
        let s2 = f0.new_val(Ty::I64);
        let s3 = f0.new_val(Ty::I64);
        let s4 = f0.new_val(Ty::I64);

        f0.blocks[b0.index()].insts = vec![
            Inst::GlobalAddr { dst: p_lay, kind: GlobalKind::Data(0) },
            Inst::Load { dst: align, ty: Ty::I64, ptr: p_lay, off: 0 },
            Inst::Load { dst: size, ty: Ty::I64, ptr: p_lay, off: 8 },
        ];
        f0.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: size,
            imm: 0,
            then_bb: b_trap,
            else_bb: b_ok,
        };
        f0.blocks[b_trap.index()].term = Terminator::Trap;
        f0.blocks[b_ok.index()].insts = vec![
            Inst::GlobalAddr { dst: p_cnt, kind: GlobalKind::Data(16) },
            Inst::Load { dst: cnt, ty: Ty::I64, ptr: p_cnt, off: 0 },
            Inst::GlobalAddr { dst: p_st, kind: GlobalKind::Data(24) },
            Inst::Load { dst: fn_ptr, ty: Ty::I64, ptr: p_st, off: 0 },
            Inst::Load { dst: st_len, ty: Ty::I64, ptr: p_st, off: 8 },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: align, rhs: size },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: st_len },
            Inst::IntBin { dst: s3, ty: Ty::I64, op: IntBinOp::Add, lhs: s2, rhs: cnt },
            Inst::IntBin { dst: s4, ty: Ty::I64, op: IntBinOp::Add, lhs: s3, rhs: fn_ptr },
        ];
        f0.blocks[b_ok.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::I64, s4)]);

        // fn 1 (`_writer`): mutates COUNTER(16) -> must keep Item 1 mutable!
        let mut f1 = SsaFn::new(1, "_writer".into());
        let wb0 = f1.new_block();
        let wp = f1.new_val(Ty::Ptr);
        let wv = f1.new_val(Ty::I64);
        f1.blocks[wb0.index()].insts = vec![
            Inst::GlobalAddr { dst: wp, kind: GlobalKind::Data(16) },
            Inst::Const { dst: wv, ty: Ty::I64, val: 99 },
            Inst::Store { ty: Ty::I64, ptr: wp, off: 0, val: wv },
        ];
        f1.blocks[wb0.index()].term = Terminator::Ret(vec![]);

        let fns = vec![Some(f0.clone()), Some(f1)];
        let ro_data = ReadOnlyData::analyze(&m, &fns, None);
        assert!(!ro_data.is_empty());
        assert_eq!(ro_data.load_const(0, 0, Ty::I64), Some(8));
        assert_eq!(ro_data.load_const(0, 8, Ty::I64), Some(24));
        assert_eq!(ro_data.load_const(16, 0, Ty::I64), None, "mutable static COUNTER must NEVER fold!");
        assert_eq!(ro_data.load_const(24, 0, Ty::I64), None, "relocated word at off 24 must NEVER fold!");
        assert_eq!(ro_data.load_const(24, 8, Ty::I64), Some(42), "non-relocated field at off 32 must fold!");
        // `never_written` overflow / negative-length guard checks (`L3`).
        assert!(ro_data.never_written(0, 0, 16));
        assert!(!ro_data.never_written(0, 0, -1));
        assert!(!ro_data.never_written(16, i64::MAX, 8));
        assert!(!ro_data.never_written(0, 0, i64::MAX));
        // The address of a function is known where nobody can have changed it.
        assert_eq!([ro_data.load_fn(24, 0), ro_data.load_fn(24, 8), ro_data.load_fn(16, 0)], [Some(0), None, None]);

        assert!(run_with_all_data(&mut f0, None, None, Some(&ro_data)));
        f0.verify().expect("valid SSA after read-only m.data SCCP");
        assert_eq!(f0.blocks.len(), 1, "dead size==0 Trap must be eliminated!");
        assert!(
            f0.blocks[0].insts.iter().any(|i| matches!(i, Inst::Const { dst, val: 74, .. } if *dst == s2)),
            "align(8) + size(24) + st_len(42) must constant-fold to 74: {:?}",
            f0.blocks[0].insts
        );
        assert!(
            f0.blocks[0].insts.iter().any(|i| matches!(i, Inst::Load { dst, .. } if *dst == cnt)),
            "mutable COUNTER load must remain live!"
        );
        assert!(
            f0.blocks[0].insts.iter().any(|i| matches!(i, Inst::Load { dst, .. } if *dst == fn_ptr)),
            "relocated fn_ptr load must remain live!"
        );

        // `const F: fn() = f; F` is `f`.
        let mut f2 = SsaFn::new(2, "_by_constant".into());
        let b = f2.new_block();
        let (at, func) = (f2.new_val(Ty::Ptr), f2.new_val(Ty::Ptr));
        f2.blocks[b.index()].insts = vec![
            Inst::GlobalAddr { dst: at, kind: GlobalKind::Data(24) },
            Inst::Load { dst: func, ty: Ty::Ptr, ptr: at, off: 0 },
        ];
        f2.blocks[b.index()].term = Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::Ptr, func)]);
        assert!(run_with_all_data(&mut f2, None, None, Some(&ro_data)));
        assert!(matches!(f2.blocks[0].insts[1], Inst::GlobalAddr { dst, kind: GlobalKind::Func(0) } if dst == func));
    }

    #[test]
    fn wave98_immut_data_items_devirtualizes_local_key_across_escape() {
        use concorde_codegen::ir::{Caps, ModuleBuf, RelocTarget};
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 3, blocks: 4 }).unwrap();
        let f_inner = m.declare_func();
        let _f_caller = m.declare_func();
        // Item 0 (off 0, len 8): `static FOO: LocalKey<T> = const { LocalKey::new(f_inner) }` in `immut_data_items`.
        // Item 1 (off 8, len 8): mutable static holding a fn ptr (NOT in `immut_data_items`).
        let off_lk = m.add_data(&0u64.to_le_bytes(), 8);
        let off_mut = m.add_data(&0u64.to_le_bytes(), 8);
        m.add_reloc(off_lk, RelocTarget::Func(f_inner), 0);
        m.add_reloc(off_mut, RelocTarget::Func(f_inner), 0);
        m.data_items = vec![(off_lk, 8), (off_mut, 8)];
        m.immut_data_items = vec![(off_lk, 8)];

        // Caller passes BOTH `&FOO` and `&MUT` to an opaque external call (`LocalKey::with`),
        // then loads the fn ptr from both!
        let mut f_caller = SsaFn::new(1, "_w98_local_key".into());
        let b0 = f_caller.new_block();
        let p_lk = f_caller.new_val(Ty::Ptr);
        let p_mut = f_caller.new_val(Ty::Ptr);
        let fn_lk = f_caller.new_val(Ty::Ptr);
        let fn_mut = f_caller.new_val(Ty::Ptr);
        f_caller.blocks[b0.index()].insts = vec![
            Inst::GlobalAddr { dst: p_lk, kind: GlobalKind::Data(off_lk) },
            Inst::GlobalAddr { dst: p_mut, kind: GlobalKind::Data(off_mut) },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(crate::ir::AbiReg::Gpr(0), Ty::Ptr, p_lk), (crate::ir::AbiReg::Gpr(1), Ty::Ptr, p_mut)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Load { dst: fn_lk, ty: Ty::Ptr, ptr: p_lk, off: 0 },
            Inst::Load { dst: fn_mut, ty: Ty::Ptr, ptr: p_mut, off: 0 },
        ];
        f_caller.blocks[b0.index()].term =
            Terminator::Ret(vec![(crate::ir::AbiReg::Gpr(0), Ty::Ptr, fn_lk), (crate::ir::AbiReg::Gpr(1), Ty::Ptr, fn_mut)]);

        let fns = vec![None, Some(f_caller.clone())];
        let ro_data = ReadOnlyData::analyze(&m, &fns, None);
        assert_eq!(ro_data.load_fn(off_lk, 0), Some(f_inner.0), "immut_data_items LocalKey MUST devirtualize across opaque Call!");
        assert_eq!(ro_data.load_fn(off_mut, 0), None, "non-immut static escaped to opaque Call MUST NOT devirtualize!");

        assert!(run_with_all_data(&mut f_caller, None, None, Some(&ro_data)));
        assert!(
            f_caller.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(*i, Inst::GlobalAddr { dst, kind: GlobalKind::Func(fid) } if dst == fn_lk && fid == f_inner.0)),
            "LocalKey Load must fold to direct GlobalAddr(Func(f_inner)): {:?}",
            f_caller.blocks[0].insts
        );
        assert!(
            f_caller.blocks[0].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == fn_mut)),
            "mutable static Load must remain a dynamic Load!"
        );
    }

    #[test]
    fn wave106_ipsccp_propagates_const_args_nonnull_bool01_and_returns_across_calls() {
        // Closed-world 3-function chain:
        // - `f0` (exported caller): calls internal `f1(mode = 1, p = &stack_slot)` and returns `r + 10`
        // - `f1` (internal): `if mode == 1 { return 7 } else { return 99 }` -> IPSCCP folds `mode = 1`,
        //   simplifies `f1` to `return 7`, AND iteration 2 propagates `7` back into `f0` -> `f0` folds `7 + 10 = 17`!
        // - `f2` (exported, addr-taken!): ALSO takes `mode`, called by `f0` with `1` — MUST NOT specialize `f2`'s param!
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: 3, blocks: 4 })
            .expect("ModuleBuf::new");
        m.n_funcs = 3;
        m.entry_func = 0;
        m.exports.push(("f2".into(), 2));

        let mut f0 = SsaFn::new(0, "main".into());
        f0.is_exported = true;
        let b0 = f0.new_block();
        let s0 = f0.new_slot(8, 8, 0);
        let c1 = f0.new_val(Ty::I64);
        let sp = f0.new_val(Ty::Ptr);
        let r1 = f0.new_val(Ty::I64);
        let r2 = f0.new_val(Ty::I64);
        let c10 = f0.new_val(Ty::I64);
        let sum = f0.new_val(Ty::I64);
        f0.blocks[b0.index()].insts = vec![
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::StackAddr { dst: sp, slot: s0, off: 0 },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c1), (AbiReg::Gpr(1), Ty::Ptr, sp)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Const { dst: c10, ty: Ty::I64, val: 10 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: c10 },
        ];
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum), (AbiReg::Gpr(1), Ty::I64, r2)]);
        f0.verify().unwrap();

        let mut f1 = SsaFn::new(1, "internal_helper".into());
        let h0 = f1.new_block();
        let ht = f1.new_block();
        let hf = f1.new_block();
        let m_arg = f1.new_val(Ty::I64);
        let p_arg = f1.new_val(Ty::Ptr);
        let p_nz = f1.new_val(Ty::I8);
        let v7 = f1.new_val(Ty::I64);
        let v99 = f1.new_val(Ty::I64);
        f1.params = vec![(AbiReg::Gpr(0), Ty::I64, m_arg), (AbiReg::Gpr(1), Ty::Ptr, p_arg)];
        f1.blocks[h0.index()].insts = vec![
            Inst::Param { dst: m_arg, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_arg, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::ICmpImm { dst: p_nz, ty: Ty::Ptr, op: ICmpOp::Ne, lhs: p_arg, imm: 0 },
        ];
        f1.blocks[h0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64, op: ICmpOp::Eq, lhs: m_arg, imm: 1, then_bb: ht, else_bb: hf,
        };
        f1.blocks[ht.index()].insts = vec![Inst::Const { dst: v7, ty: Ty::I64, val: 7 }];
        f1.blocks[ht.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v7), (AbiReg::Gpr(1), Ty::I8, p_nz)]);
        f1.blocks[hf.index()].insts = vec![Inst::Const { dst: v99, ty: Ty::I64, val: 99 }];
        f1.blocks[hf.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v99), (AbiReg::Gpr(1), Ty::I8, p_nz)]);
        f1.verify().unwrap();

        let mut f2 = SsaFn::new(2, "exported_fn".into());
        f2.is_exported = true;
        let e0 = f2.new_block();
        let e_arg = f2.new_val(Ty::I64);
        let e_res = f2.new_val(Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::I64, e_arg)];
        f2.blocks[e0.index()].insts = vec![
            Inst::Param { dst: e_arg, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: e_res, ty: Ty::I64, op: IntBinOp::Add, lhs: e_arg, imm: 5 },
        ];
        f2.blocks[e0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, e_res)]);
        f2.verify().unwrap();

        let mut fns = vec![Some(f0), Some(f1), Some(f2)];
        let prop = run_ipsccp(&mut fns, &m, None, None, None, None, 3);
        assert!(prop >= 2, "expected IPSCCP to propagate arg + return constants, got {prop}");
        for f in fns.iter().flatten() {
            f.verify().unwrap();
        }
        let g1 = fns[1].as_ref().unwrap();
        assert_eq!(g1.blocks.len(), 1, "internal helper must fold branch away to 1 block: {}", crate::dump::text(g1));
        assert!(g1.nonnull.contains(p_arg), "StackAddr arg must propagate nonnull into internal helper!");
        let g0 = fns[0].as_ref().unwrap();
        assert!(
            g0.blocks[0].insts.iter().any(|i| matches!(i, Inst::Const { val: 17, .. })),
            "return constant 7 must propagate into main and fold 7 + 10 = 17: {}",
            crate::dump::text(g0)
        );
        let g2 = fns[2].as_ref().unwrap();
        assert!(
            g2.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::Add, imm: 5, .. })),
            "exported_fn MUST NOT specialize its param to constant 1: {}",
            crate::dump::text(g2)
        );
    }

    #[test]
    fn wave109_ipsccp_interprocedural_range_and_known_bits_2hop_edge_recursion_and_live_jit() {
        // Closed-world 6-function module:
        // - `f0` (exported entry): `idx = x & 15`; `if lim < 8 { r = f1(idx, lim); if r >= 4 { Trap } return (r & 7) + f3(idx); } else { return 99; }`
        // - `f1` (internal): 2-hop relay `return f2(idx, lim)`
        // - `f2` (internal): checks `idx >= 16 -> Trap`, `lim >= 8 -> Trap`, `m = idx & 31`, `hi = idx >> 4`,
        //   `switch lim { 0 => ok, 9 => Trap, default => ok }`, returns `(m + hi + lim) & 3`!
        // - `f3` (exported!): checks `a >= 16 -> Trap` -> MUST KEEP its check!
        // - `f4` (internal recursive `f4(n)` -> `f4(n + 1)` called with `0`): MUST KEEP `n >= 16` check (soundness)!
        // - `f5` (internal recursive `f5(n)` -> `f5((n + 1) & 15)` called with `0`): MUST ELIMINATE `n >= 16` check!
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: 6, blocks: 8 })
            .expect("ModuleBuf::new");
        m.n_funcs = 6;
        m.entry_func = 0;
        m.exports.push(("f3".into(), 3));

        // --- f0 (main) ---
        let mut f0 = SsaFn::new(0, "main".into());
        f0.is_exported = true;
        let b0 = f0.new_block();
        let b_in = f0.new_block();
        let b_ok = f0.new_block();
        let b_trap = f0.new_block();
        let b_else = f0.new_block();
        let x = f0.new_val(Ty::I64);
        let lim = f0.new_val(Ty::I64);
        let idx = f0.new_val(Ty::I64);
        let r1 = f0.new_val(Ty::I64);
        let r3 = f0.new_val(Ty::I64);
        let r_mask = f0.new_val(Ty::I64);
        let sum = f0.new_val(Ty::I64);
        let c0 = f0.new_val(Ty::I64);
        let _r4 = f0.new_val(Ty::I64);
        let _r5 = f0.new_val(Ty::I64);
        let c99 = f0.new_val(Ty::I64);
        f0.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, lim)];
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: lim, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: idx, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: 15 },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(4),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, _r4)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(5),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, _r5)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f0.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64, op: ICmpOp::ULt, lhs: lim, imm: 8, then_bb: b_in, else_bb: b_else,
        };
        f0.blocks[b_in.index()].insts = vec![
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, idx), (AbiReg::Gpr(1), Ty::I64, lim)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f0.blocks[b_in.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64, op: ICmpOp::UGe, lhs: r1, imm: 4, then_bb: b_trap, else_bb: b_ok,
        };
        f0.blocks[b_trap.index()].term = Terminator::Trap;
        f0.blocks[b_ok.index()].insts = vec![
            Inst::IntBinImm { dst: r_mask, ty: Ty::I64, op: IntBinOp::And, lhs: r1, imm: 7 },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::I64, idx)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r3)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: r_mask, rhs: r3 },
        ];
        f0.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        f0.blocks[b_else.index()].insts = vec![Inst::Const { dst: c99, ty: Ty::I64, val: 99 }];
        f0.blocks[b_else.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c99)]);
        f0.verify().unwrap();

        // --- f1 (internal 2-hop relay) ---
        let mut f1 = SsaFn::new(1, "relay".into());
        let rb0 = f1.new_block();
        let a0 = f1.new_val(Ty::I64);
        let a1 = f1.new_val(Ty::I64);
        let rr = f1.new_val(Ty::I64);
        f1.params = vec![(AbiReg::Gpr(0), Ty::I64, a0), (AbiReg::Gpr(1), Ty::I64, a1)];
        f1.blocks[rb0.index()].insts = vec![
            Inst::Param { dst: a0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: a1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, a0), (AbiReg::Gpr(1), Ty::I64, a1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, rr)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f1.blocks[rb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rr)]);
        f1.verify().unwrap();

        // --- f2 (internal leaf checked callee) ---
        let mut f2 = SsaFn::new(2, "leaf_checked".into());
        let lb0 = f2.new_block();
        let lb1 = f2.new_block();
        let lb2 = f2.new_block();
        let lb_sw_ok = f2.new_block();
        let lb_trap1 = f2.new_block();
        let lb_trap2 = f2.new_block();
        let lb_trap_sw = f2.new_block();
        let p_i = f2.new_val(Ty::I64);
        let p_l = f2.new_val(Ty::I64);
        let m_i = f2.new_val(Ty::I64);
        let hi_i = f2.new_val(Ty::I64);
        let s1 = f2.new_val(Ty::I64);
        let s2 = f2.new_val(Ty::I64);
        let out = f2.new_val(Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::I64, p_i), (AbiReg::Gpr(1), Ty::I64, p_l)];
        f2.blocks[lb0.index()].insts = vec![
            Inst::Param { dst: p_i, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_l, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        f2.blocks[lb0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64, op: ICmpOp::UGe, lhs: p_i, imm: 16, then_bb: lb_trap1, else_bb: lb1,
        };
        f2.blocks[lb_trap1.index()].term = Terminator::Trap;
        f2.blocks[lb1.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64, op: ICmpOp::UGe, lhs: p_l, imm: 8, then_bb: lb_trap2, else_bb: lb2,
        };
        f2.blocks[lb_trap2.index()].term = Terminator::Trap;
        f2.blocks[lb2.index()].term = Terminator::Switch {
            ty: Ty::I64,
            val: p_l,
            default: lb_sw_ok,
            cases: vec![(0, lb_sw_ok), (9, lb_trap_sw)],
        };
        f2.blocks[lb_trap_sw.index()].term = Terminator::Trap;
        f2.blocks[lb_sw_ok.index()].insts = vec![
            Inst::IntBinImm { dst: m_i, ty: Ty::I64, op: IntBinOp::And, lhs: p_i, imm: 31 },
            Inst::IntBinImm { dst: hi_i, ty: Ty::I64, op: IntBinOp::LShr, lhs: p_i, imm: 4 },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: m_i, rhs: hi_i },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: p_l },
            Inst::IntBinImm { dst: out, ty: Ty::I64, op: IntBinOp::And, lhs: s2, imm: 3 },
        ];
        f2.blocks[lb_sw_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        f2.verify().unwrap();

        // --- f3 (exported! MUST NOT eliminate `a >= 16` check) ---
        let mut f3 = SsaFn::new(3, "exported_checked".into());
        f3.is_exported = true;
        let e0 = f3.new_block();
        let e_trap = f3.new_block();
        let e_ok = f3.new_block();
        let ea = f3.new_val(Ty::I64);
        let e_res = f3.new_val(Ty::I64);
        f3.params = vec![(AbiReg::Gpr(0), Ty::I64, ea)];
        f3.blocks[e0.index()].insts = vec![Inst::Param { dst: ea, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f3.blocks[e0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64, op: ICmpOp::UGe, lhs: ea, imm: 16, then_bb: e_trap, else_bb: e_ok,
        };
        f3.blocks[e_trap.index()].term = Terminator::Trap;
        f3.blocks[e_ok.index()].insts = vec![
            Inst::IntBinImm { dst: e_res, ty: Ty::I64, op: IntBinOp::Add, lhs: ea, imm: 10 },
        ];
        f3.blocks[e_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, e_res)]);
        f3.verify().unwrap();

        // --- f4 (unbounded self-recursion: `n + 1` -> MUST KEEP `n >= 16` check!) ---
        let mut f4 = SsaFn::new(4, "rec_unbounded".into());
        let u0 = f4.new_block();
        let u_done = f4.new_block();
        let u_step = f4.new_block();
        let un = f4.new_val(Ty::I64);
        let un1 = f4.new_val(Ty::I64);
        let ur = f4.new_val(Ty::I64);
        f4.params = vec![(AbiReg::Gpr(0), Ty::I64, un)];
        f4.blocks[u0.index()].insts = vec![Inst::Param { dst: un, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f4.blocks[u0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64, op: ICmpOp::UGe, lhs: un, imm: 16, then_bb: u_done, else_bb: u_step,
        };
        f4.blocks[u_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, un)]);
        f4.blocks[u_step.index()].insts = vec![
            Inst::IntBinImm { dst: un1, ty: Ty::I64, op: IntBinOp::Add, lhs: un, imm: 1 },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(4),
                args: vec![(AbiReg::Gpr(0), Ty::I64, un1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, ur)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f4.blocks[u_step.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ur)]);
        f4.verify().unwrap();

        // --- f5 (masked self-recursion: `(n + 1) & 15` -> MUST ELIMINATE `n >= 16` Trap!) ---
        let mut f5 = SsaFn::new(5, "rec_masked".into());
        let m0 = f5.new_block();
        let m_trap = f5.new_block();
        let m_body = f5.new_block();
        let m_done = f5.new_block();
        let m_step = f5.new_block();
        let mn = f5.new_val(Ty::I64);
        let mn1 = f5.new_val(Ty::I64);
        let mnm = f5.new_val(Ty::I64);
        let mr = f5.new_val(Ty::I64);
        f5.params = vec![(AbiReg::Gpr(0), Ty::I64, mn)];
        f5.blocks[m0.index()].insts = vec![Inst::Param { dst: mn, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f5.blocks[m0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64, op: ICmpOp::UGe, lhs: mn, imm: 16, then_bb: m_trap, else_bb: m_body,
        };
        f5.blocks[m_trap.index()].term = Terminator::Trap;
        f5.blocks[m_body.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64, op: ICmpOp::Eq, lhs: mn, imm: 5, then_bb: m_done, else_bb: m_step,
        };
        f5.blocks[m_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, mn)]);
        f5.blocks[m_step.index()].insts = vec![
            Inst::IntBinImm { dst: mn1, ty: Ty::I64, op: IntBinOp::Add, lhs: mn, imm: 1 },
            Inst::IntBinImm { dst: mnm, ty: Ty::I64, op: IntBinOp::And, lhs: mn1, imm: 15 },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(5),
                args: vec![(AbiReg::Gpr(0), Ty::I64, mnm)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, mr)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f5.blocks[m_step.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, mr)]);
        f5.verify().unwrap();

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3), Some(f4), Some(f5)];
        let prop = run_ipsccp(&mut fns, &m, None, None, None, None, 4);
        assert!(prop >= 5, "expected Wave 109 IPSCCP to fire >=5 rewrites across 2 hops, got {prop}");
        for f in fns.iter().flatten() {
            f.verify().unwrap();
        }

        // Verify `f2`: BOTH bounds checks (`idx >= 16` AND edge-derived `lim >= 8`), impossible switch case `9`,
        // redundant `& 31`, AND zero high-shift `>> 4` must ALL vanish!
        let g2 = fns[2].as_ref().unwrap();
        assert!(
            !g2.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "f2 traps (idx>=16, lim>=8, switch case 9) must ALL vanish across 2 hops:\n{}",
            crate::dump::text(g2)
        );
        assert!(
            !g2.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::And, imm: 31, .. })),
            "f2 redundant `idx & 31` must be eliminated:\n{}",
            crate::dump::text(g2)
        );
        assert!(
            !g2.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::LShr, imm: 4, .. })),
            "f2 `idx >> 4` must fold to Const(0):\n{}",
            crate::dump::text(g2)
        );

        // Verify `f0`: return range `[0..=3]` from `f2 -> f1 -> f0` eliminates `r1 >= 4` Trap AND `r1 & 7`!
        let g0 = fns[0].as_ref().unwrap();
        assert!(
            !g0.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "f0 `r1 >= 4` Trap must vanish from 2-hop return range [0..=3]:\n{}",
            crate::dump::text(g0)
        );
        assert!(
            !g0.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::And, imm: 7, .. })),
            "f0 redundant `r1 & 7` must be eliminated from return range [0..=3]:\n{}",
            crate::dump::text(g0)
        );

        // Verify `f3` (exported): MUST keep `a >= 16` Trap!
        let g3 = fns[3].as_ref().unwrap();
        assert!(
            g3.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "exported f3 MUST keep its `a >= 16` check:\n{}",
            crate::dump::text(g3)
        );

        // Verify `f4` (unbounded recursion): MUST keep `n >= 16` exit check!
        let g4 = fns[4].as_ref().unwrap();
        assert!(
            g4.blocks.len() >= 3,
            "unbounded recursive f4 MUST keep its `n >= 16` base case:\n{}",
            crate::dump::text(g4)
        );

        // Verify `f5` (masked recursion `(n+1)&15`): MUST eliminate `n >= 16` Trap!
        let g5 = fns[5].as_ref().unwrap();
        assert!(
            !g5.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "masked recursive f5 MUST eliminate `n >= 16` Trap:\n{}",
            crate::dump::text(g5)
        );

        // Live Apple Silicon `MAP_JIT` execution of `g2` (`leaf_checked`) confirming bit-exact semantics!
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::Caps;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            let mut g2_jit = g2.clone();
            crate::gvn::run(&mut g2_jit, 3);
            let mut jm = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 1, blocks: 4 }).unwrap();
            jm.n_funcs = 1;
            jm.names = vec!["_w109_leaf_checked".into()];
            let nf = crate::emit_a64::compile_fn(&g2_jit).expect("compile_fn");
            jm.native_fns = vec![Some(nf)];
            let jit = JitImage::load(&jm, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let fn_ptr: extern "C" fn(u64, u64) -> u64 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w109_leaf_checked")).unwrap() as usize) };
            for i in 0u64..16 {
                for l in 0u64..8 {
                    assert_eq!(fn_ptr(i, l), (i + l) & 3, "g2({i}, {l}) mismatch");
                }
            }
        }
    }

    #[test]
    fn wave109_ipsccp_i8_param_never_marked_ret_bool_vals_dirty_upper_bits_live_jit() {
        // Regression test for `#2557`: caller computes `b: I8 = Trunc(I32->I8, (y << 8) | (cond & 1))`
        // (low 8 bits strictly `{0, 1}` so `br.is_bool01() == true`, while upper physical bits of `w0` hold `y << 8`!).
        // `IPSCCP` MUST NOT insert callee's `Inst::Param { ty: I8 }` into `f.ret_bool_vals` so `isel` emits `uxtb`!
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: 2, blocks: 4 }).unwrap();
        m.n_funcs = 2;
        m.entry_func = 0;

        // f0 (exported caller): takes (y: I32, cond: I32), passes `Trunc((y << 8) | (cond & 1)) as I8` to f1.
        let mut f0 = SsaFn::new(0, "_w109_dirty_caller".into());
        f0.is_exported = true;
        let b0 = f0.new_block();
        let y = f0.new_val(Ty::I32);
        let cond = f0.new_val(Ty::I32);
        let ysh = f0.new_val(Ty::I32);
        let c1 = f0.new_val(Ty::I32);
        let packed = f0.new_val(Ty::I32);
        let b8 = f0.new_val(Ty::I8);
        let res = f0.new_val(Ty::I64);
        f0.params = vec![(AbiReg::Gpr(0), Ty::I32, y), (AbiReg::Gpr(1), Ty::I32, cond)];
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: y, ty: Ty::I32, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: cond, ty: Ty::I32, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: ysh, ty: Ty::I32, op: IntBinOp::Shl, lhs: y, imm: 8 },
            Inst::IntBinImm { dst: c1, ty: Ty::I32, op: IntBinOp::And, lhs: cond, imm: 1 },
            Inst::IntBin { dst: packed, ty: Ty::I32, op: IntBinOp::Or, lhs: ysh, rhs: c1 },
            Inst::Trunc { dst: b8, dst_ty: Ty::I8, src_ty: Ty::I32, src: packed },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I8, b8)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, res)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        f0.verify().unwrap();

        // f1 (internal callee): takes `flag: I8`, returns `ZExt(I8 -> I64, flag)` (plus branch on `flag != 0`).
        let mut f1 = SsaFn::new(1, "_w109_dirty_callee".into());
        let c0 = f1.new_block();
        let ct = f1.new_block();
        let cf = f1.new_block();
        let flag = f1.new_val(Ty::I8);
        let z = f1.new_val(Ty::I64);
        let v10 = f1.new_val(Ty::I64);
        let v20 = f1.new_val(Ty::I64);
        let sum = f1.new_val(Ty::I64);
        f1.params = vec![(AbiReg::Gpr(0), Ty::I8, flag)];
        f1.blocks[c0.index()].insts = vec![
            Inst::Param { dst: flag, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::ZExt { dst: z, dst_ty: Ty::I64, src_ty: Ty::I8, src: flag },
        ];
        f1.blocks[c0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I8, op: ICmpOp::Ne, lhs: flag, imm: 0, then_bb: ct, else_bb: cf,
        };
        f1.blocks[ct.index()].insts = vec![
            Inst::Const { dst: v10, ty: Ty::I64, val: 10 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: z, rhs: v10 },
        ];
        f1.blocks[ct.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        f1.blocks[cf.index()].insts = vec![Inst::Const { dst: v20, ty: Ty::I64, val: 20 }];
        f1.blocks[cf.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v20)]);
        f1.verify().unwrap();

        let mut fns = vec![Some(f0), Some(f1)];
        let _ = run_ipsccp(&mut fns, &m, None, None, None, None, 3);
        let g0 = fns[0].as_ref().unwrap();
        let g1 = fns[1].as_ref().unwrap();
        g0.verify().unwrap();
        g1.verify().unwrap();
        assert!(
            !g1.ret_bool_vals.contains(flag),
            "I8 Param MUST NOT be inserted into `ret_bool_vals` (#2557)!"
        );

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::Caps;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            let mut jm = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 2, blocks: 4 }).unwrap();
            jm.n_funcs = 2;
            jm.names = vec!["_w109_dirty_caller".into(), "_w109_dirty_callee".into()];
            let nf0 = crate::emit_a64::compile_fn(g0).expect("compile f0");
            let nf1 = crate::emit_a64::compile_fn(g1).expect("compile f1");
            jm.native_fns = vec![Some(nf0), Some(nf1)];
            let jit = JitImage::load(&jm, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let call_fn: extern "C" fn(u32, u32) -> u64 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w109_dirty_caller")).unwrap() as usize) };
            // `y = 0xAB` puts `0xAB00` in upper bits of `w0`; `cond = 0` must STILL return 20 (NOT 0xAB00 + 10)!
            assert_eq!(call_fn(0xAB, 0), 20, "dirty upper bits with low byte 0 must take false arm!");
            assert_eq!(call_fn(0xAB, 1), 11, "dirty upper bits with low byte 1 must return 1 + 10 = 11!");
            assert_eq!(call_fn(0, 0), 20);
            assert_eq!(call_fn(0, 1), 11);
        }
    }

    #[test]
    fn wave114_ipsccp_interleaved_param_slotstore_preserves_def_before_use() {
        // Regression test for `#2632`: entry block has `Param(0), SlotStore(slot, 0, p0), Param(1)`.
        // Specializing `Param(0)` to `Const(7)` MUST emit `Const(7)` BEFORE `SlotStore(slot, 0, nv)` (not after `Param(1)`!).
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: 2, blocks: 4 }).unwrap();
        m.n_funcs = 2;
        m.entry_func = 0;

        let mut f0 = SsaFn::new(0, "_w114_caller".into());
        f0.is_exported = true;
        let b0 = f0.new_block();
        let x = f0.new_val(Ty::I64);
        let c7 = f0.new_val(Ty::I64);
        let r = f0.new_val(Ty::I64);
        f0.params = vec![(AbiReg::Gpr(0), Ty::I64, x)];
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c7, ty: Ty::I64, val: 7 },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c7), (AbiReg::Gpr(1), Ty::I64, x)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        f0.verify().unwrap();

        let mut f1 = SsaFn::new(1, "_w114_callee".into());
        let c0 = f1.new_block();
        let sl = f1.new_slot(16, 8, 0);
        let p0 = f1.new_val(Ty::I64);
        let p1 = f1.new_val(Ty::I64);
        let ld = f1.new_val(Ty::I64);
        let sum = f1.new_val(Ty::I64);
        f1.params = vec![(AbiReg::Gpr(0), Ty::I64, p0), (AbiReg::Gpr(1), Ty::I64, p1)];
        f1.blocks[c0.index()].insts = vec![
            Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::SlotStore { ty: Ty::I64, slot: sl, off: 0, val: p0 },
            Inst::Param { dst: p1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::SlotLoad { dst: ld, ty: Ty::I64, slot: sl, off: 0 },
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: ld, rhs: p1 },
        ];
        f1.blocks[c0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        f1.verify().unwrap();

        let mut fns = vec![Some(f0), Some(f1)];
        assert!(run_ipsccp(&mut fns, &m, None, None, None, None, 2) >= 1);
        let g1 = fns[1].as_ref().unwrap();
        g1.verify().expect("interleaved Param + SlotStore MUST remain valid def-before-use SSA (#2632)!");
        let const_pos = g1.blocks[0]
            .insts
            .iter()
            .position(|i| matches!(i, Inst::Const { val: 7, .. }))
            .expect("Const(7) materialized");
        let store_pos = g1.blocks[0]
            .insts
            .iter()
            .position(|i| matches!(i, Inst::SlotStore { .. }))
            .expect("SlotStore present");
        assert!(const_pos < store_pos, "Const(7) must precede SlotStore: {}", crate::dump::text(g1));
    }

    #[test]
    fn wave115_merge_single_pred_blocks_preserves_non_last_unwinding_call_and_lpad_phi() {
        // `#2651` regression: `b0` has an unwinding `Call(lpad: b_lp)` followed by trailing pure insts
        // (e.g. hoisted by `if_convert_diamonds`) and `Jump(b1)` where `b1` ALSO unwinds to `b_lp`.
        // `simplify_cfg` MUST NOT merge `b1` into `b0` (which would create duplicate `(b0, _)` in `b_lp.phis`!).
        let mut f = SsaFn::new(0, "_w115_lpad_merge".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b_lp = f.new_block();
        let p0 = f.new_val(Ty::I64);
        let c1 = f.new_val(Ty::I64);
        let c2 = f.new_val(Ty::I64);
        let r0 = f.new_val(Ty::I64);
        let r1 = f.new_val(Ty::I64);
        let t0 = f.new_val(Ty::I64);
        let lp_phi = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, p0)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Const { dst: c2, ty: Ty::I64, val: 2 },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, p0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0)],
                lpad: Some(b_lp),
                lpad_catch: true,
            })),
            Inst::IntBinImm { dst: t0, ty: Ty::I64, op: IntBinOp::Add, lhs: r0, imm: 3 },
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b1);
        f.blocks[b1.index()].insts = vec![Inst::Call(Box::new(crate::ir::CallInfo {
            target: CallTarget::Ext(1),
            args: vec![(AbiReg::Gpr(0), Ty::I64, t0)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
            lpad: Some(b_lp),
            lpad_catch: true,
        }))];
        f.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]);
        f.blocks[b_lp.index()].phis = vec![Phi { dst: lp_phi, ty: Ty::I64, args: vec![(b0, c1), (b1, c2)] }];
        f.blocks[b_lp.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, lp_phi)]);

        simplify_cfg(&mut f);
        f.cut_after_unwinding_calls();
        f.verify().expect("non-last unwinding Call must never merge with successor into duplicate lpad Phi (#2651)!");
        let lp_blk = f.blocks.iter().find(|b| !b.phis.is_empty()).expect("lpad phi preserved");
        assert_eq!(lp_blk.phis[0].args.len(), 2);
        assert_ne!(lp_blk.phis[0].args[0].0, lp_blk.phis[0].args[1].0);
    }

    /// Wave 123 (`#3011` §1): IPSCCP branch-correlated `Switch`/`Select`/`BrIf` narrowing!
    /// Verifies:
    /// 1. Exhaustive `Switch` covering `[0..=2]` eliminates the unreachable `default` (`Trap`) arm completely!
    /// 2. `BrIf(flag)` narrows `flag` to `1` on `then_bb` and `0` on `else_bb`, folding downstream `Select(flag, ...)`
    ///    and redundant `BrIf(flag, ...)` directly to `Copy` / `Jump`!
    /// 3. Multi-case `Switch` arm (`1 | 2 -> b12`) narrows `tag` to `[1..=2]` in `b12`, collapsing a nested `Switch`
    ///    with dead case `0` into a single `BrICmpImm(Eq, tag, 1)`!
    #[test]
    fn wave123_ipsccp_branch_correlated_switch_default_elim_and_select_brif_narrowing_live_jit() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = concorde_codegen::ir::ModuleBuf::new(
            &ctx,
            concorde_codegen::ir::Caps { ops: 16, funcs: 2, blocks: 8 },
        )
        .unwrap();
        m.n_funcs = 2;
        m.entry_func = 0;
        m.names = vec!["_w123_ipsccp_caller".into(), "_w123_ipsccp_callee".into()];
        m.exports = vec![("_w123_ipsccp_caller".into(), 0)];

        // f0 (caller): calls f1(x % 3, (y & 1) as u8, a, b) so IPSCCP proves `tag ∈ [0..=2]` and `flag ∈ [0..=1]`!
        let mut f0 = SsaFn::new(0, "_w123_ipsccp_caller".into());
        {
            let b0 = f0.new_block();
            let x = f0.new_val(Ty::I64);
            let y = f0.new_val(Ty::I64);
            let a = f0.new_val(Ty::I64);
            let b = f0.new_val(Ty::I64);
            let tag = f0.new_val(Ty::I64);
            let y1 = f0.new_val(Ty::I64);
            let flag = f0.new_val(Ty::I8);
            let rv = f0.new_val(Ty::I64);
            f0.params = vec![
                (AbiReg::Gpr(0), Ty::I64, x),
                (AbiReg::Gpr(1), Ty::I64, y),
                (AbiReg::Gpr(2), Ty::I64, a),
                (AbiReg::Gpr(3), Ty::I64, b),
            ];
            f0.blocks[b0.index()].insts = vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(3) },
                Inst::IntBinImm { dst: tag, ty: Ty::I64, op: IntBinOp::URem, lhs: x, imm: 3 },
                Inst::IntBinImm { dst: y1, ty: Ty::I64, op: IntBinOp::And, lhs: y, imm: 1 },
                Inst::Trunc { dst: flag, dst_ty: Ty::I8, src_ty: Ty::I64, src: y1 },
                Inst::Call(Box::new(crate::ir::CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::I64, tag),
                        (AbiReg::Gpr(1), Ty::I8, flag),
                        (AbiReg::Gpr(2), Ty::I64, a),
                        (AbiReg::Gpr(3), Ty::I64, b),
                    ],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
        }

        // f1 (internal callee): tag ∈ [0..=2], flag ∈ [0..=1].
        let mut f1 = SsaFn::new(1, "_w123_ipsccp_callee".into());
        {
            let b_ent = f1.new_block();
            let b_case0 = f1.new_block();
            let b_case0_t = f1.new_block();
            let b_case0_f = f1.new_block();
            let b_case12 = f1.new_block();
            let b_is1 = f1.new_block();
            let b_is2 = f1.new_block();
            let b_trap = f1.new_block();

            let tag = f1.new_val(Ty::I64);
            let flag = f1.new_val(Ty::I8);
            let a = f1.new_val(Ty::I64);
            let b = f1.new_val(Ty::I64);
            f1.params = vec![
                (AbiReg::Gpr(0), Ty::I64, tag),
                (AbiReg::Gpr(1), Ty::I8, flag),
                (AbiReg::Gpr(2), Ty::I64, a),
                (AbiReg::Gpr(3), Ty::I64, b),
            ];
            f1.blocks[b_ent.index()].insts = vec![
                Inst::Param { dst: tag, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: flag, ty: Ty::I8, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            ];
            // Exhaustive over [0..=2] with multi-case target `1 | 2 -> b_case12` and dead `default = b_trap`!
            f1.blocks[b_ent.index()].term = Terminator::Switch {
                ty: Ty::I64,
                val: tag,
                default: b_trap,
                cases: vec![(0, b_case0), (1, b_case12), (2, b_case12)],
            };

            // `b_case0`: BrIf(flag) -> inside `b_case0_t`, `Select(flag, a, b)` MUST fold to `Copy(a)`!
            f1.blocks[b_case0.index()].term =
                Terminator::BrIf { cond: flag, then_bb: b_case0_t, else_bb: b_case0_f };
            let sel_t = f1.new_val(Ty::I64);
            f1.blocks[b_case0_t.index()].insts =
                vec![Inst::Select { dst: sel_t, ty: Ty::I64, cond: flag, tval: a, fval: b }];
            f1.blocks[b_case0_t.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sel_t)]);

            let sel_f = f1.new_val(Ty::I64);
            f1.blocks[b_case0_f.index()].insts =
                vec![Inst::Select { dst: sel_f, ty: Ty::I64, cond: flag, tval: a, fval: b }];
            f1.blocks[b_case0_f.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sel_f)]);

            // `b_case12`: multi-case edge narrows `tag ∈ [1..=2]`, so nested Switch kills dead `case 0` AND
            // dead `default = b_trap`, collapsing cleanly into `BrICmpImm(Eq, tag, 1, b_is1, b_is2)`!
            f1.blocks[b_case12.index()].term = Terminator::Switch {
                ty: Ty::I64,
                val: tag,
                default: b_trap,
                cases: vec![(0, b_trap), (1, b_is1), (2, b_is2)],
            };
            let s1 = f1.new_val(Ty::I64);
            f1.blocks[b_is1.index()].insts = vec![Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: a, rhs: b }];
            f1.blocks[b_is1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s1)]);

            let s2 = f1.new_val(Ty::I64);
            f1.blocks[b_is2.index()].insts = vec![Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Sub, lhs: a, rhs: b }];
            f1.blocks[b_is2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s2)]);

            f1.blocks[b_trap.index()].term = Terminator::Trap;
        }

        f0.verify().unwrap();
        f1.verify().unwrap();
        let mut fns = vec![Some(f0), Some(f1)];
        let changed = run_ipsccp(&mut fns, &m, None, None, None, None, 3);
        assert!(changed > 0, "IPSCCP must narrow Switch/Select/BrIf");

        let g1 = fns[1].as_ref().unwrap();
        g1.verify().unwrap();
        assert!(
            !g1.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "exhaustive Switch [0..=2] and nested Switch [1..=2] must eliminate Trap default:\n{}",
            crate::dump::text(g1)
        );
        assert!(
            !g1.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::Select { .. })),
            "BrIf-dominated Select(flag, a, b) must fold to Copy(a)/Copy(b):\n{}",
            crate::dump::text(g1)
        );

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.native_fns = vec![
                Some(crate::emit_a64::compile_fn(fns[0].as_ref().unwrap()).expect("compile caller")),
                Some(crate::emit_a64::compile_fn(fns[1].as_ref().unwrap()).expect("compile callee")),
            ];
            let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let f_jit: extern "C" fn(u64, u64, u64, u64) -> u64 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w123_ipsccp_caller")).unwrap() as usize) };
            assert_eq!(f_jit(0, 1, 100, 30), 100);
            assert_eq!(f_jit(0, 0, 100, 30), 30);
            assert_eq!(f_jit(1, 0, 100, 30), 130);
            assert_eq!(f_jit(2, 1, 100, 30), 70);
            assert_eq!(f_jit(3, 1, 100, 30), 100);
        }
    }

    /// Regression test for `#3408`: SCCP MUST fold reflexive `FuncAddr(a) == FuncAddr(a)` -> `1`/`Jump(then_bb)`
    /// and MUST NOT fold distinct `FuncAddr(a) == FuncAddr(b)` (`a != b`) or `DataAddr(a) == DataAddr(b)` (`a != b`),
    /// because raw-vs-canonicalized ICF aliases (`sccp.rs:351` vs `lift.rs:1540`) and post-opt `compact_data` /
    /// `fold_identical_native_fns` can make `a != b` compare equal at runtime!
    #[test]
    fn wave122d_sccp_folds_reflexive_func_addr_and_preserves_distinct_icf_candidates() {
        // 1. Distinct `FuncAddr(2965) == FuncAddr(2966)` MUST NOT fold (could be ICF-aliased!).
        let mut f_diff = SsaFn::new(0, "func_addr_diff".into());
        let b0 = f_diff.new_block();
        let b_eq = f_diff.new_block();
        let b_ne = f_diff.new_block();
        let f1 = f_diff.new_val(Ty::Ptr);
        let f2 = f_diff.new_val(Ty::Ptr);
        let i1 = f_diff.new_val(Ty::I64);
        let i2 = f_diff.new_val(Ty::I64);
        let cmp = f_diff.new_val(Ty::I8);
        let c10 = f_diff.new_val(Ty::I64);
        let c42 = f_diff.new_val(Ty::I64);
        f_diff.blocks[b0.index()].insts = vec![
            Inst::GlobalAddr { dst: f1, kind: GlobalKind::Func(2965) },
            Inst::GlobalAddr { dst: f2, kind: GlobalKind::Func(2966) },
            Inst::Bitcast { dst: i1, dst_ty: Ty::I64, src: f1 },
            Inst::Bitcast { dst: i2, dst_ty: Ty::I64, src: f2 },
            Inst::ICmp { dst: cmp, ty: Ty::I64, op: ICmpOp::Eq, lhs: i1, rhs: i2 },
        ];
        f_diff.blocks[b0.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: i1,
            rhs: i2,
            then_bb: b_eq,
            else_bb: b_ne,
        };
        f_diff.blocks[b_eq.index()].insts = vec![Inst::Const { dst: c10, ty: Ty::I64, val: 10 }];
        f_diff.blocks[b_eq.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c10)]);
        f_diff.blocks[b_ne.index()].insts = vec![Inst::Const { dst: c42, ty: Ty::I64, val: 42 }];
        f_diff.blocks[b_ne.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c42)]);
        f_diff.verify().unwrap();

        let _ = run_sccp(&mut f_diff, None, None, None);
        assert!(
            matches!(f_diff.blocks[b0.index()].term, Terminator::BrICmp { .. }),
            "distinct FuncAddr BrICmp must NOT fold (ICF alias soundness `#3408`): {:?}",
            f_diff.blocks[b0.index()].term
        );
        assert!(
            f_diff.blocks[b0.index()].insts.iter().any(|i| matches!(*i, Inst::ICmp { dst, .. } if dst == cmp)),
            "distinct FuncAddr ICmp must NOT fold (ICF alias soundness `#3408`): {:?}",
            f_diff.blocks[b0.index()].insts
        );

        // 2. Reflexive `FuncAddr(2965) == FuncAddr(2965)` IS 100% sound and MUST fold to `Const(1)` + `Jump(b_eq)`.
        let mut f_same = SsaFn::new(1, "func_addr_same".into());
        let s0 = f_same.new_block();
        let s_eq = f_same.new_block();
        let s_ne = f_same.new_block();
        let sf1 = f_same.new_val(Ty::Ptr);
        let sf2 = f_same.new_val(Ty::Ptr);
        let si1 = f_same.new_val(Ty::I64);
        let si2 = f_same.new_val(Ty::I64);
        let scmp = f_same.new_val(Ty::I8);
        let sc10 = f_same.new_val(Ty::I64);
        let sc42 = f_same.new_val(Ty::I64);
        f_same.blocks[s0.index()].insts = vec![
            Inst::GlobalAddr { dst: sf1, kind: GlobalKind::Func(2965) },
            Inst::GlobalAddr { dst: sf2, kind: GlobalKind::Func(2965) },
            Inst::Bitcast { dst: si1, dst_ty: Ty::I64, src: sf1 },
            Inst::Bitcast { dst: si2, dst_ty: Ty::I64, src: sf2 },
            Inst::ICmp { dst: scmp, ty: Ty::I64, op: ICmpOp::Eq, lhs: si1, rhs: si2 },
        ];
        f_same.blocks[s0.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: si1,
            rhs: si2,
            then_bb: s_eq,
            else_bb: s_ne,
        };
        f_same.blocks[s_eq.index()].insts = vec![Inst::Const { dst: sc10, ty: Ty::I64, val: 10 }];
        f_same.blocks[s_eq.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sc10)]);
        f_same.blocks[s_ne.index()].insts = vec![Inst::Const { dst: sc42, ty: Ty::I64, val: 42 }];
        f_same.blocks[s_ne.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sc42)]);
        f_same.verify().unwrap();

        assert!(run_sccp(&mut f_same, None, None, None));
        assert_eq!(f_same.blocks[s0.index()].term, Terminator::Jump(s_eq));
        assert!(
            f_same.blocks[s0.index()].insts.iter().any(|i| matches!(*i, Inst::Const { dst, val: 1, .. } if dst == scmp)),
            "reflexive FuncAddr Eq must fold to Const(1): {:?}",
            f_same.blocks[s0.index()].insts
        );

        // 3. Distinct `RodataAddr(0) == RodataAddr(16)` MUST NOT fold (post-opt `merge_rodata` can merge slices!).
        let mut f_ro = SsaFn::new(2, "rodata_addr_diff".into());
        let r0 = f_ro.new_block();
        let r_eq = f_ro.new_block();
        let r_ne = f_ro.new_block();
        let ra1 = f_ro.new_val(Ty::Ptr);
        let ra2 = f_ro.new_val(Ty::Ptr);
        let rcmp = f_ro.new_val(Ty::I8);
        let rc1 = f_ro.new_val(Ty::I64);
        let rc2 = f_ro.new_val(Ty::I64);
        f_ro.blocks[r0.index()].insts = vec![
            Inst::GlobalAddr { dst: ra1, kind: GlobalKind::Rodata(0) },
            Inst::GlobalAddr { dst: ra2, kind: GlobalKind::Rodata(16) },
            Inst::ICmp { dst: rcmp, ty: Ty::Ptr, op: ICmpOp::Eq, lhs: ra1, rhs: ra2 },
        ];
        f_ro.blocks[r0.index()].term = Terminator::BrICmp {
            ty: Ty::Ptr,
            op: ICmpOp::Eq,
            lhs: ra1,
            rhs: ra2,
            then_bb: r_eq,
            else_bb: r_ne,
        };
        f_ro.blocks[r_eq.index()].insts = vec![Inst::Const { dst: rc1, ty: Ty::I64, val: 1 }];
        f_ro.blocks[r_eq.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rc1)]);
        f_ro.blocks[r_ne.index()].insts = vec![Inst::Const { dst: rc2, ty: Ty::I64, val: 2 }];
        f_ro.blocks[r_ne.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rc2)]);
        f_ro.verify().unwrap();

        let _ = run_sccp(&mut f_ro, None, None, None);
        assert!(
            matches!(f_ro.blocks[r0.index()].term, Terminator::BrICmp { .. }),
            "distinct RodataAddr BrICmp must NOT fold (`merge_rodata` soundness `#3409`): {:?}",
            f_ro.blocks[r0.index()].term
        );
        assert!(
            f_ro.blocks[r0.index()].insts.iter().any(|i| matches!(*i, Inst::ICmp { dst, .. } if dst == rcmp)),
            "distinct RodataAddr ICmp must NOT fold (`merge_rodata` soundness `#3409`): {:?}",
            f_ro.blocks[r0.index()].insts
        );
    }

    /// Wave 124: Verifies all 3 `hashbrown`/`rustc` SCCP wins + negative soundness:
    /// 1. `simplify_i128_halves` collapses `foldhash`'s 12-insn `I128` pack/unpack + `Xor(0, seed)` straight to `key` & `seed`!
    /// 2. `thread_phi_const_branches` + `fold_dom_deref_nonnull_branches` threads `miss(NULL) -> join -> exit` AND
    ///    eliminates BOTH `cbz ptr` AND `subs ptr - 16; b.eq` on every `hashbrown` hit!
    /// 3. Negative soundness test: a non-dominating `Load` in one arm of a diamond MUST NOT fold a null check in the join!
    #[test]
    fn wave124_i128_halves_phi_jump_threading_and_dom_deref_nonnull() {
        // 1. `foldhash` `I128` pack/unpack chain -> `Xor(key, seed1) + seed2` (ZERO `I128` dependency left!):
        let mut f1 = SsaFn::new(10, "foldhash_i128".into());
        let b0 = f1.new_block();
        let key = f1.new_val(Ty::I64);
        let seed1 = f1.new_val(Ty::I64);
        let seed2 = f1.new_val(Ty::I64);
        f1.params = vec![
            (AbiReg::Gpr(0), Ty::I64, key),
            (AbiReg::Gpr(1), Ty::I64, seed1),
            (AbiReg::Gpr(2), Ty::I64, seed2),
        ];
        let z0 = f1.new_val(Ty::I64);
        let z128 = f1.new_val(Ty::I128);
        let k128 = f1.new_val(Ty::I128);
        let hi0 = f1.new_val(Ty::I128);
        let hi_sh = f1.new_val(Ty::I128);
        let or1 = f1.new_val(Ty::I128);
        let or2 = f1.new_val(Ty::I128);
        let tr_lo = f1.new_val(Ty::I64);
        let sh_hi = f1.new_val(Ty::I128);
        let tr_hi = f1.new_val(Ty::I64);
        let x1 = f1.new_val(Ty::I64);
        let x2 = f1.new_val(Ty::I64);
        let out = f1.new_val(Ty::I64);
        f1.blocks[b0.index()].insts = vec![
            Inst::Param { dst: key, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: seed1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: seed2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::ZExt { dst: z128, dst_ty: Ty::I128, src_ty: Ty::I64, src: z0 },
            Inst::ZExt { dst: k128, dst_ty: Ty::I128, src_ty: Ty::I64, src: key },
            Inst::IntBinImm { dst: hi0, ty: Ty::I128, op: IntBinOp::LShr, lhs: k128, imm: 64 },
            Inst::IntBinImm { dst: hi_sh, ty: Ty::I128, op: IntBinOp::Shl, lhs: hi0, imm: 64 },
            Inst::IntBin { dst: or1, ty: Ty::I128, op: IntBinOp::Or, lhs: k128, rhs: hi_sh },
            Inst::IntBin { dst: or2, ty: Ty::I128, op: IntBinOp::Or, lhs: z128, rhs: or1 },
            Inst::Trunc { dst: tr_lo, dst_ty: Ty::I64, src_ty: Ty::I128, src: or2 },
            Inst::IntBinImm { dst: sh_hi, ty: Ty::I128, op: IntBinOp::LShr, lhs: or2, imm: 64 },
            Inst::Trunc { dst: tr_hi, dst_ty: Ty::I64, src_ty: Ty::I128, src: sh_hi },
            Inst::IntBin { dst: x1, ty: Ty::I64, op: IntBinOp::Xor, lhs: tr_lo, rhs: seed1 },
            Inst::IntBin { dst: x2, ty: Ty::I64, op: IntBinOp::Xor, lhs: tr_hi, rhs: seed2 },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Mul, lhs: x1, rhs: x2 },
        ];
        f1.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        f1.verify().unwrap();

        assert!(run(&mut f1));
        assert!(
            f1.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(*i, Inst::IntBin { dst, op: IntBinOp::Xor, lhs, rhs, .. } if dst == x1 && lhs == key && rhs == seed1)),
            "tr_lo must resolve directly to `key` in Xor: {:?}",
            f1.blocks[0].insts
        );
        assert!(
            f1.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(*i, Inst::IntBin { dst, op: IntBinOp::Mul, lhs, rhs, .. } if dst == out && lhs == x1 && rhs == seed2)),
            "Xor(tr_hi==0, seed2) must fold straight to `seed2` in Mul: {:?}",
            f1.blocks[0].insts
        );

        // 2. `hashbrown` hit/miss join: `bb_probe (Load [p - 16]) -> bb_hit -> bb_join (phi [bb_hit: p] [bb_miss: 0])
        //    -> bb_chk2 (p - 16 == 0) -> bb_val (Load [p - 8]) -> bb_exit`!
        let mut f2 = SsaFn::new(11, "hashbrown_hit_nonnull".into());
        let b_entry = f2.new_block();
        let b_probe = f2.new_block();
        let b_miss = f2.new_block();
        let b_hit = f2.new_block();
        let b_join = f2.new_block();
        let b_chk2 = f2.new_block();
        let b_val = f2.new_block();
        let b_exit = f2.new_block();

        let flag = f2.new_val(Ty::I64);
        let p_i64 = f2.new_val(Ty::I64);
        let acc = f2.new_val(Ty::I64);
        f2.params = vec![
            (AbiReg::Gpr(0), Ty::I64, flag),
            (AbiReg::Gpr(1), Ty::I64, p_i64),
            (AbiReg::Gpr(2), Ty::I64, acc),
        ];
        let null_ptr = f2.new_val(Ty::Ptr);
        f2.blocks[b_entry.index()].insts = vec![
            Inst::Param { dst: flag, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_i64, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: acc, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: null_ptr, ty: Ty::Ptr, val: 0 },
        ];
        f2.blocks[b_entry.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: flag,
            imm: 0,
            then_bb: b_probe,
            else_bb: b_miss,
        };

        let p_sub16 = f2.new_val(Ty::I64);
        let p_sub16_ptr = f2.new_val(Ty::Ptr);
        let loaded_k = f2.new_val(Ty::I64);
        f2.blocks[b_probe.index()].insts = vec![
            Inst::IntBinImm { dst: p_sub16, ty: Ty::I64, op: IntBinOp::Sub, lhs: p_i64, imm: 16 },
            Inst::Bitcast { dst: p_sub16_ptr, dst_ty: Ty::Ptr, src: p_sub16 },
            Inst::Load { dst: loaded_k, ty: Ty::I64, ptr: p_sub16_ptr, off: 0 },
        ];
        f2.blocks[b_probe.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: loaded_k,
            rhs: flag,
            then_bb: b_hit,
            else_bb: b_miss,
        };

        let hit_ptr = f2.new_val(Ty::Ptr);
        f2.blocks[b_hit.index()].insts = vec![Inst::Bitcast { dst: hit_ptr, dst_ty: Ty::Ptr, src: p_i64 }];
        f2.blocks[b_hit.index()].term = Terminator::Jump(b_join);

        f2.blocks[b_miss.index()].term = Terminator::Jump(b_join);

        let phi_p = f2.new_val(Ty::Ptr);
        let phi_i64 = f2.new_val(Ty::I64);
        f2.blocks[b_join.index()].phis.push(crate::ir::Phi {
            dst: phi_p,
            ty: Ty::Ptr,
            args: vec![(b_hit, hit_ptr), (b_miss, null_ptr)],
        });
        f2.blocks[b_join.index()].insts = vec![Inst::Bitcast { dst: phi_i64, dst_ty: Ty::I64, src: phi_p }];
        f2.blocks[b_join.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: phi_i64,
            imm: 0,
            then_bb: b_exit,
            else_bb: b_chk2,
        };

        let chk2_sub = f2.new_val(Ty::Ptr);
        let chk2_i64 = f2.new_val(Ty::I64);
        f2.blocks[b_chk2.index()].insts = vec![
            Inst::IntBinImm { dst: chk2_sub, ty: Ty::Ptr, op: IntBinOp::Sub, lhs: phi_i64, imm: 16 },
            Inst::Bitcast { dst: chk2_i64, dst_ty: Ty::I64, src: chk2_sub },
        ];
        f2.blocks[b_chk2.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: chk2_i64,
            imm: 0,
            then_bb: b_exit,
            else_bb: b_val,
        };

        let val_ptr = f2.new_val(Ty::Ptr);
        let loaded_v = f2.new_val(Ty::I64);
        let new_acc = f2.new_val(Ty::I64);
        f2.blocks[b_val.index()].insts = vec![
            Inst::IntBinImm { dst: val_ptr, ty: Ty::Ptr, op: IntBinOp::Add, lhs: phi_i64, imm: (-8i64) as u64 },
            Inst::Load { dst: loaded_v, ty: Ty::I64, ptr: val_ptr, off: 0 },
            Inst::IntBin { dst: new_acc, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: loaded_v },
        ];
        f2.blocks[b_val.index()].term = Terminator::Jump(b_exit);

        let res = f2.new_val(Ty::I64);
        f2.blocks[b_exit.index()].phis.push(crate::ir::Phi {
            dst: res,
            ty: Ty::I64,
            args: vec![(b_join, acc), (b_chk2, acc), (b_val, new_acc)],
        });
        f2.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        f2.verify().unwrap();

        assert!(run(&mut f2));
        let zero_brs = f2
            .blocks
            .iter()
            .filter(|b| matches!(b.term, Terminator::BrICmpImm { op: ICmpOp::Eq, imm: 0, .. }))
            .count();
        assert_eq!(
            zero_brs, 0,
            "BOTH redundant null checks (`cbz p` & `subs p-16; b.eq`) must collapse completely after phi-threading + dom-deref: {:?}",
            f2.blocks
        );

        // 3. Negative soundness: non-dominating `Load` in one arm of a diamond MUST NOT fold null check in join!
        let mut f3 = SsaFn::new(12, "nondom_load_sound".into());
        let d0 = f3.new_block();
        let d_left = f3.new_block();
        let d_right = f3.new_block();
        let d_join = f3.new_block();
        let d_null = f3.new_block();
        let d_ok = f3.new_block();
        let df = f3.new_val(Ty::I64);
        let dp = f3.new_val(Ty::Ptr);
        f3.params = vec![(AbiReg::Gpr(0), Ty::I64, df), (AbiReg::Gpr(1), Ty::Ptr, dp)];
        f3.blocks[d0.index()].insts = vec![
            Inst::Param { dst: df, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: dp, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        ];
        f3.blocks[d0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: df,
            imm: 0,
            then_bb: d_left,
            else_bb: d_right,
        };
        let dlv = f3.new_val(Ty::I64);
        f3.blocks[d_left.index()].insts = vec![Inst::Load { dst: dlv, ty: Ty::I64, ptr: dp, off: 0 }];
        f3.blocks[d_left.index()].term = Terminator::Jump(d_join);
        f3.blocks[d_right.index()].term = Terminator::Jump(d_join);
        f3.blocks[d_join.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr,
            op: ICmpOp::Eq,
            lhs: dp,
            imm: 0,
            then_bb: d_null,
            else_bb: d_ok,
        };
        let c0 = f3.new_val(Ty::I64);
        let c1 = f3.new_val(Ty::I64);
        f3.blocks[d_null.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I64, val: 0 }];
        f3.blocks[d_null.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c0)]);
        f3.blocks[d_ok.index()].insts = vec![Inst::Const { dst: c1, ty: Ty::I64, val: 1 }];
        f3.blocks[d_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c1)]);
        f3.verify().unwrap();

        let _ = run(&mut f3);
        assert!(
            f3.blocks.iter().any(|b| matches!(b.term, Terminator::BrICmpImm { ty: Ty::Ptr, op: ICmpOp::Eq, imm: 0, .. })),
            "non-dominating Load in d_left MUST NOT fold null check in d_join: {:?}",
            f3.blocks
        );
    }

    /// Wave 125 (`#3560` #7): Verifies dominated integer equality substitution + niche-discriminant `Select-Xor`
    /// equivalence + `fold_icmp_chain_to_switch` collapsing a 6-variant `TyKind::eq`-style `#[derive(PartialEq)]`
    /// linear `(d1 ^ k) | (d2 ^ k)` chain into ONE `Terminator::Switch` -> `O(1)` ARM64 jump table, executed live
    /// via `MAP_JIT` across all matching/mismatching & niche-mapped inputs!
    #[test]
    fn wave125_dom_eq_niche_partial_eq_collapses_to_switch_jump_table_live_jit() {
        let mut f = SsaFn::new(0, "_w125_niche_eq".into());
        let b0 = f.new_block();
        let b_match = f.new_block();
        let b_false = f.new_block();
        let b_def = f.new_block();

        let raw_a = f.new_val(Ty::I32);
        let raw_b = f.new_val(Ty::I32);
        let pay_a = f.new_val(Ty::I64);
        let pay_b = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::I32, raw_a),
            (AbiReg::Gpr(1), Ty::I32, raw_b),
            (AbiReg::Gpr(2), Ty::I64, pay_a),
            (AbiReg::Gpr(3), Ty::I64, pay_b),
        ];

        // Niche discriminant: `d1 = select(raw_a <= 28, zext(raw_a), 23)`, `d2 = select(raw_b <= 28, zext(raw_b), 23)`
        let za = f.new_val(Ty::I64);
        let zb = f.new_val(Ty::I64);
        let ca = f.new_val(Ty::I8);
        let cb = f.new_val(Ty::I8);
        let c23 = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let d1 = f.new_val(Ty::I64);
        let d2 = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: raw_a, ty: Ty::I32, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: raw_b, ty: Ty::I32, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: pay_a, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: pay_b, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::ZExt { dst: za, dst_ty: Ty::I64, src_ty: Ty::I32, src: raw_a },
            Inst::ZExt { dst: zb, dst_ty: Ty::I64, src_ty: Ty::I32, src: raw_b },
            Inst::ICmpImm { dst: ca, ty: Ty::I64, op: ICmpOp::ULe, lhs: za, imm: 28 },
            Inst::ICmpImm { dst: cb, ty: Ty::I64, op: ICmpOp::ULe, lhs: zb, imm: 28 },
            Inst::Const { dst: c23, ty: Ty::I64, val: 23 },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::Select { dst: d1, ty: Ty::I64, cond: ca, tval: za, fval: c23 },
            Inst::Select { dst: d2, ty: Ty::I64, cond: cb, tval: zb, fval: c23 },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: d1,
            rhs: d2,
            then_bb: b_match,
            else_bb: b_false,
        };

        let mut arms = Vec::new();
        let mut chains = vec![b_match];
        for _ in 0..6 {
            arms.push(f.new_block());
        }
        for _ in 0..5 {
            chains.push(f.new_block());
        }

        // Arm 0 (`k = 2`): pre-ZExt `I32` niche pair `(raw_a ^ 2) | (raw_b ^ 2) == 0`
        {
            let xa = f.new_val(Ty::I32);
            let xb = f.new_val(Ty::I32);
            let orv = f.new_val(Ty::I32);
            f.blocks[chains[0].index()].insts = vec![
                Inst::IntBinImm { dst: xa, ty: Ty::I32, op: IntBinOp::Xor, lhs: raw_a, imm: 2 },
                Inst::IntBinImm { dst: xb, ty: Ty::I32, op: IntBinOp::Xor, lhs: raw_b, imm: 2 },
                Inst::IntBin { dst: orv, ty: Ty::I32, op: IntBinOp::Or, lhs: xa, rhs: xb },
            ];
            f.blocks[chains[0].index()].term = Terminator::BrICmpImm {
                ty: Ty::I32,
                op: ICmpOp::Eq,
                lhs: orv,
                imm: 0,
                then_bb: arms[0],
                else_bb: chains[1],
            };
        }
        // Arm 1 (`k = 3`): exact GVN-pushed `Select(cb, zb ^ 23, 0) ^ (23 ^ 3)` + recomputed `Select(ca, za, 23)`!
        {
            let d1_dup = f.new_val(Ty::I64);
            let zb_x23 = f.new_val(Ty::I64);
            let sel_x23 = f.new_val(Ty::I64);
            let xa = f.new_val(Ty::I64);
            let xb = f.new_val(Ty::I64);
            let orv = f.new_val(Ty::I64);
            f.blocks[chains[1].index()].insts = vec![
                Inst::Select { dst: d1_dup, ty: Ty::I64, cond: ca, tval: za, fval: c23 },
                Inst::IntBinImm { dst: zb_x23, ty: Ty::I64, op: IntBinOp::Xor, lhs: zb, imm: 23 },
                Inst::Select { dst: sel_x23, ty: Ty::I64, cond: cb, tval: zb_x23, fval: c0 },
                Inst::IntBinImm { dst: xa, ty: Ty::I64, op: IntBinOp::Xor, lhs: d1_dup, imm: 3 },
                Inst::IntBinImm { dst: xb, ty: Ty::I64, op: IntBinOp::Xor, lhs: sel_x23, imm: 23 ^ 3 },
                Inst::IntBin { dst: orv, ty: Ty::I64, op: IntBinOp::Or, lhs: xa, rhs: xb },
            ];
            f.blocks[chains[1].index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: orv,
                imm: 0,
                then_bb: arms[1],
                else_bb: chains[2],
            };
        }
        // Arms 2..=5 (`k = 4, 5, 6, 7`): `(d1 ^ k) | (d2 ^ k) == 0`
        for idx in 2..6 {
            let k = (idx + 2) as u64;
            let xa = f.new_val(Ty::I64);
            let xb = f.new_val(Ty::I64);
            let orv = f.new_val(Ty::I64);
            f.blocks[chains[idx].index()].insts = vec![
                Inst::IntBinImm { dst: xa, ty: Ty::I64, op: IntBinOp::Xor, lhs: d1, imm: k },
                Inst::IntBinImm { dst: xb, ty: Ty::I64, op: IntBinOp::Xor, lhs: d2, imm: k },
                Inst::IntBin { dst: orv, ty: Ty::I64, op: IntBinOp::Or, lhs: xa, rhs: xb },
            ];
            let next_bb = if idx + 1 < 6 { chains[idx + 1] } else { b_def };
            f.blocks[chains[idx].index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: orv,
                imm: 0,
                then_bb: arms[idx],
                else_bb: next_bb,
            };
        }

        // Each arm returns `(k * 100) + (pay_a == pay_b)`.
        for (idx, &arm) in arms.iter().enumerate() {
            let k = (idx + 2) as u64;
            let eqp = f.new_val(Ty::I8);
            let eqp64 = f.new_val(Ty::I64);
            let rv = f.new_val(Ty::I64);
            f.blocks[arm.index()].insts = vec![
                Inst::ICmp { dst: eqp, ty: Ty::I64, op: ICmpOp::Eq, lhs: pay_a, rhs: pay_b },
                Inst::ZExt { dst: eqp64, dst_ty: Ty::I64, src_ty: Ty::I8, src: eqp },
                Inst::IntBinImm { dst: rv, ty: Ty::I64, op: IntBinOp::Add, lhs: eqp64, imm: k * 100 },
            ];
            f.blocks[arm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
        }
        let c_def = f.new_val(Ty::I64);
        f.blocks[b_def.index()].insts = vec![Inst::Const { dst: c_def, ty: Ty::I64, val: 999 }];
        f.blocks[b_def.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c_def)]);

        let c_false = f.new_val(Ty::I64);
        f.blocks[b_false.index()].insts = vec![Inst::Const { dst: c_false, ty: Ty::I64, val: 0 }];
        f.blocks[b_false.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c_false)]);

        f.verify().unwrap();
        assert!(run(&mut f));
        crate::gvn::run(&mut f, 3);
        f.verify().unwrap();

        let sw = f.blocks.iter().find_map(|b| match &b.term {
            Terminator::Switch { val, cases, .. } => Some((*val, cases.len())),
            _ => None,
        });
        assert_eq!(
            sw,
            Some((d1, 6)),
            "all 6 niche PartialEq arms must collapse into ONE Switch(d1, 6 cases): {:?}",
            f.blocks
        );

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::Caps;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            let ctx = concorde_gpu::MetalContext::host_only();
            let mut jm = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 1, blocks: 4 }).unwrap();
            jm.n_funcs = 1;
            jm.names = vec!["_w125_niche_eq".into()];
            let nf = crate::emit_a64::compile_fn(&f).expect("compile_fn");
            jm.native_fns = vec![Some(nf)];
            let jit = JitImage::load(&jm, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let func: extern "C" fn(u32, u32, u64, u64) -> u64 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w125_niche_eq")).unwrap() as usize) };
            for a in [0u32, 2, 3, 4, 5, 6, 7, 10, 23, 30, 100] {
                for b in [0u32, 2, 3, 4, 5, 6, 7, 10, 23, 30, 100] {
                    let da = if a <= 28 { a as u64 } else { 23 };
                    let db = if b <= 28 { b as u64 } else { 23 };
                    for (pa, pb) in [(7u64, 7u64), (7u64, 9u64)] {
                        let expected = if da != db {
                            0
                        } else if (2..=7).contains(&da) {
                            da * 100 + u64::from(pa == pb)
                        } else {
                            999
                        };
                        assert_eq!(func(a, b, pa, pb), expected, "mismatch for ({a},{b},{pa},{pb})");
                    }
                }
            }
        }
    }


    /// Wave 126 (`#3611` / `#3560` #7): Verifies `dedup_switch_arms` collapses duplicate 1-block (`ldrb; ldrb; cmp; ret`)
    /// AND 2-block (`ldr; ldr; br_icmp -> (ret 0, ldr+8; ldr+8; cmp; ret)`) `TyKind::eq`-style `Switch` arm bodies
    /// into ONE canonical copy each, preserving bit-exact execution!
    #[test]
    fn wave126_dedup_switch_arms_collapses_duplicate_partial_eq_variants() {
        let mut f = SsaFn::new(0, "_w126_dedup_sw".into());
        let b0 = f.new_block();
        let b_def = f.new_block();
        let tag = f.new_val(Ty::I64);
        let pa = f.new_val(Ty::Ptr);
        let pb = f.new_val(Ty::Ptr);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::I64, tag),
            (AbiReg::Gpr(1), Ty::Ptr, pa),
            (AbiReg::Gpr(2), Ty::Ptr, pb),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: tag, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
        ];
        let mut cases = Vec::new();
        // 3 identical 1-block `ldrb [pa]; ldrb [pb]; cmp; ret` arms (tags 0, 1, 2)
        for k in 0u64..3 {
            let bb = f.new_block();
            let a0 = f.new_val(Ty::I8);
            let b0v = f.new_val(Ty::I8);
            let eq = f.new_val(Ty::I8);
            f.blocks[bb.index()].insts = vec![
                Inst::Load { dst: a0, ty: Ty::I8, ptr: pa, off: 0 },
                Inst::Load { dst: b0v, ty: Ty::I8, ptr: pb, off: 0 },
                Inst::ICmp { dst: eq, ty: Ty::I8, op: ICmpOp::Eq, lhs: a0, rhs: b0v },
            ];
            f.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, eq)]);
            cases.push((k, bb));
        }
        // 3 identical 2-block `ldr [pa+16] == ldr [pb+16] && ldr [pa+24] == ldr [pb+24]` arms (tags 3, 4, 5)
        for k in 3u64..6 {
            let h = f.new_block();
            let t = f.new_block();
            let e = f.new_block();
            let a1 = f.new_val(Ty::I64);
            let b1 = f.new_val(Ty::I64);
            f.blocks[h.index()].insts = vec![
                Inst::Load { dst: a1, ty: Ty::I64, ptr: pa, off: 16 },
                Inst::Load { dst: b1, ty: Ty::I64, ptr: pb, off: 16 },
            ];
            f.blocks[h.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: a1,
                rhs: b1,
                then_bb: t,
                else_bb: e,
            };
            let a2 = f.new_val(Ty::I64);
            let b2 = f.new_val(Ty::I64);
            let eq2 = f.new_val(Ty::I8);
            f.blocks[t.index()].insts = vec![
                Inst::Load { dst: a2, ty: Ty::I64, ptr: pa, off: 24 },
                Inst::Load { dst: b2, ty: Ty::I64, ptr: pb, off: 24 },
                Inst::ICmp { dst: eq2, ty: Ty::I64, op: ICmpOp::Eq, lhs: a2, rhs: b2 },
            ];
            f.blocks[t.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, eq2)]);
            let z = f.new_val(Ty::I8);
            f.blocks[e.index()].insts = vec![Inst::Const { dst: z, ty: Ty::I8, val: 0 }];
            f.blocks[e.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, z)]);
            cases.push((k, h));
        }
        let c1 = f.new_val(Ty::I8);
        f.blocks[b_def.index()].insts = vec![Inst::Const { dst: c1, ty: Ty::I8, val: 1 }];
        f.blocks[b_def.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, c1)]);
        f.blocks[b0.index()].term = Terminator::Switch { val: tag, ty: Ty::I64, default: b_def, cases };
        f.verify().unwrap();

        let blocks_before = f.blocks.len();
        assert!(run(&mut f));
        f.verify().unwrap();
        let blocks_after = f.blocks.len();
        assert!(
            blocks_after <= 6,
            "6 duplicate switch arms (14 blocks) must deduplicate down to <= 6 blocks (before={blocks_before}, after={blocks_after}): {:?}",
            f.blocks
        );
    }

    #[test]
    fn wave127_dedup_switch_arms_collapses_shared_phi_ret_partial_eq() {
        // Exact `TyKind::eq` CFG shape (`#3663`): 1-field and 2-field arms all jump to a single shared
        // `bb_ret` holding `ret_phi = Phi[(arm_k, eq_k), ...]`.
        let mut f = SsaFn::new(0, "_w127_tykind_eq_phi_ret".into());
        let b0 = f.new_block();
        let b_ret = f.new_block();
        let b_def = f.new_block();
        let tag = f.new_val(Ty::I64);
        let pa = f.new_val(Ty::Ptr);
        let pb = f.new_val(Ty::Ptr);
        let c0 = f.new_val(Ty::I8);
        let c1 = f.new_val(Ty::I8);
        let ret_phi_v = f.new_val(Ty::I8);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::I64, tag),
            (AbiReg::Gpr(1), Ty::Ptr, pa),
            (AbiReg::Gpr(2), Ty::Ptr, pb),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: tag, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: c0, ty: Ty::I8, val: 0 },
            Inst::Const { dst: c1, ty: Ty::I8, val: 1 },
        ];
        let mut cases = Vec::new();
        let mut phi_args = Vec::new();
        // 4 identical 1-field `ldrb [pa+8] == ldrb [pb+8] -> Jump(b_ret)` arms (tags 0..4)
        for k in 0u64..4 {
            let bb = f.new_block();
            let a = f.new_val(Ty::I8);
            let b = f.new_val(Ty::I8);
            let eq = f.new_val(Ty::I8);
            f.blocks[bb.index()].insts = vec![
                Inst::Load { dst: a, ty: Ty::I8, ptr: pa, off: 8 },
                Inst::Load { dst: b, ty: Ty::I8, ptr: pb, off: 8 },
                Inst::ICmp { dst: eq, ty: Ty::I8, op: ICmpOp::Eq, lhs: a, rhs: b },
            ];
            f.blocks[bb.index()].term = Terminator::Jump(b_ret);
            cases.push((k, bb));
            phi_args.push((bb, eq));
        }
        // 3 identical 2-field `ldr [pa+8]==[pb+8] ? ([pa+16]==[pb+16] -> b_ret) : (0 -> b_ret)` arms (tags 4..7)
        for k in 4u64..7 {
            let h = f.new_block();
            let t = f.new_block();
            let a1 = f.new_val(Ty::I64);
            let b1 = f.new_val(Ty::I64);
            f.blocks[h.index()].insts = vec![
                Inst::Load { dst: a1, ty: Ty::I64, ptr: pa, off: 8 },
                Inst::Load { dst: b1, ty: Ty::I64, ptr: pb, off: 8 },
            ];
            f.blocks[h.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: a1,
                rhs: b1,
                then_bb: t,
                else_bb: b_ret,
            };
            phi_args.push((h, c0));
            let a2 = f.new_val(Ty::I64);
            let b2 = f.new_val(Ty::I64);
            let eq2 = f.new_val(Ty::I8);
            f.blocks[t.index()].insts = vec![
                Inst::Load { dst: a2, ty: Ty::I64, ptr: pa, off: 16 },
                Inst::Load { dst: b2, ty: Ty::I64, ptr: pb, off: 16 },
                Inst::ICmp { dst: eq2, ty: Ty::I64, op: ICmpOp::Eq, lhs: a2, rhs: b2 },
            ];
            f.blocks[t.index()].term = Terminator::Jump(b_ret);
            phi_args.push((t, eq2));
            cases.push((k, h));
        }
        f.blocks[b_def.index()].term = Terminator::Jump(b_ret);
        phi_args.push((b_def, c1));
        f.blocks[b_ret.index()].phis = vec![Phi { dst: ret_phi_v, ty: Ty::I8, args: phi_args }];
        f.blocks[b_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, ret_phi_v)]);
        f.blocks[b0.index()].term = Terminator::Switch { val: tag, ty: Ty::I64, default: b_def, cases };
        f.verify().unwrap();

        let before = f.blocks.len();
        assert!(run(&mut f));
        f.verify().unwrap();
        let after = f.blocks.len();
        assert!(
            after <= 6,
            "7 duplicate shared-Phi PartialEq arms ({before} blocks) must deduplicate to <= 6 blocks (got {after}): {:?}",
            f.blocks
        );
    }

    #[test]
    fn wave128_dedup_switch_arms_normalizes_ptr_i64_const_and_trampoline() {
        // Verifies Wave 128 `dedup_switch_arms` upgrades (`TyKind::eq` 2-field arms):
        // - Arm 0: `Load(Ptr)` + `Bitcast(I64)` + `BrICmp(Eq)` with direct `else_bb = b_ret` (phi arg = entry `c0`)
        // - Arm 1: `Load(I64)` + `BrICmp(Ne)` (swapped polarity & operands!) with `else_bb = b_tramp` (`Const(I8, 0) -> Jump(b_ret)`)
        // - Arm 2..4: duplicate `Load(Ptr)` arms using distinct `Const(I8, 0)` SSA defs
        // All 4 must collapse into a SINGLE canonical 2-block arm!
        let mut f = SsaFn::new(0, "_w128_tykind_eq_norm".into());
        let b0 = f.new_block();
        let b_ret = f.new_block();
        let b_def = f.new_block();
        let tag = f.new_val(Ty::I64);
        let pa = f.new_val(Ty::Ptr);
        let pb = f.new_val(Ty::Ptr);
        let c0_entry = f.new_val(Ty::I8);
        let c1_entry = f.new_val(Ty::I8);
        let ret_phi_v = f.new_val(Ty::I8);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::I64, tag),
            (AbiReg::Gpr(1), Ty::Ptr, pa),
            (AbiReg::Gpr(2), Ty::Ptr, pb),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: tag, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: c0_entry, ty: Ty::I8, val: 0 },
            Inst::Const { dst: c1_entry, ty: Ty::I8, val: 1 },
        ];
        let mut cases = Vec::new();
        let mut phi_args = Vec::new();

        // Arm 0: Load(Ptr) + Bitcast(I64) + BrICmp(Eq) -> direct b_ret on else
        {
            let h = f.new_block();
            let t = f.new_block();
            let p1 = f.new_val(Ty::Ptr);
            let p2 = f.new_val(Ty::Ptr);
            let i1 = f.new_val(Ty::I64);
            let i2 = f.new_val(Ty::I64);
            f.blocks[h.index()].insts = vec![
                Inst::Load { dst: p1, ty: Ty::Ptr, ptr: pa, off: 16 },
                Inst::Bitcast { dst: i1, dst_ty: Ty::I64, src: p1 },
                Inst::Load { dst: p2, ty: Ty::Ptr, ptr: pb, off: 16 },
                Inst::Bitcast { dst: i2, dst_ty: Ty::I64, src: p2 },
            ];
            f.blocks[h.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: i1,
                rhs: i2,
                then_bb: t,
                else_bb: b_ret,
            };
            phi_args.push((h, c0_entry));
            let a2 = f.new_val(Ty::Ptr);
            let b2 = f.new_val(Ty::Ptr);
            let eq2 = f.new_val(Ty::I8);
            f.blocks[t.index()].insts = vec![
                Inst::Load { dst: a2, ty: Ty::Ptr, ptr: pa, off: 24 },
                Inst::Load { dst: b2, ty: Ty::Ptr, ptr: pb, off: 24 },
                Inst::ICmp { dst: eq2, ty: Ty::Ptr, op: ICmpOp::Eq, lhs: a2, rhs: b2 },
            ];
            f.blocks[t.index()].term = Terminator::Jump(b_ret);
            phi_args.push((t, eq2));
            cases.push((0, h));
        }

        // Arm 1: Load(I64) + BrICmp(Ne, swapped rhs/lhs!) -> trampoline block defining fresh Const(I8, 0) -> Jump(b_ret)
        {
            let h = f.new_block();
            let t = f.new_block();
            let tramp = f.new_block();
            let a1 = f.new_val(Ty::I64);
            let b1 = f.new_val(Ty::I64);
            f.blocks[h.index()].insts = vec![
                Inst::Load { dst: a1, ty: Ty::I64, ptr: pa, off: 16 },
                Inst::Load { dst: b1, ty: Ty::I64, ptr: pb, off: 16 },
            ];
            f.blocks[h.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::Ne,
                lhs: b1,
                rhs: a1,
                then_bb: tramp,
                else_bb: t,
            };
            let c0_local = f.new_val(Ty::I8);
            f.blocks[tramp.index()].insts = vec![Inst::Const { dst: c0_local, ty: Ty::I8, val: 0 }];
            f.blocks[tramp.index()].term = Terminator::Jump(b_ret);
            phi_args.push((tramp, c0_local));
            let a2 = f.new_val(Ty::I64);
            let b2 = f.new_val(Ty::I64);
            let eq2 = f.new_val(Ty::I8);
            f.blocks[t.index()].insts = vec![
                Inst::Load { dst: a2, ty: Ty::I64, ptr: pa, off: 24 },
                Inst::Load { dst: b2, ty: Ty::I64, ptr: pb, off: 24 },
                Inst::ICmp { dst: eq2, ty: Ty::I64, op: ICmpOp::Eq, lhs: b2, rhs: a2 },
            ];
            f.blocks[t.index()].term = Terminator::Jump(b_ret);
            phi_args.push((t, eq2));
            cases.push((1, h));
        }

        // Arms 2..4: two more Load(I64) arms with distinct local Const(I8, 0)
        for k in 2u64..4 {
            let h = f.new_block();
            let t = f.new_block();
            let a1 = f.new_val(Ty::I64);
            let b1 = f.new_val(Ty::I64);
            let c0_k = f.new_val(Ty::I8);
            f.blocks[h.index()].insts = vec![
                Inst::Load { dst: a1, ty: Ty::I64, ptr: pa, off: 16 },
                Inst::Load { dst: b1, ty: Ty::I64, ptr: pb, off: 16 },
                Inst::Const { dst: c0_k, ty: Ty::I8, val: 0 },
            ];
            f.blocks[h.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: a1,
                rhs: b1,
                then_bb: t,
                else_bb: b_ret,
            };
            phi_args.push((h, c0_k));
            let a2 = f.new_val(Ty::I64);
            let b2 = f.new_val(Ty::I64);
            let eq2 = f.new_val(Ty::I8);
            f.blocks[t.index()].insts = vec![
                Inst::Load { dst: a2, ty: Ty::I64, ptr: pa, off: 24 },
                Inst::Load { dst: b2, ty: Ty::I64, ptr: pb, off: 24 },
                Inst::ICmp { dst: eq2, ty: Ty::I64, op: ICmpOp::Eq, lhs: a2, rhs: b2 },
            ];
            f.blocks[t.index()].term = Terminator::Jump(b_ret);
            phi_args.push((t, eq2));
            cases.push((k, h));
        }

        f.blocks[b_def.index()].term = Terminator::Jump(b_ret);
        phi_args.push((b_def, c1_entry));
        f.blocks[b_ret.index()].phis = vec![Phi { dst: ret_phi_v, ty: Ty::I8, args: phi_args }];
        f.blocks[b_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, ret_phi_v)]);
        f.blocks[b0.index()].term = Terminator::Switch { val: tag, ty: Ty::I64, default: b_def, cases };
        f.verify().unwrap();

        let before = f.blocks.len();
        assert!(run(&mut f));
        f.verify().unwrap();
        let after = f.blocks.len();
        assert!(
            after <= 5,
            "4 normalized Ptr/I64/Const/trampoline arms ({before} blocks) must collapse to <= 5 blocks (got {after}): {:?}",
            f.blocks
        );
    }

    #[test]
    fn wave134_sccp_folds_same_base_add_imm_eq_ne() {
        let mut f = SsaFn::new(0, "t".into());
        let b0 = f.new_block();
        let b_empty = f.new_block();
        let b_body = f.new_block();
        let p = f.new_val(Ty::Ptr);
        let end = f.new_val(Ty::Ptr);
        let eq_v = f.new_val(Ty::I8);
        let c0 = f.new_val(Ty::I64);
        let c1 = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: end, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p, imm: 16 },
            Inst::ICmp { dst: eq_v, ty: Ty::Ptr, op: ICmpOp::Eq, lhs: p, rhs: end },
        ];
        f.blocks[b0.index()].term =
            Terminator::BrICmp { ty: Ty::Ptr, op: ICmpOp::Eq, lhs: p, rhs: end, then_bb: b_empty, else_bb: b_body };
        f.blocks[b_empty.index()].insts = vec![Inst::Const { dst: c0, ty: Ty::I64, val: 0 }];
        f.blocks[b_empty.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c0)]);
        f.blocks[b_body.index()].insts = vec![Inst::Const { dst: c1, ty: Ty::I64, val: 42 }];
        f.blocks[b_body.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c1)]);
        f.verify().unwrap();

        assert!(run(&mut f));
        f.verify().unwrap();
        assert_eq!(
            f.blocks.len(),
            1,
            "p == p + 16 empty-slice guard must fold unconditionally to body: {:?}",
            f.blocks
        );
    }

    #[test]
    fn wave135_sccp_i128_narrow_and_dom_select_eliminates_option_v128_tag_checks() {
        let mut f = SsaFn::new(0, "opt_v128".into());
        let b0 = f.new_block();
        let b_chk1 = f.new_block();
        let b_err = f.new_block();
        let b_ok = f.new_block();
        let p_in = f.new_val(Ty::I8);
        let p_lo = f.new_val(Ty::I64);
        let p_dst = f.new_val(Ty::Ptr);
        let z0 = f.new_val(Ty::I64);
        let cond = f.new_val(Ty::I8);
        let sel = f.new_val(Ty::I64);
        let z_cond = f.new_val(Ty::I128);
        let z_zero = f.new_val(Ty::I128);
        let hi_zero = f.new_val(Ty::I128);
        let tag = f.new_val(Ty::I128);
        let zero128 = f.new_val(Ty::I128);
        let c1_64 = f.new_val(Ty::I64);
        let z_one = f.new_val(Ty::I128);
        let one128 = f.new_val(Ty::I128);
        let r_err = f.new_val(Ty::I8);
        let r_ok = f.new_val(Ty::I8);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::I8, p_in),
            (AbiReg::Gpr(1), Ty::I64, p_lo),
            (AbiReg::Gpr(2), Ty::Ptr, p_dst),
        ];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_in, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_lo, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p_dst, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::ICmpImm { dst: cond, ty: Ty::I8, op: ICmpOp::UGe, lhs: p_in, imm: 128 },
            Inst::Select { dst: sel, ty: Ty::I64, cond, tval: z0, fval: p_lo },
            Inst::ZExt { dst: z_cond, dst_ty: Ty::I128, src_ty: Ty::I8, src: cond },
            Inst::ZExt { dst: z_zero, dst_ty: Ty::I128, src_ty: Ty::I64, src: z0 },
            Inst::IntBinImm { dst: hi_zero, ty: Ty::I128, op: IntBinOp::Shl, lhs: z_zero, imm: 64 },
            Inst::IntBin { dst: tag, ty: Ty::I128, op: IntBinOp::Or, lhs: z_cond, rhs: hi_zero },
            Inst::IntBin { dst: zero128, ty: Ty::I128, op: IntBinOp::Or, lhs: z_zero, rhs: hi_zero },
        ];
        f.blocks[b0.index()].term =
            Terminator::BrICmp { ty: Ty::I128, op: ICmpOp::Eq, lhs: tag, rhs: zero128, then_bb: b_ok, else_bb: b_chk1 };
        f.blocks[b_chk1.index()].insts = vec![
            Inst::Const { dst: c1_64, ty: Ty::I64, val: 1 },
            Inst::ZExt { dst: z_one, dst_ty: Ty::I128, src_ty: Ty::I64, src: c1_64 },
            Inst::IntBin { dst: one128, ty: Ty::I128, op: IntBinOp::Or, lhs: z_one, rhs: hi_zero },
        ];
        f.blocks[b_chk1.index()].term =
            Terminator::BrICmp { ty: Ty::I128, op: ICmpOp::Ne, lhs: tag, rhs: one128, then_bb: b_ok, else_bb: b_err };
        f.blocks[b_err.index()].insts = vec![Inst::Const { dst: r_err, ty: Ty::I8, val: 1 }];
        f.blocks[b_err.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, r_err)]);
        f.blocks[b_ok.index()].insts = vec![
            Inst::Store { ty: Ty::I64, ptr: p_dst, off: 0, val: sel },
            Inst::Const { dst: r_ok, ty: Ty::I8, val: 0 },
        ];
        f.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, r_ok)]);
        f.verify().unwrap();

        assert!(run(&mut f));
        f.verify().unwrap();
        assert_eq!(f.blocks.len(), 3, "dead second i128 tag check block must collapse: {:?}", f.blocks);
        assert!(
            matches!(f.blocks[0].term, Terminator::BrICmpImm { ty: Ty::I8, op: ICmpOp::Eq, imm: 0, .. }),
            "i128 discriminant branch must narrow to I8 BrICmpImm: {:?}",
            f.blocks[0].term
        );
        let ok_store = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find_map(|i| match *i {
                Inst::Store { val, .. } => Some(val),
                _ => None,
            })
            .expect("ok store present");
        assert_eq!(ok_store, p_lo, "dominated ok-branch store must bypass Select directly to p_lo");
    }

    /// Wave 135 (`#4191`): Entry block `bb0` with a loop backedge (`preds[0] == [bb_loop]`) has an implicit
    /// function-entry edge not recorded in `preds[0]`, so `fold_dom_deref_nonnull_branches` MUST NEVER treat the
    /// backedge condition (`v == 0`) as dominating `bb0` (previously miscompiled `tokio::runtime::task::id::Id::next`
    /// into an unconditional infinite loop!).
    #[test]
    fn wave135_sccp_entry_block_backedge_never_propagates_edge_facts_live_jit() {
        use crate::ir::{AtomicOrd, AtomicRmwOp};
        use std::sync::atomic::{AtomicU64, Ordering};
        let ctr = AtomicU64::new(0);
        let ctr_addr = (&ctr as *const AtomicU64) as u64;
        let mut f = SsaFn::new(0, "_w135_id_next".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b_ret = f.new_block();
        let p_ctr = f.new_val(Ty::Ptr);
        let c1 = f.new_val(Ty::I64);
        let old = f.new_val(Ty::I64);
        // Zero-arg fn whose entry block `b0` is itself the loop header (`preds[0] == [b1]`), matching `Id::next`!
        f.blocks[b0.index()].insts = vec![
            Inst::Const { dst: p_ctr, ty: Ty::Ptr, val: ctr_addr },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b1);
        f.blocks[b1.index()].insts = vec![Inst::AtomicRmw {
            dst: old,
            ty: Ty::I64,
            op: AtomicRmwOp::Add,
            ord: AtomicOrd::Relaxed,
            ptr: p_ctr,
            val: c1,
        }];
        // Mirrors `Id::next`: retry via backedge into entry `b0` iff fetched value == 0, else return `old`!
        f.blocks[b1.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: old, imm: 0, then_bb: b0, else_bb: b_ret };
        f.blocks[b_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, old)]);
        f.verify().unwrap();

        run(&mut f);
        f.verify().unwrap();

        assert!(
            f.blocks.iter().any(|b| matches!(b.term, Terminator::Ret(_))),
            "entry-block backedge must NOT fold exit branch into unconditional infinite loop: {:?}",
            f.blocks
        );
        assert!(
            f.blocks.iter().any(|b| matches!(b.term, Terminator::BrICmpImm { .. })),
            "conditional retry branch must remain intact: {:?}",
            f.blocks
        );

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::Caps;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            let ctx = concorde_gpu::MetalContext::host_only();
            let mut jm = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 1, blocks: 4 }).unwrap();
            jm.n_funcs = 1;
            jm.names = vec!["_w135_id_next".into()];
            let nf = crate::emit_a64::compile_fn(&f).expect("compile_fn");
            jm.native_fns = vec![Some(nf)];
            let jit = JitImage::load(&jm, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let func: extern "C" fn() -> u64 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w135_id_next")).unwrap() as usize) };
            // First fetch returns 0 (retries via backedge to b0), second fetch returns 1 (exits!).
            assert_eq!(func(), 1);
            assert_eq!(ctr.load(Ordering::Relaxed), 2);
            // Next call fetches 2 and returns immediately without looping.
            assert_eq!(func(), 2);
            assert_eq!(ctr.load(Ordering::Relaxed), 3);
        }
    }
}
