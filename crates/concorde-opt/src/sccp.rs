//! Wegman-Zadeck Sparse Conditional Constant Propagation (SCCP) + CFG simplification.
//!
//! Propagates constants across SSA values and conditional branches simultaneously, folds
//! constant branches/switches to unconditional jumps, removes unreachable blocks, eliminates
//! trivial `Phi` nodes, threads empty jump trampolines, and merges single-predecessor chains.

use std::sync::atomic::{AtomicBool, Ordering};

use concorde_codegen::ir::{ModuleBuf, RelocTarget};
use concorde_codegen::opcodes::OP_GLOBALADDR;
use crate::attrs::FnAttrs;
use crate::inline::compute_fn_op_ranges;
use crate::ir::{
    Block, BlockId, CallTarget, FCmpOp, FltBinOp, FltUnOp, GlobalKind, ICmpOp, Inst, IntBinOp, IntUnOp, OvfOp, SsaFn,
    Terminator, Ty, Val,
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

impl<'a> ReadOnlyData<'a> {
    #[allow(dead_code)]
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

        let mutable: Vec<AtomicBool> = (0..items.len()).map(|_| AtomicBool::new(false)).collect();
        let abort_all = AtomicBool::new(false);
        let mark_mut_off = |off: u32| {
            if let Some(idx) = find_item(off) {
                mutable[idx].store(true, Ordering::Relaxed);
            } else {
                abort_all.store(true, Ordering::Relaxed);
            }
        };

        // 2. Mark exported data symbols, personality slot, and any `RelocTarget::Data` targets mutable.
        for &(_, off) in &m.data_exports {
            mark_mut_off(off);
        }
        if let Some((_, off)) = m.personality {
            mark_mut_off(off);
        }
        for r in m.relocs.iter().chain(m.tdata_relocs.iter()) {
            if let RelocTarget::Data(off) = r.target {
                mark_mut_off(off);
                if r.addend != 0
                    && let Some(adj) = off.checked_add(r.addend)
                    && adj < data_len_u32
                {
                    mark_mut_off(adj);
                }
            }
        }
        if abort_all.load(Ordering::Relaxed) {
            return Self { data, ro_ranges: Vec::new(), ro_items: Vec::new(), fn_slots: Vec::new() };
        }

        // 3. Parallel scan across ALL lifted & unlifted functions in the closed program.
        let fn_ranges_ref: &[(u32, u32)] = &fn_ranges;
        let mutable_ref: &[AtomicBool] = &mutable;
        let abort_ref = &abort_all;
        shared_pool().for_each_claimed(n_funcs, 32, |fid| {
            if abort_ref.load(Ordering::Relaxed) {
                return;
            }
            let Some(f) = fns[fid].as_ref() else {
                // Unlifted fallback function: conservatively mark every referenced `Data` item mutable.
                if let Some(&(st, en)) = fn_ranges_ref.get(fid)
                    && en > st
                {
                    for op in &ops[st as usize..en as usize] {
                        if op.code == OP_GLOBALADDR && (op.flags & 7) == 0 {
                            if let Some(idx) = find_item(op.a) {
                                mutable_ref[idx].store(true, Ordering::Relaxed);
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
                    && mutable_ref[idx].load(Ordering::Relaxed)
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

        if abort_all.load(Ordering::Relaxed) {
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
            if len == 0 || mutable[i].load(Ordering::Relaxed) {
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

/// Runs Wegman-Zadeck SCCP + direct & immutable-vtable devirtualization + CFG simplification on `f`.
pub fn run_with_vtables(f: &mut SsaFn, vtable_fns: Option<&FxMap<u32, u32>>) -> bool {
    run_with_all_data(f, vtable_fns, None, None)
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
    changed |= run_sccp(f, vtable_fns, rodata, ro_data);
    changed |= simplify_cfg(f);
    changed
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

    // Build sparse use-lists (`uses[v]`) for O(1) incremental propagation.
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

    let mut lat = vec![Lat::Top; nv];
    let mut exec_block = vec![false; nb];
    let mut exec_edges: FxSet<(u32, u32)> = FxSet::default();
    let mut cfg_wl: Vec<(u32, u32)> = Vec::with_capacity(nb * 2);
    let mut ssa_wl: Vec<u32> = Vec::with_capacity(nv.min(256));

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
                    (Lat::RodataAddr(a), Lat::RodataAddr(b)) if matches!(op, ICmpOp::Eq | ICmpOp::Ne) => {
                        Lat::Const(u64::from(if op == ICmpOp::Eq { a == b } else { a != b }))
                    }
                    (s, Lat::Const(0)) | (Lat::Const(0), s)
                        if s.is_nonnull_sym() && matches!(op, ICmpOp::Eq | ICmpOp::Ne) && matches!(ty, Ty::Ptr | Ty::I64) =>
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
                    s if s.is_nonnull_sym() && imm == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) && matches!(ty, Ty::Ptr | Ty::I64) => {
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
                s if s.is_nonnull_sym() && *imm == 0 && matches!(*op, ICmpOp::Eq | ICmpOp::Ne) && matches!(*ty, Ty::Ptr | Ty::I64) => {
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

    // Main Wegman-Zadeck worklist loop.
    while !cfg_wl.is_empty() || !ssa_wl.is_empty() {
        while let Some((_, dst)) = cfg_wl.pop() {
            let bi = dst as usize;
            let first = !exec_block[bi];
            exec_block[bi] = true;
            for pi in 0..f.blocks[bi].phis.len() {
                eval_phi(f, bi, pi, &mut lat, &exec_edges, &mut ssa_wl);
            }
            if first {
                for ii in 0..f.blocks[bi].insts.len() {
                    eval_inst(f, bi, ii, &mut lat, &mut exec_edges, &mut cfg_wl, &mut ssa_wl);
                }
                eval_term(f, bi, &lat, &mut exec_edges, &mut cfg_wl);
            }
        }
        while let Some(v) = ssa_wl.pop() {
            for &site in &uses[v as usize] {
                match site {
                    UseSite::Phi(b, pi) if exec_block[b as usize] => {
                        eval_phi(f, b as usize, pi as usize, &mut lat, &exec_edges, &mut ssa_wl);
                    }
                    UseSite::Inst(b, ii) if exec_block[b as usize] => {
                        eval_inst(f, b as usize, ii as usize, &mut lat, &mut exec_edges, &mut cfg_wl, &mut ssa_wl);
                    }
                    UseSite::Term(b) if exec_block[b as usize] => {
                        eval_term(f, b as usize, &lat, &mut exec_edges, &mut cfg_wl);
                    }
                    _ => {}
                }
            }
        }
    }

    // Materialize folded constants & simplify constant terminators.
    let mut changed = false;
    let mut new_consts: Vec<(usize, Val, Ty, u64)> = Vec::new();
    for bi in 0..nb {
        if !exec_block[bi] {
            continue;
        }
        // Replace constant Phis with `Const` instructions at the top of the block.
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
                } else {
                    None
                }
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                if then_bb == else_bb {
                    Some(Terminator::Jump(*then_bb))
                } else if let Lat::Const(a) = lat[lhs.index()] {
                    fold_icmp(*ty, *op, a, *imm).map(|c| Terminator::Jump(if c != 0 { *then_bb } else { *else_bb }))
                } else if lat[lhs.index()].is_nonnull_sym()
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
                _ if cases.is_empty() => Some(Terminator::Jump(*default)),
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
    for (bi, dst, ty, val) in new_consts {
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
    let mut changed = false;
    for _ in 0..8 {
        let mut round = false;
        round |= compact_unreachable_blocks(f);
        round |= simplify_trivial_phis(f);
        round |= thread_empty_jumps(f);
        round |= drop_empty_blocks(f);
        round |= merge_single_pred_blocks(f);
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
    let rpo = f.rpo();
    let mut reach = vec![false; nb];
    for &b in &rpo {
        reach[b.index()] = true;
    }
    let preds = f.preds();
    let mut changed = false;

    // Prune phi args whose predecessor is not an actual reachable predecessor of the block.
    for &b in &rpo {
        let bi = b.index();
        let ps = &preds[bi];
        for phi in &mut f.blocks[bi].phis {
            let before = phi.args.len();
            phi.args.retain(|&(p, _)| reach[p.index()] && ps.contains(&p));
            if phi.args.len() != before {
                changed = true;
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
    let preds = f.preds();
    let is_lpad = collect_lpad_targets(f);
    let mut merged_into = vec![false; nb];
    let mut repl: Vec<Val> = (0..f.val_ty.len() as u32).map(Val).collect();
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
        // A call that can unwind stays the last instruction of its block (`SsaFn::cut_after_unwinding_calls`).
        if matches!(f.blocks[ai].insts.last(), Some(Inst::Call(ci)) if ci.lpad.is_some()) {
            continue;
        }

        // Resolve `B`'s single-pred Phis.
        let b_phis = std::mem::take(&mut f.blocks[bi].phis);
        for phi in b_phis {
            if let Some(&(_, v)) = phi.args.first() {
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
}
