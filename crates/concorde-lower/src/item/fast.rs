//! Fast-path IR lowering helpers for pointers, slices, `Vec`/`String`, `Pin`, `Cell`, bit swaps, and primitive refs.

use crate::R;
use crate::expr::V;
use crate::fx::{Base, Fx, Pl};
use crate::inst::Key;
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_layout::data::{FieldsShape, TagEncoding, Variants};
use concorde_ty::consts::tk;

impl Fx<'_, '_, '_> {
    pub(super) fn is_pointee_kind(&mut self, ty: u32, kind: u32) -> bool {
        self.cx.pointee(ty).is_some_and(|p| self.cx.tkind(p) == kind)
    }

    pub(super) fn is_thin_ptr_ty(&mut self, ty: u32) -> R<bool> {
        let tl = self.tl(ty)?;
        Ok(is_thin_ptr(&tl))
    }

    pub(super) fn fast_ptr_id(&mut self, v: V, t0: u32, ret: u32, allow_fat: bool) -> R<Option<V>> {
        let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
        if is_thin_ptr(&vtl) && is_thin_ptr(&rtl) {
            return Ok(Some(V::Sc(self.sc(v, TY_PTR)?, TY_PTR)));
        }
        if allow_fat && vtl.l.size == 16 && rtl.l.size == 16 && self.cx.is_fat(t0) {
            if let (d, Some(m)) = self.ptr_parts(v, t0)? {
                return Ok(Some(self.fat_v(d, m)));
            }
        }
        Ok(None)
    }

    pub(super) fn vec_or_string_fat_slice(&mut self, v0: V, t0: u32, ret: u32) -> R<Option<V>> {
        if !self.is_thin_ptr_ty(t0)?
            || self.tl(ret)?.l.size != 16
            || !self.cx.pointee(ret).is_some_and(|p| matches!(self.cx.tkind(p), tk::SLICE | tk::STR))
        {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        let vp = self.sc(v0, TY_PTR)?;
        let ptr = self.ld(Pl::ptr(vp).at(base_off + offs.ptr_off), TY_PTR);
        let len = self.ld(Pl::ptr(vp).at(base_off + offs.len_off), TY_I64);
        Ok(Some(self.fat_v(ptr, len)))
    }

    #[inline]
    pub(super) fn take_sret_dst(&mut self, ret: u32) -> Option<Pl> {
        match self.sret_dst {
            Some((t, d)) if t == ret => {
                self.sret_dst = None;
                Some(d)
            }
            _ => None,
        }
    }

    #[inline]
    pub(super) fn is_built_arg(&self, v: V) -> bool {
        matches!(v, V::Mem(q) if self.built_args.iter().any(|&b| crate::expr::same_pl(b, q)))
    }

    #[inline]
    pub(crate) fn consume_built_arg(&mut self, v: V) -> bool {
        if let V::Mem(q) = v
            && let Some(i) = self.built_args.iter().position(|&b| crate::expr::same_pl(b, q))
        {
            self.built_args.swap_remove(i);
            return true;
        }
        false
    }

    pub(super) fn fast_ptr_load(&mut self, v: V, t0: u32, ret: u32, max_copy: u64) -> R<Option<V>> {
        if !self.is_thin_ptr_ty(t0)? {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        if rtl.l.size == 0 {
            return Ok(Some(V::Zst));
        }
        if let Some(rty) = rtl.sc {
            if rty != TY_I128 {
                let p = self.sc(v, TY_PTR)?;
                return Ok(Some(V::Sc(self.ld(Pl::ptr(p), rty), rty)));
            }
        }
        if max_copy > 0 && rtl.l.size <= max_copy && rtl.l.size < crate::place::HUGE as u64 {
            let p = self.sc(v, TY_PTR)?;
            let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
            self.copy(dst, Pl::ptr(p), rtl.size);
            return Ok(Some(self.load_v(dst, &rtl)));
        }
        Ok(None)
    }

    pub(super) fn fast_ptr_store(&mut self, vp: V, tp: u32, vv: V, tv: u32, ret: u32, max_copy: u64) -> R<Option<V>> {
        if self.tl(ret)?.l.size != 0 || !self.is_thin_ptr_ty(tp)? {
            return Ok(None);
        }
        let vtl = self.tl(tv)?;
        if vtl.l.size == 0 {
            self.consume_built_arg(vv);
            return Ok(Some(V::Zst));
        }
        if let Some(vty) = vtl.sc {
            if vty != TY_I128 {
                let p = self.sc(vp, TY_PTR)?;
                let val = self.sc(vv, vty)?;
                self.st(Pl::ptr(p), vty, val);
                return Ok(Some(V::Zst));
            }
        }
        if vtl.l.size <= max_copy && vtl.l.size < crate::place::HUGE as u64 {
            let p = self.sc(vp, TY_PTR)?;
            self.consume_built_arg(vv);
            self.store_v(Pl::ptr(p), vv, &vtl);
            return Ok(Some(V::Zst));
        }
        Ok(None)
    }

    /// Branchless `if bit8 != 0 { ptr } else { null }` via 1-op `OP_SELECT(TY_PTR, sub=1)`
    /// (lifts directly to `Inst::Select` -> ARM64 `csel x, y, xzr, cond` / x86_64 `cmovne`).
    pub(super) fn mask_ptr_by_bool(&mut self, ptr: Slot, bit8: Slot) -> Slot {
        let out = self.tmp(TY_PTR);
        self.b.op(OP_SELECT, TY_PTR, 1, out, bit8, ptr);
        out
    }

    /// Wrapping `base + idx * size` (`TY_I64`, never marks `nonnull`): safe for speculative out-of-bounds
    /// address computation masked immediately by [`Self::mask_ptr_by_bool`] (e.g. checked `slice.get(i)` / `last()`).
    pub(super) fn scaled_ptr_wrapping(&mut self, base: Slot, idx: Slot, size: u32) -> Slot {
        let d = self.tmp(TY_PTR);
        if size.is_power_of_two() && size <= 16 {
            self.b.op(OP_PTRIDX, TY_I64, size.trailing_zeros() as u16, d, base, idx);
        } else {
            let sz = self.konst(TY_I64, size as u64);
            let off = self.b.bin_new(OP_MUL, TY_I64, idx, sz);
            self.b.bin(OP_ADD, TY_I64, d, base, off);
        }
        d
    }

    /// Branchless `if bit != 0 { when_true } else { when_false }` via `when_false ^ ((when_true ^ when_false) & -bit)`.
    pub(super) fn select_by_bit(&mut self, bit: Slot, when_true: Slot, when_false: Slot, op_ty: u8, out_ty: u8) -> Slot {
        let mask = self.tmp(op_ty);
        self.b.op(OP_NEG, op_ty, 0, mask, bit, 0);
        let diff = self.b.bin_new(OP_XOR, op_ty, when_true, when_false);
        let masked = self.b.bin_new(OP_AND, op_ty, diff, mask);
        let out = self.tmp(out_ty);
        self.b.bin(OP_XOR, op_ty, out, when_false, masked);
        out
    }

    pub(crate) fn is_adt_path(&mut self, ty: u32, path: &str) -> bool {
        if self.cx.tkind(ty) != tk::ADT {
            return false;
        }
        let def = self.cx.ent(ty)[1];
        self.cx.path_str(def) == path
    }

    pub(super) fn is_cell_ref(&mut self, ref_ty: u32, elem_ty: u32) -> R<bool> {
        let Some(cell_ty) = self.cx.pointee(ref_ty) else { return Ok(false) };
        Ok(self.is_adt_path(cell_ty, "core::cell::Cell") && self.tl(cell_ty)?.l.size == self.tl(elem_ty)?.l.size)
    }

    pub(super) fn fast_transparent_id(&mut self, v: V, t0: u32, ret: u32) -> R<Option<V>> {
        let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
        if vtl.l.size != rtl.l.size || vtl.l.size >= crate::place::HUGE as u64 {
            return Ok(None);
        }
        if vtl.size == 0 {
            self.consume_built_arg(v);
            return Ok(Some(V::Zst));
        }
        match (vtl.sc, rtl.sc) {
            (Some(vty), Some(rty))
                if vty == rty || (matches!(vty, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64)) =>
            {
                return Ok(Some(V::Sc(self.sc(v, vty)?, rty)));
            }
            (Some(vty), None) => {
                let s = self.sc(v, vty)?;
                let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align.max(vtl.align)));
                self.st(dst, vty, s);
                return Ok(Some(V::Mem(dst)));
            }
            (None, Some(rty)) => {
                self.consume_built_arg(v);
                let p = self.v_place(v, &vtl);
                return Ok(Some(V::Sc(self.ld(p, rty), rty)));
            }
            (None, None) => {
                let was_built = self.consume_built_arg(v);
                if let Some(dst) = self.take_sret_dst(ret) {
                    self.store_v(dst, v, &vtl);
                    return Ok(Some(V::Mem(dst)));
                }
                if was_built && !self.colouring() && vtl.align >= rtl.align && let V::Mem(src) = v {
                    return Ok(Some(V::Mem(src)));
                }
                let dst = self.obj(rtl.size, rtl.align.max(vtl.align));
                self.store_v(dst, v, &vtl);
                return Ok(Some(V::Mem(dst)));
            }
            _ => {}
        }
        Ok(None)
    }

    /// 1-instruction hardware byte-swap (`OP_BITOP sub=2`: `rev16`/`rev32`/`rev64` on ARM64, `bswap` on x86_64)
    /// for `TY_I16..=TY_I64`, and 2-op paired 64-bit swap for `TY_I128`.
    pub(crate) fn bswap_scalar(&mut self, x: Slot, ty: u8) -> Slot {
        match ty {
            TY_I16 | TY_I32 | TY_I64 => {
                let d = self.tmp(ty);
                self.b.op(OP_BITOP, ty, 2, d, x, 0);
                d
            }
            TY_I128 => {
                let (lo, hi) = (
                    self.ld(Pl { b: Base::Fr(x), off: 0, meta: None }, TY_I64),
                    self.ld(Pl { b: Base::Fr(x), off: 8, meta: None }, TY_I64),
                );
                let (slo, shi) = (self.bswap_scalar(lo, TY_I64), self.bswap_scalar(hi, TY_I64));
                let d = self.tmp(TY_I128);
                self.st(Pl { b: Base::Fr(d), off: 0, meta: None }, TY_I64, shi);
                self.st(Pl { b: Base::Fr(d), off: 8, meta: None }, TY_I64, slo);
                d
            }
            _ => x,
        }
    }

    /// `Pin::<&T>::as_ref(&self) -> Pin<&T>` / `Pin::<&mut T>::as_mut(&mut self) -> Pin<&mut T>` (thin or fat):
    /// fires ONLY when the inner `Ptr` is directly `&U`/`&mut U` matching `ret`'s inner pointee `U` (never `Box`/`Rc`).
    pub(super) fn pin_as_ref_mut_fast(&mut self, v0: V, t0: u32, ret: u32) -> R<Option<V>> {
        if !self.is_thin_ptr_ty(t0)? {
            return Ok(None);
        }
        let Some(pin_ty) = self.cx.pointee(t0) else { return Ok(None) };
        if self.cx.tkind(pin_ty) != tk::ADT || self.cx.tkind(ret) != tk::ADT {
            return Ok(None);
        }
        let pe = self.cx.ent(pin_ty);
        let re = self.cx.ent(ret);
        if self.cx.path_str(pe[1]) != "core::pin::Pin" || self.cx.path_str(re[1]) != "core::pin::Pin" {
            return Ok(None);
        }
        let (pargs, rargs) = (self.cx.list(pe[2]), self.cx.list(re[2]));
        let (Some(&ptr_ty), Some(&rptr_ty)) = (pargs.first(), rargs.first()) else { return Ok(None) };
        if !matches!(self.cx.tkind(ptr_ty), tk::REF | tk::REF_MUT)
            || !matches!(self.cx.tkind(rptr_ty), tk::REF | tk::REF_MUT)
            || self.cx.pointee(ptr_ty) != self.cx.pointee(rptr_ty)
        {
            return Ok(None);
        }
        if self.tl(pin_ty)?.l.size != self.tl(ret)?.l.size {
            return Ok(None);
        }
        self.fast_ptr_load(v0, t0, ret, 16)
    }

    /// Direct thin-pointer arithmetic for `ptr::{add, sub, byte_add, byte_sub}` and `NonNull::{add, sub, byte_add, byte_sub}`.
    pub(super) fn ptr_arith_fast(&mut self, name: &str, v0: V, t0: u32, v1: V) -> R<Option<V>> {
        let p = self.sc(v0, TY_PTR)?;
        let cnt = self.sc(v1, TY_I64)?;
        if matches!(name, "byte_add" | "byte_sub") {
            let d = self.tmp(TY_PTR);
            if name == "byte_add" {
                let ty = self.step_ty();
                self.b.bin(OP_ADD, ty, d, p, cnt);
            } else {
                self.b.bin(OP_SUB, TY_I64, d, p, cnt);
            }
            return Ok(Some(V::Sc(d, TY_PTR)));
        }
        let elem_ty = match self.cx.pointee(t0) {
            Some(pt) => pt,
            None if self.cx.tkind(t0) == tk::ADT => {
                let e = self.cx.ent(t0);
                if self.cx.path_str(e[1]) != "core::ptr::non_null::NonNull" {
                    return Ok(None);
                }
                let Some(&et) = self.cx.list(e[2]).first() else { return Ok(None) };
                et
            }
            None => return Ok(None),
        };
        let etl = self.tl(elem_ty)?;
        if etl.l.size > u32::MAX as u64 {
            return Ok(None);
        }
        let esz = etl.l.size as u32;
        if esz == 0 {
            return Ok(Some(V::Sc(p, TY_PTR)));
        }
        if name == "add" {
            return Ok(Some(V::Sc(self.scaled_ptr(p, cnt, esz), TY_PTR)));
        }
        let bytes = if esz == 1 {
            cnt
        } else {
            let k = self.konst(TY_I64, esz as u64);
            self.b.bin_new(OP_MUL, TY_I64, cnt, k)
        };
        let d = self.tmp(TY_PTR);
        self.b.bin(OP_SUB, TY_I64, d, p, bytes);
        Ok(Some(V::Sc(d, TY_PTR)))
    }

    /// Branchless `cond_i8 != 0 ? when_true : when_false` for scalar integer/pointer `ty` (`<= 8 B`), emitting
    /// `OP_SELECT(sub=0)` (lifting straight to `Inst::Select` -> ARM64 `csel` / x86_64 `cmovne`!).
    pub(crate) fn select_scalar(&mut self, ty: u8, cond_i8: Slot, when_true: Slot, when_false: Slot) -> Slot {
        let sz = crate::place::tsize(ty);
        let pair = self.b.slot_bytes(2 * sz, sz);
        self.fr_top = self.fr_top.max(pair.saturating_add(2 * sz));
        self.b.copy(ty, pair, when_true);
        self.b.copy(ty, pair + sz, when_false);
        let out = self.tmp(ty);
        self.b.op(OP_SELECT, ty, 0, out, cond_i8, pair);
        out
    }

    /// Emits `val != imm` as `TY_I8` (`0`/`1`), using 1-op `OP_ICMP_NE(sub=1)` when `imm < 4096` (supports `TY_PTR`
    /// with zero `OP_CONST`), and falling back to `OP_ICMP_NE(sub=0)` on `INT_TYS` otherwise.
    pub(crate) fn cmp_ne_imm(&mut self, ty: u8, val: Slot, imm: u64) -> Slot {
        if imm < 4096 {
            let out = self.tmp(TY_I8);
            self.b.op(OP_ICMP_NE, ty, 1, out, val, imm as u32);
            out
        } else {
            let cmp_ty = if ty == TY_PTR { TY_I64 } else { ty };
            let k = self.konst(cmp_ty, imm);
            self.b.cmp_new(OP_ICMP_NE, cmp_ty, val, k)
        }
    }

    /// Emits `val == imm` as `TY_I8` (`0`/`1`), using 1-op `OP_ICMP_EQ(sub=1)` when `imm < 4096` (supports `TY_PTR`
    /// with zero `OP_CONST`), and falling back to `OP_ICMP_EQ(sub=0)` on `INT_TYS` otherwise.
    pub(crate) fn cmp_eq_imm(&mut self, ty: u8, val: Slot, imm: u64) -> Slot {
        if imm < 4096 {
            let out = self.tmp(TY_I8);
            self.b.op(OP_ICMP_EQ, ty, 1, out, val, imm as u32);
            out
        } else {
            let cmp_ty = if ty == TY_PTR { TY_I64 } else { ty };
            let k = self.konst(cmp_ty, imm);
            self.b.cmp_new(OP_ICMP_EQ, cmp_ty, val, k)
        }
    }

    /// Emits `if val != imm { goto target }`, using 1-op `OP_JMP_NE(sub=1)` when `imm < 4096` (supports `TY_PTR`
    /// with zero `OP_CONST`), and falling back to `OP_JMP_NE(sub=0)` on `INT_TYS` otherwise.
    pub(crate) fn jmp_ne_imm(&mut self, ty: u8, val: Slot, imm: u64, target: concorde_codegen::ir::Block) {
        if imm < 4096 {
            self.b.op(OP_JMP_NE, ty, 1, target.0, val, imm as u32);
        } else {
            let cmp_ty = if ty == TY_PTR { TY_I64 } else { ty };
            let k = self.konst(cmp_ty, imm);
            self.b.jmp_cmp(OP_JMP_NE, cmp_ty, val, k, target);
        }
    }

    /// Emits `if val == imm { goto target }`, using 1-op `OP_JMP_EQ(sub=1)` when `imm < 4096` (supports `TY_PTR`
    /// with zero `OP_CONST`), and falling back to `OP_JMP_EQ(sub=0)` on `INT_TYS` otherwise.
    pub(crate) fn jmp_eq_imm(&mut self, ty: u8, val: Slot, imm: u64, target: concorde_codegen::ir::Block) {
        if imm < 4096 {
            self.b.op(OP_JMP_EQ, ty, 1, target.0, val, imm as u32);
        } else {
            let cmp_ty = if ty == TY_PTR { TY_I64 } else { ty };
            let k = self.konst(cmp_ty, imm);
            self.b.jmp_cmp(OP_JMP_EQ, cmp_ty, val, k, target);
        }
    }

    /// Dynamically verifies `core::slice::iter::{Iter, IterMut}`'s `(ptr, end_or_len, _marker)` layout from `AdtTable`,
    /// returning `(ptr_off, end_off, elem_ty, elem_sz)` strictly for non-ZST `T` (`elem_sz > 0`).
    pub(crate) fn slice_iter_layout(&mut self, iter_ty: u32) -> R<Option<(u32, u32, u32, u32)>> {
        if self.cx.tkind(iter_ty) != tk::ADT {
            return Ok(None);
        }
        let id = self.cx.ent(iter_ty)[1];
        let ipath = self.cx.path_str(id);
        if !matches!(ipath, "core::slice::iter::Iter" | "core::slice::iter::IterMut") {
            return Ok(None);
        }
        let iter_tl = self.tl(iter_ty)?;
        if iter_tl.l.size != 16 {
            return Ok(None);
        }
        let ftys = self.field_tys(iter_ty, 0)?;
        if ftys.len() != 3 {
            return Ok(None);
        }
        let (f0, f1, f2) = (self.tl(ftys[0])?, self.tl(ftys[1])?, self.tl(ftys[2])?);
        if !is_thin_ptr(&f0) || !is_thin_ptr(&f1) || f2.l.size != 0 {
            return Ok(None);
        }
        let Some(elem_ty) = self.cx.pointee(ftys[1]) else { return Ok(None) };
        let etl = self.tl(elem_ty)?;
        if etl.l.size == 0 || etl.l.size > u32::MAX as u64 {
            return Ok(None);
        }
        let ptr_off = self.field_off(&iter_tl, 0, 0)?;
        let end_off = self.field_off(&iter_tl, 0, 1)?;
        Ok(Some((ptr_off, end_off, elem_ty, etl.l.size as u32)))
    }

    /// 0-block branchless `<core::slice::Iter<'_, T> as Iterator>::next` / `next_back` (and `IterMut`) for non-ZST `T`.
    pub(super) fn slice_iter_next_fast(&mut self, v0: V, t0: u32, ret: u32, back: bool) -> R<Option<V>> {
        if !self.is_thin_ptr_ty(t0)? {
            return Ok(None);
        }
        let Some(iter_ty) = self.cx.pointee(t0) else { return Ok(None) };
        let Some((ptr_off, end_off, _elem_ty, elem_sz)) = self.slice_iter_layout(iter_ty)? else { return Ok(None) };
        let rtl = self.tl(ret)?;
        if !is_thin_ptr(&rtl) || !is_niche_some_at_0(&rtl, true) {
            return Ok(None);
        }
        let sp = self.sc(v0, TY_PTR)?;
        let cur = self.ld(Pl::ptr(sp).at(ptr_off), TY_PTR);
        let end = self.ld(Pl::ptr(sp).at(end_off), TY_PTR);
        let has_more = self.b.cmp_new(OP_ICMP_NE, TY_I64, cur, end);
        let has64 = self.zext64(has_more, TY_I8);
        let out_ptr = if back {
            let step = if elem_sz == 1 {
                has64
            } else {
                let k = self.konst(TY_I64, elem_sz as u64);
                self.b.bin_new(OP_MUL, TY_I64, has64, k)
            };
            let prev_p = self.tmp(TY_PTR);
            self.b.bin(OP_SUB, TY_I64, prev_p, end, step);
            self.st(Pl::ptr(sp).at(end_off), TY_PTR, prev_p);
            prev_p
        } else {
            let next_p = self.scaled_ptr(cur, has64, elem_sz);
            self.st(Pl::ptr(sp).at(ptr_off), TY_PTR, next_p);
            cur
        };
        Ok(Some(V::Sc(self.mask_ptr_by_bool(out_ptr, has_more), TY_PTR)))
    }

    /// Whether `t`'s `Clone::clone` is guaranteed in `core` to be a pure bitwise copy (primitives, raw pointers, `&U`).
    #[inline]
    pub(crate) fn is_bitwise_clone_ty(&mut self, t: u32) -> bool {
        matches!(
            self.cx.tkind(t),
            tk::INT | tk::UINT | tk::BOOL | tk::CHAR | tk::FLOAT | tk::PTR_CONST | tk::PTR_MUT | tk::REF
        )
    }

    /// 0-block branchless `<[T]>::first` / `first_mut` / `last` / `last_mut` (and direct `&Vec`/`&IndexVec` forms:
    /// `len != 0 ? Some(ptr) : None`), emitting 1-op `OP_SELECT(TY_PTR, sub=1)` with zero spill & zero tag round-trip.
    pub(super) fn slice_first_last_fast(&mut self, v0: V, t0: u32, ret: u32, is_last: bool) -> R<Option<V>> {
        let rtl = self.tl(ret)?;
        if !is_thin_ptr(&rtl) || !is_niche_some_at_0(&rtl, true) {
            return Ok(None);
        }
        let Some(pt) = self.cx.pointee(t0) else { return Ok(None) };
        let (base, len, elem_sz) = if self.cx.tkind(pt) == tk::SLICE && self.tl(t0)?.l.size == 16 {
            let elem_ty = self.cx.ent(pt)[1];
            let etl = self.tl(elem_ty)?;
            if etl.l.size > u32::MAX as u64 {
                return Ok(None);
            }
            let (base, Some(len)) = self.ptr_parts(v0, t0)? else { return Ok(None) };
            (base, len, etl.l.size as u32)
        } else if self.is_thin_ptr_ty(t0)?
            && let Some((base_off, offs)) = self.vec_or_string_offs(t0)?
            && offs.elem_sz <= u32::MAX as u64
        {
            let vp = self.sc(v0, TY_PTR)?;
            let base = self.ld(Pl::ptr(vp).at(base_off + offs.ptr_off), TY_PTR);
            let len = self.ld(Pl::ptr(vp).at(base_off + offs.len_off), TY_I64);
            (base, len, offs.elem_sz as u32)
        } else {
            return Ok(None);
        };
        let non_empty = self.cmp_ne_imm(TY_I64, len, 0);
        let elem_ptr = if !is_last || elem_sz == 0 {
            base
        } else {
            let last_idx = self.tmp(TY_I64);
            self.b.imm(OP_SUBI, TY_I64, last_idx, len, 1);
            self.scaled_ptr_wrapping(base, last_idx, elem_sz)
        };
        Ok(Some(V::Sc(self.mask_ptr_by_bool(elem_ptr, non_empty), TY_PTR)))
    }

    /// Returns whether `ty` is a slice iterator (`Iter`, `IterMut`) or integer `Range`/`RangeInclusive`, optionally
    /// wrapped in `Rev` / `Copied` / `Cloned` adapters.
    pub(super) fn is_fast_iter_chain(&mut self, mut ty: u32, allow_range: bool) -> R<bool> {
        for _ in 0..4 {
            if self.cx.tkind(ty) != tk::ADT {
                return Ok(false);
            }
            let def = self.cx.ent(ty)[1];
            match self.cx.path_str(def) {
                "core::slice::iter::Iter" | "core::slice::iter::IterMut" => return Ok(true),
                "core::ops::range::Range" | "core::ops::range::RangeInclusive" if allow_range => return Ok(true),
                "core::str::iter::Bytes"
                | "core::iter::adapters::rev::Rev"
                | "core::iter::adapters::copied::Copied"
                | "core::iter::adapters::cloned::Cloned" => {
                    let ftys = self.field_tys(ty, 0)?;
                    if ftys.len() != 1 {
                        return Ok(false);
                    }
                    ty = ftys[0];
                }
                "core::iter::adapters::skip::Skip" | "core::iter::adapters::take::Take" if !allow_range => {
                    let ftys = self.field_tys(ty, 0)?;
                    if ftys.len() != 2 {
                        return Ok(false);
                    }
                    ty = ftys[0];
                }
                _ => return Ok(false),
            }
        }
        Ok(false)
    }

    /// 0-call `Iterator::enumerate(self) -> Enumerate<Self>` construction for slice/range iterators so `for_slice` /
    /// `for_range_plan` and SROA eliminate the `Enumerate<I>` struct completely.
    pub(super) fn iter_enumerate_new_fast(&mut self, v0: V, t0: u32, ret: u32) -> R<Option<V>> {
        if !self.is_adt_path(ret, "core::iter::adapters::enumerate::Enumerate") || !self.is_fast_iter_chain(t0, true)? {
            return Ok(None);
        }
        let ftys = self.field_tys(ret, 0)?;
        if ftys.len() != 2 || ftys[0] != t0 || self.cx.tkind(ftys[1]) != tk::UINT || self.tl(ftys[1])?.sc != Some(TY_I64) {
            return Ok(None);
        }
        let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
        let iter_off = self.field_off(&rtl, 0, 0)?;
        let cnt_off = self.field_off(&rtl, 0, 1)?;
        let out = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        self.consume_built_arg(v0);
        self.store_v(out.at(iter_off), v0, &vtl);
        let z = self.konst(TY_I64, 0);
        self.st(out.at(cnt_off), TY_I64, z);
        Ok(Some(V::Mem(out)))
    }

    /// Peels optional `str::iter::Bytes` + `Copied<Iter>` / `Cloned<Iter>` wrapper from `iter_ty`, returning
    /// `(inner_iter_ty, wrapper_off, ptr_off, end_off, elem_ty, elem_sz, by_val)`.
    pub(crate) fn unwrap_slice_iter_wrapper(&mut self, mut iter_ty: u32) -> R<Option<(u32, u32, u32, u32, u32, u32, bool)>> {
        if self.cx.tkind(iter_ty) != tk::ADT {
            return Ok(None);
        }
        let mut base_off = 0u32;
        if self.is_adt_path(iter_ty, "core::str::iter::Bytes") {
            let ftys = self.field_tys(iter_ty, 0)?;
            if ftys.len() != 1 {
                return Ok(None);
            }
            let tl = self.tl(iter_ty)?;
            base_off += self.field_off(&tl, 0, 0)?;
            iter_ty = ftys[0];
            if self.cx.tkind(iter_ty) != tk::ADT {
                return Ok(None);
            }
        }
        let def = self.cx.ent(iter_ty)[1];
        let (inner_ty, wrap_off, by_val, is_cloned) = match self.cx.path_str(def) {
            "core::iter::adapters::copied::Copied" => {
                let ftys = self.field_tys(iter_ty, 0)?;
                if ftys.len() != 1 {
                    return Ok(None);
                }
                let tl = self.tl(iter_ty)?;
                (ftys[0], base_off + self.field_off(&tl, 0, 0)?, true, false)
            }
            "core::iter::adapters::cloned::Cloned" => {
                let ftys = self.field_tys(iter_ty, 0)?;
                if ftys.len() != 1 {
                    return Ok(None);
                }
                let tl = self.tl(iter_ty)?;
                (ftys[0], base_off + self.field_off(&tl, 0, 0)?, true, true)
            }
            _ => (iter_ty, base_off, false, false),
        };
        let Some((ptr_off, end_off, elem_ty, elem_sz)) = self.slice_iter_layout(inner_ty)? else { return Ok(None) };
        if by_val {
            // `Copied`/`Cloned` only wrap `&T` (`Iter`); `Cloned` requires guaranteed bitwise-copy primitive/ref `T`.
            let inner_def = self.cx.ent(inner_ty)[1];
            if self.cx.path_str(inner_def) != "core::slice::iter::Iter" {
                return Ok(None);
            }
            if is_cloned && !self.is_bitwise_clone_ty(elem_ty) {
                return Ok(None);
            }
        }
        Ok(Some((inner_ty, wrap_off, ptr_off, end_off, elem_ty, elem_sz, by_val)))
    }

    /// Extracts `(ptr, end, len, ptr_off, end_off)` for one side of `iter_zip_new_fast` when `arg_ty` is `&[T]`,
    /// `&mut [T]`, `Iter<'_, T>`, `IterMut<'_, T>`, `Copied<Iter<'_, T>>`, or `Cloned<Iter<'_, T>>`.
    fn zip_slice_side(&mut self, arg_v: V, arg_ty: u32, iter_ty: u32) -> R<Option<(Slot, Slot, Slot, u32, u32)>> {
        let Some((inner_ty, wrap_off, ptr_off, end_off, elem_ty, elem_sz, by_val)) =
            self.unwrap_slice_iter_wrapper(iter_ty)?
        else {
            return Ok(None);
        };
        if arg_ty == iter_ty {
            if !elem_sz.is_power_of_two() {
                return Ok(None);
            }
            let itl = self.tl(iter_ty)?;
            let ip = self.v_place(arg_v, &itl);
            let ptr = self.ld(ip.at(wrap_off + ptr_off), TY_PTR);
            let end = self.ld(ip.at(wrap_off + end_off), TY_PTR);
            let diff = self.b.bin_new(OP_SUB, TY_I64, end, ptr);
            let len = if elem_sz == 1 {
                diff
            } else {
                let l = self.tmp(TY_I64);
                self.b.imm(OP_LSHRI, TY_I64, l, diff, elem_sz.trailing_zeros());
                l
            };
            return Ok(Some((ptr, end, len, wrap_off + ptr_off, wrap_off + end_off)));
        }
        if by_val {
            return Ok(None);
        }
        let tk_a = self.cx.tkind(arg_ty);
        if matches!(tk_a, tk::REF | tk::REF_MUT)
            && self.tl(arg_ty)?.l.size == 16
            && let Some(sl_ty) = self.cx.pointee(arg_ty)
            && self.cx.tkind(sl_ty) == tk::SLICE
            && self.cx.ent(sl_ty)[1] == elem_ty
        {
            let def_id = self.cx.ent(inner_ty)[1];
            let is_mut = self.cx.path_str(def_id) == "core::slice::iter::IterMut";
            if is_mut != (tk_a == tk::REF_MUT) {
                return Ok(None);
            }
            let (base, Some(len)) = self.ptr_parts(arg_v, arg_ty)? else { return Ok(None) };
            let end = self.scaled_ptr(base, len, elem_sz);
            return Ok(Some((base, end, len, ptr_off, end_off)));
        }
        Ok(None)
    }

    /// Zero-spill `Option<&T>::copied`/`cloned`, `Option<&mut T>::copied`/`cloned`, and `Result<&T, ZstErr>::copied`/
    /// `cloned` (bitwise `Clone` `T` for `cloned`): 1-branch null check (`OP_JMP_EQ(TY_PTR, sub=1, 0)`), 0-copy scalar
    /// load (no `OP_MEMCPY`/`OP_FRAMEADDR` on `Option<u32>`/`Option<u64>`/`Option<f64>`!), and 1-op `cmp_ne_imm` on ZST!
    pub(super) fn option_copied_fast(
        &mut self,
        v0: V,
        t0: u32,
        ret: u32,
        is_cloned: bool,
        is_result: bool,
    ) -> R<Option<V>> {
        if self.cx.tkind(t0) != tk::ADT || self.cx.tkind(ret) != tk::ADT {
            return Ok(None);
        }
        let a0_id = self.cx.ent(t0)[2];
        let ar_id = self.cx.ent(ret)[2];
        let (a0, ar) = (self.cx.list(a0_id), self.cx.list(ar_id));
        let (ok_var, err_var) = if is_result {
            if a0.len() != 2 || ar.len() != 2 || a0[1] != ar[1] || self.cx.needs_drop(a0[1]) {
                return Ok(None);
            }
            (0usize, 1usize)
        } else {
            if a0.len() != 1 || ar.len() != 1 {
                return Ok(None);
            }
            (1usize, 0usize)
        };
        if self.cx.pointee(a0[0]) != Some(ar[0]) {
            return Ok(None);
        }
        let elem_ty = ar[0];
        if is_cloned && !self.is_bitwise_clone_ty(elem_ty) {
            return Ok(None);
        }
        let (vtl, rtl, etl) = (self.tl(t0)?, self.tl(ret)?, self.tl(elem_ty)?);
        if niche_untagged_scalar(&vtl, ok_var, err_var) != Some((TY_PTR, 0)) || etl.l.size > 16 || rtl.l.size > 16 {
            return Ok(None);
        }
        let ptr = self.sc(v0, TY_PTR)?;
        // ZST `Option<&()>::copied()` -> 1-op `ptr != 0` (`Result<&(), ()>` -> `ptr == 0`)!
        if etl.l.size == 0 {
            if is_unit_bool_enum(&rtl) {
                let b = if is_result { self.cmp_eq_imm(TY_PTR, ptr, 0) } else { self.cmp_ne_imm(TY_PTR, ptr, 0) };
                return Ok(Some(V::Sc(b, TY_I8)));
            }
            return Ok(None);
        }
        if !matches!(&rtl.l.variants, Variants::Multiple { variants, .. } if variants.len() == 2) {
            return Ok(None);
        }
        let (none_blk, done_blk) = (self.b.new_block(), self.b.new_block());
        if let Some((rty, ret_ns)) = niche_untagged_scalar(&rtl, ok_var, err_var)
            && etl.size == rtl.size
            && let Some(ety) = etl.sc
            && (ety == rty || (matches!(ety, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64)))
        {
            let out = self.b.slot(rty);
            self.jmp_eq_imm(TY_PTR, ptr, 0, none_blk);
            let loaded = self.ld(Pl::ptr(ptr), rty);
            self.b.copy(rty, out, loaded);
            self.goto(done_blk);
            self.b.place(none_blk);
            let ns_c = self.konst(rty, ret_ns);
            self.b.copy(rty, out, ns_c);
            self.goto(done_blk);
            self.b.place(done_blk);
            return Ok(Some(V::Sc(out, rty)));
        }
        let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        self.jmp_eq_imm(TY_PTR, ptr, 0, none_blk);
        let payload_dst = self.field_pl_raw(dst, ret, ok_var, 0)?;
        if let Some(ety) = etl.sc.filter(|&sc| sc != TY_I128) {
            let loaded = self.ld(Pl::ptr(ptr), ety);
            self.st(payload_dst, ety, loaded);
        } else {
            self.copy(payload_dst, Pl::ptr(ptr), etl.size);
        }
        self.set_variant(dst, ret, ok_var)?;
        self.goto(done_blk);
        self.b.place(none_blk);
        self.set_variant(dst, ret, err_var)?;
        self.goto(done_blk);
        self.b.place(done_blk);
        Ok(Some(self.load_v(dst, &rtl)))
    }

    /// 0-block zero-spill `Option<T>::take(&mut self) -> Option<T>` (3 ops) and `Option<T>::replace(&mut self, val: T)`
    /// (2 ops) for niche-scalar `Option<T>` (sound even for `needs_drop` like `Option<Box<T>>` since ownership moves!).
    pub(super) fn option_take_replace_fast(
        &mut self,
        v0: V,
        t0: u32,
        new_val: Option<(V, u32)>,
        ret: u32,
    ) -> R<Option<V>> {
        if !self.is_thin_ptr_ty(t0)? || self.cx.pointee(t0) != Some(ret) {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        let Some((vty, ns)) = niche_none_scalar(&rtl) else { return Ok(None) };
        let p = self.sc(v0, TY_PTR)?;
        let store_val = if let Some((nv, nt)) = new_val {
            let ntl = self.tl(nt)?;
            let Some(nty) = ntl.sc else { return Ok(None) };
            if ntl.size != rtl.size || !(nty == vty || (matches!(nty, TY_PTR | TY_I64) && matches!(vty, TY_PTR | TY_I64))) {
                return Ok(None);
            }
            self.sc(nv, vty)?
        } else {
            self.konst(vty, ns)
        };
        let old = self.ld(Pl::ptr(p), vty);
        self.st(Pl::ptr(p), vty, store_val);
        Ok(Some(V::Sc(old, vty)))
    }

    /// Zero-bounds-check, zero-call `Vec<T>::pop(&mut self) -> Option<T>` (and `IndexVec<I, T>::pop(&mut self)`):
    /// decrements `len`, loads `ptr[new_len]`, and returns scalar directly when `Option<T>` is niche-encoded!
    pub(super) fn vec_pop_fast(&mut self, v0: V, t0: u32, ret: u32) -> R<Option<V>> {
        if !self.is_thin_ptr_ty(t0)? || self.cx.tkind(ret) != tk::ADT {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        if offs.elem_sz == 0 || offs.elem_sz > 16 {
            return Ok(None);
        }
        let ar_id = self.cx.ent(ret)[2];
        let ar = self.cx.list(ar_id);
        if ar.len() != 1 || ar[0] != offs.elem_ty {
            return Ok(None);
        }
        let (rtl, etl) = (self.tl(ret)?, self.tl(offs.elem_ty)?);
        if rtl.l.size > 16 || !matches!(&rtl.l.variants, Variants::Multiple { .. }) {
            return Ok(None);
        }
        let vp = self.sc(v0, TY_PTR)?;
        let len = self.ld(Pl::ptr(vp).at(base_off + offs.len_off), TY_I64);
        let (none_blk, done_blk) = (self.b.new_block(), self.b.new_block());
        if let Some((rty, ret_ns)) = niche_none_scalar(&rtl)
            && etl.size == rtl.size
            && let Some(ety) = etl.sc
            && (ety == rty || (matches!(ety, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64)))
        {
            let out = self.b.slot(rty);
            self.jmp_eq_imm(TY_I64, len, 0, none_blk);
            let new_len = self.tmp(TY_I64);
            self.b.imm(OP_SUBI, TY_I64, new_len, len, 1);
            self.st(Pl::ptr(vp).at(base_off + offs.len_off), TY_I64, new_len);
            let base = self.ld(Pl::ptr(vp).at(base_off + offs.ptr_off), TY_PTR);
            let ep = self.scaled_ptr(base, new_len, offs.elem_sz as u32);
            let val = self.ld(Pl::ptr(ep), rty);
            self.b.copy(rty, out, val);
            self.goto(done_blk);
            self.b.place(none_blk);
            let ns_c = self.konst(rty, ret_ns);
            self.b.copy(rty, out, ns_c);
            self.goto(done_blk);
            self.b.place(done_blk);
            return Ok(Some(V::Sc(out, rty)));
        }
        let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        self.jmp_eq_imm(TY_I64, len, 0, none_blk);
        let new_len = self.tmp(TY_I64);
        self.b.imm(OP_SUBI, TY_I64, new_len, len, 1);
        self.st(Pl::ptr(vp).at(base_off + offs.len_off), TY_I64, new_len);
        let base = self.ld(Pl::ptr(vp).at(base_off + offs.ptr_off), TY_PTR);
        let ep = self.scaled_ptr(base, new_len, offs.elem_sz as u32);
        let payload_dst = self.field_pl_raw(dst, ret, 1, 0)?;
        self.copy(payload_dst, Pl::ptr(ep), etl.size);
        self.set_variant(dst, ret, 1)?;
        self.goto(done_blk);
        self.b.place(none_blk);
        self.set_variant(dst, ret, 0)?;
        self.goto(done_blk);
        self.b.place(done_blk);
        Ok(Some(self.load_v(dst, &rtl)))
    }

    /// 0-call, zero-bounds-check `<[T]>::split_first` / `split_first_mut` / `split_last` / `split_last_mut`:
    /// lowers directly into `Option<(&T, &[T])>` (`sret_dst` when available) with dynamic `AdtTable` offsets.
    pub(super) fn slice_split_first_last_fast(&mut self, v0: V, t0: u32, ret: u32, is_last: bool) -> R<Option<V>> {
        let Some(sl_ty) = self.cx.pointee(t0) else { return Ok(None) };
        if self.cx.tkind(sl_ty) != tk::SLICE || self.tl(t0)?.l.size != 16 || self.cx.tkind(ret) != tk::ADT {
            return Ok(None);
        }
        let ar_id = self.cx.ent(ret)[2];
        let ar = self.cx.list(ar_id);
        if ar.len() != 1 || self.cx.tkind(ar[0]) != tk::TUPLE {
            return Ok(None);
        }
        let tup_ty = ar[0];
        let ftys = self.field_tys(tup_ty, 0)?;
        if ftys.len() != 2 || !self.is_thin_ptr_ty(ftys[0])? || self.tl(ftys[1])?.l.size != 16 {
            return Ok(None);
        }
        let elem_ty = self.cx.ent(sl_ty)[1];
        if self.cx.pointee(ftys[0]) != Some(elem_ty) || self.cx.pointee(ftys[1]) != Some(sl_ty) {
            return Ok(None);
        }
        let (rtl, etl, tup_tl) = (self.tl(ret)?, self.tl(elem_ty)?, self.tl(tup_ty)?);
        if rtl.l.size > 32
            || etl.l.size > u32::MAX as u64
            || !matches!(&rtl.l.variants, Variants::Multiple { variants, .. } if variants.len() == 2)
        {
            return Ok(None);
        }
        let elem_sz = etl.l.size as u32;
        let (base, Some(len)) = self.ptr_parts(v0, t0)? else { return Ok(None) };
        let f0_off = self.field_off(&tup_tl, 0, 0)?;
        let f1_off = self.field_off(&tup_tl, 0, 1)?;
        let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        let (none_blk, done_blk) = (self.b.new_block(), self.b.new_block());
        self.jmp_eq_imm(TY_I64, len, 0, none_blk);
        let new_len = self.tmp(TY_I64);
        self.b.imm(OP_SUBI, TY_I64, new_len, len, 1);
        let (elem_ptr, rem_base) = if is_last {
            let ep = if elem_sz == 0 { base } else { self.scaled_ptr(base, new_len, elem_sz) };
            (ep, base)
        } else {
            let rb = if elem_sz == 0 {
                base
            } else {
                let d = self.tmp(TY_PTR);
                let step_ty = self.step_ty();
                if elem_sz < 4096 {
                    self.b.imm(OP_ADDI, step_ty, d, base, elem_sz);
                } else {
                    let k = self.konst(TY_I64, elem_sz as u64);
                    self.b.bin(OP_ADD, step_ty, d, base, k);
                }
                d
            };
            (base, rb)
        };
        let tup_pl = self.field_pl_raw(dst, ret, 1, 0)?;
        self.st(tup_pl.at(f0_off), TY_PTR, elem_ptr);
        self.store_fat(tup_pl.at(f1_off), rem_base, new_len);
        self.set_variant(dst, ret, 1)?;
        self.goto(done_blk);
        self.b.place(none_blk);
        self.set_variant(dst, ret, 0)?;
        self.goto(done_blk);
        self.b.place(done_blk);
        Ok(Some(self.load_v(dst, &rtl)))
    }

    /// Zero-spill, cold-outlined `Option<T>::{unwrap, expect}` and `Result<T, ZstErr>::{unwrap, expect}`:
    /// hot path is straight-line fallthrough (`V::Sc(s, rty)`), while `None`/`Err` jumps to an out-of-line `panic_blk`
    /// calling `def` (exact `#[track_caller]` location & message) terminated with `OP_TRAP` (marks `is_cold = true` in `lift.rs`!).
    pub(super) fn option_result_unwrap_expect_fast(
        &mut self,
        def: u32,
        args: &[u32],
        vals: &[(V, u32)],
        ret: u32,
        is_result: bool,
    ) -> R<Option<V>> {
        let (v0, t0) = vals[0];
        if self.cx.tkind(t0) != tk::ADT {
            return Ok(None);
        }
        if is_result {
            let args_id = self.cx.ent(t0)[2];
            let a = self.cx.list(args_id);
            if a.len() != 2 || self.cx.needs_drop(a[1]) {
                return Ok(None);
            }
        }
        let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
        let niche = if is_result { niche_err_scalar(&vtl) } else { niche_none_scalar(&vtl) };
        let Some((vty, ns)) = niche else { return Ok(None) };
        let Some(rty) = rtl.sc else { return Ok(None) };
        if rtl.size != vtl.size || !(rty == vty || (matches!(vty, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64))) {
            return Ok(None);
        }
        let s = self.sc(v0, vty)?;
        let (panic_blk, done_blk) = (self.b.new_block(), self.b.new_block());
        self.jmp_eq_imm(vty, s, ns, panic_blk);
        self.goto(done_blk);
        self.b.place(panic_blk);
        let mut slow_vals = vals.to_vec();
        slow_vals[0] = (V::Sc(s, vty), t0);
        let _ = self.emit_direct_item_call(def, args, &slow_vals, ret)?;
        self.b.trap();
        self.b.place(done_blk);
        Ok(Some(V::Sc(s, rty)))
    }

    /// 0-call `Iterator::zip` / `core::iter::zip` construction for slice iterators (`Zip<Iter/IterMut, Iter/IterMut>`):
    /// populates `(a, b, index=0, len=min(len_a, len_b))` directly so `for_zip_slices` + SROA eliminate `Zip` completely!
    pub(super) fn iter_zip_new_fast(&mut self, v0: V, t0: u32, v1: V, t1: u32, ret: u32) -> R<Option<V>> {
        if !self.is_adt_path(ret, "core::iter::adapters::zip::Zip") {
            return Ok(None);
        }
        let ftys = self.field_tys(ret, 0)?;
        if ftys.len() != 4
            || self.cx.tkind(ftys[2]) != tk::UINT
            || self.cx.tkind(ftys[3]) != tk::UINT
            || self.tl(ftys[2])?.sc != Some(TY_I64)
            || self.tl(ftys[3])?.sc != Some(TY_I64)
        {
            return Ok(None);
        }
        let Some((p0, e0, l0, po0, eo0)) = self.zip_slice_side(v0, t0, ftys[0])? else { return Ok(None) };
        let Some((p1, e1, l1, po1, eo1)) = self.zip_slice_side(v1, t1, ftys[1])? else { return Ok(None) };
        let rtl = self.tl(ret)?;
        let a_off = self.field_off(&rtl, 0, 0)?;
        let b_off = self.field_off(&rtl, 0, 1)?;
        let idx_off = self.field_off(&rtl, 0, 2)?;
        let len_off = self.field_off(&rtl, 0, 3)?;
        let lt = self.b.cmp_new(OP_ICMP_ULT, TY_I64, l0, l1);
        let min_len = self.select_scalar(TY_I64, lt, l0, l1);
        let z = self.konst(TY_I64, 0);
        let out = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        self.consume_built_arg(v0);
        self.consume_built_arg(v1);
        self.st(out.at(a_off + po0), TY_PTR, p0);
        self.st(out.at(a_off + eo0), TY_PTR, e0);
        self.st(out.at(b_off + po1), TY_PTR, p1);
        self.st(out.at(b_off + eo1), TY_PTR, e1);
        self.st(out.at(idx_off), TY_I64, z);
        self.st(out.at(len_off), TY_I64, min_len);
        Ok(Some(V::Mem(out)))
    }

    /// Direct `<[T]>::iter` / `iter_mut` construction for non-ZST `T` (`Iter { ptr: base, end: base + len * elem_sz }`).
    pub(super) fn slice_iter_new_fast(&mut self, v0: V, t0: u32, ret: u32) -> R<Option<V>> {
        if self.tl(t0)?.l.size != 16 {
            return Ok(None);
        }
        let Some(sl_ty) = self.cx.pointee(t0) else { return Ok(None) };
        let Some((ptr_off, end_off, elem_ty, elem_sz)) = self.slice_iter_layout(ret)? else { return Ok(None) };
        if self.cx.ent(sl_ty)[1] != elem_ty {
            return Ok(None);
        }
        let (base, Some(len)) = self.ptr_parts(v0, t0)? else { return Ok(None) };
        let end = self.scaled_ptr(base, len, elem_sz);
        let rtl = self.tl(ret)?;
        let out = self.obj(rtl.size, rtl.align);
        self.st(out.at(ptr_off), TY_PTR, base);
        self.st(out.at(end_off), TY_PTR, end);
        Ok(Some(V::Mem(out)))
    }

    /// Dynamically reads `(ptr, cap, len)` byte offsets of `alloc::vec::Vec<T, A>` from `AdtTable` (zero hardcoded offsets).
    pub(super) fn vec_layout_offsets(&mut self, vec_ty: u32) -> R<Option<VecOffs>> {
        if !self.is_adt_path(vec_ty, "alloc::vec::Vec") {
            return Ok(None);
        }
        let args = self.cx.ent(vec_ty)[2];
        let Some(&elem_ty) = self.cx.list(args).first() else { return Ok(None) };
        let ftys = self.field_tys(vec_ty, 0)?;
        if ftys.len() != 2 || self.cx.tkind(ftys[1]) != tk::UINT || self.tl(ftys[1])?.l.size != 8 {
            return Ok(None);
        }
        let vec_tl = self.tl(vec_ty)?;
        let (buf_off, len_off, buf_ty) = (self.field_off(&vec_tl, 0, 0)?, self.field_off(&vec_tl, 0, 1)?, ftys[0]);
        if !self.is_adt_path(buf_ty, "alloc::raw_vec::RawVec") {
            return Ok(None);
        }
        let Some(&inner_ty) = self.field_tys(buf_ty, 0)?.first() else { return Ok(None) };
        let buf_tl = self.tl(buf_ty)?;
        let inner_off = self.field_off(&buf_tl, 0, 0)?;
        if !self.is_adt_path(inner_ty, "alloc::raw_vec::RawVecInner") {
            return Ok(None);
        }
        let iftys = self.field_tys(inner_ty, 0)?;
        if iftys.len() < 2 {
            return Ok(None);
        }
        let (ptl, ctl) = (self.tl(iftys[0])?, self.tl(iftys[1])?);
        if !is_thin_ptr(&ptl) || ctl.l.size != 8 || ctl.sc != Some(TY_I64) {
            return Ok(None);
        }
        let inner_tl = self.tl(inner_ty)?;
        let (raw_ptr_off, raw_cap_off) = (self.field_off(&inner_tl, 0, 0)?, self.field_off(&inner_tl, 0, 1)?);
        let elem_sz = self.tl(elem_ty)?.l.size;
        Ok(Some(VecOffs {
            buf_off,
            buf_ty,
            ptr_off: buf_off + inner_off + raw_ptr_off,
            cap_off: buf_off + inner_off + raw_cap_off,
            len_off,
            elem_ty,
            elem_sz,
        }))
    }

    /// Resolves `(base_off, VecOffs)` for `&Vec<T, A>`, `&mut Vec<T, A>`, `&String`, `&mut String`,
    /// `&rustc_index::vec::IndexVec<I, T>`, or `&mut rustc_index::vec::IndexVec<I, T>`.
    pub(crate) fn vec_or_string_offs(&mut self, ref_ty: u32) -> R<Option<(u32, VecOffs)>> {
        let Some(pt) = self.cx.pointee(ref_ty) else { return Ok(None) };
        if self.cx.tkind(pt) != tk::ADT {
            return Ok(None);
        }
        let def = self.cx.ent(pt)[1];
        match self.cx.path_str(def) {
            "alloc::vec::Vec" => Ok(self.vec_layout_offsets(pt)?.map(|o| (0, o))),
            "alloc::string::String" => {
                let ftys = self.field_tys(pt, 0)?;
                if ftys.len() != 1 {
                    return Ok(None);
                }
                let pt_tl = self.tl(pt)?;
                let vec_off = self.field_off(&pt_tl, 0, 0)?;
                let Some(offs) = self.vec_layout_offsets(ftys[0])? else { return Ok(None) };
                Ok((offs.elem_sz == 1).then_some((vec_off, offs)))
            }
            "rustc_index::vec::IndexVec" => {
                let ftys = self.field_tys(pt, 0)?;
                if ftys.len() != 2 || self.tl(ftys[1])?.l.size != 0 {
                    return Ok(None);
                }
                let pt_tl = self.tl(pt)?;
                let vec_off = self.field_off(&pt_tl, 0, 0)?;
                Ok(self.vec_layout_offsets(ftys[0])?.map(|o| (vec_off, o)))
            }
            _ => Ok(None),
        }
    }

    /// Direct slow-path call to the real resolved item `def<args>` (preserving `#[track_caller]` and `nounwind`).
    pub(super) fn emit_direct_item_call(&mut self, def: u32, args: &[u32], vals: &[(V, u32)], ret: u32) -> R<V> {
        let mut call_vals = vals.to_vec();
        if self.cx.track_caller(def) {
            let loc = self.caller_arg()?;
            call_vals.push((V::Sc(loc, TY_PTR), self.cx.loc_ref_ty()?));
        }
        let f = self.cx.func_id(self.b.m, Key::item(def, args.to_vec()));
        let (mask, cap) = self.cx.direct_item_fast_arg(def);
        self.callee_nounwind = self.unwinds && self.cx.cannot_unwind(def);
        self.emit_call_with_mask(crate::call::Target::Direct(f), &call_vals, ret, mask, cap)
    }

    /// Resolves and caches `alloc::raw_vec::{impl}::grow_one(&mut RawVec<T, A>)` (2 generics `<T, A>`, `#[cold]`)
    /// so `vec_or_string_push_fast` can call cold `grow_one` directly on the reallocation path (`slow.is_cold = true`!).
    fn raw_vec_grow_one_def(&mut self, buf_ty: u32) -> Option<u32> {
        if let Some(cached) = self.cx.raw_vec_grow_one {
            return cached;
        }
        let rv_def = self.cx.ent(buf_ty)[1];
        let rv_mod = self.cx.w.defs[rv_def as usize].parent;
        let mut found = None;
        for (i, d) in self.cx.w.defs.iter().enumerate() {
            if d.kind != concorde_resolve::consts::dk::ASSOC_FN || self.cx.w.gen_total[i] != 2 {
                continue;
            }
            let par = d.parent as usize;
            if par >= self.cx.w.defs.len()
                || self.cx.w.defs[par].kind != concorde_resolve::consts::dk::IMPL
                || self.cx.w.defs[par].parent != rv_mod
            {
                continue;
            }
            if self.cx.name_str(i as u32) != "grow_one" {
                continue;
            }
            let sty = self.cx.w.ty_of[par];
            if self.cx.tkind(sty) == tk::ADT && self.cx.ent(sty)[1] == rv_def {
                found = Some(i as u32);
                break;
            }
        }
        self.cx.raw_vec_grow_one = Some(found);
        found
    }

    /// Resolves and caches `alloc::raw_vec::{impl}::reserve(&mut RawVec<T, A>, len: usize, additional: usize)`
    /// (2 generics `<T, A>`, 3 value params) so `vec_or_string_extend_slice_fast` calls `RawVec::reserve` directly on
    /// reallocation and shares a single `memcpy` + `len += add_len` block (killing `SpecExtend` push loops!).
    fn raw_vec_reserve_def(&mut self, buf_ty: u32) -> Option<u32> {
        if let Some(cached) = self.cx.raw_vec_reserve {
            return cached;
        }
        let rv_def = self.cx.ent(buf_ty)[1];
        let rv_mod = self.cx.w.defs[rv_def as usize].parent;
        let mut found = None;
        for (i, d) in self.cx.w.defs.iter().enumerate() {
            if d.kind != concorde_resolve::consts::dk::ASSOC_FN || self.cx.w.gen_total[i] != 2 {
                continue;
            }
            let par = d.parent as usize;
            if par >= self.cx.w.defs.len()
                || self.cx.w.defs[par].kind != concorde_resolve::consts::dk::IMPL
                || self.cx.w.defs[par].parent != rv_mod
            {
                continue;
            }
            if self.cx.name_str(i as u32) != "reserve" {
                continue;
            }
            let sty = self.cx.w.ty_of[par];
            if self.cx.tkind(sty) != tk::ADT || self.cx.ent(sty)[1] != rv_def {
                continue;
            }
            let sig = self.cx.w.ty_of.get(i).copied().unwrap_or(0);
            if sig != 0 && self.cx.tkind(sig) == tk::FN_PTR {
                let lid = self.cx.ent(sig)[1];
                let l = self.cx.list(lid);
                if l.len() == 5 && concorde_ty::consts::fnh::splat(l[0]).is_none() {
                    found = Some(i as u32);
                    break;
                }
            }
        }
        self.cx.raw_vec_reserve = Some(found);
        found
    }

    /// Materializes a by-value argument `v` living behind a pointer (`V::Mem(Pl { b: Base::Ptr(_) })`) into a
    /// register or fresh stack object BEFORE an operation that may reallocate/free heap memory (e.g.
    /// `RawVec::grow_one` in `vec_or_string_push_fast` / `index_vec_push_fast`), preventing use-after-free on
    /// `v.push(v[0])`!
    pub(super) fn snapshot_ptr_arg(&mut self, v: V, tl: &crate::ty::TL) -> V {
        if let V::Mem(p) = v
            && matches!(p.b, Base::Ptr(_))
        {
            if let Some(sc) = tl.sc {
                return V::Sc(self.ld(p, sc), sc);
            }
            let tmp = self.obj(tl.size, tl.align);
            self.store_v(tmp, v, tl);
            return V::Mem(tmp);
        }
        v
    }

    /// Inline fast path for `Vec::<T>::push` (`<= 16 B` non-ZST `!needs_drop` OR scalar `needs_drop` like `Box<T>`)
    /// and ASCII `String::push`, active at BOTH `-O0` and `-O1+`:
    /// - Under `-O1+` for `!needs_drop(T)`, the slow block calls `#[cold]` `RawVec::<T, A>::grow_one(&mut vec.buf)`
    ///   directly (`FN_HINT_COLD` -> `inline.rs` marks `slow.is_cold = true` & splits to `.text.cold`!) and shares one
    ///   `store_blk` with the fast path!
    /// - At `-O0` or for scalar `needs_drop(T)` (preserving exact OOM-unwind drop of `val`), slow falls back to `def`.
    pub(super) fn vec_or_string_push_fast(&mut self, def: u32, args: &[u32], vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let ((v0, t0), (v1, t1)) = (vals[0], vals[1]);
        if self.tl(ret)?.l.size != 0 || !self.is_thin_ptr_ty(t0)? {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        let p_def = self.cx.pointee(t0).map(|p| self.cx.ent(p)[1]);
        let is_string_char = self.cx.tkind(t1) == tk::CHAR
            && offs.elem_sz == 1
            && p_def.is_some_and(|d| self.cx.path_str(d) == "alloc::string::String");
        let elem_needs_drop = !is_string_char && self.cx.needs_drop(offs.elem_ty);
        if !is_string_char {
            if t1 != offs.elem_ty || offs.elem_sz == 0 || offs.elem_sz > 16 {
                return Ok(None);
            }
            if elem_needs_drop {
                let etl = self.tl(offs.elem_ty)?;
                if !self.optimizing() || !matches!(etl.sc, Some(TY_I8..=TY_I64 | TY_PTR)) {
                    return Ok(None);
                }
            }
        }
        let vp_slot = self.sc(v0, TY_PTR)?;
        let vp = Pl::ptr(vp_slot);
        let (len, cap) = (self.ld(vp.at(base_off + offs.len_off), TY_I64), self.ld(vp.at(base_off + offs.cap_off), TY_I64));

        // Direct cold `RawVec::grow_one` path (optimizing, `!needs_drop(T)`, non-String-char):
        if !is_string_char
            && !elem_needs_drop
            && self.optimizing()
            && let Some(grow_def) = self.raw_vec_grow_one_def(offs.buf_ty)
        {
            let buf_args_id = self.cx.ent(offs.buf_ty)[2];
            let buf_args = self.cx.list(buf_args_id);
            if buf_args.len() == 2 {
                let etl = self.tl(offs.elem_ty)?;
                let v1 = self.snapshot_ptr_arg(v1, &etl);
                let (store_blk, slow, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
                self.b.jmp_cmp(OP_JMP_ULE, TY_I64, cap, len, slow);
                self.goto(store_blk);

                self.b.place(slow);
                let buf_ptr = if base_off + offs.buf_off == 0 {
                    vp_slot
                } else {
                    let d = self.tmp(TY_PTR);
                    let step_ty = self.step_ty();
                    self.b.imm(OP_ADDI, step_ty, d, vp_slot, base_off + offs.buf_off);
                    d
                };
                let buf_mref = self.cx.tcx().mk(tk::REF_MUT, offs.buf_ty, 0);
                let unit_ty = self.cx.tcx().tuple(&[]);
                let _ = self.emit_direct_item_call(grow_def, &buf_args, &[(V::Sc(buf_ptr, TY_PTR), buf_mref)], unit_ty)?;
                self.goto(store_blk);

                self.b.place(store_blk);
                let ptr = self.ld(vp.at(base_off + offs.ptr_off), TY_PTR);
                let dst = self.scaled_ptr(ptr, len, offs.elem_sz as u32);
                self.consume_built_arg(v1);
                self.store_v(Pl::ptr(dst), v1, &etl);
                let new_len = self.tmp(TY_I64);
                self.b.imm(OP_ADDI, TY_I64, new_len, len, 1);
                self.st(vp.at(base_off + offs.len_off), TY_I64, new_len);
                self.goto(done);
                self.b.place(done);
                return Ok(Some(V::Zst));
            }
        }

        let (slow, done) = (self.b.new_block(), self.b.new_block());
        if is_string_char {
            let c = self.sc(v1, TY_I32)?;
            let lim = self.konst(TY_I32, 0x80);
            self.b.jmp_cmp(OP_JMP_ULE, TY_I32, lim, c, slow);
            self.b.jmp_cmp(OP_JMP_ULE, TY_I64, cap, len, slow);
            let ptr = self.ld(vp.at(base_off + offs.ptr_off), TY_PTR);
            let dst = self.scaled_ptr(ptr, len, 1);
            let c8 = self.int_conv(c, TY_I32, TY_I8, false);
            self.st(Pl::ptr(dst), TY_I8, c8);
        } else {
            let etl = self.tl(offs.elem_ty)?;
            self.b.jmp_cmp(OP_JMP_ULE, TY_I64, cap, len, slow);
            let ptr = self.ld(vp.at(base_off + offs.ptr_off), TY_PTR);
            let dst = self.scaled_ptr(ptr, len, offs.elem_sz as u32);
            self.store_v(Pl::ptr(dst), v1, &etl);
        }
        let new_len = self.tmp(TY_I64);
        self.b.imm(OP_ADDI, TY_I64, new_len, len, 1);
        self.st(vp.at(base_off + offs.len_off), TY_I64, new_len);
        self.goto(done);
        self.b.place(slow);
        let _ = self.emit_direct_item_call(def, args, vals, ret)?;
        self.goto(done);
        self.b.place(done);
        Ok(Some(V::Zst))
    }

    /// Invokes a `!needs_drop` Rust callable (`tk::CLOSURE`, `tk::FN_DEF`, or non-C-ABI `tk::FN_PTR`) with `call_args`,
    /// returning `Ok(None)` if `fn_ty` is not directly callable (e.g. async closure, `dyn Fn`, custom `FnOnce` struct).
    fn try_invoke_callable_direct(&mut self, fn_v: V, fn_ty: u32, call_args: &[(V, u32)], out_ty: u32) -> R<Option<V>> {
        if self.cx.needs_drop(fn_ty) {
            return Ok(None);
        }
        let arg_vals: Vec<(V, u32)> = call_args.to_vec();
        match self.cx.tkind(fn_ty) {
            tk::CLOSURE if !self.is_by_move(out_ty) => {
                let e = self.cx.ent(fn_ty);
                let cargs = self.cx.list(e[2]);
                if cargs.len() < 3 {
                    return Ok(None);
                }
                let key_args = cargs[..cargs.len() - 3].to_vec();
                let ctl = self.tl(fn_ty)?;
                let pl = self.v_place(fn_v, &ctl);
                let v = self.emit_closure_call(e[1], key_args, fn_ty, pl, None, arg_vals, out_ty)?;
                Ok(Some(v))
            }
            tk::FN_DEF => {
                let e = self.cx.ent(fn_ty);
                let fdef = e[1];
                if !matches!(
                    self.cx.w.kind(fdef),
                    concorde_resolve::consts::dk::FN
                        | concorde_resolve::consts::dk::ASSOC_FN
                        | concorde_resolve::consts::dk::STRUCT
                        | concorde_resolve::consts::dk::VARIANT
                ) {
                    return Ok(None);
                }
                let fargs = self.cx.list(e[2]);
                let sig = self.cx.w.ty_of.get(fdef as usize).copied().unwrap_or(0);
                if sig != 0 && self.cx.tkind(sig) == tk::FN_PTR {
                    let lid = self.cx.ent(sig)[1];
                    let l = self.cx.list(lid);
                    if l.len() < 2
                        || concorde_ty::consts::fnh::splat(l[0]).is_some()
                        || l.len() - 2 != arg_vals.len()
                    {
                        return Ok(None);
                    }
                }
                let v = self.call_def(fdef, fargs, arg_vals, out_ty)?;
                Ok(Some(v))
            }
            tk::FN_PTR if !self.cx.is_c_abi_fn_ptr(fn_ty) => {
                let lid = self.cx.ent(fn_ty)[1];
                let l = self.cx.list(lid);
                if l.len() < 2 || concorde_ty::consts::fnh::splat(l[0]).is_some() || l.len() - 2 != arg_vals.len() {
                    return Ok(None);
                }
                let p = self.sc(fn_v, TY_PTR)?;
                let v = self.emit_call(crate::call::Target::Indirect(p), &arg_vals, out_ty)?;
                Ok(Some(v))
            }
            _ => Ok(None),
        }
    }

    /// Returns whether `fn_ty` is eligible for [`Self::try_invoke_callable_direct`] (checked before emitting CFG blocks).
    /// Extracts the exact normalized return type of a `CLOSURE`, `FN_DEF`, or `FN_PTR` callable (matching
    /// `solve_cpu::builtin::fn_sig_output`), returning `None` if opaque/unresolved. Essential for trait-polymorphic
    /// consumers (`Sum<A>`, `Product<A>`, `FromIterator<A>`) where `|(_, s)| s` can return `&usize` (`Sum<&usize>`)!
    fn callable_ret_ty(&mut self, fn_ty: u32) -> R<Option<u32>> {
        let e = self.cx.ent(fn_ty);
        let raw_ret = match e[0] {
            tk::FN_PTR => {
                let l = self.cx.list(e[1]);
                let Some(&rt) = l.last() else { return Ok(None) };
                rt
            }
            tk::FN_DEF => {
                let fdef = e[1];
                let sig = self.cx.w.ty_of.get(fdef as usize).copied().unwrap_or(0);
                if sig != 0 && self.cx.tkind(sig) == tk::FN_PTR {
                    let lid = self.cx.ent(sig)[1];
                    let l = self.cx.list(lid);
                    let Some(&raw_out) = l.last() else { return Ok(None) };
                    let fargs = self.cx.list(e[2]);
                    if fargs.is_empty() { raw_out } else { self.cx.tcx().subst(raw_out, &fargs) }
                } else if matches!(self.cx.w.kind(fdef), concorde_resolve::consts::dk::VARIANT | concorde_resolve::consts::dk::STRUCT) {
                    let adt = if self.cx.w.kind(fdef) == concorde_resolve::consts::dk::VARIANT {
                        self.cx.w.parent(fdef)
                    } else {
                        fdef
                    };
                    if adt == concorde_ty::consts::NONE {
                        return Ok(None);
                    }
                    let fargs = self.cx.list(e[2]);
                    self.cx.tcx().adt(adt, &fargs)
                } else {
                    return Ok(None);
                }
            }
            tk::CLOSURE => {
                if self.cx.tcx().coro_of(fn_ty).is_some() {
                    return Ok(None);
                }
                let cargs = self.cx.list(e[2]);
                if cargs.len() < 3 {
                    return Ok(None);
                }
                let sig = cargs[cargs.len() - 2];
                if self.cx.tkind(sig) != tk::FN_PTR {
                    return Ok(None);
                }
                let lid = self.cx.ent(sig)[1];
                let l = self.cx.list(lid);
                let Some(&rt) = l.last() else { return Ok(None) };
                rt
            }
            _ => return Ok(None),
        };
        if raw_ret == 0 || raw_ret == concorde_ty::consts::UNSET {
            return Ok(None);
        }
        Ok(Some(self.cx.norm(raw_ret)?))
    }

    fn is_direct_callable_ty(&mut self, fn_ty: u32, n_args: usize, out_ty: u32) -> R<bool> {
        if self.cx.needs_drop(fn_ty) {
            return Ok(false);
        }
        match self.cx.tkind(fn_ty) {
            tk::CLOSURE => {
                if self.is_by_move(out_ty) {
                    return Ok(false);
                }
                let cargs_id = self.cx.ent(fn_ty)[2];
                Ok(self.cx.list(cargs_id).len() >= 3)
            }
            tk::FN_DEF => {
                let e = self.cx.ent(fn_ty);
                let fdef = e[1];
                if !matches!(
                    self.cx.w.kind(fdef),
                    concorde_resolve::consts::dk::FN
                        | concorde_resolve::consts::dk::ASSOC_FN
                        | concorde_resolve::consts::dk::STRUCT
                        | concorde_resolve::consts::dk::VARIANT
                ) {
                    return Ok(false);
                }
                let sig = self.cx.w.ty_of.get(fdef as usize).copied().unwrap_or(0);
                if sig != 0 && self.cx.tkind(sig) == tk::FN_PTR {
                    let lid = self.cx.ent(sig)[1];
                    let l = self.cx.list(lid);
                    Ok(l.len() >= 2 && concorde_ty::consts::fnh::splat(l[0]).is_none() && l.len() - 2 == n_args)
                } else {
                    Ok(true)
                }
            }
            tk::FN_PTR => {
                if self.cx.is_c_abi_fn_ptr(fn_ty) {
                    return Ok(false);
                }
                let lid = self.cx.ent(fn_ty)[1];
                let l = self.cx.list(lid);
                Ok(l.len() >= 2 && concorde_ty::consts::fnh::splat(l[0]).is_none() && l.len() - 2 == n_args)
            }
            _ => Ok(false),
        }
    }

    /// Zero-spill `Option<T>::map` / `Option<T>::and_then` / `Result<T, ZstErr>::map` for niche-scalar receivers:
    /// tests scalar directly (`OP_JMP_EQ(sub=1)`), invokes/inlines `f(s)` directly on `Some`/`Ok`, and returns a direct
    /// scalar when `ret` is also niche-encoded (eliminating `Option::map` monomorphization & tag store/load round-trips!).
    pub(super) fn option_result_map_fast(
        &mut self,
        v0: V,
        t0: u32,
        v1: V,
        t1: u32,
        ret: u32,
        is_result: bool,
        is_and_then: bool,
    ) -> R<Option<V>> {
        if self.cx.tkind(t0) != tk::ADT || self.cx.tkind(ret) != tk::ADT {
            return Ok(None);
        }
        let a0_id = self.cx.ent(t0)[2];
        let ar_id = self.cx.ent(ret)[2];
        let (a0, ar) = (self.cx.list(a0_id), self.cx.list(ar_id));
        let (in_inner_ty, ok_var, err_var) = if is_result {
            if a0.len() != 2 || ar.len() != 2 || a0[1] != ar[1] || self.cx.needs_drop(a0[1]) {
                return Ok(None);
            }
            (a0[0], 0usize, 1usize)
        } else {
            if a0.len() != 1 || ar.len() != 1 {
                return Ok(None);
            }
            (a0[0], 1usize, 0usize)
        };
        let call_ret_ty = if is_and_then { ret } else { ar[0] };
        if !self.is_direct_callable_ty(t1, 1, call_ret_ty)? {
            return Ok(None);
        }
        let (vtl, rtl, itl, crtl) = (self.tl(t0)?, self.tl(ret)?, self.tl(in_inner_ty)?, self.tl(call_ret_ty)?);
        let Some((vty, ns0)) = niche_untagged_scalar(&vtl, ok_var, err_var) else { return Ok(None) };
        let Some(ity) = itl.sc else { return Ok(None) };
        if itl.size != vtl.size
            || !(ity == vty || (matches!(vty, TY_PTR | TY_I64) && matches!(ity, TY_PTR | TY_I64)))
            || rtl.l.size > 16
            || !matches!(&rtl.l.variants, Variants::Multiple { .. })
        {
            return Ok(None);
        }
        let s = self.sc(v0, vty)?;
        let (none_blk, done_blk) = (self.b.new_block(), self.b.new_block());
        // Direct scalar output when `ret` is also niche-scalar (e.g. `Option<&T>::map(|x| &x.field) -> Option<&U>`!):
        if let Some((rty, ns1)) = niche_untagged_scalar(&rtl, ok_var, err_var)
            && (is_and_then
                || (crtl.size == rtl.size
                    && crtl.sc.is_some_and(|cty| {
                        cty == rty || (matches!(cty, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64))
                    })))
        {
            let out = self.b.slot(rty);
            self.jmp_eq_imm(vty, s, ns0, none_blk);
            let Some(res_v) = self.try_invoke_callable_direct(v1, t1, &[(V::Sc(s, ity), in_inner_ty)], call_ret_ty)?
            else {
                return Ok(None);
            };
            let res_s = self.sc(res_v, rty)?;
            self.b.copy(rty, out, res_s);
            self.goto(done_blk);
            self.b.place(none_blk);
            let ns1_c = self.konst(rty, ns1);
            self.b.copy(rty, out, ns1_c);
            self.goto(done_blk);
            self.b.place(done_blk);
            return Ok(Some(V::Sc(out, rty)));
        }
        // General `<= 16 B` `Option<U>` / `Result<U, ZstErr>` output (still zero `Option<T>` spill & zero `map` wrapper!):
        let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        self.jmp_eq_imm(vty, s, ns0, none_blk);
        let Some(res_v) = self.try_invoke_callable_direct(v1, t1, &[(V::Sc(s, ity), in_inner_ty)], call_ret_ty)?
        else {
            return Ok(None);
        };
        if is_and_then {
            self.store_v(dst, res_v, &rtl);
        } else {
            if crtl.size > 0 {
                let payload_dst = self.field_pl_raw(dst, ret, ok_var, 0)?;
                self.store_v(payload_dst, res_v, &crtl);
            }
            self.set_variant(dst, ret, ok_var)?;
        }
        self.goto(done_blk);
        self.b.place(none_blk);
        self.set_variant(dst, ret, err_var)?;
        self.goto(done_blk);
        self.b.place(done_blk);
        Ok(Some(self.load_v(dst, &rtl)))
    }

    /// Zero-spill `Option<T>::unwrap_or_else(self, f)` for niche-scalar `Option<T>`:
    /// hot path skips `f()` completely (`OP_JMP_NE(sub=1)` -> `s`), calling/inlining `f()` only on `None`!
    pub(super) fn option_unwrap_or_else_fast(&mut self, v0: V, t0: u32, v1: V, t1: u32, ret: u32) -> R<Option<V>> {
        if !self.is_direct_callable_ty(t1, 0, ret)? {
            return Ok(None);
        }
        let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
        let Some((vty, ns)) = niche_none_scalar(&vtl) else { return Ok(None) };
        let Some(rty) = rtl.sc else { return Ok(None) };
        if rtl.size != vtl.size || !(rty == vty || (matches!(vty, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64))) {
            return Ok(None);
        }
        let s = self.sc(v0, vty)?;
        let out = self.b.slot(rty);
        self.b.copy(rty, out, s);
        let done_blk = self.b.new_block();
        self.jmp_ne_imm(vty, s, ns, done_blk);
        let Some(def_v) = self.try_invoke_callable_direct(v1, t1, &[], ret)? else { return Ok(None) };
        let def_s = self.sc(def_v, rty)?;
        self.b.copy(rty, out, def_s);
        self.goto(done_blk);
        self.b.place(done_blk);
        Ok(Some(V::Sc(out, rty)))
    }

    /// 1-op `Vec::clear` / `String::clear` / `IndexVec::clear` (`!needs_drop(elem_ty)`): `*(vp + len_off) = 0`.
    pub(super) fn vec_clear_fast(&mut self, v0: V, t0: u32, ret: u32) -> R<Option<V>> {
        if self.tl(ret)?.l.size != 0 || !self.is_thin_ptr_ty(t0)? {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        if self.cx.needs_drop(offs.elem_ty) {
            return Ok(None);
        }
        let vp = Pl::ptr(self.sc(v0, TY_PTR)?);
        let z = self.konst(TY_I64, 0);
        self.st(vp.at(base_off + offs.len_off), TY_I64, z);
        Ok(Some(V::Zst))
    }

    /// 0-block branchless `Vec::truncate` / `IndexVec::truncate` (`!needs_drop(elem_ty)`, strictly NOT `String`):
    /// `len = min(len, new_len)` via `OP_ICMP_ULT + OP_SELECT(sub=0)`.
    pub(super) fn vec_truncate_fast(&mut self, v0: V, t0: u32, v1: V, t1: u32, ret: u32) -> R<Option<V>> {
        if self.tl(ret)?.l.size != 0
            || !self.is_thin_ptr_ty(t0)?
            || self.cx.tkind(t1) != tk::UINT
            || self.tl(t1)?.sc != Some(TY_I64)
        {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        if self.cx.needs_drop(offs.elem_ty) {
            return Ok(None);
        }
        let vp = Pl::ptr(self.sc(v0, TY_PTR)?);
        let new_len = self.sc(v1, TY_I64)?;
        let cur_len = self.ld(vp.at(base_off + offs.len_off), TY_I64);
        let lt = self.b.cmp_new(OP_ICMP_ULT, TY_I64, new_len, cur_len);
        let clamped = self.select_scalar(TY_I64, lt, new_len, cur_len);
        self.st(vp.at(base_off + offs.len_off), TY_I64, clamped);
        Ok(Some(V::Zst))
    }

    /// Direct `rustc_index::vec::IndexVec<I, T>::push(&mut self, val: T) -> I` fast-path with cold `RawVec::grow_one`
    /// and exact `Idx` `valid_range` overflow check (falls back to `def` only if `len > valid_range.end`).
    pub(super) fn index_vec_push_fast(&mut self, def: u32, args: &[u32], vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        use concorde_layout::abi::{Integer, Primitive, Scalar};
        use concorde_layout::data::BackendRepr;
        let ((v0, t0), (v1, t1)) = (vals[0], vals[1]);
        if !self.is_thin_ptr_ty(t0)? {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        if t1 != offs.elem_ty || offs.elem_sz == 0 || offs.elem_sz > 16 || self.cx.needs_drop(offs.elem_ty) {
            return Ok(None);
        }
        // Verify `I` (`ret`) is `u32`/`usize` or a transparent 1-field `newtype_index!` wrapping `u32`/`usize` with
        // `valid_range.start == 0` (rejecting 1-based / `NonZero` indices cleanly!).
        let rtl = self.tl(ret)?;
        let (rty, max_valid) = match rtl.l.backend_repr {
            BackendRepr::Scalar(Scalar::Initialized {
                value: Primitive::Int(int @ (Integer::I32 | Integer::I64), false),
                valid_range,
            }) if valid_range.start == 0 && valid_range.end <= u64::MAX as u128 => {
                let is_plain_idx = match self.cx.tkind(ret) {
                    tk::UINT => true,
                    tk::ADT => self
                        .field_tys(ret, 0)
                        .ok()
                        .is_some_and(|ft| ft.len() == 1 && self.cx.tkind(ft[0]) == tk::UINT),
                    _ => false,
                };
                if !is_plain_idx {
                    return Ok(None);
                }
                (if int == Integer::I32 { TY_I32 } else { TY_I64 }, valid_range.end as u64)
            }
            _ => return Ok(None),
        };
        let Some(grow_def) = self.raw_vec_grow_one_def(offs.buf_ty) else { return Ok(None) };
        let buf_args_id = self.cx.ent(offs.buf_ty)[2];
        let buf_args = self.cx.list(buf_args_id);
        if buf_args.len() != 2 {
            return Ok(None);
        }
        let etl = self.tl(offs.elem_ty)?;
        let v1 = self.snapshot_ptr_arg(v1, &etl);
        let vp_slot = self.sc(v0, TY_PTR)?;
        let vp = Pl::ptr(vp_slot);
        let (len, cap) = (self.ld(vp.at(base_off + offs.len_off), TY_I64), self.ld(vp.at(base_off + offs.cap_off), TY_I64));

        let (store_blk, slow_grow, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
        let ovf_blk = (max_valid < u64::MAX).then(|| self.b.new_block());
        let out = self.b.slot(rty);
        if let Some(ovf) = ovf_blk {
            let max_k = self.konst(TY_I64, max_valid);
            self.b.jmp_cmp(OP_JMP_ULT, TY_I64, max_k, len, ovf);
        }
        self.b.jmp_cmp(OP_JMP_ULE, TY_I64, cap, len, slow_grow);
        self.goto(store_blk);

        self.b.place(slow_grow);
        let buf_ptr = if base_off + offs.buf_off == 0 {
            vp_slot
        } else {
            let d = self.tmp(TY_PTR);
            let step_ty = self.step_ty();
            self.b.imm(OP_ADDI, step_ty, d, vp_slot, base_off + offs.buf_off);
            d
        };
        let buf_mref = self.cx.tcx().mk(tk::REF_MUT, offs.buf_ty, 0);
        let unit_ty = self.cx.tcx().tuple(&[]);
        let _ = self.emit_direct_item_call(grow_def, &buf_args, &[(V::Sc(buf_ptr, TY_PTR), buf_mref)], unit_ty)?;
        self.goto(store_blk);

        self.b.place(store_blk);
        let ptr = self.ld(vp.at(base_off + offs.ptr_off), TY_PTR);
        let dst = self.scaled_ptr(ptr, len, offs.elem_sz as u32);
        self.consume_built_arg(v1);
        self.store_v(Pl::ptr(dst), v1, &etl);
        let new_len = self.tmp(TY_I64);
        self.b.imm(OP_ADDI, TY_I64, new_len, len, 1);
        self.st(vp.at(base_off + offs.len_off), TY_I64, new_len);
        let idx_v = if rty == TY_I64 { len } else { self.int_conv(len, TY_I64, rty, false) };
        self.b.copy(rty, out, idx_v);
        self.goto(done);

        if let Some(ovf) = ovf_blk {
            self.b.place(ovf);
            let slow_ret = self.emit_direct_item_call(def, args, vals, ret)?;
            let slow_s = self.sc(slow_ret, rty)?;
            self.b.copy(rty, out, slow_s);
            self.goto(done);
        }
        self.b.place(done);
        Ok(Some(V::Sc(out, rty)))
    }

    /// Direct 2-pointer loop lowering for `Iterator::{any, all, position, find}` on `&mut Iter` / `&mut IterMut` /
    /// `&mut Copied<Iter>` / `&mut Cloned<Iter>`: inlines tiny `FnMut` predicates straight into the loop with ZERO
    /// `Iter` stores inside the hot loop (updates `*(iter + ptr_off)` once on exit) and ZERO `Option` tag round-trip!
    pub(super) fn slice_iter_pred_fast(
        &mut self,
        v0: V,
        t0: u32,
        v1: V,
        t1: u32,
        ret: u32,
        kind: IterPredKind,
    ) -> R<Option<V>> {
        if !self.is_thin_ptr_ty(t0)? {
            return Ok(None);
        }
        let Some(iter_ty) = self.cx.pointee(t0) else { return Ok(None) };
        let Some((inner_ty, wrap_off, ptr_off, end_off, elem_ty, elem_sz, by_val)) =
            self.unwrap_slice_iter_wrapper(iter_ty)?
        else {
            return Ok(None);
        };
        if by_val && elem_sz > 16 {
            return Ok(None);
        }
        // Predicate `f` runs repeatedly inside the loop: must be `!needs_drop`, non-`FnOnce` closure / `FN_DEF` / `FN_PTR`.
        if self.cx.tkind(t1) == tk::CLOSURE {
            let cargs_id = self.cx.ent(t1)[2];
            let cargs = self.cx.list(cargs_id);
            if cargs.len() < 3 || cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                return Ok(None);
            }
        }
        let bool_ty = self.cx.tcx().mk(tk::BOOL, 0, 0);
        if !self.is_direct_callable_ty(t1, 1, bool_ty)? {
            return Ok(None);
        }
        let inner_def = self.cx.ent(inner_ty)[1];
        let is_mut = self.cx.path_str(inner_def) == "core::slice::iter::IterMut";
        let item_ty = if by_val {
            elem_ty
        } else {
            self.cx.tcx().mk(if is_mut { tk::REF_MUT } else { tk::REF }, elem_ty, 0)
        };
        let pred_arg_ty = match kind {
            IterPredKind::Find => self.cx.tcx().mk(tk::REF, item_ty, 0),
            _ => item_ty,
        };
        let rtl = self.tl(ret)?;
        match kind {
            IterPredKind::Any | IterPredKind::All => {
                if rtl.sc != Some(TY_I8) {
                    return Ok(None);
                }
            }
            IterPredKind::Position => {
                if rtl.l.size > 16 || !matches!(&rtl.l.variants, Variants::Multiple { variants, .. } if variants.len() == 2)
                {
                    return Ok(None);
                }
            }
            IterPredKind::Find => {
                if !by_val && niche_none_scalar(&rtl) != Some((TY_PTR, 0)) {
                    return Ok(None);
                }
                if by_val
                    && (rtl.l.size > 16
                        || !matches!(&rtl.l.variants, Variants::Multiple { variants, .. } if variants.len() == 2))
                {
                    return Ok(None);
                }
            }
        }

        // Materialize closure environment ONCE before the loop so `FnMut` captures persist across every iteration!
        let clo_pl = if self.cx.tkind(t1) == tk::CLOSURE {
            let ctl = self.tl(t1)?;
            Some(self.v_place(v1, &ctl))
        } else {
            None
        };
        let etl = self.tl(elem_ty)?;
        let by_val_sc = if by_val { etl.sc.filter(|&sc| sc != TY_I128) } else { None };
        let find_ref_slot = (kind == IterPredKind::Find && !by_val).then(|| self.obj(8, 8));

        let iter_sp = self.sc(v0, TY_PTR)?;
        let cur = self.b.slot(TY_PTR);
        let init_cur = self.ld(Pl::ptr(iter_sp).at(wrap_off + ptr_off), TY_PTR);
        self.b.copy(TY_PTR, cur, init_cur);
        let end_s = self.b.slot(TY_PTR);
        let init_end = self.ld(Pl::ptr(iter_sp).at(wrap_off + end_off), TY_PTR);
        self.b.copy(TY_PTR, end_s, init_end);
        let pos_idx = (kind == IterPredKind::Position).then(|| {
            let s = self.b.slot(TY_I64);
            let z = self.konst(TY_I64, 0);
            self.b.copy(TY_I64, s, z);
            s
        });
        let step_ty = self.step_ty();
        let step_k = (elem_sz >= 4096).then(|| self.konst(TY_I64, elem_sz as u64));

        let (head, found_blk, exhaust_blk, done_blk) =
            (self.b.new_block(), self.b.new_block(), self.b.new_block(), self.b.new_block());
        let saved_elem_ptr = self.b.slot(TY_PTR);
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end_s, exhaust_blk);
        self.b.copy(TY_PTR, saved_elem_ptr, cur);
        if let Some(k) = step_k {
            self.b.bin(OP_ADD, step_ty, cur, cur, k);
        } else {
            self.b.imm(OP_ADDI, step_ty, cur, cur, elem_sz);
        }

        // Build predicate argument (`&T` / `&mut T` / copied `T` / `&&T`):
        let pred_arg_v = match (kind, by_val) {
            (IterPredKind::Find, true) => V::Sc(saved_elem_ptr, TY_PTR),
            (IterPredKind::Find, false) => {
                let rpl = find_ref_slot.unwrap();
                self.st(rpl, TY_PTR, saved_elem_ptr);
                V::Sc(self.addr(rpl), TY_PTR)
            }
            (_, false) => V::Sc(saved_elem_ptr, TY_PTR),
            (_, true) => match by_val_sc {
                Some(sc) => V::Sc(self.ld(Pl::ptr(saved_elem_ptr), sc), sc),
                None => {
                    let tmp_pl = self.obj(etl.size, etl.align);
                    self.copy(tmp_pl, Pl::ptr(saved_elem_ptr), etl.size);
                    self.load_v(tmp_pl, &etl)
                }
            },
        };

        let pred_v = if let Some(pl) = clo_pl {
            let e = self.cx.ent(t1);
            let cargs = self.cx.list(e[2]);
            let key_args = cargs[..cargs.len() - 3].to_vec();
            self.emit_closure_call(e[1], key_args, t1, pl, None, vec![(pred_arg_v, pred_arg_ty)], bool_ty)?
        } else {
            let Some(rv) = self.try_invoke_callable_direct(v1, t1, &[(pred_arg_v, pred_arg_ty)], bool_ty)? else {
                return Ok(None);
            };
            rv
        };
        let pred_b = self.sc(pred_v, TY_I8)?;
        if kind == IterPredKind::All {
            self.jmp_eq_imm(TY_I8, pred_b, 0, found_blk);
        } else {
            self.jmp_ne_imm(TY_I8, pred_b, 0, found_blk);
        }
        if let Some(idx) = pos_idx {
            self.b.imm(OP_ADDI, TY_I64, idx, idx, 1);
        }
        self.goto(head);

        // Found / early-exit block: update `iter.ptr = cur` ONCE outside hot loop!
        self.b.place(found_blk);
        self.st(Pl::ptr(iter_sp).at(wrap_off + ptr_off), TY_PTR, cur);
        match kind {
            IterPredKind::Any | IterPredKind::All => {
                let out = self.b.slot(TY_I8);
                let hit_v = self.konst(TY_I8, if kind == IterPredKind::Any { 1 } else { 0 });
                self.b.copy(TY_I8, out, hit_v);
                self.goto(done_blk);
                self.b.place(exhaust_blk);
                self.st(Pl::ptr(iter_sp).at(wrap_off + ptr_off), TY_PTR, end_s);
                let miss_v = self.konst(TY_I8, if kind == IterPredKind::Any { 0 } else { 1 });
                self.b.copy(TY_I8, out, miss_v);
                self.goto(done_blk);
                self.b.place(done_blk);
                Ok(Some(V::Sc(out, TY_I8)))
            }
            IterPredKind::Position => {
                let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
                let payload_dst = self.field_pl_raw(dst, ret, 1, 0)?;
                self.st(payload_dst, TY_I64, pos_idx.unwrap());
                self.set_variant(dst, ret, 1)?;
                self.goto(done_blk);
                self.b.place(exhaust_blk);
                self.st(Pl::ptr(iter_sp).at(wrap_off + ptr_off), TY_PTR, end_s);
                self.set_variant(dst, ret, 0)?;
                self.goto(done_blk);
                self.b.place(done_blk);
                Ok(Some(self.load_v(dst, &rtl)))
            }
            IterPredKind::Find => {
                if !by_val {
                    let out = self.b.slot(TY_PTR);
                    self.b.copy(TY_PTR, out, saved_elem_ptr);
                    self.goto(done_blk);
                    self.b.place(exhaust_blk);
                    self.st(Pl::ptr(iter_sp).at(wrap_off + ptr_off), TY_PTR, end_s);
                    let z = self.konst(TY_PTR, 0);
                    self.b.copy(TY_PTR, out, z);
                    self.goto(done_blk);
                    self.b.place(done_blk);
                    return Ok(Some(V::Sc(out, TY_PTR)));
                }
                if let Some((rty, ret_ns)) = niche_none_scalar(&rtl)
                    && etl.size == rtl.size
                    && let Some(ety) = etl.sc
                    && (ety == rty || (matches!(ety, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64)))
                {
                    let out = self.b.slot(rty);
                    let val = self.ld(Pl::ptr(saved_elem_ptr), rty);
                    self.b.copy(rty, out, val);
                    self.goto(done_blk);
                    self.b.place(exhaust_blk);
                    self.st(Pl::ptr(iter_sp).at(wrap_off + ptr_off), TY_PTR, end_s);
                    let ns_c = self.konst(rty, ret_ns);
                    self.b.copy(rty, out, ns_c);
                    self.goto(done_blk);
                    self.b.place(done_blk);
                    return Ok(Some(V::Sc(out, rty)));
                }
                let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
                let payload_dst = self.field_pl_raw(dst, ret, 1, 0)?;
                self.copy(payload_dst, Pl::ptr(saved_elem_ptr), etl.size);
                self.set_variant(dst, ret, 1)?;
                self.goto(done_blk);
                self.b.place(exhaust_blk);
                self.st(Pl::ptr(iter_sp).at(wrap_off + ptr_off), TY_PTR, end_s);
                self.set_variant(dst, ret, 0)?;
                self.goto(done_blk);
                self.b.place(done_blk);
                Ok(Some(self.load_v(dst, &rtl)))
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum IterPredKind {
    Any,
    All,
    Position,
    Find,
}

impl Fx<'_, '_, '_> {
    /// Direct 2-pointer `(cur, end)` loop lowering for `Iterator::fold(self, init, f)` and `Iterator::for_each(self, f)`
    /// on by-value slice iterators (`Iter`, `IterMut`, `Copied<Iter>`, `Cloned<Iter>`, `Rev<...>`, `Enumerate<...>`):
    /// consumes `self` once before the loop (ZERO `Iter` struct/write-back inside loop!), keeps scalar accumulators
    /// (`i8..i64`, `f32`, `f64`, `ptr`) in SSA registers with zero spill, and inlines `f` directly -> auto-vectorizable!
    pub(super) fn slice_iter_fold_or_for_each_fast(
        &mut self,
        iter: (V, u32),
        init: Option<(V, u32)>,
        func: (V, u32),
        ret: u32,
    ) -> R<Option<V>> {
        let (iter_v, iter_ty) = iter;
        let (f_v, f_ty) = func;
        if self.cx.tkind(iter_ty) != tk::ADT {
            return Ok(None);
        }
        // Peel optional outer `Enumerate` (at most once) + `Rev` / `Copied` / `Cloned` dynamically via `AdtTable`.
        // Strictly refuses `Rev<Enumerate<...>>` (requires `ExactSizeIterator::len` backward index counting).
        let mut cur_ty = iter_ty;
        let mut off_acc = 0u32;
        let mut enum_meta: Option<(u32, u32)> = None; // (count_field_off, usize_ty)
        let mut rev = false;
        let mut by_val = false;
        let mut need_bitwise_clone = false;
        let mut bound_ops: Vec<SliceBoundOp> = Vec::new();

        let top_def = self.cx.ent(cur_ty)[1];
        if self.cx.path_str(top_def) == "core::iter::adapters::enumerate::Enumerate" {
            let ftys = self.field_tys(cur_ty, 0)?;
            if ftys.len() != 2 || self.cx.tkind(ftys[1]) != tk::UINT || self.tl(ftys[1])?.sc != Some(TY_I64) {
                return Ok(None);
            }
            let ctl = self.tl(cur_ty)?;
            let iter_off = self.field_off(&ctl, 0, 0)?;
            let cnt_off = self.field_off(&ctl, 0, 1)?;
            enum_meta = Some((cnt_off, ftys[1]));
            off_acc += iter_off;
            cur_ty = ftys[0];
        }

        for _ in 0..8 {
            if self.cx.tkind(cur_ty) != tk::ADT {
                return Ok(None);
            }
            let d = self.cx.ent(cur_ty)[1];
            match self.cx.path_str(d) {
                "core::str::iter::Bytes" => {
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 1 {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    off_acc += self.field_off(&ctl, 0, 0)?;
                    cur_ty = ftys[0];
                }
                "core::iter::adapters::rev::Rev" => {
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 1 {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    off_acc += self.field_off(&ctl, 0, 0)?;
                    cur_ty = ftys[0];
                    rev = !rev;
                    bound_ops.push(SliceBoundOp::Rev);
                }
                "core::iter::adapters::skip::Skip" | "core::iter::adapters::take::Take" => {
                    let is_skip = self.cx.path_str(d) == "core::iter::adapters::skip::Skip";
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 2 || self.cx.tkind(ftys[1]) != tk::UINT || self.tl(ftys[1])?.sc != Some(TY_I64) {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    let i_off = self.field_off(&ctl, 0, 0)?;
                    let n_off = self.field_off(&ctl, 0, 1)?;
                    bound_ops.push(if is_skip {
                        SliceBoundOp::Skip(off_acc + n_off)
                    } else {
                        SliceBoundOp::Take(off_acc + n_off)
                    });
                    off_acc += i_off;
                    cur_ty = ftys[0];
                }
                "core::iter::adapters::copied::Copied" if !by_val => {
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 1 {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    off_acc += self.field_off(&ctl, 0, 0)?;
                    cur_ty = ftys[0];
                    by_val = true;
                }
                "core::iter::adapters::cloned::Cloned" if !by_val => {
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 1 {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    off_acc += self.field_off(&ctl, 0, 0)?;
                    cur_ty = ftys[0];
                    by_val = true;
                    need_bitwise_clone = true;
                }
                _ => break,
            }
        }

        let Some((ptr_off, end_off, elem_ty, elem_sz)) = self.slice_iter_layout(cur_ty)? else { return Ok(None) };
        let inner_def = self.cx.ent(cur_ty)[1];
        let is_mut = self.cx.path_str(inner_def) == "core::slice::iter::IterMut";
        if by_val && (is_mut || elem_sz > 16 || (need_bitwise_clone && !self.is_bitwise_clone_ty(elem_ty))) {
            return Ok(None);
        }

        // Reject `FnOnce` closures (`f` runs once per element) and verify direct callability before emitting CFG.
        if self.cx.tkind(f_ty) == tk::CLOSURE {
            let cargs_id = self.cx.ent(f_ty)[2];
            let cargs = self.cx.list(cargs_id);
            if cargs.len() < 3 || cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                return Ok(None);
            }
        }
        let n_args = if init.is_some() { 2 } else { 1 };
        if !self.is_direct_callable_ty(f_ty, n_args, ret)? {
            return Ok(None);
        }

        let rtl = self.tl(ret)?;
        if let Some((_, init_ty)) = init {
            if init_ty != ret || self.cx.needs_drop(ret) || rtl.l.size > 16 {
                return Ok(None);
            }
        } else if rtl.l.size != 0 {
            return Ok(None);
        }

        let elem_item_ty = if by_val {
            elem_ty
        } else {
            self.cx.tcx().mk(if is_mut { tk::REF_MUT } else { tk::REF }, elem_ty, 0)
        };
        let enum_tup = if let Some((cnt_off, usize_ty)) = enum_meta {
            let tup_ty = self.cx.tcx().tuple(&[usize_ty, elem_item_ty]);
            let tup_tl = self.tl(tup_ty)?;
            if tup_tl.l.size > 16 {
                return Ok(None);
            }
            let f0_off = self.field_off(&tup_tl, 0, 0)?;
            let f1_off = self.field_off(&tup_tl, 0, 1)?;
            Some((cnt_off, tup_ty, tup_tl, f0_off, f1_off))
        } else {
            None
        };
        let item_ty = enum_tup.as_ref().map_or(elem_item_ty, |(_, tup_ty, ..)| *tup_ty);

        // Materialize closure environment ONCE before the loop so `FnMut` captures persist across every iteration.
        let clo_pl = if self.cx.tkind(f_ty) == tk::CLOSURE {
            let ctl = self.tl(f_ty)?;
            Some(self.v_place(f_v, &ctl))
        } else {
            None
        };
        let etl = self.tl(elem_ty)?;
        let elem_item_tl = self.tl(elem_item_ty)?;
        let by_val_sc = if by_val { etl.sc.filter(|&sc| sc != TY_I128) } else { None };
        let by_val_tmp_pl = (by_val && by_val_sc.is_none()).then(|| self.obj(etl.size, etl.align));
        let enum_tup_pl = enum_tup.as_ref().map(|(_, _, ttl, ..)| self.obj(ttl.size, ttl.align));

        // Load `(ptr, end)` (and optional `Enumerate::count`) ONCE from `self` — zero `Iter` struct inside loop!
        let itl = self.tl(iter_ty)?;
        let ip = self.v_place(iter_v, &itl);
        let raw_ptr = self.ld(ip.at(off_acc + ptr_off), TY_PTR);
        let raw_end = self.ld(ip.at(off_acc + end_off), TY_PTR);
        let (init_ptr, init_end) = self.apply_slice_bound_ops(ip, raw_ptr, raw_end, elem_sz, &bound_ops);
        let init_cnt = enum_tup.as_ref().map(|&(cnt_off, ..)| self.ld(ip.at(cnt_off), TY_I64));
        self.consume_built_arg(iter_v);

        let cur = self.b.slot(TY_PTR);
        let stop = self.b.slot(TY_PTR);
        if rev {
            self.b.copy(TY_PTR, cur, init_end);
            self.b.copy(TY_PTR, stop, init_ptr);
        } else {
            self.b.copy(TY_PTR, cur, init_ptr);
            self.b.copy(TY_PTR, stop, init_end);
        }
        let idx_slot = init_cnt.map(|ic| {
            let s = self.b.slot(TY_I64);
            self.b.copy(TY_I64, s, ic);
            s
        });

        enum AccState {
            None,
            Zst,
            Scalar(Slot, u8),
            Mem(Pl),
        }
        let acc_state = match init {
            None => AccState::None,
            Some(_) if rtl.l.size == 0 => AccState::Zst,
            Some((init_v, _)) => match rtl.sc {
                Some(sc) if sc != TY_I128 => {
                    let s = self.b.slot(sc);
                    let iv = self.sc(init_v, sc)?;
                    self.b.copy(sc, s, iv);
                    AccState::Scalar(s, sc)
                }
                _ => {
                    let pl = self.obj(rtl.size, rtl.align);
                    self.consume_built_arg(init_v);
                    self.store_v(pl, init_v, &rtl);
                    AccState::Mem(pl)
                }
            },
        };

        let step_ty = self.step_ty();
        let step_k = (elem_sz >= 4096).then(|| self.konst(TY_I64, elem_sz as u64));
        let (head, done_blk) = (self.b.new_block(), self.b.new_block());
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, stop, done_blk);
        let elem_ptr = if rev {
            if let Some(k) = step_k {
                self.b.bin(OP_SUB, TY_I64, cur, cur, k);
            } else {
                self.b.imm(OP_SUBI, TY_I64, cur, cur, elem_sz);
            }
            cur
        } else {
            let ep = self.tmp(TY_PTR);
            self.b.copy(TY_PTR, ep, cur);
            if let Some(k) = step_k {
                self.b.bin(OP_ADD, step_ty, cur, cur, k);
            } else {
                self.b.imm(OP_ADDI, step_ty, cur, cur, elem_sz);
            }
            ep
        };

        let elem_v = if !by_val {
            V::Sc(elem_ptr, TY_PTR)
        } else if let Some(sc) = by_val_sc {
            V::Sc(self.ld(Pl::ptr(elem_ptr), sc), sc)
        } else {
            let tmp_pl = by_val_tmp_pl.unwrap();
            self.copy(tmp_pl, Pl::ptr(elem_ptr), etl.size);
            self.load_v(tmp_pl, &etl)
        };

        let item_v = if let Some((_, _, ref tup_tl, f0_off, f1_off)) = enum_tup {
            let idx = idx_slot.unwrap();
            let tup_pl = enum_tup_pl.unwrap();
            self.st(tup_pl.at(f0_off), TY_I64, idx);
            self.store_v(tup_pl.at(f1_off), elem_v, &elem_item_tl);
            self.b.imm(OP_ADDI, TY_I64, idx, idx, 1);
            self.load_v(tup_pl, tup_tl)
        } else {
            elem_v
        };

        let call_args = match acc_state {
            AccState::None => vec![(item_v, item_ty)],
            AccState::Zst => vec![(V::Zst, ret), (item_v, item_ty)],
            AccState::Scalar(s, sc) => vec![(V::Sc(s, sc), ret), (item_v, item_ty)],
            AccState::Mem(pl) => vec![(self.load_v(pl, &rtl), ret), (item_v, item_ty)],
        };
        let next_v = if let Some(pl) = clo_pl {
            let e = self.cx.ent(f_ty);
            let cargs = self.cx.list(e[2]);
            let key_args = cargs[..cargs.len() - 3].to_vec();
            self.emit_closure_call(e[1], key_args, f_ty, pl, None, call_args, ret)?
        } else {
            let Some(rv) = self.try_invoke_callable_direct(f_v, f_ty, &call_args, ret)? else {
                return Ok(None);
            };
            rv
        };
        match acc_state {
            AccState::None | AccState::Zst => {}
            AccState::Scalar(s, sc) => {
                let ns = self.sc(next_v, sc)?;
                self.b.copy(sc, s, ns);
            }
            AccState::Mem(pl) => {
                self.store_v(pl, next_v, &rtl);
            }
        }
        self.goto(head);

        self.b.place(done_blk);
        Ok(Some(match acc_state {
            AccState::None | AccState::Zst => V::Zst,
            AccState::Scalar(s, sc) => V::Sc(s, sc),
            AccState::Mem(pl) => self.load_v(pl, &rtl),
        }))
    }

    /// Direct fast path for `Vec::<T, A>::extend_from_slice(&mut self, other: &[T])` (ANY non-ZST `Copy` `T`!) and
    /// `String::push_str(&mut self, s: &str)`:
    /// - Empty-slice 1-op fast exit before touching `vec` memory.
    /// - Under `-O1+`, calls `RawVec::<T, A>::reserve(&mut vec.buf, len, add_len)` on the slow reallocation path and
    ///   converges to a single shared `memcpy(ptr + len * elem_sz, src, add_len * elem_sz)` + `len += add_len` block,
    ///   eliminating `SpecExtend` element-by-element push loops even on freshly-created `Vec::new()`!
    pub(super) fn vec_or_string_extend_slice_fast(
        &mut self,
        def: u32,
        args: &[u32],
        vals: &[(V, u32)],
        ret: u32,
    ) -> R<Option<V>> {
        let ((v0, t0), (v1, t1)) = (vals[0], vals[1]);
        if self.tl(ret)?.l.size != 0 || !self.is_thin_ptr_ty(t0)? || self.tl(t1)?.l.size != 16 {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        if offs.elem_sz == 0 || offs.elem_sz > u32::MAX as u64 {
            return Ok(None);
        }
        let Some(p1) = self.cx.pointee(t1) else { return Ok(None) };
        match self.cx.tkind(p1) {
            tk::STR if offs.elem_sz == 1 && self.cx.tkind(offs.elem_ty) == tk::UINT => {}
            tk::SLICE
                if self.cx.ent(p1)[1] == offs.elem_ty
                    && !self.cx.needs_drop(offs.elem_ty)
                    && self.cx.is_copy(offs.elem_ty) => {}
            _ => return Ok(None),
        }
        let (src, Some(add_len)) = self.ptr_parts(v1, t1)? else { return Ok(None) };
        let vp_slot = self.sc(v0, TY_PTR)?;
        let vp = Pl::ptr(vp_slot);
        let (copy_blk, slow, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
        self.jmp_eq_imm(TY_I64, add_len, 0, done);
        let (len, cap) = (self.ld(vp.at(base_off + offs.len_off), TY_I64), self.ld(vp.at(base_off + offs.cap_off), TY_I64));
        let avail = self.b.bin_new(OP_SUB, TY_I64, cap, len);
        self.b.jmp_cmp(OP_JMP_ULT, TY_I64, avail, add_len, slow);
        self.goto(copy_blk);

        self.b.place(slow);
        let reserve_opt = if self.optimizing() { self.raw_vec_reserve_def(offs.buf_ty) } else { None };
        let buf_args_id = self.cx.ent(offs.buf_ty)[2];
        let buf_args = self.cx.list(buf_args_id);
        if let Some(res_def) = reserve_opt
            && buf_args.len() == 2
        {
            let buf_ptr = if base_off + offs.buf_off == 0 {
                vp_slot
            } else {
                let d = self.tmp(TY_PTR);
                let step_ty = self.step_ty();
                self.b.imm(OP_ADDI, step_ty, d, vp_slot, base_off + offs.buf_off);
                d
            };
            let buf_mref = self.cx.tcx().mk(tk::REF_MUT, offs.buf_ty, 0);
            let usize_ty = concorde_ty::consts::ty::UINT0 + 5;
            let unit_ty = concorde_ty::consts::ty::UNIT;
            let _ = self.emit_direct_item_call(
                res_def,
                &buf_args,
                &[(V::Sc(buf_ptr, TY_PTR), buf_mref), (V::Sc(len, TY_I64), usize_ty), (V::Sc(add_len, TY_I64), usize_ty)],
                unit_ty,
            )?;
            self.goto(copy_blk);
        } else {
            let _ = self.emit_direct_item_call(def, args, vals, ret)?;
            self.goto(done);
        }

        self.b.place(copy_blk);
        let ptr = self.ld(vp.at(base_off + offs.ptr_off), TY_PTR);
        let elem_sz = offs.elem_sz as u32;
        let dst = self.scaled_ptr(ptr, len, elem_sz);
        let byte_len = if elem_sz == 1 {
            add_len
        } else if elem_sz.is_power_of_two() {
            let bl = self.tmp(TY_I64);
            self.b.imm(OP_SHLI, TY_I64, bl, add_len, elem_sz.trailing_zeros());
            bl
        } else {
            let k = self.konst(TY_I64, elem_sz as u64);
            self.b.bin_new(OP_MUL, TY_I64, add_len, k)
        };
        let imp = self.import_c("memcpy");
        self.b.call_ext(imp, &[(TY_PTR, dst), (TY_PTR, src), (TY_I64, byte_len)], None);
        let new_len = self.b.bin_new(OP_ADD, TY_I64, len, add_len);
        self.st(vp.at(base_off + offs.len_off), TY_I64, new_len);
        self.goto(done);
        self.b.place(done);
        Ok(Some(V::Zst))
    }

    /// Direct `<[T]>::copy_from_slice(&mut self, src: &[T])` and `<[T]>::clone_from_slice(&mut self, src: &[T])` for
    /// `Copy` `T`: straight-line `dst_len != src_len -> cold_panic(def)+OP_TRAP`, 1-op empty-slice exit, and single
    /// `memcpy(dst, src, len * elem_sz)` (killing `SpecClone` loops and outlining len-mismatch panic to `.text.cold`!).
    pub(super) fn slice_copy_or_clone_from_slice_fast(
        &mut self,
        def: u32,
        args: &[u32],
        vals: &[(V, u32)],
        ret: u32,
    ) -> R<Option<V>> {
        let ((v0, t0), (v1, t1)) = (vals[0], vals[1]);
        if self.tl(ret)?.l.size != 0
            || self.cx.tkind(t0) != tk::REF_MUT
            || self.cx.tkind(t1) != tk::REF
            || self.tl(t0)?.l.size != 16
            || self.tl(t1)?.l.size != 16
        {
            return Ok(None);
        }
        let (Some(p0), Some(p1)) = (self.cx.pointee(t0), self.cx.pointee(t1)) else { return Ok(None) };
        if self.cx.tkind(p0) != tk::SLICE || self.cx.tkind(p1) != tk::SLICE {
            return Ok(None);
        }
        let elem_ty = self.cx.ent(p0)[1];
        if self.cx.ent(p1)[1] != elem_ty || self.cx.needs_drop(elem_ty) || !self.cx.is_copy(elem_ty) {
            return Ok(None);
        }
        let etl = self.tl(elem_ty)?;
        if etl.l.size > u32::MAX as u64 {
            return Ok(None);
        }
        let (dst, Some(dst_len)) = self.ptr_parts(v0, t0)? else { return Ok(None) };
        let (src, Some(src_len)) = self.ptr_parts(v1, t1)? else { return Ok(None) };
        let (panic_blk, done_blk) = (self.b.new_block(), self.b.new_block());
        self.b.jmp_cmp(OP_JMP_NE, TY_I64, dst_len, src_len, panic_blk);
        let elem_sz = etl.l.size as u32;
        if elem_sz > 0 {
            self.jmp_eq_imm(TY_I64, dst_len, 0, done_blk);
            let byte_len = if elem_sz == 1 {
                dst_len
            } else if elem_sz.is_power_of_two() {
                let bl = self.tmp(TY_I64);
                self.b.imm(OP_SHLI, TY_I64, bl, dst_len, elem_sz.trailing_zeros());
                bl
            } else {
                let k = self.konst(TY_I64, elem_sz as u64);
                self.b.bin_new(OP_MUL, TY_I64, dst_len, k)
            };
            let imp = self.import_c("memcpy");
            self.b.call_ext(imp, &[(TY_PTR, dst), (TY_PTR, src), (TY_I64, byte_len)], None);
        }
        self.goto(done_blk);

        self.b.place(panic_blk);
        let _ = self.emit_direct_item_call(def, args, vals, ret)?;
        self.b.trap();

        self.b.place(done_blk);
        Ok(Some(V::Zst))
    }

    /// Zero-spill `Option<T>::ok_or(self, err)` and `Option<T>::ok_or_else(self, f)` for niche-scalar `Option<T>`:
    /// - When `Result<T, ZstErr>` is also niche-scalar: `ok_or` compiles to **0 ops** (when `ns0 == ns1`) or 1-op
    ///   branchless `OP_SELECT(sub=0)`; `ok_or_else` skips `f()` on `Some` and invokes/inlines `f()` only on `None`!
    /// - For general `<= 16 B` `Result<T, E>`: writes directly into `sret_dst` with zero `Option<T>` spill (`ok_or`
    ///   requires `!needs_drop(E)` so dropping unused `err` on `Some` is a no-op; `ok_or_else` only runs `f()` on `None`).
    pub(super) fn option_ok_or_fast(
        &mut self,
        v0: V,
        t0: u32,
        v1: V,
        t1: u32,
        ret: u32,
        is_else: bool,
    ) -> R<Option<V>> {
        if self.cx.tkind(t0) != tk::ADT || self.cx.tkind(ret) != tk::ADT {
            return Ok(None);
        }
        let a0_id = self.cx.ent(t0)[2];
        let ar_id = self.cx.ent(ret)[2];
        let (a0, ar) = (self.cx.list(a0_id), self.cx.list(ar_id));
        if a0.len() != 1 || ar.len() != 2 || ar[0] != a0[0] {
            return Ok(None);
        }
        let (inner_ty, err_ty) = (a0[0], ar[1]);
        if is_else {
            if !self.is_direct_callable_ty(t1, 0, err_ty)? {
                return Ok(None);
            }
        } else if t1 != err_ty || self.cx.needs_drop(err_ty) {
            return Ok(None);
        }
        let (vtl, rtl, itl, etl) = (self.tl(t0)?, self.tl(ret)?, self.tl(inner_ty)?, self.tl(err_ty)?);
        let Some((vty, ns0)) = niche_none_scalar(&vtl) else { return Ok(None) };
        let Some(ity) = itl.sc else { return Ok(None) };
        if itl.size != vtl.size
            || !(ity == vty || (matches!(vty, TY_PTR | TY_I64) && matches!(ity, TY_PTR | TY_I64)))
            || rtl.l.size > 16
            || !matches!(&rtl.l.variants, Variants::Multiple { variants, .. } if variants.len() == 2)
        {
            return Ok(None);
        }
        let s = self.sc(v0, vty)?;
        // Niche-scalar `Result<T, ZstErr>` output (e.g. `Option<&T>::ok_or(())` -> 0 ops!!):
        if let Some((rty, ns1)) = niche_err_scalar(&rtl)
            && !self.cx.needs_drop(err_ty)
            && rtl.size == vtl.size
            && (rty == vty || (matches!(vty, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64)))
        {
            if !is_else {
                if ns0 == ns1 {
                    return Ok(Some(V::Sc(s, rty)));
                }
                let is_none = self.cmp_eq_imm(vty, s, ns0);
                let ns1_c = self.konst(rty, ns1);
                return Ok(Some(V::Sc(self.select_scalar(rty, is_none, ns1_c, s), rty)));
            }
            let out = self.b.slot(rty);
            self.b.copy(rty, out, s);
            let done_blk = self.b.new_block();
            self.jmp_ne_imm(vty, s, ns0, done_blk);
            let Some(_) = self.try_invoke_callable_direct(v1, t1, &[], err_ty)? else { return Ok(None) };
            let ns1_c = self.konst(rty, ns1);
            self.b.copy(rty, out, ns1_c);
            self.goto(done_blk);
            self.b.place(done_blk);
            return Ok(Some(V::Sc(out, rty)));
        }
        // General `<= 16 B` `Result<T, E>` output directly into `sret_dst`:
        let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        let (none_blk, done_blk) = (self.b.new_block(), self.b.new_block());
        self.jmp_eq_imm(vty, s, ns0, none_blk);
        let ok_pl = self.field_pl_raw(dst, ret, 0, 0)?;
        self.st(ok_pl, ity, s);
        self.set_variant(dst, ret, 0)?;
        self.goto(done_blk);

        self.b.place(none_blk);
        let err_v = if is_else {
            let Some(ev) = self.try_invoke_callable_direct(v1, t1, &[], err_ty)? else { return Ok(None) };
            ev
        } else {
            self.consume_built_arg(v1);
            v1
        };
        if etl.size > 0 {
            let err_pl = self.field_pl_raw(dst, ret, 1, 0)?;
            self.store_v(err_pl, err_v, &etl);
        }
        self.set_variant(dst, ret, 1)?;
        self.goto(done_blk);

        self.b.place(done_blk);
        Ok(Some(self.load_v(dst, &rtl)))
    }

    /// Validates a 24-byte by-value `Vec<T, Global>` / `String` / `IndexVec<I, T>` return type (non-ZST `T`,
    /// default zero-sized `alloc::alloc::Global` allocator, no custom `#[global_allocator]`, standard `std` linked),
    /// returning `(offs, p_off, c_off, l_off, elem_align, rdl_alloc_def, rust_oom_def)`.
    fn vec_global_alloc_meta(&mut self, ret: u32) -> R<Option<(VecOffs, u32, u32, u32, u64, u32, u32)>> {
        if self.cx.tkind(ret) != tk::ADT || self.cx.global_allocator().is_some() {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        if rtl.l.size != 24 {
            return Ok(None);
        }
        let ret_def = self.cx.ent(ret)[1];
        let (base_off, vec_ty, offs) = match self.cx.path_str(ret_def) {
            "alloc::vec::Vec" => {
                let Some(o) = self.vec_layout_offsets(ret)? else { return Ok(None) };
                (0u32, ret, o)
            }
            "alloc::string::String" => {
                let ftys = self.field_tys(ret, 0)?;
                if ftys.len() != 1 {
                    return Ok(None);
                }
                let vo = self.field_off(&rtl, 0, 0)?;
                let Some(o) = self.vec_layout_offsets(ftys[0])? else { return Ok(None) };
                if o.elem_sz != 1 {
                    return Ok(None);
                }
                (vo, ftys[0], o)
            }
            "rustc_index::vec::IndexVec" => {
                let ftys = self.field_tys(ret, 0)?;
                if ftys.len() != 2 || self.tl(ftys[1])?.l.size != 0 {
                    return Ok(None);
                }
                let vo = self.field_off(&rtl, 0, 0)?;
                let Some(o) = self.vec_layout_offsets(ftys[0])? else { return Ok(None) };
                (vo, ftys[0], o)
            }
            _ => return Ok(None),
        };
        let vargs_id = self.cx.ent(vec_ty)[2];
        let vargs = self.cx.list(vargs_id);
        if vargs.len() != 2
            || !self.is_adt_path(vargs[1], "alloc::alloc::Global")
            || self.tl(vargs[1])?.l.size != 0
            || offs.elem_sz == 0
            || offs.elem_sz > u32::MAX as u64
        {
            return Ok(None);
        }
        let (p_off, c_off, l_off) = (base_off + offs.ptr_off, base_off + offs.cap_off, base_off + offs.len_off);
        if p_off >= 24 || c_off >= 24 || l_off >= 24 || p_off == c_off || p_off == l_off || c_off == l_off {
            return Ok(None);
        }
        let etl = self.tl(offs.elem_ty)?;
        let elem_align = etl.align.max(1) as u64;
        if !elem_align.is_power_of_two() || offs.elem_sz % elem_align != 0 {
            return Ok(None);
        }
        let rdl_def = if let Some(cached) = self.cx.rdl_alloc_def {
            cached
        } else {
            let found = self.cx.f.def("std::alloc::__default_lib_allocator::__rdl_alloc");
            self.cx.rdl_alloc_def = Some(found);
            found
        };
        let oom_def = if let Some(cached) = self.cx.rust_oom_def {
            cached
        } else {
            let found = self.cx.f.def("std::alloc::rust_oom").filter(|&d| self.cx.body_of(d).is_ok());
            self.cx.rust_oom_def = Some(found);
            found
        };
        let (Some(rdl_def), Some(oom_def)) = (rdl_def, oom_def) else { return Ok(None) };
        Ok(Some((offs, p_off, c_off, l_off, elem_align, rdl_def, oom_def)))
    }

    /// Direct `Vec::<T>::with_capacity(cap)` / `String::with_capacity(cap)` / `IndexVec::<I, T>::with_capacity(cap)`
    /// fast path (default `Global` allocator, non-ZST `T`, standard `std` linked):
    /// - `cap == 0` -> zero allocator call (`Unique::dangling()`, `cap = 0`, `len = 0`).
    /// - `0 < cap <= max_cap` -> direct `__rdl_alloc(cap * elem_sz, elem_align)` (exposing allocation directly to
    ///   `alloc_opt` `I-07` MT-TLS slab & `I-08a/b` heap-to-stack promotion and killing 4-deep `TryReserveError` calls!).
    /// - `cap > max_cap` -> cold `ovf_blk` calling `def(cap)` + `OP_TRAP`; `ptr == null` -> cold `oom_blk` calling
    ///   `std::alloc::rust_oom(Layout)` + `OP_TRAP`.
    pub(super) fn vec_or_string_with_capacity_fast(
        &mut self,
        def: u32,
        args: &[u32],
        vals: &[(V, u32)],
        ret: u32,
    ) -> R<Option<V>> {
        let (v0, t0) = vals[0];
        if self.cx.tkind(t0) != tk::UINT || self.tl(t0)?.sc != Some(TY_I64) {
            return Ok(None);
        }
        let Some((offs, p_off, c_off, l_off, elem_align, rdl_def, oom_def)) = self.vec_global_alloc_meta(ret)? else {
            return Ok(None);
        };
        let rtl = self.tl(ret)?;
        let cap = self.sc(v0, TY_I64)?;
        let max_cap = ((i64::MAX as u64) - (elem_align - 1)) / offs.elem_sz;
        let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        let (empty_blk, ovf_blk, oom_blk, done_blk) =
            (self.b.new_block(), self.b.new_block(), self.b.new_block(), self.b.new_block());

        self.jmp_eq_imm(TY_I64, cap, 0, empty_blk);
        let max_k = self.konst(TY_I64, max_cap);
        self.b.jmp_cmp(OP_JMP_ULT, TY_I64, max_k, cap, ovf_blk);
        let elem_sz = offs.elem_sz as u32;
        let byte_len = if elem_sz == 1 {
            cap
        } else if elem_sz.is_power_of_two() {
            let bl = self.tmp(TY_I64);
            self.b.imm(OP_SHLI, TY_I64, bl, cap, elem_sz.trailing_zeros());
            bl
        } else {
            let k = self.konst(TY_I64, elem_sz as u64);
            self.b.bin_new(OP_MUL, TY_I64, cap, k)
        };
        let align_k = self.konst(TY_I64, elem_align);
        let ptr = self.emit_rdl_alloc_direct(rdl_def, byte_len, align_k)?;
        self.jmp_eq_imm(TY_PTR, ptr, 0, oom_blk);
        let z = self.konst(TY_I64, 0);
        self.st(dst.at(p_off), TY_PTR, ptr);
        self.st(dst.at(c_off), TY_I64, cap);
        self.st(dst.at(l_off), TY_I64, z);
        self.goto(done_blk);

        self.b.place(empty_blk);
        let dang = self.konst(TY_PTR, elem_align);
        let z0 = self.konst(TY_I64, 0);
        self.st(dst.at(p_off), TY_PTR, dang);
        self.st(dst.at(c_off), TY_I64, z0);
        self.st(dst.at(l_off), TY_I64, z0);
        self.goto(done_blk);

        self.b.place(ovf_blk);
        let _ = self.emit_direct_item_call(def, args, vals, ret)?;
        self.b.trap();

        self.b.place(oom_blk);
        self.emit_rust_oom_direct(oom_def, byte_len, align_k)?;
        self.b.trap();

        self.b.place(done_blk);
        Ok(Some(self.load_v(dst, &rtl)))
    }

    /// Emits a non-empty fill of `count > 0` elements of scalar `Copy` type (`elem_sz` in `{1, 2, 4, 8}`) at `dst`
    /// with `val_s`: uses `emit_memset` for 1-byte scalars and runtime-zero `2/4/8`-byte integer/ptr scalars, and a
    /// pure 2-pointer `(cur, end)` fill loop (auto-vectorizable!) otherwise.
    fn emit_scalar_slice_fill_nonempty(
        &mut self,
        dst: Slot,
        count: Slot,
        val_s: Slot,
        ety: u8,
        elem_sz: u32,
        done_blk: concorde_codegen::ir::Block,
    ) {
        if elem_sz == 1 {
            self.emit_memset(dst, val_s, count);
            self.goto(done_blk);
            return;
        }
        let zero_blk = matches!(ety, TY_I16 | TY_I32 | TY_I64 | TY_PTR).then(|| self.b.new_block());
        if let Some(zb) = zero_blk {
            self.jmp_eq_imm(ety, val_s, 0, zb);
        }
        let end_p = self.scaled_ptr(dst, count, elem_sz);
        let cur = self.b.slot(TY_PTR);
        self.b.copy(TY_PTR, cur, dst);
        let step_ty = self.step_ty();
        let head = self.b.new_block();
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end_p, done_blk);
        self.st(Pl::ptr(cur), ety, val_s);
        self.b.imm(OP_ADDI, step_ty, cur, cur, elem_sz);
        self.goto(head);

        if let Some(zb) = zero_blk {
            self.b.place(zb);
            let byte_len = self.tmp(TY_I64);
            self.b.imm(OP_SHLI, TY_I64, byte_len, count, elem_sz.trailing_zeros());
            let z8 = self.konst(TY_I8, 0);
            self.emit_memset(dst, z8, byte_len);
            self.goto(done_blk);
        }
    }

    /// Direct `<[T]>::fill(&mut self, value: T)` for `Copy` scalar `T` (`1`/`2`/`4`/`8` B & ZST):
    /// `memset` for `u8`/`i8`/`bool` & zero `u16..u64`/`*T`, and auto-vectorizable 2-pointer fill loop otherwise!
    pub(super) fn slice_fill_fast(&mut self, v0: V, t0: u32, v1: V, t1: u32, ret: u32) -> R<Option<V>> {
        if self.tl(ret)?.l.size != 0 || self.cx.tkind(t0) != tk::REF_MUT || self.tl(t0)?.l.size != 16 {
            return Ok(None);
        }
        let Some(sl_ty) = self.cx.pointee(t0) else { return Ok(None) };
        if self.cx.tkind(sl_ty) != tk::SLICE {
            return Ok(None);
        }
        let elem_ty = self.cx.ent(sl_ty)[1];
        if elem_ty != t1 || self.cx.needs_drop(elem_ty) || !self.cx.is_copy(elem_ty) {
            return Ok(None);
        }
        let etl = self.tl(elem_ty)?;
        if etl.l.size == 0 {
            return Ok(Some(V::Zst));
        }
        let Some(ety) = etl.sc else { return Ok(None) };
        if !matches!(etl.l.size, 1 | 2 | 4 | 8) || ety == TY_I128 {
            return Ok(None);
        }
        let (dst, Some(len)) = self.ptr_parts(v0, t0)? else { return Ok(None) };
        let val_s = self.sc(v1, ety)?;
        let done_blk = self.b.new_block();
        self.jmp_eq_imm(TY_I64, len, 0, done_blk);
        self.emit_scalar_slice_fill_nonempty(dst, len, val_s, ety, etl.l.size as u32, done_blk);
        self.b.place(done_blk);
        Ok(Some(V::Zst))
    }

    /// Direct `Vec::<T, A>::resize(&mut self, new_len: usize, value: T)` for `!needs_drop(T) && is_copy(T)` scalars:
    /// - `new_len <= len`: 1-store truncate (`*(vp + len_off) = new_len`).
    /// - `new_len > len`: `RawVec::reserve` if `avail < add`, then `memset` (for `u8`/zero) or 2-pointer fill loop + `len = new_len`.
    pub(super) fn vec_resize_fast(&mut self, v0: V, t0: u32, v1: V, t1: u32, v2: V, t2: u32, ret: u32) -> R<Option<V>> {
        if !self.optimizing()
            || self.tl(ret)?.l.size != 0
            || !self.is_thin_ptr_ty(t0)?
            || self.cx.tkind(t1) != tk::UINT
            || self.tl(t1)?.sc != Some(TY_I64)
        {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        if t2 != offs.elem_ty
            || !matches!(offs.elem_sz, 1 | 2 | 4 | 8)
            || self.cx.needs_drop(offs.elem_ty)
            || !self.cx.is_copy(offs.elem_ty)
        {
            return Ok(None);
        }
        let etl = self.tl(offs.elem_ty)?;
        let Some(ety) = etl.sc.filter(|&sc| sc != TY_I128) else { return Ok(None) };
        let Some(res_def) = self.raw_vec_reserve_def(offs.buf_ty) else { return Ok(None) };
        let buf_args_id = self.cx.ent(offs.buf_ty)[2];
        let buf_args = self.cx.list(buf_args_id);
        if buf_args.len() != 2 {
            return Ok(None);
        }

        let vp_slot = self.sc(v0, TY_PTR)?;
        let vp = Pl::ptr(vp_slot);
        let new_len = self.sc(v1, TY_I64)?;
        let val_s = self.sc(v2, ety)?;
        let len = self.ld(vp.at(base_off + offs.len_off), TY_I64);
        let (trunc_blk, slow_res, fill_blk, finish_fill, done_blk) = (
            self.b.new_block(),
            self.b.new_block(),
            self.b.new_block(),
            self.b.new_block(),
            self.b.new_block(),
        );

        self.b.jmp_cmp(OP_JMP_ULE, TY_I64, new_len, len, trunc_blk);
        let add = self.b.bin_new(OP_SUB, TY_I64, new_len, len);
        let cap = self.ld(vp.at(base_off + offs.cap_off), TY_I64);
        let avail = self.b.bin_new(OP_SUB, TY_I64, cap, len);
        self.b.jmp_cmp(OP_JMP_ULT, TY_I64, avail, add, slow_res);
        self.goto(fill_blk);

        self.b.place(slow_res);
        let buf_ptr = if base_off + offs.buf_off == 0 {
            vp_slot
        } else {
            let d = self.tmp(TY_PTR);
            let step_ty = self.step_ty();
            self.b.imm(OP_ADDI, step_ty, d, vp_slot, base_off + offs.buf_off);
            d
        };
        let buf_mref = self.cx.tcx().mk(tk::REF_MUT, offs.buf_ty, 0);
        let usize_ty = concorde_ty::consts::ty::UINT0 + 5;
        let unit_ty = concorde_ty::consts::ty::UNIT;
        let _ = self.emit_direct_item_call(
            res_def,
            &buf_args,
            &[(V::Sc(buf_ptr, TY_PTR), buf_mref), (V::Sc(len, TY_I64), usize_ty), (V::Sc(add, TY_I64), usize_ty)],
            unit_ty,
        )?;
        self.goto(fill_blk);

        self.b.place(fill_blk);
        let ptr = self.ld(vp.at(base_off + offs.ptr_off), TY_PTR);
        let elem_sz = offs.elem_sz as u32;
        let start = self.scaled_ptr(ptr, len, elem_sz);
        self.emit_scalar_slice_fill_nonempty(start, add, val_s, ety, elem_sz, finish_fill);

        self.b.place(finish_fill);
        self.st(vp.at(base_off + offs.len_off), TY_I64, new_len);
        self.goto(done_blk);

        self.b.place(trunc_blk);
        self.st(vp.at(base_off + offs.len_off), TY_I64, new_len);
        self.goto(done_blk);

        self.b.place(done_blk);
        Ok(Some(V::Zst))
    }

    /// 0-block branchless `Option<T>::unwrap_or_default` and `Result<T, E>::unwrap_or_default` (`!needs_drop(self)`)
    /// for built-in zero-default scalars (`bool`, `char`, `i8..i64`, `isize`, `u8..u64`, `usize`, `()`) via 1-op
    /// `OP_SELECT(rty, sub=1)` (`is_valid ? payload : 0`)!
    pub(super) fn option_result_unwrap_or_default_fast(
        &mut self,
        v0: V,
        t0: u32,
        ret: u32,
        is_result: bool,
    ) -> R<Option<V>> {
        if self.cx.needs_drop(t0) || self.cx.tkind(t0) != tk::ADT {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        if rtl.l.size == 0 {
            return Ok(Some(V::Zst));
        }
        if !matches!(self.cx.tkind(ret), tk::BOOL | tk::CHAR | tk::INT | tk::UINT) {
            return Ok(None);
        }
        let Some(rty) = rtl.sc.filter(|&sc| matches!(sc, TY_I8 | TY_I16 | TY_I32 | TY_I64)) else {
            return Ok(None);
        };
        let vtl = self.tl(t0)?;
        let niche = if is_result { niche_err_scalar(&vtl) } else { niche_none_scalar(&vtl) };
        if let Some((vty, ns)) = niche
            && vty == rty
        {
            let raw = self.sc(v0, rty)?;
            let is_valid = self.cmp_ne_imm(rty, raw, ns);
            let out = self.tmp(rty);
            self.b.op(OP_SELECT, rty, 1, out, is_valid, raw);
            return Ok(Some(V::Sc(out, rty)));
        }
        if vtl.l.size <= 16
            && matches!(&vtl.l.variants, Variants::Multiple { variants, .. } if variants.len() == 2)
        {
            let ok_var = if is_result { 0usize } else { 1usize };
            let p = self.v_place(v0, &vtl);
            let vi = self.variant_index(p, t0)?;
            let is_valid = if is_result {
                self.cmp_eq_imm(TY_I64, vi, 0)
            } else {
                self.int_conv(vi, TY_I64, TY_I8, false)
            };
            let ok_pl = self.field_pl(p, t0, ok_var, 0)?;
            let ok_v = self.ld(ok_pl, rty);
            let out = self.tmp(rty);
            self.b.op(OP_SELECT, rty, 1, out, is_valid, ok_v);
            return Ok(Some(V::Sc(out, rty)));
        }
        Ok(None)
    }

    /// Direct `<[T]>::to_vec` / `<[T]>::to_owned` / `Vec::from(&[T])` (for `Copy` non-ZST `T`) and
    /// `str::to_owned` / `String::from(&str)`:
    /// - `len == 0` -> zero allocator call (`Unique::dangling() = align`, `cap = 0`, `len = 0`).
    /// - `len > 0` -> direct nounwind `__rdl_alloc(len * elem_sz, align)` + cold `rust_oom + OP_TRAP` + single
    ///   `memcpy(ptr, src, byte_len)` (exposing allocation directly to `I-07` MT-TLS slab & `I-08a/b` stack promotion!).
    pub(super) fn slice_or_str_to_vec_fast(&mut self, v0: V, t0: u32, ret: u32) -> R<Option<V>> {
        if self.tl(t0)?.l.size != 16 {
            return Ok(None);
        }
        let Some((offs, p_off, c_off, l_off, elem_align, rdl_def, oom_def)) = self.vec_global_alloc_meta(ret)? else {
            return Ok(None);
        };
        let Some(p0) = self.cx.pointee(t0) else { return Ok(None) };
        match self.cx.tkind(p0) {
            tk::STR if offs.elem_sz == 1 && self.cx.tkind(offs.elem_ty) == tk::UINT => {}
            tk::SLICE
                if self.cx.ent(p0)[1] == offs.elem_ty
                    && !self.cx.needs_drop(offs.elem_ty)
                    && self.cx.is_copy(offs.elem_ty) => {}
            _ => return Ok(None),
        }
        let (src, Some(len)) = self.ptr_parts(v0, t0)? else { return Ok(None) };
        let rtl = self.tl(ret)?;
        let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        let (empty_blk, oom_blk, done_blk) = (self.b.new_block(), self.b.new_block(), self.b.new_block());

        self.jmp_eq_imm(TY_I64, len, 0, empty_blk);
        let elem_sz = offs.elem_sz as u32;
        let byte_len = if elem_sz == 1 {
            len
        } else if elem_sz.is_power_of_two() {
            let bl = self.tmp(TY_I64);
            self.b.imm(OP_SHLI, TY_I64, bl, len, elem_sz.trailing_zeros());
            bl
        } else {
            let k = self.konst(TY_I64, elem_sz as u64);
            self.b.bin_new(OP_MUL, TY_I64, len, k)
        };
        let align_k = self.konst(TY_I64, elem_align);
        let ptr = self.emit_rdl_alloc_direct(rdl_def, byte_len, align_k)?;
        self.jmp_eq_imm(TY_PTR, ptr, 0, oom_blk);
        let imp = self.import_c("memcpy");
        self.b.call_ext(imp, &[(TY_PTR, ptr), (TY_PTR, src), (TY_I64, byte_len)], None);
        self.st(dst.at(p_off), TY_PTR, ptr);
        self.st(dst.at(c_off), TY_I64, len);
        self.st(dst.at(l_off), TY_I64, len);
        self.goto(done_blk);

        self.b.place(empty_blk);
        let dang = self.konst(TY_PTR, elem_align);
        let z0 = self.konst(TY_I64, 0);
        self.st(dst.at(p_off), TY_PTR, dang);
        self.st(dst.at(c_off), TY_I64, z0);
        self.st(dst.at(l_off), TY_I64, z0);
        self.goto(done_blk);

        self.b.place(oom_blk);
        self.emit_rust_oom_direct(oom_def, byte_len, align_k)?;
        self.b.trap();

        self.b.place(done_blk);
        Ok(Some(self.load_v(dst, &rtl)))
    }

    /// Direct 2-insn fast path for `Vec::reserve` / `String::reserve` / `IndexVec::reserve` (`&mut self, add: usize`):
    /// checks `cap - len < add` inline and calls cached `RawVec::<T, A>::reserve(&mut vec.buf, len, add)` only on growth!
    pub(super) fn vec_reserve_fast(&mut self, v0: V, t0: u32, v1: V, t1: u32, ret: u32) -> R<Option<V>> {
        if !self.optimizing()
            || self.tl(ret)?.l.size != 0
            || !self.is_thin_ptr_ty(t0)?
            || self.cx.tkind(t1) != tk::UINT
            || self.tl(t1)?.sc != Some(TY_I64)
        {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        if offs.elem_sz == 0 {
            return Ok(None);
        }
        let Some(res_def) = self.raw_vec_reserve_def(offs.buf_ty) else { return Ok(None) };
        let buf_args_id = self.cx.ent(offs.buf_ty)[2];
        let buf_args = self.cx.list(buf_args_id);
        if buf_args.len() != 2 {
            return Ok(None);
        }
        let vp_slot = self.sc(v0, TY_PTR)?;
        let vp = Pl::ptr(vp_slot);
        let add = self.sc(v1, TY_I64)?;
        let (len, cap) = (self.ld(vp.at(base_off + offs.len_off), TY_I64), self.ld(vp.at(base_off + offs.cap_off), TY_I64));
        let avail = self.b.bin_new(OP_SUB, TY_I64, cap, len);
        let (slow, done) = (self.b.new_block(), self.b.new_block());
        self.b.jmp_cmp(OP_JMP_ULT, TY_I64, avail, add, slow);
        self.goto(done);

        self.b.place(slow);
        let buf_ptr = if base_off + offs.buf_off == 0 {
            vp_slot
        } else {
            let d = self.tmp(TY_PTR);
            let step_ty = self.step_ty();
            self.b.imm(OP_ADDI, step_ty, d, vp_slot, base_off + offs.buf_off);
            d
        };
        let buf_mref = self.cx.tcx().mk(tk::REF_MUT, offs.buf_ty, 0);
        let usize_ty = concorde_ty::consts::ty::UINT0 + 5;
        let unit_ty = concorde_ty::consts::ty::UNIT;
        let _ = self.emit_direct_item_call(
            res_def,
            &buf_args,
            &[(V::Sc(buf_ptr, TY_PTR), buf_mref), (V::Sc(len, TY_I64), usize_ty), (V::Sc(add, TY_I64), usize_ty)],
            unit_ty,
        )?;
        self.goto(done);
        self.b.place(done);
        Ok(Some(V::Zst))
    }

    /// Direct `<[T]>::starts_with` / `ends_with` (strictly bitwise-eq `INT`/`UINT`/`BOOL`/`CHAR` `T`) and
    /// `str::starts_with(&str)` / `str::ends_with(&str)`: bounds check + empty fast-true + single `memcmp == 0`!
    pub(super) fn slice_or_str_starts_ends_with_fast(
        &mut self,
        v0: V,
        t0: u32,
        v1: V,
        t1: u32,
        ret: u32,
        is_ends: bool,
    ) -> R<Option<V>> {
        if self.tl(ret)?.sc != Some(TY_I8) || self.tl(t0)?.l.size != 16 || self.tl(t1)?.l.size != 16 {
            return Ok(None);
        }
        let (Some(p0), Some(p1)) = (self.cx.pointee(t0), self.cx.pointee(t1)) else { return Ok(None) };
        let elem_sz: u32 = match (self.cx.tkind(p0), self.cx.tkind(p1)) {
            (tk::STR, tk::STR) => 1,
            (tk::SLICE, tk::SLICE) => {
                let elem_ty = self.cx.ent(p0)[1];
                if self.cx.ent(p1)[1] != elem_ty
                    || !matches!(self.cx.tkind(elem_ty), tk::INT | tk::UINT | tk::BOOL | tk::CHAR)
                {
                    return Ok(None);
                }
                let esz = self.tl(elem_ty)?.l.size;
                if esz == 0 || esz > 16 || !esz.is_power_of_two() {
                    return Ok(None);
                }
                esz as u32
            }
            _ => return Ok(None),
        };
        let (hay_ptr, Some(hay_len)) = self.ptr_parts(v0, t0)? else { return Ok(None) };
        let (ndl_ptr, Some(ndl_len)) = self.ptr_parts(v1, t1)? else { return Ok(None) };
        let out = self.b.slot(TY_I8);
        let (false_blk, true_blk, done_blk) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
        self.b.jmp_cmp(OP_JMP_ULT, TY_I64, hay_len, ndl_len, false_blk);
        self.jmp_eq_imm(TY_I64, ndl_len, 0, true_blk);
        let cmp_ptr = if is_ends {
            let off = self.b.bin_new(OP_SUB, TY_I64, hay_len, ndl_len);
            self.scaled_ptr(hay_ptr, off, elem_sz)
        } else {
            hay_ptr
        };
        let byte_len = if elem_sz == 1 {
            ndl_len
        } else {
            let bl = self.tmp(TY_I64);
            self.b.imm(OP_SHLI, TY_I64, bl, ndl_len, elem_sz.trailing_zeros());
            bl
        };
        let imp = self.import_c("memcmp");
        let cmp_r = self.b.call_ext(imp, &[(TY_PTR, cmp_ptr), (TY_PTR, ndl_ptr), (TY_I64, byte_len)], Some(TY_I32)).unwrap();
        let eq = self.cmp_eq_imm(TY_I32, cmp_r, 0);
        self.b.copy(TY_I8, out, eq);
        self.goto(done_blk);

        self.b.place(false_blk);
        let z0 = self.konst(TY_I8, 0);
        self.b.copy(TY_I8, out, z0);
        self.goto(done_blk);

        self.b.place(true_blk);
        let z1 = self.konst(TY_I8, 1);
        self.b.copy(TY_I8, out, z1);
        self.goto(done_blk);

        self.b.place(done_blk);
        Ok(Some(V::Sc(out, TY_I8)))
    }

    /// Cached lookup of `(std::alloc::__default_lib_allocator::__rdl_alloc, std::alloc::rust_oom)` when default
    /// `Global` allocator + `std` are active (`None` under custom `#[global_allocator]` or `#![no_std]`).
    fn default_rdl_alloc_and_oom(&mut self) -> Option<(u32, u32)> {
        if self.cx.global_allocator().is_some() {
            return None;
        }
        let rdl_def = if let Some(cached) = self.cx.rdl_alloc_def {
            cached
        } else {
            let found = self.cx.f.def("std::alloc::__default_lib_allocator::__rdl_alloc");
            self.cx.rdl_alloc_def = Some(found);
            found
        };
        let oom_def = if let Some(cached) = self.cx.rust_oom_def {
            cached
        } else {
            let found = self.cx.f.def("std::alloc::rust_oom").filter(|&d| self.cx.body_of(d).is_ok());
            self.cx.rust_oom_def = Some(found);
            found
        };
        Some((rdl_def?, oom_def?))
    }

    /// Direct `Box::<T>::new(val)` and `Arc::<T>::new(val)` (default `Global` allocator, `Sized` `T`, `std` linked):
    /// - ZST `Box::new`: 1-op `const align_of::<T>()` (0 calls, 0 branches!).
    /// - Non-ZST `Box::new` & `Arc::new`: direct nounwind `__rdl_alloc(const_size, const_align)` right in the caller
    ///   (immediately visible to `alloc_opt` `I-07` MT-TLS slab & `I-08a` loop-local stack promotion!) + cold `rust_oom +
    ///   OP_TRAP` + direct store (`Arc::new` dynamically reads `ArcInner::{strong, weak, data}` offsets with zero copy!).
    pub(super) fn box_or_arc_new_fast(&mut self, v0: V, t0: u32, ret: u32) -> R<Option<V>> {
        if self.cx.tkind(ret) != tk::ADT || self.cx.global_allocator().is_some() {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        if !is_thin_ptr(&rtl) {
            return Ok(None);
        }
        let rdef = self.cx.ent(ret)[1];
        let rpath = self.cx.path_str(rdef);
        let rargs_id = self.cx.ent(ret)[2];
        let rargs = self.cx.list(rargs_id);
        if rargs.len() != 2
            || rargs[0] != t0
            || !self.is_adt_path(rargs[1], "alloc::alloc::Global")
            || self.tl(rargs[1])?.l.size != 0
        {
            return Ok(None);
        }
        let vtl = self.tl(t0)?;
        if vtl.l.size >= crate::place::HUGE as u64 {
            return Ok(None);
        }
        if rpath == "alloc::boxed::Box" {
            let elem_align = vtl.align.max(1) as u64;
            if !elem_align.is_power_of_two() {
                return Ok(None);
            }
            if vtl.l.size == 0 {
                self.consume_built_arg(v0);
                return Ok(Some(V::Sc(self.konst(TY_PTR, elem_align), TY_PTR)));
            }
            if vtl.l.size % elem_align != 0 || vtl.l.size > (i64::MAX as u64) - (elem_align - 1) {
                return Ok(None);
            }
            let Some((rdl_def, oom_def)) = self.default_rdl_alloc_and_oom() else { return Ok(None) };
            let size_k = self.konst(TY_I64, vtl.l.size);
            let align_k = self.konst(TY_I64, elem_align);
            let ptr = self.emit_rdl_alloc_direct(rdl_def, size_k, align_k)?;
            let (oom_blk, done_blk) = (self.b.new_block(), self.b.new_block());
            self.jmp_eq_imm(TY_PTR, ptr, 0, oom_blk);
            self.consume_built_arg(v0);
            self.store_v(Pl::ptr(ptr), v0, &vtl);
            self.goto(done_blk);

            self.b.place(oom_blk);
            self.emit_rust_oom_direct(oom_def, size_k, align_k)?;
            self.b.trap();

            self.b.place(done_blk);
            return Ok(Some(V::Sc(ptr, TY_PTR)));
        }
        if rpath == "alloc::sync::Arc" {
            let arc_ftys = self.field_tys(ret, 0)?;
            if arc_ftys.is_empty() || !self.is_adt_path(arc_ftys[0], "core::ptr::non_null::NonNull") {
                return Ok(None);
            }
            let nn_args_id = self.cx.ent(arc_ftys[0])[2];
            let nn_args = self.cx.list(nn_args_id);
            if nn_args.len() != 1 || !self.is_adt_path(nn_args[0], "alloc::sync::ArcInner") {
                return Ok(None);
            }
            let inner_ty = nn_args[0];
            let inner_ftys = self.field_tys(inner_ty, 0)?;
            if inner_ftys.len() != 3
                || self.tl(inner_ftys[0])?.l.size != 8
                || self.tl(inner_ftys[1])?.l.size != 8
                || inner_ftys[2] != t0
            {
                return Ok(None);
            }
            let inner_tl = self.tl(inner_ty)?;
            let inner_sz = inner_tl.l.size;
            let inner_align = inner_tl.align.max(1) as u64;
            if inner_sz < 16
                || inner_sz >= crate::place::HUGE as u64
                || !inner_align.is_power_of_two()
                || inner_sz % inner_align != 0
                || inner_sz > (i64::MAX as u64) - (inner_align - 1)
            {
                return Ok(None);
            }
            let (strong_off, weak_off, data_off) = (
                self.field_off(&inner_tl, 0, 0)?,
                self.field_off(&inner_tl, 0, 1)?,
                self.field_off(&inner_tl, 0, 2)?,
            );
            let Some((rdl_def, oom_def)) = self.default_rdl_alloc_and_oom() else { return Ok(None) };
            let size_k = self.konst(TY_I64, inner_sz);
            let align_k = self.konst(TY_I64, inner_align);
            let ptr = self.emit_rdl_alloc_direct(rdl_def, size_k, align_k)?;
            let (oom_blk, done_blk) = (self.b.new_block(), self.b.new_block());
            self.jmp_eq_imm(TY_PTR, ptr, 0, oom_blk);
            let one = self.konst(TY_I64, 1);
            self.st(Pl::ptr(ptr).at(strong_off), TY_I64, one);
            self.st(Pl::ptr(ptr).at(weak_off), TY_I64, one);
            self.consume_built_arg(v0);
            if vtl.size > 0 {
                self.store_v(Pl::ptr(ptr).at(data_off), v0, &vtl);
            }
            self.goto(done_blk);

            self.b.place(oom_blk);
            self.emit_rust_oom_direct(oom_def, size_k, align_k)?;
            self.b.trap();

            self.b.place(done_blk);
            return Ok(Some(V::Sc(ptr, TY_PTR)));
        }
        Ok(None)
    }

    /// Direct `Vec::swap_remove(&mut self, idx)` & `Vec::remove(&mut self, idx)` (`!needs_drop(T)`, `<= 16 B`, non-ZST):
    /// cold OOB panic calling `def` + `OP_TRAP` (`is_cold = true`), 0-branch scalar `swap_remove`, and `memmove` tail
    /// shift for `remove`!
    pub(super) fn vec_remove_fast(
        &mut self,
        def: u32,
        args: &[u32],
        vals: &[(V, u32)],
        ret: u32,
        is_swap: bool,
    ) -> R<Option<V>> {
        let ((v0, t0), (v1, t1)) = (vals[0], vals[1]);
        if !self.is_thin_ptr_ty(t0)? || self.cx.tkind(t1) != tk::UINT || self.tl(t1)?.sc != Some(TY_I64) {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        if ret != offs.elem_ty || offs.elem_sz == 0 || offs.elem_sz > 16 || self.cx.needs_drop(offs.elem_ty) {
            return Ok(None);
        }
        let etl = self.tl(offs.elem_ty)?;
        let elem_sz = offs.elem_sz as u32;
        let vp = Pl::ptr(self.sc(v0, TY_PTR)?);
        let idx = self.sc(v1, TY_I64)?;
        let len = self.ld(vp.at(base_off + offs.len_off), TY_I64);
        let (panic_blk, done_blk) = (self.b.new_block(), self.b.new_block());
        self.b.jmp_cmp(OP_JMP_ULE, TY_I64, len, idx, panic_blk);

        let ptr = self.ld(vp.at(base_off + offs.ptr_off), TY_PTR);
        let new_len = self.tmp(TY_I64);
        self.b.imm(OP_SUBI, TY_I64, new_len, len, 1);
        let slot_ptr = self.scaled_ptr(ptr, idx, elem_sz);

        let sc_opt = etl.sc.filter(|&sc| sc != TY_I128);
        let out_val = if let Some(ety) = sc_opt {
            V::Sc(self.ld(Pl::ptr(slot_ptr), ety), ety)
        } else {
            let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(etl.size, etl.align));
            self.copy(dst, Pl::ptr(slot_ptr), etl.size);
            self.load_v(dst, &etl)
        };

        if is_swap {
            let last_ptr = self.scaled_ptr(ptr, new_len, elem_sz);
            if let Some(ety) = sc_opt {
                let last_v = self.ld(Pl::ptr(last_ptr), ety);
                self.st(Pl::ptr(slot_ptr), ety, last_v);
            } else {
                let after_swap = self.b.new_block();
                self.b.jmp_cmp(OP_JMP_EQ, TY_I64, idx, new_len, after_swap);
                self.copy(Pl::ptr(slot_ptr), Pl::ptr(last_ptr), etl.size);
                self.goto(after_swap);
                self.b.place(after_swap);
            }
        } else {
            let tail = self.b.bin_new(OP_SUB, TY_I64, new_len, idx);
            let after_shift = self.b.new_block();
            self.jmp_eq_imm(TY_I64, tail, 0, after_shift);
            let src_ptr = self.tmp(TY_PTR);
            let step_ty = self.step_ty();
            self.b.imm(OP_ADDI, step_ty, src_ptr, slot_ptr, elem_sz);
            let byte_len = if elem_sz == 1 {
                tail
            } else if elem_sz.is_power_of_two() {
                let bl = self.tmp(TY_I64);
                self.b.imm(OP_SHLI, TY_I64, bl, tail, elem_sz.trailing_zeros());
                bl
            } else {
                let k = self.konst(TY_I64, elem_sz as u64);
                self.b.bin_new(OP_MUL, TY_I64, tail, k)
            };
            let imp = self.import_c("memmove");
            self.b.call_ext(imp, &[(TY_PTR, slot_ptr), (TY_PTR, src_ptr), (TY_I64, byte_len)], None);
            self.goto(after_shift);
            self.b.place(after_shift);
        }
        self.st(vp.at(base_off + offs.len_off), TY_I64, new_len);
        self.goto(done_blk);

        self.b.place(panic_blk);
        let _ = self.emit_direct_item_call(def, args, vals, ret)?;
        self.b.trap();

        self.b.place(done_blk);
        Ok(Some(out_val))
    }

    /// 0-block zero-spill `Result<T, E>::err(self) -> Option<E>` (`!needs_drop(self)`):
    /// - Niche `Result<ZstOk, E>` -> niche `Option<E>`: 0 ops (`ns0 == ns1`) or 1-op `OP_SELECT(sub=0)`.
    /// - Niche `Result<T, ZstErr>` -> `Option<()>` (`UnitBool`): 1-op `cmp_eq_imm`.
    /// - Tagged `<= 16 B` `Result<T, E>` -> niche `Option<E>`: 0-block `OP_SELECT` (`is_err ? err_v : ns1`).
    pub(super) fn result_err_fast(&mut self, v0: V, t0: u32, ret: u32) -> R<Option<V>> {
        if self.cx.needs_drop(t0) || self.cx.tkind(t0) != tk::ADT || self.cx.tkind(ret) != tk::ADT {
            return Ok(None);
        }
        let a0_id = self.cx.ent(t0)[2];
        let ar_id = self.cx.ent(ret)[2];
        let (a0, ar) = (self.cx.list(a0_id), self.cx.list(ar_id));
        if a0.len() != 2 || ar.len() != 1 || a0[1] != ar[0] {
            return Ok(None);
        }
        let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
        // Case A: niche `Result<ZstOk, E>` -> niche `Option<E>`:
        if let Some((vty, ns0)) = niche_untagged_scalar(&vtl, 1, 0)
            && let Some((rty, ns1)) = niche_none_scalar(&rtl)
            && vtl.size == rtl.size
            && (vty == rty || (matches!(vty, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64)))
        {
            let s = self.sc(v0, vty)?;
            if ns0 == ns1 {
                return Ok(Some(V::Sc(s, rty)));
            }
            let is_ok = self.cmp_eq_imm(vty, s, ns0);
            let ns1_c = self.konst(rty, ns1);
            return Ok(Some(V::Sc(self.select_scalar(rty, is_ok, ns1_c, s), rty)));
        }
        // Case B: niche `Result<T, ZstErr>` -> `Option<()>` (`UnitBool`):
        if let Some((vty, ns0)) = niche_err_scalar(&vtl)
            && is_unit_bool_enum(&rtl)
        {
            let s = self.sc(v0, vty)?;
            return Ok(Some(V::Sc(self.cmp_eq_imm(vty, s, ns0), TY_I8)));
        }
        // Case C: tagged `<= 16 B` `Result<T, E>` -> niche `Option<E>`:
        if let Some((rty, ns1)) = niche_none_scalar(&rtl)
            && vtl.l.size <= 16
            && matches!(&vtl.l.variants, Variants::Multiple { variants, .. } if variants.len() == 2)
        {
            let etl = self.tl(a0[1])?;
            if etl.size == rtl.size
                && etl.sc.is_some_and(|ety| ety == rty || (matches!(ety, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64)))
            {
                let p = self.v_place(v0, &vtl);
                let vi = self.variant_index(p, t0)?;
                let is_err = self.int_conv(vi, TY_I64, TY_I8, false);
                let err_pl = self.field_pl(p, t0, 1, 0)?;
                let err_v = self.ld(err_pl, rty);
                if ns1 == 0 {
                    let out = self.tmp(rty);
                    self.b.op(OP_SELECT, rty, 1, out, is_err, err_v);
                    return Ok(Some(V::Sc(out, rty)));
                }
                let ns1_c = self.konst(rty, ns1);
                return Ok(Some(V::Sc(self.select_scalar(rty, is_err, err_v, ns1_c), rty)));
            }
        }
        Ok(None)
    }

    /// Zero-spill `Result<T, E>::map_err(self, f)` for niche-scalar `Result<T, ZstErr>` and `Result<ZstOk, E>`:
    /// hot `Ok` path skips `f` completely (`OP_JMP_NE`/`OP_JMP_EQ(sub=1)`), invoking/inlining `f` only on `Err`!
    pub(super) fn result_map_err_fast(&mut self, v0: V, t0: u32, v1: V, t1: u32, ret: u32) -> R<Option<V>> {
        if self.cx.tkind(t0) != tk::ADT || self.cx.tkind(ret) != tk::ADT {
            return Ok(None);
        }
        let a0_id = self.cx.ent(t0)[2];
        let ar_id = self.cx.ent(ret)[2];
        let (a0, ar) = (self.cx.list(a0_id), self.cx.list(ar_id));
        if a0.len() != 2 || ar.len() != 2 || a0[0] != ar[0] {
            return Ok(None);
        }
        let (ok_ty, in_err_ty, out_err_ty) = (a0[0], a0[1], ar[1]);
        if !self.is_direct_callable_ty(t1, 1, out_err_ty)? {
            return Ok(None);
        }
        let (vtl, rtl, otl, oetl) = (self.tl(t0)?, self.tl(ret)?, self.tl(ok_ty)?, self.tl(out_err_ty)?);
        if rtl.l.size > 16 || !matches!(&rtl.l.variants, Variants::Multiple { variants, .. } if variants.len() == 2) {
            return Ok(None);
        }
        // Case A: niche `Result<T, ZstErr>` (`Ok` = untagged scalar, `Err` = niche `ns0`):
        if let Some((vty, ns0)) = niche_err_scalar(&vtl)
            && !self.cx.needs_drop(in_err_ty)
            && let Some(oty) = otl.sc
            && otl.size == vtl.size
            && (oty == vty || (matches!(vty, TY_PTR | TY_I64) && matches!(oty, TY_PTR | TY_I64)))
        {
            let s = self.sc(v0, vty)?;
            if let Some((rty, ns1)) = niche_err_scalar(&rtl)
                && !self.cx.needs_drop(out_err_ty)
                && rtl.size == vtl.size
                && (rty == vty || (matches!(vty, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64)))
            {
                let out = self.b.slot(rty);
                self.b.copy(rty, out, s);
                let done_blk = self.b.new_block();
                self.jmp_ne_imm(vty, s, ns0, done_blk);
                let Some(_) = self.try_invoke_callable_direct(v1, t1, &[(V::Zst, in_err_ty)], out_err_ty)? else {
                    return Ok(None);
                };
                let ns1_c = self.konst(rty, ns1);
                self.b.copy(rty, out, ns1_c);
                self.goto(done_blk);
                self.b.place(done_blk);
                return Ok(Some(V::Sc(out, rty)));
            }
            let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
            let (err_blk, done_blk) = (self.b.new_block(), self.b.new_block());
            self.jmp_eq_imm(vty, s, ns0, err_blk);
            let ok_pl = self.field_pl_raw(dst, ret, 0, 0)?;
            self.st(ok_pl, oty, s);
            self.set_variant(dst, ret, 0)?;
            self.goto(done_blk);

            self.b.place(err_blk);
            let Some(ev) = self.try_invoke_callable_direct(v1, t1, &[(V::Zst, in_err_ty)], out_err_ty)? else {
                return Ok(None);
            };
            if oetl.size > 0 {
                let err_pl = self.field_pl_raw(dst, ret, 1, 0)?;
                self.store_v(err_pl, ev, &oetl);
            }
            self.set_variant(dst, ret, 1)?;
            self.goto(done_blk);

            self.b.place(done_blk);
            return Ok(Some(self.load_v(dst, &rtl)));
        }
        // Case B: niche `Result<ZstOk, E>` (`Err` = untagged scalar, `Ok` = niche `ns0`):
        if let Some((vty, ns0)) = niche_untagged_scalar(&vtl, 1, 0)
            && !self.cx.needs_drop(ok_ty)
            && let ietl = self.tl(in_err_ty)?
            && let Some(iety) = ietl.sc
            && ietl.size == vtl.size
            && (iety == vty || (matches!(vty, TY_PTR | TY_I64) && matches!(iety, TY_PTR | TY_I64)))
        {
            let s = self.sc(v0, vty)?;
            if let Some((rty, ns1)) = niche_untagged_scalar(&rtl, 1, 0)
                && oetl.size == rtl.size
                && oetl.sc.is_some_and(|cty| cty == rty || (matches!(cty, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64)))
            {
                let out = self.b.slot(rty);
                let (ok_blk, done_blk) = (self.b.new_block(), self.b.new_block());
                self.jmp_eq_imm(vty, s, ns0, ok_blk);
                let Some(ev) = self.try_invoke_callable_direct(v1, t1, &[(V::Sc(s, iety), in_err_ty)], out_err_ty)?
                else {
                    return Ok(None);
                };
                let es = self.sc(ev, rty)?;
                self.b.copy(rty, out, es);
                self.goto(done_blk);
                self.b.place(ok_blk);
                let ns1_c = self.konst(rty, ns1);
                self.b.copy(rty, out, ns1_c);
                self.goto(done_blk);
                self.b.place(done_blk);
                return Ok(Some(V::Sc(out, rty)));
            }
        }
        Ok(None)
    }

    /// 0-block branchless `Option<T>::xor(self, optb)` (`!needs_drop(T)`) for niche-scalar `Option<T>`:
    /// `pick = a_some ? a : b; out = (a_some ^ b_some) ? pick : None` via `OP_XOR + OP_SELECT` (0 branches!).
    pub(super) fn option_xor_fast(&mut self, v0: V, t0: u32, v1: V, t1: u32, ret: u32) -> R<Option<V>> {
        if t0 != ret || t1 != ret || self.cx.needs_drop(ret) {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        let Some((vty, ns)) = niche_none_scalar(&rtl) else { return Ok(None) };
        let (a, b) = (self.sc(v0, vty)?, self.sc(v1, vty)?);
        let a_some = self.cmp_ne_imm(vty, a, ns);
        let b_some = self.cmp_ne_imm(vty, b, ns);
        let pick = self.select_scalar(vty, a_some, a, b);
        let xor_some = self.b.bin_new(OP_XOR, TY_I8, a_some, b_some);
        if ns == 0 {
            let out = self.tmp(vty);
            self.b.op(OP_SELECT, vty, 1, out, xor_some, pick);
            return Ok(Some(V::Sc(out, vty)));
        }
        let ns_c = self.konst(vty, ns);
        Ok(Some(V::Sc(self.select_scalar(vty, xor_some, pick, ns_c), vty)))
    }

    /// Direct 2-pointer in-place filter loop for `Vec::retain(&mut self, f)` & `Vec::retain_mut(&mut self, f)`
    /// (`!needs_drop(T) && is_copy(T)`, `1..=16 B`): eliminates `BackshiftOnDrop` guard/drop-glue and inlines `FnMut`
    /// predicate `f` directly into a tight `(rd, wr, kept)` loop!
    pub(super) fn vec_retain_fast(&mut self, v0: V, t0: u32, v1: V, t1: u32, ret: u32, is_mut: bool) -> R<Option<V>> {
        if self.tl(ret)?.l.size != 0 || !self.is_thin_ptr_ty(t0)? {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        if offs.elem_sz == 0
            || offs.elem_sz > 16
            || self.cx.needs_drop(offs.elem_ty)
            || !self.cx.is_copy(offs.elem_ty)
        {
            return Ok(None);
        }
        // Predicate `f` runs once per element: reject `FnOnce` closures and verify direct callability before emitting CFG.
        if self.cx.tkind(t1) == tk::CLOSURE {
            let cargs_id = self.cx.ent(t1)[2];
            let cargs = self.cx.list(cargs_id);
            if cargs.len() < 3 || cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                return Ok(None);
            }
        }
        let bool_ty = self.cx.tcx().mk(tk::BOOL, 0, 0);
        if !self.is_direct_callable_ty(t1, 1, bool_ty)? {
            return Ok(None);
        }
        let elem_ref_ty = self.cx.tcx().mk(if is_mut { tk::REF_MUT } else { tk::REF }, offs.elem_ty, 0);
        let etl = self.tl(offs.elem_ty)?;
        let sc_opt = etl.sc.filter(|&sc| sc != TY_I128);
        let elem_sz = offs.elem_sz as u32;

        // Materialize `FnMut` closure environment ONCE before the loop so captures persist across iterations!
        let clo_pl = if self.cx.tkind(t1) == tk::CLOSURE {
            let ctl = self.tl(t1)?;
            Some(self.v_place(v1, &ctl))
        } else {
            None
        };

        let vp = Pl::ptr(self.sc(v0, TY_PTR)?);
        let len = self.ld(vp.at(base_off + offs.len_off), TY_I64);
        let (head, after_loop, done_blk) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
        self.jmp_eq_imm(TY_I64, len, 0, done_blk);

        let base = self.ld(vp.at(base_off + offs.ptr_off), TY_PTR);
        let end_p = self.scaled_ptr(base, len, elem_sz);
        let rd = self.b.slot(TY_PTR);
        let wr = self.b.slot(TY_PTR);
        let kept = self.b.slot(TY_I64);
        self.b.copy(TY_PTR, rd, base);
        self.b.copy(TY_PTR, wr, base);
        let z0 = self.konst(TY_I64, 0);
        self.b.copy(TY_I64, kept, z0);
        let step_ty = self.step_ty();
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, rd, end_p, after_loop);
        let cur_rd = self.tmp(TY_PTR);
        self.b.copy(TY_PTR, cur_rd, rd);
        self.b.imm(OP_ADDI, step_ty, rd, rd, elem_sz);
        let pred_v = if let Some(pl) = clo_pl {
            let e = self.cx.ent(t1);
            let cargs = self.cx.list(e[2]);
            let key_args = cargs[..cargs.len() - 3].to_vec();
            self.emit_closure_call(e[1], key_args, t1, pl, None, vec![(V::Sc(cur_rd, TY_PTR), elem_ref_ty)], bool_ty)?
        } else {
            let Some(rv) = self.try_invoke_callable_direct(v1, t1, &[(V::Sc(cur_rd, TY_PTR), elem_ref_ty)], bool_ty)?
            else {
                return Ok(None);
            };
            rv
        };
        let pred_b = self.sc(pred_v, TY_I8)?;
        self.jmp_eq_imm(TY_I8, pred_b, 0, head);
        // Keep element (load AFTER `f` so `retain_mut` mutations to `*cur_rd` are preserved!):
        if let Some(ety) = sc_opt {
            let val = self.ld(Pl::ptr(cur_rd), ety);
            self.st(Pl::ptr(wr), ety, val);
        } else {
            let skip_copy = self.b.new_block();
            self.b.jmp_cmp(OP_JMP_EQ, TY_I64, wr, cur_rd, skip_copy);
            self.copy(Pl::ptr(wr), Pl::ptr(cur_rd), etl.size);
            self.goto(skip_copy);
            self.b.place(skip_copy);
        }
        self.b.imm(OP_ADDI, step_ty, wr, wr, elem_sz);
        self.b.imm(OP_ADDI, TY_I64, kept, kept, 1);
        self.goto(head);

        self.b.place(after_loop);
        self.st(vp.at(base_off + offs.len_off), TY_I64, kept);
        self.goto(done_blk);

        self.b.place(done_blk);
        Ok(Some(V::Zst))
    }

    /// Direct `<[T]>::split_at` & `<[T]>::split_at_mut` (`&[T], usize -> (&[T], &[T])`):
    /// cold OOB panic (`mid > len -> def + OP_TRAP`, `is_cold = true`), direct `sret_dst` fat-pointer stores!
    pub(super) fn slice_split_at_fast(&mut self, def: u32, args: &[u32], vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let ((v0, t0), (v1, t1)) = (vals[0], vals[1]);
        if self.tl(t0)?.l.size != 16
            || self.cx.tkind(t1) != tk::UINT
            || self.tl(t1)?.sc != Some(TY_I64)
            || self.cx.tkind(ret) != tk::TUPLE
        {
            return Ok(None);
        }
        let Some(sl_ty) = self.cx.pointee(t0) else { return Ok(None) };
        if self.cx.tkind(sl_ty) != tk::SLICE {
            return Ok(None);
        }
        let ftys = self.field_tys(ret, 0)?;
        if ftys.len() != 2 || ftys[0] != t0 || ftys[1] != t0 {
            return Ok(None);
        }
        let elem_ty = self.cx.ent(sl_ty)[1];
        let (rtl, etl) = (self.tl(ret)?, self.tl(elem_ty)?);
        if rtl.l.size != 32 || etl.l.size > u32::MAX as u64 {
            return Ok(None);
        }
        let (base, Some(len)) = self.ptr_parts(v0, t0)? else { return Ok(None) };
        let mid = self.sc(v1, TY_I64)?;
        let (f0_off, f1_off) = (self.field_off(&rtl, 0, 0)?, self.field_off(&rtl, 0, 1)?);
        let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        let (panic_blk, done_blk) = (self.b.new_block(), self.b.new_block());
        self.b.jmp_cmp(OP_JMP_ULT, TY_I64, len, mid, panic_blk);
        let right_len = self.b.bin_new(OP_SUB, TY_I64, len, mid);
        let elem_sz = etl.l.size as u32;
        let right_ptr = if elem_sz == 0 { base } else { self.scaled_ptr(base, mid, elem_sz) };
        self.store_fat(dst.at(f0_off), base, mid);
        self.store_fat(dst.at(f1_off), right_ptr, right_len);
        self.goto(done_blk);

        self.b.place(panic_blk);
        let _ = self.emit_direct_item_call(def, args, vals, ret)?;
        self.b.trap();

        self.b.place(done_blk);
        Ok(Some(self.load_v(dst, &rtl)))
    }

    /// Direct O(1) `(end - ptr) / elem_sz` lowering for `Iterator::count(self)` (`by_ref = false`) and
    /// `ExactSizeIterator::{len, is_empty}(&self)` (`by_ref = true`) on slice iterator chains
    /// (`Iter`, `IterMut`, `Copied`, `Cloned`, `Rev`, `Enumerate`): 1-op `sub` (1B) / 2-op `sub + lsr` (pow2)!
    pub(super) fn slice_iter_count_or_len_fast(&mut self, v0: V, t0: u32, by_ref: bool) -> R<Option<Slot>> {
        let iter_ty = if by_ref {
            if !self.is_thin_ptr_ty(t0)? {
                return Ok(None);
            }
            let Some(pt) = self.cx.pointee(t0) else { return Ok(None) };
            pt
        } else {
            t0
        };
        let mut cur_ty = iter_ty;
        let mut off_acc = 0u32;
        let mut bound_ops: Vec<SliceBoundOp> = Vec::new();
        for _ in 0..8 {
            if self.cx.tkind(cur_ty) != tk::ADT {
                return Ok(None);
            }
            let d = self.cx.ent(cur_ty)[1];
            match self.cx.path_str(d) {
                "core::str::iter::Bytes"
                | "core::iter::adapters::enumerate::Enumerate"
                | "core::iter::adapters::copied::Copied"
                | "core::iter::adapters::cloned::Cloned" => {
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.is_empty() {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    off_acc += self.field_off(&ctl, 0, 0)?;
                    cur_ty = ftys[0];
                }
                "core::iter::adapters::rev::Rev" => {
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 1 {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    off_acc += self.field_off(&ctl, 0, 0)?;
                    cur_ty = ftys[0];
                    bound_ops.push(SliceBoundOp::Rev);
                }
                "core::iter::adapters::skip::Skip" | "core::iter::adapters::take::Take" => {
                    let is_skip = self.cx.path_str(d) == "core::iter::adapters::skip::Skip";
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 2 || self.cx.tkind(ftys[1]) != tk::UINT || self.tl(ftys[1])?.sc != Some(TY_I64) {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    let i_off = self.field_off(&ctl, 0, 0)?;
                    let n_off = self.field_off(&ctl, 0, 1)?;
                    bound_ops.push(if is_skip {
                        SliceBoundOp::Skip(off_acc + n_off)
                    } else {
                        SliceBoundOp::Take(off_acc + n_off)
                    });
                    off_acc += i_off;
                    cur_ty = ftys[0];
                }
                _ => break,
            }
        }
        let Some((ptr_off, end_off, _elem_ty, elem_sz)) = self.slice_iter_layout(cur_ty)? else { return Ok(None) };
        let ip = if by_ref {
            Pl::ptr(self.sc(v0, TY_PTR)?)
        } else {
            let itl = self.tl(iter_ty)?;
            self.v_place(v0, &itl)
        };
        let raw_ptr = self.ld(ip.at(off_acc + ptr_off), TY_PTR);
        let raw_end = self.ld(ip.at(off_acc + end_off), TY_PTR);
        let (ptr, end) = self.apply_slice_bound_ops(ip, raw_ptr, raw_end, elem_sz, &bound_ops);
        if !by_ref {
            self.consume_built_arg(v0);
        }
        let diff = self.b.bin_new(OP_SUB, TY_I64, end, ptr);
        let len = if elem_sz == 1 {
            diff
        } else if elem_sz.is_power_of_two() {
            let l = self.tmp(TY_I64);
            self.b.imm(OP_LSHRI, TY_I64, l, diff, elem_sz.trailing_zeros());
            l
        } else {
            let k = self.konst(TY_I64, elem_sz as u64);
            self.b.bin_new(OP_UDIV, TY_I64, diff, k)
        };
        Ok(Some(len))
    }

    /// 0-call `Iterator::map(self, f) -> Map<Self, F>` construction for slice & range iterators so `sum`/`product`/
    /// `collect` and SROA eliminate `Map<I, F>` completely!
    pub(super) fn iter_map_new_fast(&mut self, v0: V, t0: u32, v1: V, t1: u32, ret: u32) -> R<Option<V>> {
        if !self.is_adt_path(ret, "core::iter::adapters::map::Map") || !self.is_fast_iter_chain(t0, true)? {
            return Ok(None);
        }
        let ftys = self.field_tys(ret, 0)?;
        if ftys.len() != 2 || ftys[0] != t0 || ftys[1] != t1 {
            return Ok(None);
        }
        let (v0tl, v1tl, rtl) = (self.tl(t0)?, self.tl(t1)?, self.tl(ret)?);
        let iter_off = self.field_off(&rtl, 0, 0)?;
        let f_off = self.field_off(&rtl, 0, 1)?;
        let out = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        self.consume_built_arg(v0);
        self.consume_built_arg(v1);
        self.store_v(out.at(iter_off), v0, &v0tl);
        if v1tl.size > 0 {
            self.store_v(out.at(f_off), v1, &v1tl);
        }
        Ok(Some(V::Mem(out)))
    }

    /// 0-call `Iterator::filter(self, predicate) -> Filter<Self, P>` construction for slice & range iterators so
    /// direct `filter(p).{count, fold, for_each}` and SROA eliminate `Filter<I, P>` completely!
    pub(super) fn iter_filter_new_fast(&mut self, v0: V, t0: u32, v1: V, t1: u32, ret: u32) -> R<Option<V>> {
        if !self.is_adt_path(ret, "core::iter::adapters::filter::Filter") || !self.is_fast_iter_chain(t0, true)? {
            return Ok(None);
        }
        let ftys = self.field_tys(ret, 0)?;
        if ftys.len() != 2 || ftys[0] != t0 || ftys[1] != t1 {
            return Ok(None);
        }
        let (v0tl, v1tl, rtl) = (self.tl(t0)?, self.tl(t1)?, self.tl(ret)?);
        let iter_off = self.field_off(&rtl, 0, 0)?;
        let pred_off = self.field_off(&rtl, 0, 1)?;
        let out = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        self.consume_built_arg(v0);
        self.consume_built_arg(v1);
        self.store_v(out.at(iter_off), v0, &v0tl);
        if v1tl.size > 0 {
            self.store_v(out.at(pred_off), v1, &v1tl);
        }
        Ok(Some(V::Mem(out)))
    }

    /// Peels optional outer `Map<Inner, F>` + `Rev` / `Copied` / `Cloned` wrapping `slice::Iter` / `IterMut`.
    fn peel_slice_iter_or_map(&mut self, iter_ty: u32) -> R<Option<SliceIterMapInfo>> {
        let mut cur_ty = iter_ty;
        let mut off_acc = 0u32;
        let mut map: Option<(u32, u32)> = None;
        let mut rev = false;
        let mut by_val = false;
        let mut need_bitwise_clone = false;
        let mut bound_ops: Vec<SliceBoundOp> = Vec::new();

        if self.cx.tkind(cur_ty) != tk::ADT {
            return Ok(None);
        }
        let top_def = self.cx.ent(cur_ty)[1];
        if self.cx.path_str(top_def) == "core::iter::adapters::map::Map" {
            let ftys = self.field_tys(cur_ty, 0)?;
            if ftys.len() != 2 {
                return Ok(None);
            }
            let ctl = self.tl(cur_ty)?;
            let iter_off = self.field_off(&ctl, 0, 0)?;
            let f_off = self.field_off(&ctl, 0, 1)?;
            map = Some((f_off, ftys[1]));
            off_acc += iter_off;
            cur_ty = ftys[0];
        }
        for _ in 0..8 {
            if self.cx.tkind(cur_ty) != tk::ADT {
                return Ok(None);
            }
            let d = self.cx.ent(cur_ty)[1];
            match self.cx.path_str(d) {
                "core::str::iter::Bytes" => {
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 1 {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    off_acc += self.field_off(&ctl, 0, 0)?;
                    cur_ty = ftys[0];
                }
                "core::iter::adapters::rev::Rev" => {
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 1 {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    off_acc += self.field_off(&ctl, 0, 0)?;
                    cur_ty = ftys[0];
                    rev = !rev;
                    bound_ops.push(SliceBoundOp::Rev);
                }
                "core::iter::adapters::skip::Skip" | "core::iter::adapters::take::Take" => {
                    let is_skip = self.cx.path_str(d) == "core::iter::adapters::skip::Skip";
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 2 || self.cx.tkind(ftys[1]) != tk::UINT || self.tl(ftys[1])?.sc != Some(TY_I64) {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    let i_off = self.field_off(&ctl, 0, 0)?;
                    let n_off = self.field_off(&ctl, 0, 1)?;
                    bound_ops.push(if is_skip {
                        SliceBoundOp::Skip(off_acc + n_off)
                    } else {
                        SliceBoundOp::Take(off_acc + n_off)
                    });
                    off_acc += i_off;
                    cur_ty = ftys[0];
                }
                "core::iter::adapters::copied::Copied" if !by_val => {
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 1 {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    off_acc += self.field_off(&ctl, 0, 0)?;
                    cur_ty = ftys[0];
                    by_val = true;
                }
                "core::iter::adapters::cloned::Cloned" if !by_val => {
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 1 {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    off_acc += self.field_off(&ctl, 0, 0)?;
                    cur_ty = ftys[0];
                    by_val = true;
                    need_bitwise_clone = true;
                }
                _ => break,
            }
        }
        let Some((ptr_off, end_off, elem_ty, elem_sz)) = self.slice_iter_layout(cur_ty)? else { return Ok(None) };
        let inner_def = self.cx.ent(cur_ty)[1];
        let is_mut = self.cx.path_str(inner_def) == "core::slice::iter::IterMut";
        if by_val && (is_mut || elem_sz > 16 || (need_bitwise_clone && !self.is_bitwise_clone_ty(elem_ty))) {
            return Ok(None);
        }
        Ok(Some(SliceIterMapInfo {
            ptr_off: off_acc + ptr_off,
            end_off: off_acc + end_off,
            elem_ty,
            elem_sz,
            is_mut,
            rev,
            by_val,
            map,
            bound_ops,
        }))
    }

    /// Direct 2-pointer reduction loop for `Iterator::sum` & `Iterator::product` on `Iter`/`IterMut`/`Copied`/`Cloned`/
    /// `Rev`/`Map` over `u8..u64`, `usize`, `i8..i64`, `isize`, `f32`, `f64`:
    /// - Exact IEEE-754 `-0.0` (`sum`) / `1.0` (`product`) float init; integer gated on `!self.ovf()` (release builds).
    /// - Zero `Iter`/`Map` struct inside loop -> directly exposes to `vectorize::run_loops` (`128 B/iter` NEON / `64 B/iter` SSE)!
    pub(super) fn slice_iter_sum_or_product_fast(
        &mut self,
        v0: V,
        t0: u32,
        ret: u32,
        is_product: bool,
    ) -> R<Option<V>> {
        let rtk = self.cx.tkind(ret);
        let is_float = rtk == tk::FLOAT;
        if !matches!(rtk, tk::INT | tk::UINT | tk::FLOAT) {
            return Ok(None);
        }
        if !is_float && self.cx.ovf {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        let Some(rty) = rtl.sc else { return Ok(None) };
        if is_float {
            if !matches!(rty, TY_F32 | TY_F64) {
                return Ok(None);
            }
        } else if !matches!(rty, TY_I8 | TY_I16 | TY_I32 | TY_I64) {
            return Ok(None);
        }
        let Some(info) = self.peel_slice_iter_or_map(t0)? else { return Ok(None) };
        let inner_item_ty = if info.by_val {
            info.elem_ty
        } else {
            self.cx.tcx().mk(if info.is_mut { tk::REF_MUT } else { tk::REF }, info.elem_ty, 0)
        };
        let mut map_out_ty = ret;
        let mut map_ref_deref = false;
        if let Some((_, f_ty)) = info.map {
            if self.cx.tkind(f_ty) == tk::CLOSURE {
                let cargs_id = self.cx.ent(f_ty)[2];
                let cargs = self.cx.list(cargs_id);
                if cargs.len() < 3 || cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                    return Ok(None);
                }
            }
            let Some(actual_out) = self.callable_ret_ty(f_ty)? else { return Ok(None) };
            if actual_out == ret {
                map_out_ty = ret;
            } else if self.cx.tkind(actual_out) == tk::REF
                && self.cx.pointee(actual_out) == Some(ret)
                && self.is_thin_ptr_ty(actual_out)?
            {
                map_out_ty = actual_out;
                map_ref_deref = true;
            } else {
                return Ok(None);
            }
            if !self.is_direct_callable_ty(f_ty, 1, map_out_ty)? {
                return Ok(None);
            }
        } else if info.is_mut || info.elem_ty != ret {
            return Ok(None);
        }

        let itl = self.tl(t0)?;
        let ip = self.v_place(v0, &itl);
        let raw_ptr = self.ld(ip.at(info.ptr_off), TY_PTR);
        let raw_end = self.ld(ip.at(info.end_off), TY_PTR);
        let (init_ptr, init_end) = self.apply_slice_bound_ops(ip, raw_ptr, raw_end, info.elem_sz, &info.bound_ops);
        let map_fn = if let Some((f_off, f_ty)) = info.map {
            let ftl = self.tl(f_ty)?;
            let f_pl = ip.at(f_off);
            let f_v = if self.cx.tkind(f_ty) == tk::CLOSURE { V::Zst } else { self.load_v(f_pl, &ftl) };
            Some((f_pl, f_v, f_ty))
        } else {
            None
        };
        let etl = self.tl(info.elem_ty)?;
        let by_val_sc = if info.by_val { etl.sc.filter(|&sc| sc != TY_I128) } else { None };
        let by_val_tmp_pl = (info.map.is_some() && info.by_val && by_val_sc.is_none()).then(|| self.obj(etl.size, etl.align));

        let (cur, stop, acc) = (self.b.slot(TY_PTR), self.b.slot(TY_PTR), self.b.slot(rty));
        if info.rev {
            self.b.copy(TY_PTR, cur, init_end);
            self.b.copy(TY_PTR, stop, init_ptr);
        } else {
            self.b.copy(TY_PTR, cur, init_ptr);
            self.b.copy(TY_PTR, stop, init_end);
        }
        let init_bits: u64 = match (is_float, is_product, rty) {
            (false, false, _) => 0,
            (false, true, _) => 1,
            (true, false, TY_F32) => (-0.0f32).to_bits() as u64,
            (true, false, _) => (-0.0f64).to_bits(),
            (true, true, TY_F32) => 1.0f32.to_bits() as u64,
            (true, true, _) => 1.0f64.to_bits(),
        };
        let init_k = self.konst(rty, init_bits);
        self.b.copy(rty, acc, init_k);

        let step_ty = self.step_ty();
        let step_k = (info.elem_sz >= 4096).then(|| self.konst(TY_I64, info.elem_sz as u64));
        let (head, done_blk) = (self.b.new_block(), self.b.new_block());
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, stop, done_blk);
        let elem_ptr = if info.rev {
            if let Some(k) = step_k {
                self.b.bin(OP_SUB, TY_I64, cur, cur, k);
            } else {
                self.b.imm(OP_SUBI, TY_I64, cur, cur, info.elem_sz);
            }
            cur
        } else {
            let ep = self.tmp(TY_PTR);
            self.b.copy(TY_PTR, ep, cur);
            if let Some(k) = step_k {
                self.b.bin(OP_ADD, step_ty, cur, cur, k);
            } else {
                self.b.imm(OP_ADDI, step_ty, cur, cur, info.elem_sz);
            }
            ep
        };

        let val_s = if let Some((f_pl, f_v, f_ty)) = map_fn {
            let item_v = if !info.by_val {
                V::Sc(elem_ptr, TY_PTR)
            } else if let Some(sc) = by_val_sc {
                V::Sc(self.ld(Pl::ptr(elem_ptr), sc), sc)
            } else {
                let tmp_pl = by_val_tmp_pl.unwrap();
                self.copy(tmp_pl, Pl::ptr(elem_ptr), etl.size);
                self.load_v(tmp_pl, &etl)
            };
            let mapped = if self.cx.tkind(f_ty) == tk::CLOSURE {
                let e = self.cx.ent(f_ty);
                let cargs = self.cx.list(e[2]);
                let key_args = cargs[..cargs.len() - 3].to_vec();
                self.emit_closure_call(e[1], key_args, f_ty, f_pl, None, vec![(item_v, inner_item_ty)], map_out_ty)?
            } else {
                let Some(rv) = self.try_invoke_callable_direct(f_v, f_ty, &[(item_v, inner_item_ty)], map_out_ty)? else {
                    return Ok(None);
                };
                rv
            };
            if map_ref_deref {
                let ptr = self.sc(mapped, TY_PTR)?;
                self.ld(Pl::ptr(ptr), rty)
            } else {
                self.sc(mapped, rty)?
            }
        } else {
            self.ld(Pl::ptr(elem_ptr), rty)
        };

        let op = match (is_float, is_product) {
            (false, false) => OP_ADD,
            (false, true) => OP_MUL,
            (true, false) => OP_FADD,
            (true, true) => OP_FMUL,
        };
        let next_acc = self.b.bin_new(op, rty, acc, val_s);
        self.b.copy(rty, acc, next_acc);
        self.goto(head);

        self.b.place(done_blk);
        self.consume_built_arg(v0);
        Ok(Some(V::Sc(acc, rty)))
    }

    /// Direct branchless 2-pointer loop for `Iterator::min` & `Iterator::max` on `Iter`/`IterMut`/`Copied`/`Cloned`/
    /// `Rev` over `Ord` integer/bool/char scalars (`i8..i64`, `isize`, `u8..u64`, `usize`, `bool`, `char`):
    /// - Empty slice -> `None` upfront; non-empty loop uses 0-branch `OP_SELECT` (directly auto-vectorizable to
    ///   `smin`/`smax`/`umin`/`umax`!) and preserves exact Rust tie-breaking (FIRST for `min`, LAST for `max`)!
    pub(super) fn slice_iter_min_or_max_fast(&mut self, v0: V, t0: u32, ret: u32, is_max: bool) -> R<Option<V>> {
        let Some(info) = self.peel_slice_iter_or_map(t0)? else { return Ok(None) };
        if info.map.is_some() || !self.is_adt_path(ret, "core::option::Option") {
            return Ok(None);
        }
        if !matches!(self.cx.tkind(info.elem_ty), tk::INT | tk::UINT | tk::BOOL | tk::CHAR) {
            return Ok(None);
        }
        let Some((ety, signed)) = self.cx.tint(info.elem_ty) else { return Ok(None) };
        if !matches!(ety, TY_I8 | TY_I16 | TY_I32 | TY_I64) {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        if info.by_val {
            if rtl.l.size > 16 || !matches!(&rtl.l.variants, Variants::Multiple { variants, .. } if variants.len() == 2)
            {
                return Ok(None);
            }
        } else if niche_none_scalar(&rtl) != Some((TY_PTR, 0)) {
            return Ok(None);
        }

        let itl = self.tl(t0)?;
        let ip = self.v_place(v0, &itl);
        let raw_ptr = self.ld(ip.at(info.ptr_off), TY_PTR);
        let raw_end = self.ld(ip.at(info.end_off), TY_PTR);
        let (init_ptr, init_end) = self.apply_slice_bound_ops(ip, raw_ptr, raw_end, info.elem_sz, &info.bound_ops);
        self.consume_built_arg(v0);

        let (cur, stop) = (self.b.slot(TY_PTR), self.b.slot(TY_PTR));
        if info.rev {
            self.b.copy(TY_PTR, cur, init_end);
            self.b.copy(TY_PTR, stop, init_ptr);
        } else {
            self.b.copy(TY_PTR, cur, init_ptr);
            self.b.copy(TY_PTR, stop, init_end);
        }
        let step_ty = self.step_ty();
        let step_k = (info.elem_sz >= 4096).then(|| self.konst(TY_I64, info.elem_sz as u64));
        let (head, some_blk, none_blk, done_blk) =
            (self.b.new_block(), self.b.new_block(), self.b.new_block(), self.b.new_block());

        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, stop, none_blk);
        // Peel first element (non-empty guaranteed!):
        let first_ptr = if info.rev {
            if let Some(k) = step_k {
                self.b.bin(OP_SUB, TY_I64, cur, cur, k);
            } else {
                self.b.imm(OP_SUBI, TY_I64, cur, cur, info.elem_sz);
            }
            let fp = self.tmp(TY_PTR);
            self.b.copy(TY_PTR, fp, cur);
            fp
        } else {
            let fp = self.tmp(TY_PTR);
            self.b.copy(TY_PTR, fp, cur);
            if let Some(k) = step_k {
                self.b.bin(OP_ADD, step_ty, cur, cur, k);
            } else {
                self.b.imm(OP_ADDI, step_ty, cur, cur, info.elem_sz);
            }
            fp
        };
        let best_val = self.b.slot(ety);
        let init_val = self.ld(Pl::ptr(first_ptr), ety);
        self.b.copy(ety, best_val, init_val);
        let best_ptr = (!info.by_val).then(|| {
            let bp = self.b.slot(TY_PTR);
            self.b.copy(TY_PTR, bp, first_ptr);
            bp
        });
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, stop, some_blk);
        let elem_ptr = if info.rev {
            if let Some(k) = step_k {
                self.b.bin(OP_SUB, TY_I64, cur, cur, k);
            } else {
                self.b.imm(OP_SUBI, TY_I64, cur, cur, info.elem_sz);
            }
            cur
        } else {
            let ep = self.tmp(TY_PTR);
            self.b.copy(TY_PTR, ep, cur);
            if let Some(k) = step_k {
                self.b.bin(OP_ADD, step_ty, cur, cur, k);
            } else {
                self.b.imm(OP_ADDI, step_ty, cur, cur, info.elem_sz);
            }
            ep
        };
        let x = self.ld(Pl::ptr(elem_ptr), ety);
        // Exact Rust tie-breaking: `min` keeps FIRST (`x < best`), `max` keeps LAST (`best <= x` for `&T`, `best < x` for by-val).
        let (cmp_op, lhs, rhs) = match (is_max, signed, info.by_val) {
            (false, true, _) => (OP_ICMP_SLT, x, best_val),
            (false, false, _) => (OP_ICMP_ULT, x, best_val),
            (true, true, true) => (OP_ICMP_SLT, best_val, x),
            (true, false, true) => (OP_ICMP_ULT, best_val, x),
            (true, true, false) => (OP_ICMP_SLE, best_val, x),
            (true, false, false) => (OP_ICMP_ULE, best_val, x),
        };
        let take_new = self.b.cmp_new(cmp_op, ety, lhs, rhs);
        let nb = self.select_scalar(ety, take_new, x, best_val);
        self.b.copy(ety, best_val, nb);
        if let Some(bp) = best_ptr {
            let np = self.select_scalar(TY_PTR, take_new, elem_ptr, bp);
            self.b.copy(TY_PTR, bp, np);
        }
        self.goto(head);

        if let Some(bp) = best_ptr {
            let out = self.b.slot(TY_PTR);
            self.b.place(some_blk);
            self.b.copy(TY_PTR, out, bp);
            self.goto(done_blk);
            self.b.place(none_blk);
            let z = self.konst(TY_PTR, 0);
            self.b.copy(TY_PTR, out, z);
            self.goto(done_blk);
            self.b.place(done_blk);
            return Ok(Some(V::Sc(out, TY_PTR)));
        }
        if let Some((rty, ret_ns)) = niche_none_scalar(&rtl)
            && rty == ety
        {
            let out = self.b.slot(rty);
            self.b.place(some_blk);
            self.b.copy(rty, out, best_val);
            self.goto(done_blk);
            self.b.place(none_blk);
            let ns_c = self.konst(rty, ret_ns);
            self.b.copy(rty, out, ns_c);
            self.goto(done_blk);
            self.b.place(done_blk);
            return Ok(Some(V::Sc(out, rty)));
        }
        let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        self.b.place(some_blk);
        let payload_dst = self.field_pl_raw(dst, ret, 1, 0)?;
        self.st(payload_dst, ety, best_val);
        self.set_variant(dst, ret, 1)?;
        self.goto(done_blk);
        self.b.place(none_blk);
        self.set_variant(dst, ret, 0)?;
        self.goto(done_blk);
        self.b.place(done_blk);
        Ok(Some(self.load_v(dst, &rtl)))
    }

    /// Direct exact-size `collect::<Vec<U>>()` on `slice::Iter`/`Copied`/`Cloned`/`Rev`/`Map` (`!needs_drop(U)`,
    /// default `Global` allocator, `std` linked):
    /// - Single exact `emit_rdl_alloc_direct(len * out_elem_sz, out_align)` (0 `RawVec::grow`, 0 `realloc`, exposed
    ///   straight to `I-07` MT-TLS slab & `I-08a/b` stack promotion!).
    /// - Forward `Copied`/`Cloned` -> single `memcpy`; `Rev` / `Map(f)` -> tight 2-pointer fill loop (auto-vectorizable!).
    pub(super) fn slice_iter_collect_vec_fast(
        &mut self,
        def: u32,
        args: &[u32],
        vals: &[(V, u32)],
        ret: u32,
    ) -> R<Option<V>> {
        let (v0, t0) = vals[0];
        if !self.is_adt_path(ret, "alloc::vec::Vec") {
            return Ok(None);
        }
        let Some((offs, p_off, c_off, l_off, out_align, rdl_def, oom_def)) = self.vec_global_alloc_meta(ret)? else {
            return Ok(None);
        };
        if self.cx.needs_drop(offs.elem_ty) || offs.elem_sz > 16 {
            return Ok(None);
        }
        let Some(info) = self.peel_slice_iter_or_map(t0)? else { return Ok(None) };
        let inner_item_ty = if info.by_val {
            info.elem_ty
        } else {
            self.cx.tcx().mk(if info.is_mut { tk::REF_MUT } else { tk::REF }, info.elem_ty, 0)
        };
        if let Some((_, f_ty)) = info.map {
            if self.cx.tkind(f_ty) == tk::CLOSURE {
                let cargs_id = self.cx.ent(f_ty)[2];
                let cargs = self.cx.list(cargs_id);
                if cargs.len() < 3 || cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                    return Ok(None);
                }
            }
            if self.callable_ret_ty(f_ty)? != Some(offs.elem_ty) || !self.is_direct_callable_ty(f_ty, 1, offs.elem_ty)? {
                return Ok(None);
            }
        } else {
            if !info.by_val || info.elem_ty != offs.elem_ty {
                return Ok(None);
            }
        }

        let rtl = self.tl(ret)?;
        let out_etl = self.tl(offs.elem_ty)?;
        let in_etl = self.tl(info.elem_ty)?;
        let out_elem_sz = offs.elem_sz as u32;
        let itl = self.tl(t0)?;
        let ip = self.v_place(v0, &itl);
        let raw_ptr = self.ld(ip.at(info.ptr_off), TY_PTR);
        let raw_end = self.ld(ip.at(info.end_off), TY_PTR);
        let (init_ptr, init_end) = self.apply_slice_bound_ops(ip, raw_ptr, raw_end, info.elem_sz, &info.bound_ops);
        let map_fn = if let Some((f_off, f_ty)) = info.map {
            let ftl = self.tl(f_ty)?;
            let f_pl = ip.at(f_off);
            let f_v = if self.cx.tkind(f_ty) == tk::CLOSURE { V::Zst } else { self.load_v(f_pl, &ftl) };
            Some((f_pl, f_v, f_ty))
        } else {
            None
        };

        let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        let (empty_blk, oom_blk, done_blk) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
        let ovf_blk = (out_elem_sz > info.elem_sz).then(|| self.b.new_block());

        let diff = self.b.bin_new(OP_SUB, TY_I64, init_end, init_ptr);
        let len = if info.elem_sz == 1 {
            diff
        } else if info.elem_sz.is_power_of_two() {
            let l = self.tmp(TY_I64);
            self.b.imm(OP_LSHRI, TY_I64, l, diff, info.elem_sz.trailing_zeros());
            l
        } else {
            let k = self.konst(TY_I64, info.elem_sz as u64);
            self.b.bin_new(OP_UDIV, TY_I64, diff, k)
        };
        self.jmp_eq_imm(TY_I64, len, 0, empty_blk);
        if let Some(ovf) = ovf_blk {
            let max_cap = ((i64::MAX as u64) - (out_align - 1)) / offs.elem_sz;
            let max_k = self.konst(TY_I64, max_cap);
            self.b.jmp_cmp(OP_JMP_ULT, TY_I64, max_k, len, ovf);
        }
        let out_bytes = if out_elem_sz == 1 {
            len
        } else if out_elem_sz.is_power_of_two() {
            let bl = self.tmp(TY_I64);
            self.b.imm(OP_SHLI, TY_I64, bl, len, out_elem_sz.trailing_zeros());
            bl
        } else {
            let k = self.konst(TY_I64, out_elem_sz as u64);
            self.b.bin_new(OP_MUL, TY_I64, len, k)
        };
        let align_k = self.konst(TY_I64, out_align);
        let out_ptr = self.emit_rdl_alloc_direct(rdl_def, out_bytes, align_k)?;
        self.jmp_eq_imm(TY_PTR, out_ptr, 0, oom_blk);

        // Fast memcpy path for forward `Copied<Iter>` / `Cloned<Iter>` without `Map`:
        if map_fn.is_none() && !info.rev {
            let imp = self.import_c("memcpy");
            self.b.call_ext(imp, &[(TY_PTR, out_ptr), (TY_PTR, init_ptr), (TY_I64, out_bytes)], None);
        } else {
            let by_val_sc = if info.by_val { in_etl.sc.filter(|&sc| sc != TY_I128) } else { None };
            let by_val_tmp_pl = (info.by_val && by_val_sc.is_none()).then(|| self.obj(in_etl.size, in_etl.align));
            let (cur, stop, wr) = (self.b.slot(TY_PTR), self.b.slot(TY_PTR), self.b.slot(TY_PTR));
            if info.rev {
                self.b.copy(TY_PTR, cur, init_end);
                self.b.copy(TY_PTR, stop, init_ptr);
            } else {
                self.b.copy(TY_PTR, cur, init_ptr);
                self.b.copy(TY_PTR, stop, init_end);
            }
            self.b.copy(TY_PTR, wr, out_ptr);
            let step_ty = self.step_ty();
            let in_step_k = (info.elem_sz >= 4096).then(|| self.konst(TY_I64, info.elem_sz as u64));
            let (head, after_loop) = (self.b.new_block(), self.b.new_block());
            self.goto(head);

            self.b.place(head);
            self.b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, stop, after_loop);
            let elem_ptr = if info.rev {
                if let Some(k) = in_step_k {
                    self.b.bin(OP_SUB, TY_I64, cur, cur, k);
                } else {
                    self.b.imm(OP_SUBI, TY_I64, cur, cur, info.elem_sz);
                }
                cur
            } else {
                let ep = self.tmp(TY_PTR);
                self.b.copy(TY_PTR, ep, cur);
                if let Some(k) = in_step_k {
                    self.b.bin(OP_ADD, step_ty, cur, cur, k);
                } else {
                    self.b.imm(OP_ADDI, step_ty, cur, cur, info.elem_sz);
                }
                ep
            };

            if let Some((f_pl, f_v, f_ty)) = map_fn {
                let item_v = if !info.by_val {
                    V::Sc(elem_ptr, TY_PTR)
                } else if let Some(sc) = by_val_sc {
                    V::Sc(self.ld(Pl::ptr(elem_ptr), sc), sc)
                } else {
                    let tmp_pl = by_val_tmp_pl.unwrap();
                    self.copy(tmp_pl, Pl::ptr(elem_ptr), in_etl.size);
                    self.load_v(tmp_pl, &in_etl)
                };
                let mapped = if self.cx.tkind(f_ty) == tk::CLOSURE {
                    let e = self.cx.ent(f_ty);
                    let cargs = self.cx.list(e[2]);
                    let key_args = cargs[..cargs.len() - 3].to_vec();
                    self.emit_closure_call(e[1], key_args, f_ty, f_pl, None, vec![(item_v, inner_item_ty)], offs.elem_ty)?
                } else {
                    let Some(rv) =
                        self.try_invoke_callable_direct(f_v, f_ty, &[(item_v, inner_item_ty)], offs.elem_ty)?
                    else {
                        return Ok(None);
                    };
                    rv
                };
                self.store_v(Pl::ptr(wr), mapped, &out_etl);
            } else if let Some(sc) = by_val_sc {
                let val = self.ld(Pl::ptr(elem_ptr), sc);
                self.st(Pl::ptr(wr), sc, val);
            } else {
                self.copy(Pl::ptr(wr), Pl::ptr(elem_ptr), out_etl.size);
            }
            self.b.imm(OP_ADDI, step_ty, wr, wr, out_elem_sz);
            self.goto(head);

            self.b.place(after_loop);
        }

        self.st(dst.at(p_off), TY_PTR, out_ptr);
        self.st(dst.at(c_off), TY_I64, len);
        self.st(dst.at(l_off), TY_I64, len);
        self.goto(done_blk);

        self.b.place(empty_blk);
        let dang = self.konst(TY_PTR, out_align);
        let z0 = self.konst(TY_I64, 0);
        self.st(dst.at(p_off), TY_PTR, dang);
        self.st(dst.at(c_off), TY_I64, z0);
        self.st(dst.at(l_off), TY_I64, z0);
        self.goto(done_blk);

        if let Some(ovf) = ovf_blk {
            self.b.place(ovf);
            let _ = self.emit_direct_item_call(def, args, vals, ret)?;
            self.b.trap();
        }

        self.b.place(oom_blk);
        self.emit_rust_oom_direct(oom_def, out_bytes, align_k)?;
        self.b.trap();

        self.b.place(done_blk);
        self.consume_built_arg(v0);
        Ok(Some(self.load_v(dst, &rtl)))
    }

    /// Direct `alloc::vec::from_elem(elem, n)` (`vec![val; n]`) for `!needs_drop(T) && is_copy(T)` scalars (`1/2/4/8 B`,
    /// default `Global` allocator, `std` linked):
    /// - `n == 0` -> zero allocator call (`Unique::dangling()`, `cap = 0`, `len = 0`).
    /// - `val == 0` (exact bit-zero, including `+0.0f32`/`+0.0f64`, excluding `-0.0`) -> direct
    ///   `__rdl_alloc_zeroed(n * elem_sz, elem_align)` (hits `@alloc-alien` 0-`_memset` OS-zeroed MT-TLS slab &
    ///   `I-08a/b` stack promotion directly; constant `0` folds the non-zero path completely!).
    /// - Non-zero -> direct `__rdl_alloc(n * elem_sz, elem_align)` + `memset` (`1 B`) or auto-vectorizable 2-pointer
    ///   fill loop (`2/4/8 B`), with cold `ovf_blk(def) + OP_TRAP` & `oom_blk(rust_oom) + OP_TRAP`.
    pub(super) fn vec_from_elem_fast(
        &mut self,
        def: u32,
        args: &[u32],
        vals: &[(V, u32)],
        ret: u32,
    ) -> R<Option<V>> {
        let ((v0, t0), (v1, t1)) = (vals[0], vals[1]);
        if !self.is_adt_path(ret, "alloc::vec::Vec")
            || self.cx.tkind(t1) != tk::UINT
            || self.tl(t1)?.sc != Some(TY_I64)
        {
            return Ok(None);
        }
        let Some((offs, p_off, c_off, l_off, elem_align, rdl_def, oom_def)) = self.vec_global_alloc_meta(ret)? else {
            return Ok(None);
        };
        if t0 != offs.elem_ty
            || !matches!(offs.elem_sz, 1 | 2 | 4 | 8)
            || self.cx.needs_drop(offs.elem_ty)
            || !self.cx.is_copy(offs.elem_ty)
        {
            return Ok(None);
        }
        let etl = self.tl(offs.elem_ty)?;
        let Some(ety) = etl.sc else { return Ok(None) };
        if ety == TY_I128 {
            return Ok(None);
        }
        let rdl_zeroed_def = if let Some(cached) = self.cx.rdl_alloc_zeroed_def {
            cached
        } else {
            let found = self.cx.f.def("std::alloc::__default_lib_allocator::__rdl_alloc_zeroed");
            self.cx.rdl_alloc_zeroed_def = Some(found);
            found
        };

        let rtl = self.tl(ret)?;
        let val_s = self.sc(v0, ety)?;
        let n = self.sc(v1, TY_I64)?;
        let elem_sz = offs.elem_sz as u32;
        let max_cap = ((i64::MAX as u64) - (elem_align - 1)) / offs.elem_sz;
        let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        let (empty_blk, ovf_blk, oom_blk, done_blk) =
            (self.b.new_block(), self.b.new_block(), self.b.new_block(), self.b.new_block());
        let zero_blk = rdl_zeroed_def.map(|_| self.b.new_block());

        self.jmp_eq_imm(TY_I64, n, 0, empty_blk);
        let max_k = self.konst(TY_I64, max_cap);
        self.b.jmp_cmp(OP_JMP_ULT, TY_I64, max_k, n, ovf_blk);
        let byte_len = if elem_sz == 1 {
            n
        } else {
            let bl = self.tmp(TY_I64);
            self.b.imm(OP_SHLI, TY_I64, bl, n, elem_sz.trailing_zeros());
            bl
        };
        let align_k = self.konst(TY_I64, elem_align);

        if let Some(zb) = zero_blk {
            if matches!(ety, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR) {
                self.jmp_eq_imm(ety, val_s, 0, zb);
            } else {
                // Float (`TY_F32`/`TY_F64`): bit-check via stack slot so `+0.0` hits `__rdl_alloc_zeroed` while `-0.0` fills!
                let bits_ty = if ety == TY_F32 { TY_I32 } else { TY_I64 };
                let tmp_pl = self.obj(elem_sz, elem_sz);
                self.st(tmp_pl, ety, val_s);
                let bits = self.ld(tmp_pl, bits_ty);
                self.jmp_eq_imm(bits_ty, bits, 0, zb);
            }
        }

        // Non-zero path: direct `__rdl_alloc` + `memset` (`1 B`) or 2-pointer fill loop (`2/4/8 B`).
        let ptr = self.emit_rdl_alloc_direct(rdl_def, byte_len, align_k)?;
        self.jmp_eq_imm(TY_PTR, ptr, 0, oom_blk);
        if elem_sz == 1 {
            self.emit_memset(ptr, val_s, n);
        } else {
            let end_p = self.scaled_ptr(ptr, n, elem_sz);
            let cur = self.b.slot(TY_PTR);
            self.b.copy(TY_PTR, cur, ptr);
            let step_ty = self.step_ty();
            let (head, filled) = (self.b.new_block(), self.b.new_block());
            self.goto(head);
            self.b.place(head);
            self.b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end_p, filled);
            self.st(Pl::ptr(cur), ety, val_s);
            self.b.imm(OP_ADDI, step_ty, cur, cur, elem_sz);
            self.goto(head);
            self.b.place(filled);
        }
        self.st(dst.at(p_off), TY_PTR, ptr);
        self.st(dst.at(c_off), TY_I64, n);
        self.st(dst.at(l_off), TY_I64, n);
        self.goto(done_blk);

        if let (Some(zb), Some(zdef)) = (zero_blk, rdl_zeroed_def) {
            self.b.place(zb);
            let zptr = self.emit_rdl_alloc_direct(zdef, byte_len, align_k)?;
            self.jmp_eq_imm(TY_PTR, zptr, 0, oom_blk);
            self.st(dst.at(p_off), TY_PTR, zptr);
            self.st(dst.at(c_off), TY_I64, n);
            self.st(dst.at(l_off), TY_I64, n);
            self.goto(done_blk);
        }

        self.b.place(empty_blk);
        let dang = self.konst(TY_PTR, elem_align);
        let z0 = self.konst(TY_I64, 0);
        self.st(dst.at(p_off), TY_PTR, dang);
        self.st(dst.at(c_off), TY_I64, z0);
        self.st(dst.at(l_off), TY_I64, z0);
        self.goto(done_blk);

        self.b.place(ovf_blk);
        let _ = self.emit_direct_item_call(def, args, vals, ret)?;
        self.b.trap();

        self.b.place(oom_blk);
        self.emit_rust_oom_direct(oom_def, byte_len, align_k)?;
        self.b.trap();

        self.b.place(done_blk);
        Ok(Some(self.load_v(dst, &rtl)))
    }

    /// Peels `Filter<Inner, P>` wrapping a slice iterator (`Iter`/`IterMut`/`Copied`/`Cloned`/`Rev`), validating that
    /// predicate `P` is a directly-callable non-`FnOnce` `FnMut(&Item) -> bool`.
    fn peel_slice_iter_filter(&mut self, iter_ty: u32) -> R<Option<SliceIterFilterInfo>> {
        if !self.is_adt_path(iter_ty, "core::iter::adapters::filter::Filter") {
            return Ok(None);
        }
        let ftys = self.field_tys(iter_ty, 0)?;
        if ftys.len() != 2 {
            return Ok(None);
        }
        let (inner_ty, pred_ty) = (ftys[0], ftys[1]);
        let Some(info) = self.peel_slice_iter_or_map(inner_ty)? else { return Ok(None) };
        if info.map.is_some() {
            return Ok(None);
        }
        if self.cx.tkind(pred_ty) == tk::CLOSURE {
            let cargs_id = self.cx.ent(pred_ty)[2];
            let cargs = self.cx.list(cargs_id);
            if cargs.len() < 3 || cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                return Ok(None);
            }
        }
        let bool_ty = self.cx.tcx().mk(tk::BOOL, 0, 0);
        if !self.is_direct_callable_ty(pred_ty, 1, bool_ty)? {
            return Ok(None);
        }
        let ctl = self.tl(iter_ty)?;
        let iter_off = self.field_off(&ctl, 0, 0)?;
        let pred_off = self.field_off(&ctl, 0, 1)?;
        let bound_ops = info
            .bound_ops
            .into_iter()
            .map(|op| match op {
                SliceBoundOp::Rev => SliceBoundOp::Rev,
                SliceBoundOp::Skip(o) => SliceBoundOp::Skip(iter_off + o),
                SliceBoundOp::Take(o) => SliceBoundOp::Take(iter_off + o),
            })
            .collect();
        Ok(Some(SliceIterFilterInfo {
            ptr_off: iter_off + info.ptr_off,
            end_off: iter_off + info.end_off,
            elem_ty: info.elem_ty,
            elem_sz: info.elem_sz,
            is_mut: info.is_mut,
            rev: info.rev,
            by_val: info.by_val,
            pred_off,
            pred_ty,
            bound_ops,
        }))
    }

    /// Direct branchless 2-pointer loop for `slice.iter().filter(p).count()` (`Iter`/`IterMut`/`Copied`/`Cloned`/
    /// `Rev`): inlines predicate `p` directly with `cnt += zext64(pred)` (0 conditional branch on `pred`, 0 `Filter`
    /// struct spill — exposing `.filter(p).count()` straight to `128 B/iter` `count_if` vectorization!).
    pub(super) fn slice_iter_filter_count_fast(&mut self, v0: V, t0: u32) -> R<Option<Slot>> {
        let Some(info) = self.peel_slice_iter_filter(t0)? else { return Ok(None) };
        let item_ty = if info.by_val {
            info.elem_ty
        } else {
            self.cx.tcx().mk(if info.is_mut { tk::REF_MUT } else { tk::REF }, info.elem_ty, 0)
        };
        let pred_arg_ty = self.cx.tcx().mk(tk::REF, item_ty, 0);
        let bool_ty = self.cx.tcx().mk(tk::BOOL, 0, 0);

        let itl = self.tl(t0)?;
        let ip = self.v_place(v0, &itl);
        let raw_ptr = self.ld(ip.at(info.ptr_off), TY_PTR);
        let raw_end = self.ld(ip.at(info.end_off), TY_PTR);
        let (init_ptr, init_end) = self.apply_slice_bound_ops(ip, raw_ptr, raw_end, info.elem_sz, &info.bound_ops);
        let pred_pl = ip.at(info.pred_off);
        let pred_is_clo = self.cx.tkind(info.pred_ty) == tk::CLOSURE;
        let pred_v = if pred_is_clo {
            V::Zst
        } else {
            let ptl = self.tl(info.pred_ty)?;
            self.load_v(pred_pl, &ptl)
        };
        let ref_slot = (!info.by_val).then(|| self.obj(8, 8));

        let (cur, stop, cnt) = (self.b.slot(TY_PTR), self.b.slot(TY_PTR), self.b.slot(TY_I64));
        if info.rev {
            self.b.copy(TY_PTR, cur, init_end);
            self.b.copy(TY_PTR, stop, init_ptr);
        } else {
            self.b.copy(TY_PTR, cur, init_ptr);
            self.b.copy(TY_PTR, stop, init_end);
        }
        let z0 = self.konst(TY_I64, 0);
        self.b.copy(TY_I64, cnt, z0);

        let step_ty = self.step_ty();
        let step_k = (info.elem_sz >= 4096).then(|| self.konst(TY_I64, info.elem_sz as u64));
        let (head, done_blk) = (self.b.new_block(), self.b.new_block());
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, stop, done_blk);
        let elem_ptr = if info.rev {
            if let Some(k) = step_k {
                self.b.bin(OP_SUB, TY_I64, cur, cur, k);
            } else {
                self.b.imm(OP_SUBI, TY_I64, cur, cur, info.elem_sz);
            }
            cur
        } else {
            let ep = self.tmp(TY_PTR);
            self.b.copy(TY_PTR, ep, cur);
            if let Some(k) = step_k {
                self.b.bin(OP_ADD, step_ty, cur, cur, k);
            } else {
                self.b.imm(OP_ADDI, step_ty, cur, cur, info.elem_sz);
            }
            ep
        };

        let pred_arg_v = if info.by_val {
            V::Sc(elem_ptr, TY_PTR)
        } else {
            let rpl = ref_slot.unwrap();
            self.st(rpl, TY_PTR, elem_ptr);
            V::Sc(self.addr(rpl), TY_PTR)
        };
        let pred_rv = if pred_is_clo {
            let e = self.cx.ent(info.pred_ty);
            let cargs = self.cx.list(e[2]);
            let key_args = cargs[..cargs.len() - 3].to_vec();
            self.emit_closure_call(e[1], key_args, info.pred_ty, pred_pl, None, vec![(pred_arg_v, pred_arg_ty)], bool_ty)?
        } else {
            let Some(rv) = self.try_invoke_callable_direct(pred_v, info.pred_ty, &[(pred_arg_v, pred_arg_ty)], bool_ty)? else {
                return Ok(None);
            };
            rv
        };
        let pred_b = self.sc(pred_rv, TY_I8)?;
        let add_u64 = self.zext64(pred_b, TY_I8);
        let next_cnt = self.b.bin_new(OP_ADD, TY_I64, cnt, add_u64);
        self.b.copy(TY_I64, cnt, next_cnt);
        self.goto(head);

        self.b.place(done_blk);
        self.consume_built_arg(v0);
        Ok(Some(cnt))
    }

    /// Direct 2-pointer loop for `slice.iter().filter(p).{fold(init, f), for_each(f)}`: inlines predicate `p` and
    /// body `f` right into the 2-pointer loop with zero `Filter` struct spill and SSA register accumulators!
    pub(super) fn slice_iter_filter_fold_or_for_each_fast(
        &mut self,
        iter: (V, u32),
        init: Option<(V, u32)>,
        func: (V, u32),
        ret: u32,
    ) -> R<Option<V>> {
        let (iter_v, iter_ty) = iter;
        let (f_v, f_ty) = func;
        let Some(info) = self.peel_slice_iter_filter(iter_ty)? else { return Ok(None) };

        if self.cx.tkind(f_ty) == tk::CLOSURE {
            let cargs_id = self.cx.ent(f_ty)[2];
            let cargs = self.cx.list(cargs_id);
            if cargs.len() < 3 || cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                return Ok(None);
            }
        }
        let n_args = if init.is_some() { 2 } else { 1 };
        if !self.is_direct_callable_ty(f_ty, n_args, ret)? {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        if let Some((_, init_ty)) = init {
            if init_ty != ret || self.cx.needs_drop(ret) || rtl.l.size > 16 {
                return Ok(None);
            }
        } else if rtl.l.size != 0 {
            return Ok(None);
        }

        let item_ty = if info.by_val {
            info.elem_ty
        } else {
            self.cx.tcx().mk(if info.is_mut { tk::REF_MUT } else { tk::REF }, info.elem_ty, 0)
        };
        let pred_arg_ty = self.cx.tcx().mk(tk::REF, item_ty, 0);
        let bool_ty = self.cx.tcx().mk(tk::BOOL, 0, 0);

        let clo_pl = if self.cx.tkind(f_ty) == tk::CLOSURE {
            let ctl = self.tl(f_ty)?;
            Some(self.v_place(f_v, &ctl))
        } else {
            None
        };
        let etl = self.tl(info.elem_ty)?;
        let by_val_sc = if info.by_val { etl.sc.filter(|&sc| sc != TY_I128) } else { None };
        let by_val_tmp_pl = (info.by_val && by_val_sc.is_none()).then(|| self.obj(etl.size, etl.align));
        let ref_slot = (!info.by_val).then(|| self.obj(8, 8));

        let itl = self.tl(iter_ty)?;
        let ip = self.v_place(iter_v, &itl);
        let raw_ptr = self.ld(ip.at(info.ptr_off), TY_PTR);
        let raw_end = self.ld(ip.at(info.end_off), TY_PTR);
        let (init_ptr, init_end) = self.apply_slice_bound_ops(ip, raw_ptr, raw_end, info.elem_sz, &info.bound_ops);
        let pred_pl = ip.at(info.pred_off);
        let pred_is_clo = self.cx.tkind(info.pred_ty) == tk::CLOSURE;
        let pred_v = if pred_is_clo {
            V::Zst
        } else {
            let ptl = self.tl(info.pred_ty)?;
            self.load_v(pred_pl, &ptl)
        };

        let (cur, stop) = (self.b.slot(TY_PTR), self.b.slot(TY_PTR));
        if info.rev {
            self.b.copy(TY_PTR, cur, init_end);
            self.b.copy(TY_PTR, stop, init_ptr);
        } else {
            self.b.copy(TY_PTR, cur, init_ptr);
            self.b.copy(TY_PTR, stop, init_end);
        }

        enum AccState {
            None,
            Zst,
            Scalar(Slot, u8),
            Mem(Pl),
        }
        let acc_state = match init {
            None => AccState::None,
            Some(_) if rtl.l.size == 0 => AccState::Zst,
            Some((init_v, _)) => match rtl.sc {
                Some(sc) if sc != TY_I128 => {
                    let s = self.b.slot(sc);
                    let iv = self.sc(init_v, sc)?;
                    self.b.copy(sc, s, iv);
                    AccState::Scalar(s, sc)
                }
                _ => {
                    let pl = self.obj(rtl.size, rtl.align);
                    self.consume_built_arg(init_v);
                    self.store_v(pl, init_v, &rtl);
                    AccState::Mem(pl)
                }
            },
        };

        let step_ty = self.step_ty();
        let step_k = (info.elem_sz >= 4096).then(|| self.konst(TY_I64, info.elem_sz as u64));
        let (head, done_blk) = (self.b.new_block(), self.b.new_block());
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, stop, done_blk);
        let elem_ptr = if info.rev {
            if let Some(k) = step_k {
                self.b.bin(OP_SUB, TY_I64, cur, cur, k);
            } else {
                self.b.imm(OP_SUBI, TY_I64, cur, cur, info.elem_sz);
            }
            cur
        } else {
            let ep = self.tmp(TY_PTR);
            self.b.copy(TY_PTR, ep, cur);
            if let Some(k) = step_k {
                self.b.bin(OP_ADD, step_ty, cur, cur, k);
            } else {
                self.b.imm(OP_ADDI, step_ty, cur, cur, info.elem_sz);
            }
            ep
        };

        let pred_arg_v = if info.by_val {
            V::Sc(elem_ptr, TY_PTR)
        } else {
            let rpl = ref_slot.unwrap();
            self.st(rpl, TY_PTR, elem_ptr);
            V::Sc(self.addr(rpl), TY_PTR)
        };
        let pred_rv = if pred_is_clo {
            let e = self.cx.ent(info.pred_ty);
            let cargs = self.cx.list(e[2]);
            let key_args = cargs[..cargs.len() - 3].to_vec();
            self.emit_closure_call(e[1], key_args, info.pred_ty, pred_pl, None, vec![(pred_arg_v, pred_arg_ty)], bool_ty)?
        } else {
            let Some(rv) = self.try_invoke_callable_direct(pred_v, info.pred_ty, &[(pred_arg_v, pred_arg_ty)], bool_ty)? else {
                return Ok(None);
            };
            rv
        };
        let pred_b = self.sc(pred_rv, TY_I8)?;
        self.jmp_eq_imm(TY_I8, pred_b, 0, head);

        let item_v = if !info.by_val {
            V::Sc(elem_ptr, TY_PTR)
        } else if let Some(sc) = by_val_sc {
            V::Sc(self.ld(Pl::ptr(elem_ptr), sc), sc)
        } else {
            let tmp_pl = by_val_tmp_pl.unwrap();
            self.copy(tmp_pl, Pl::ptr(elem_ptr), etl.size);
            self.load_v(tmp_pl, &etl)
        };
        let call_args = match acc_state {
            AccState::None => vec![(item_v, item_ty)],
            AccState::Zst => vec![(V::Zst, ret), (item_v, item_ty)],
            AccState::Scalar(s, sc) => vec![(V::Sc(s, sc), ret), (item_v, item_ty)],
            AccState::Mem(pl) => vec![(self.load_v(pl, &rtl), ret), (item_v, item_ty)],
        };
        let next_v = if let Some(pl) = clo_pl {
            let e = self.cx.ent(f_ty);
            let cargs = self.cx.list(e[2]);
            let key_args = cargs[..cargs.len() - 3].to_vec();
            self.emit_closure_call(e[1], key_args, f_ty, pl, None, call_args, ret)?
        } else {
            let Some(rv) = self.try_invoke_callable_direct(f_v, f_ty, &call_args, ret)? else {
                return Ok(None);
            };
            rv
        };
        match acc_state {
            AccState::None | AccState::Zst => {}
            AccState::Scalar(s, sc) => {
                let ns = self.sc(next_v, sc)?;
                self.b.copy(sc, s, ns);
            }
            AccState::Mem(pl) => {
                self.store_v(pl, next_v, &rtl);
            }
        }
        self.goto(head);

        self.b.place(done_blk);
        self.consume_built_arg(iter_v);
        Ok(Some(match acc_state {
            AccState::None | AccState::Zst => V::Zst,
            AccState::Scalar(s, sc) => V::Sc(s, sc),
            AccState::Mem(pl) => self.load_v(pl, &rtl),
        }))
    }

    /// Peels optional outer `Map<Range<T>, F>` around `core::ops::range::Range<T>` for `T` in
    /// `{u32, i32, u64, i64, usize, isize}` (`TY_I32 | TY_I64`).
    fn peel_range_iter_or_map(&mut self, iter_ty: u32, allow_map: bool) -> R<Option<RangeIterMapInfo>> {
        if self.cx.tkind(iter_ty) != tk::ADT {
            return Ok(None);
        }
        let mut cur_ty = iter_ty;
        let mut off_acc = 0u32;
        let mut map: Option<(u32, u32)> = None;
        if allow_map && self.is_adt_path(cur_ty, "core::iter::adapters::map::Map") {
            let ftys = self.field_tys(cur_ty, 0)?;
            if ftys.len() != 2 {
                return Ok(None);
            }
            let ctl = self.tl(cur_ty)?;
            let iter_off = self.field_off(&ctl, 0, 0)?;
            let f_off = self.field_off(&ctl, 0, 1)?;
            map = Some((f_off, ftys[1]));
            off_acc += iter_off;
            cur_ty = ftys[0];
        }
        if !self.is_adt_path(cur_ty, "core::ops::range::Range") {
            return Ok(None);
        }
        let ftys = self.field_tys(cur_ty, 0)?;
        if ftys.len() != 2 || ftys[0] != ftys[1] {
            return Ok(None);
        }
        let elem_ty = ftys[0];
        if !matches!(self.cx.tkind(elem_ty), tk::INT | tk::UINT) {
            return Ok(None);
        }
        let Some((ety, signed)) = self.cx.tint(elem_ty) else { return Ok(None) };
        if !matches!(ety, TY_I32 | TY_I64) {
            return Ok(None);
        }
        let rtl = self.tl(cur_ty)?;
        let start_off = self.field_off(&rtl, 0, 0)?;
        let end_off = self.field_off(&rtl, 0, 1)?;
        Ok(Some(RangeIterMapInfo {
            start_off: off_acc + start_off,
            end_off: off_acc + end_off,
            elem_ty,
            ety,
            signed,
            map,
        }))
    }

    /// Direct counted loop for `(lo..hi).fold(init, f)` and `(lo..hi).for_each(f)` on `u32`/`i32`/`u64`/`i64`/`usize`/
    /// `isize` (`Range<T>`): eliminates `Range` struct spill, `Step::forward_checked`, and `Option` tag round-trips!
    pub(super) fn range_iter_fold_or_for_each_fast(
        &mut self,
        iter: (V, u32),
        init: Option<(V, u32)>,
        func: (V, u32),
        ret: u32,
    ) -> R<Option<V>> {
        let (iter_v, iter_ty) = iter;
        let (f_v, f_ty) = func;
        let Some(info) = self.peel_range_iter_or_map(iter_ty, false)? else { return Ok(None) };

        if self.cx.tkind(f_ty) == tk::CLOSURE {
            let cargs_id = self.cx.ent(f_ty)[2];
            let cargs = self.cx.list(cargs_id);
            if cargs.len() < 3 || cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                return Ok(None);
            }
        }
        let n_args = if init.is_some() { 2 } else { 1 };
        if !self.is_direct_callable_ty(f_ty, n_args, ret)? {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        if let Some((_, init_ty)) = init {
            if init_ty != ret || self.cx.needs_drop(ret) || rtl.l.size > 16 {
                return Ok(None);
            }
        } else if rtl.l.size != 0 {
            return Ok(None);
        }

        let clo_pl = if self.cx.tkind(f_ty) == tk::CLOSURE {
            let ctl = self.tl(f_ty)?;
            Some(self.v_place(f_v, &ctl))
        } else {
            None
        };
        let itl = self.tl(iter_ty)?;
        let ip = self.v_place(iter_v, &itl);
        let init_start = self.ld(ip.at(info.start_off), info.ety);
        let init_end = self.ld(ip.at(info.end_off), info.ety);
        self.consume_built_arg(iter_v);

        let cur = self.b.slot(info.ety);
        self.b.copy(info.ety, cur, init_start);

        enum AccState {
            None,
            Zst,
            Scalar(Slot, u8),
            Mem(Pl),
        }
        let acc_state = match init {
            None => AccState::None,
            Some(_) if rtl.l.size == 0 => AccState::Zst,
            Some((init_v, _)) => match rtl.sc {
                Some(sc) if sc != TY_I128 => {
                    let s = self.b.slot(sc);
                    let iv = self.sc(init_v, sc)?;
                    self.b.copy(sc, s, iv);
                    AccState::Scalar(s, sc)
                }
                _ => {
                    let pl = self.obj(rtl.size, rtl.align);
                    self.consume_built_arg(init_v);
                    self.store_v(pl, init_v, &rtl);
                    AccState::Mem(pl)
                }
            },
        };

        let le_op = if info.signed { OP_JMP_SLE } else { OP_JMP_ULE };
        let (head, done_blk) = (self.b.new_block(), self.b.new_block());
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(le_op, info.ety, init_end, cur, done_blk);
        let item_s = self.tmp(info.ety);
        self.b.copy(info.ety, item_s, cur);
        self.b.imm(OP_ADDI, info.ety, cur, cur, 1);

        let item_v = V::Sc(item_s, info.ety);
        let call_args = match acc_state {
            AccState::None => vec![(item_v, info.elem_ty)],
            AccState::Zst => vec![(V::Zst, ret), (item_v, info.elem_ty)],
            AccState::Scalar(s, sc) => vec![(V::Sc(s, sc), ret), (item_v, info.elem_ty)],
            AccState::Mem(pl) => vec![(self.load_v(pl, &rtl), ret), (item_v, info.elem_ty)],
        };
        let next_v = if let Some(pl) = clo_pl {
            let e = self.cx.ent(f_ty);
            let cargs = self.cx.list(e[2]);
            let key_args = cargs[..cargs.len() - 3].to_vec();
            self.emit_closure_call(e[1], key_args, f_ty, pl, None, call_args, ret)?
        } else {
            let Some(rv) = self.try_invoke_callable_direct(f_v, f_ty, &call_args, ret)? else {
                return Ok(None);
            };
            rv
        };
        match acc_state {
            AccState::None | AccState::Zst => {}
            AccState::Scalar(s, sc) => {
                let ns = self.sc(next_v, sc)?;
                self.b.copy(sc, s, ns);
            }
            AccState::Mem(pl) => {
                self.store_v(pl, next_v, &rtl);
            }
        }
        self.goto(head);

        self.b.place(done_blk);
        Ok(Some(match acc_state {
            AccState::None | AccState::Zst => V::Zst,
            AccState::Scalar(s, sc) => V::Sc(s, sc),
            AccState::Mem(pl) => self.load_v(pl, &rtl),
        }))
    }

    /// Direct counted reduction loop for `(lo..hi).{sum, product}` & `(lo..hi).map(f).{sum, product}` (`u32`/`i32`/
    /// `u64`/`i64`/`usize`/`isize`, exact IEEE-754 `-0.0`/`1.0` float init, `!self.cx.ovf` integer guard).
    pub(super) fn range_iter_sum_or_product_fast(
        &mut self,
        v0: V,
        t0: u32,
        ret: u32,
        is_product: bool,
    ) -> R<Option<V>> {
        let rtk = self.cx.tkind(ret);
        let is_float = rtk == tk::FLOAT;
        if !matches!(rtk, tk::INT | tk::UINT | tk::FLOAT) {
            return Ok(None);
        }
        if !is_float && self.cx.ovf {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        let Some(rty) = rtl.sc else { return Ok(None) };
        if is_float {
            if !matches!(rty, TY_F32 | TY_F64) {
                return Ok(None);
            }
        } else if !matches!(rty, TY_I8 | TY_I16 | TY_I32 | TY_I64) {
            return Ok(None);
        }
        let Some(info) = self.peel_range_iter_or_map(t0, true)? else { return Ok(None) };
        let mut map_out_ty = ret;
        let mut map_ref_deref = false;
        if let Some((_, f_ty)) = info.map {
            if self.cx.tkind(f_ty) == tk::CLOSURE {
                let cargs_id = self.cx.ent(f_ty)[2];
                let cargs = self.cx.list(cargs_id);
                if cargs.len() < 3 || cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                    return Ok(None);
                }
            }
            let Some(actual_out) = self.callable_ret_ty(f_ty)? else { return Ok(None) };
            if actual_out == ret {
                map_out_ty = ret;
            } else if self.cx.tkind(actual_out) == tk::REF
                && self.cx.pointee(actual_out) == Some(ret)
                && self.is_thin_ptr_ty(actual_out)?
            {
                map_out_ty = actual_out;
                map_ref_deref = true;
            } else {
                return Ok(None);
            }
            if !self.is_direct_callable_ty(f_ty, 1, map_out_ty)? {
                return Ok(None);
            }
        } else if info.elem_ty != ret {
            return Ok(None);
        }

        let itl = self.tl(t0)?;
        let ip = self.v_place(v0, &itl);
        let init_start = self.ld(ip.at(info.start_off), info.ety);
        let init_end = self.ld(ip.at(info.end_off), info.ety);
        let map_fn = if let Some((f_off, f_ty)) = info.map {
            let ftl = self.tl(f_ty)?;
            let f_pl = ip.at(f_off);
            let f_v = if self.cx.tkind(f_ty) == tk::CLOSURE { V::Zst } else { self.load_v(f_pl, &ftl) };
            Some((f_pl, f_v, f_ty))
        } else {
            None
        };

        let (cur, acc) = (self.b.slot(info.ety), self.b.slot(rty));
        self.b.copy(info.ety, cur, init_start);
        let init_bits: u64 = match (is_float, is_product, rty) {
            (false, false, _) => 0,
            (false, true, _) => 1,
            (true, false, TY_F32) => (-0.0f32).to_bits() as u64,
            (true, false, _) => (-0.0f64).to_bits(),
            (true, true, TY_F32) => 1.0f32.to_bits() as u64,
            (true, true, _) => 1.0f64.to_bits(),
        };
        let init_k = self.konst(rty, init_bits);
        self.b.copy(rty, acc, init_k);

        let le_op = if info.signed { OP_JMP_SLE } else { OP_JMP_ULE };
        let (head, done_blk) = (self.b.new_block(), self.b.new_block());
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(le_op, info.ety, init_end, cur, done_blk);
        let item_s = self.tmp(info.ety);
        self.b.copy(info.ety, item_s, cur);
        self.b.imm(OP_ADDI, info.ety, cur, cur, 1);

        let val_s = if let Some((f_pl, f_v, f_ty)) = map_fn {
            let item_v = V::Sc(item_s, info.ety);
            let mapped = if self.cx.tkind(f_ty) == tk::CLOSURE {
                let e = self.cx.ent(f_ty);
                let cargs = self.cx.list(e[2]);
                let key_args = cargs[..cargs.len() - 3].to_vec();
                self.emit_closure_call(e[1], key_args, f_ty, f_pl, None, vec![(item_v, info.elem_ty)], map_out_ty)?
            } else {
                let Some(rv) = self.try_invoke_callable_direct(f_v, f_ty, &[(item_v, info.elem_ty)], map_out_ty)? else {
                    return Ok(None);
                };
                rv
            };
            if map_ref_deref {
                let ptr = self.sc(mapped, TY_PTR)?;
                self.ld(Pl::ptr(ptr), rty)
            } else {
                self.sc(mapped, rty)?
            }
        } else {
            item_s
        };

        let op = match (is_float, is_product) {
            (false, false) => OP_ADD,
            (false, true) => OP_MUL,
            (true, false) => OP_FADD,
            (true, true) => OP_FMUL,
        };
        let next_acc = self.b.bin_new(op, rty, acc, val_s);
        self.b.copy(rty, acc, next_acc);
        self.goto(head);

        self.b.place(done_blk);
        self.consume_built_arg(v0);
        Ok(Some(V::Sc(acc, rty)))
    }

    /// Direct counted loop for `(&mut (lo..hi)).{any, all}(f)` (`u32`/`i32`/`u64`/`i64`/`usize`/`isize`): inlines
    /// `f` into the counted loop and writes updated `start = cur` ONCE on exit (exact short-circuit & inverted-range
    /// `lo >= hi` preservation!).
    pub(super) fn range_iter_pred_fast(
        &mut self,
        v0: V,
        t0: u32,
        v1: V,
        t1: u32,
        ret: u32,
        is_all: bool,
    ) -> R<Option<V>> {
        if !self.is_thin_ptr_ty(t0)? || self.tl(ret)?.sc != Some(TY_I8) {
            return Ok(None);
        }
        let Some(range_ty) = self.cx.pointee(t0) else { return Ok(None) };
        let Some(info) = self.peel_range_iter_or_map(range_ty, false)? else { return Ok(None) };

        if self.cx.tkind(t1) == tk::CLOSURE {
            let cargs_id = self.cx.ent(t1)[2];
            let cargs = self.cx.list(cargs_id);
            if cargs.len() < 3 || cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                return Ok(None);
            }
        }
        let bool_ty = self.cx.tcx().mk(tk::BOOL, 0, 0);
        if !self.is_direct_callable_ty(t1, 1, bool_ty)? {
            return Ok(None);
        }
        let clo_pl = if self.cx.tkind(t1) == tk::CLOSURE {
            let ctl = self.tl(t1)?;
            Some(self.v_place(v1, &ctl))
        } else {
            None
        };

        let rp = self.sc(v0, TY_PTR)?;
        let cur = self.b.slot(info.ety);
        let init_start = self.ld(Pl::ptr(rp).at(info.start_off), info.ety);
        self.b.copy(info.ety, cur, init_start);
        let end_s = self.ld(Pl::ptr(rp).at(info.end_off), info.ety);

        let le_op = if info.signed { OP_JMP_SLE } else { OP_JMP_ULE };
        let (head, hit_blk, exhaust_blk, done_blk) =
            (self.b.new_block(), self.b.new_block(), self.b.new_block(), self.b.new_block());
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(le_op, info.ety, end_s, cur, exhaust_blk);
        let item_s = self.tmp(info.ety);
        self.b.copy(info.ety, item_s, cur);
        self.b.imm(OP_ADDI, info.ety, cur, cur, 1);

        let item_v = V::Sc(item_s, info.ety);
        let pred_v = if let Some(pl) = clo_pl {
            let e = self.cx.ent(t1);
            let cargs = self.cx.list(e[2]);
            let key_args = cargs[..cargs.len() - 3].to_vec();
            self.emit_closure_call(e[1], key_args, t1, pl, None, vec![(item_v, info.elem_ty)], bool_ty)?
        } else {
            let Some(rv) = self.try_invoke_callable_direct(v1, t1, &[(item_v, info.elem_ty)], bool_ty)? else {
                return Ok(None);
            };
            rv
        };
        let pred_b = self.sc(pred_v, TY_I8)?;
        if is_all {
            self.jmp_eq_imm(TY_I8, pred_b, 0, hit_blk);
        } else {
            self.jmp_ne_imm(TY_I8, pred_b, 0, hit_blk);
        }
        self.goto(head);

        let out = self.b.slot(TY_I8);
        self.b.place(hit_blk);
        self.st(Pl::ptr(rp).at(info.start_off), info.ety, cur);
        let hit_k = self.konst(TY_I8, if is_all { 0 } else { 1 });
        self.b.copy(TY_I8, out, hit_k);
        self.goto(done_blk);

        self.b.place(exhaust_blk);
        self.st(Pl::ptr(rp).at(info.start_off), info.ety, cur);
        let miss_k = self.konst(TY_I8, if is_all { 1 } else { 0 });
        self.b.copy(TY_I8, out, miss_k);
        self.goto(done_blk);

        self.b.place(done_blk);
        Ok(Some(V::Sc(out, TY_I8)))
    }

    /// Direct exact-size `(lo..hi).map(f).collect::<Vec<U>>()` and `(lo..hi).collect::<Vec<T>>()` (`u32`/`i32`/`u64`/
    /// `i64`/`usize`/`isize`, `!needs_drop(U)`, default `Global` allocator, `std` linked):
    /// - Computes exact unsigned `len = if start < end { end - start } else { 0 }` (overflow-safe across `i32::MIN..i32::MAX`
    ///   & `i64::MIN..i64::MAX`), performs ONE exact `__rdl_alloc(len * out_sz, out_align)` (0 `RawVec::grow`!), and fills
    ///   via a tight counted loop!
    pub(super) fn range_iter_collect_vec_fast(
        &mut self,
        def: u32,
        args: &[u32],
        vals: &[(V, u32)],
        ret: u32,
    ) -> R<Option<V>> {
        let (v0, t0) = vals[0];
        if !self.is_adt_path(ret, "alloc::vec::Vec") {
            return Ok(None);
        }
        let Some((offs, p_off, c_off, l_off, out_align, rdl_def, oom_def)) = self.vec_global_alloc_meta(ret)? else {
            return Ok(None);
        };
        if self.cx.needs_drop(offs.elem_ty) || offs.elem_sz > 16 {
            return Ok(None);
        }
        let Some(info) = self.peel_range_iter_or_map(t0, true)? else { return Ok(None) };
        if let Some((_, f_ty)) = info.map {
            if self.cx.tkind(f_ty) == tk::CLOSURE {
                let cargs_id = self.cx.ent(f_ty)[2];
                let cargs = self.cx.list(cargs_id);
                if cargs.len() < 3 || cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                    return Ok(None);
                }
            }
            if self.callable_ret_ty(f_ty)? != Some(offs.elem_ty) || !self.is_direct_callable_ty(f_ty, 1, offs.elem_ty)? {
                return Ok(None);
            }
        } else if info.elem_ty != offs.elem_ty {
            return Ok(None);
        }

        let rtl = self.tl(ret)?;
        let out_etl = self.tl(offs.elem_ty)?;
        let out_elem_sz = offs.elem_sz as u32;
        let itl = self.tl(t0)?;
        let ip = self.v_place(v0, &itl);
        let start = self.ld(ip.at(info.start_off), info.ety);
        let end = self.ld(ip.at(info.end_off), info.ety);
        let map_fn = if let Some((f_off, f_ty)) = info.map {
            let ftl = self.tl(f_ty)?;
            let f_pl = ip.at(f_off);
            let f_v = if self.cx.tkind(f_ty) == tk::CLOSURE { V::Zst } else { self.load_v(f_pl, &ftl) };
            Some((f_pl, f_v, f_ty))
        } else {
            None
        };

        let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        let (empty_blk, ovf_blk, oom_blk, done_blk) =
            (self.b.new_block(), self.b.new_block(), self.b.new_block(), self.b.new_block());

        let le_op = if info.signed { OP_JMP_SLE } else { OP_JMP_ULE };
        self.b.jmp_cmp(le_op, info.ety, end, start, empty_blk);
        let len = if info.ety == TY_I64 {
            self.b.bin_new(OP_SUB, TY_I64, end, start)
        } else {
            let s64 = self.int_conv(start, info.ety, TY_I64, info.signed);
            let e64 = self.int_conv(end, info.ety, TY_I64, info.signed);
            self.b.bin_new(OP_SUB, TY_I64, e64, s64)
        };
        let max_cap = ((i64::MAX as u64) - (out_align - 1)) / offs.elem_sz;
        let max_k = self.konst(TY_I64, max_cap);
        self.b.jmp_cmp(OP_JMP_ULT, TY_I64, max_k, len, ovf_blk);

        let out_bytes = if out_elem_sz == 1 {
            len
        } else if out_elem_sz.is_power_of_two() {
            let bl = self.tmp(TY_I64);
            self.b.imm(OP_SHLI, TY_I64, bl, len, out_elem_sz.trailing_zeros());
            bl
        } else {
            let k = self.konst(TY_I64, out_elem_sz as u64);
            self.b.bin_new(OP_MUL, TY_I64, len, k)
        };
        let align_k = self.konst(TY_I64, out_align);
        let out_ptr = self.emit_rdl_alloc_direct(rdl_def, out_bytes, align_k)?;
        self.jmp_eq_imm(TY_PTR, out_ptr, 0, oom_blk);

        let (cur, wr) = (self.b.slot(info.ety), self.b.slot(TY_PTR));
        self.b.copy(info.ety, cur, start);
        self.b.copy(TY_PTR, wr, out_ptr);
        let step_ty = self.step_ty();
        let (head, after_loop) = (self.b.new_block(), self.b.new_block());
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(le_op, info.ety, end, cur, after_loop);
        let item_s = self.tmp(info.ety);
        self.b.copy(info.ety, item_s, cur);
        self.b.imm(OP_ADDI, info.ety, cur, cur, 1);

        if let Some((f_pl, f_v, f_ty)) = map_fn {
            let item_v = V::Sc(item_s, info.ety);
            let mapped = if self.cx.tkind(f_ty) == tk::CLOSURE {
                let e = self.cx.ent(f_ty);
                let cargs = self.cx.list(e[2]);
                let key_args = cargs[..cargs.len() - 3].to_vec();
                self.emit_closure_call(e[1], key_args, f_ty, f_pl, None, vec![(item_v, info.elem_ty)], offs.elem_ty)?
            } else {
                let Some(rv) = self.try_invoke_callable_direct(f_v, f_ty, &[(item_v, info.elem_ty)], offs.elem_ty)? else {
                    return Ok(None);
                };
                rv
            };
            self.store_v(Pl::ptr(wr), mapped, &out_etl);
        } else {
            self.st(Pl::ptr(wr), info.ety, item_s);
        }
        self.b.imm(OP_ADDI, step_ty, wr, wr, out_elem_sz);
        self.goto(head);

        self.b.place(after_loop);
        self.st(dst.at(p_off), TY_PTR, out_ptr);
        self.st(dst.at(c_off), TY_I64, len);
        self.st(dst.at(l_off), TY_I64, len);
        self.goto(done_blk);

        self.b.place(empty_blk);
        let dang = self.konst(TY_PTR, out_align);
        let z0 = self.konst(TY_I64, 0);
        self.st(dst.at(p_off), TY_PTR, dang);
        self.st(dst.at(c_off), TY_I64, z0);
        self.st(dst.at(l_off), TY_I64, z0);
        self.goto(done_blk);

        self.b.place(ovf_blk);
        let _ = self.emit_direct_item_call(def, args, vals, ret)?;
        self.b.trap();

        self.b.place(oom_blk);
        self.emit_rust_oom_direct(oom_def, out_bytes, align_k)?;
        self.b.trap();

        self.b.place(done_blk);
        self.consume_built_arg(v0);
        Ok(Some(self.load_v(dst, &rtl)))
    }

    /// 0-call `str::bytes(&self) -> Bytes<'_>` construction (`Bytes(Copied(Iter { ptr: base, end: base + len }))`):
    /// exposes `s.bytes().{position, find, any, all, fold, for_each, filter(p).count, sum, ...}` and `for b in s.bytes()`
    /// directly to 2-pointer `128 B/iter` SIMD & `32 B/iter` `VecTbl` DFA with zero wrapper calls!
    pub(super) fn str_bytes_new_fast(&mut self, v0: V, t0: u32, ret: u32) -> R<Option<V>> {
        if !self.is_pointee_kind(t0, tk::STR)
            || self.tl(t0)?.l.size != 16
            || !self.is_adt_path(ret, "core::str::iter::Bytes")
        {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        if rtl.l.size != 16 {
            return Ok(None);
        }
        let Some((_inner_ty, wrap_off, ptr_off, end_off, _elem_ty, elem_sz, true)) =
            self.unwrap_slice_iter_wrapper(ret)?
        else {
            return Ok(None);
        };
        if elem_sz != 1 {
            return Ok(None);
        }
        let (base, Some(len)) = self.ptr_parts(v0, t0)? else { return Ok(None) };
        let end = self.scaled_ptr(base, len, 1);
        let out = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        self.st(out.at(wrap_off + ptr_off), TY_PTR, base);
        self.st(out.at(wrap_off + end_off), TY_PTR, end);
        Ok(Some(V::Mem(out)))
    }

    /// Dynamically verifies `core::slice::iter::Windows<'_, T>` (`v: &[T]`, `size: NonZero<usize>`) for non-ZST `T`,
    /// returning `(v_off, sz_off, slice_ref_ty, elem_sz)`.
    pub(crate) fn slice_windows_layout(&mut self, win_ty: u32) -> R<Option<(u32, u32, u32, u32)>> {
        if !self.is_adt_path(win_ty, "core::slice::iter::Windows") {
            return Ok(None);
        }
        let ftys = self.field_tys(win_ty, 0)?;
        if ftys.len() != 2
            || self.cx.tkind(ftys[0]) != tk::REF
            || self.tl(ftys[0])?.l.size != 16
            || self.tl(ftys[1])?.sc != Some(TY_I64)
        {
            return Ok(None);
        }
        let Some(sl_ty) = self.cx.pointee(ftys[0]) else { return Ok(None) };
        if self.cx.tkind(sl_ty) != tk::SLICE {
            return Ok(None);
        }
        let elem_ty = self.cx.ent(sl_ty)[1];
        let etl = self.tl(elem_ty)?;
        if etl.l.size == 0 || etl.l.size > u32::MAX as u64 {
            return Ok(None);
        }
        let wtl = self.tl(win_ty)?;
        let v_off = self.field_off(&wtl, 0, 0)?;
        let sz_off = self.field_off(&wtl, 0, 1)?;
        Ok(Some((v_off, sz_off, ftys[0], etl.l.size as u32)))
    }

    /// Direct `<[T]>::windows(&self, size: usize) -> Windows<'_, T>` construction: cold `size == 0` panic (`def + OP_TRAP`,
    /// completely folded away by `O2` SCCP for constant `windows(2)`!), zero calls on hot path!
    pub(super) fn slice_windows_new_fast(
        &mut self,
        def: u32,
        args: &[u32],
        vals: &[(V, u32)],
        ret: u32,
    ) -> R<Option<V>> {
        let ((v0, t0), (v1, t1)) = (vals[0], vals[1]);
        if self.cx.tkind(t0) != tk::REF
            || self.tl(t0)?.l.size != 16
            || self.cx.tkind(t1) != tk::UINT
            || self.tl(t1)?.sc != Some(TY_I64)
        {
            return Ok(None);
        }
        let Some((v_off, sz_off, slice_ref_ty, _elem_sz)) = self.slice_windows_layout(ret)? else { return Ok(None) };
        if slice_ref_ty != t0 {
            return Ok(None);
        }
        let (base, Some(len)) = self.ptr_parts(v0, t0)? else { return Ok(None) };
        let size = self.sc(v1, TY_I64)?;
        let rtl = self.tl(ret)?;
        let out = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        let (panic_blk, done_blk) = (self.b.new_block(), self.b.new_block());
        self.jmp_eq_imm(TY_I64, size, 0, panic_blk);
        self.store_fat(out.at(v_off), base, len);
        self.st(out.at(sz_off), TY_I64, size);
        self.goto(done_blk);

        self.b.place(panic_blk);
        let _ = self.emit_direct_item_call(def, args, vals, ret)?;
        self.b.trap();

        self.b.place(done_blk);
        Ok(Some(V::Mem(out)))
    }

    /// Branchless O(1) `(win_size <= v_len) ? (v_len - win_size + 1) : 0` for `Windows::{count, len, is_empty}`.
    pub(super) fn windows_iter_count_or_len_fast(&mut self, v0: V, t0: u32, by_ref: bool) -> R<Option<Slot>> {
        let win_ty = if by_ref {
            if !self.is_thin_ptr_ty(t0)? {
                return Ok(None);
            }
            let Some(pt) = self.cx.pointee(t0) else { return Ok(None) };
            pt
        } else {
            t0
        };
        let Some((v_off, sz_off, _, _)) = self.slice_windows_layout(win_ty)? else { return Ok(None) };
        let wp = if by_ref {
            Pl::ptr(self.sc(v0, TY_PTR)?)
        } else {
            let wtl = self.tl(win_ty)?;
            self.v_place(v0, &wtl)
        };
        let (_, v_len) = self.load_fat(wp.at(v_off));
        let win_sz = self.ld(wp.at(sz_off), TY_I64);
        if !by_ref {
            self.consume_built_arg(v0);
        }
        let has = self.b.cmp_new(OP_ICMP_ULE, TY_I64, win_sz, v_len);
        let diff = self.b.bin_new(OP_SUB, TY_I64, v_len, win_sz);
        let raw_n = self.tmp(TY_I64);
        self.b.imm(OP_ADDI, TY_I64, raw_n, diff, 1);
        let n = self.tmp(TY_I64);
        self.b.op(OP_SELECT, TY_I64, 1, n, has, raw_n);
        Ok(Some(n))
    }

    /// Direct register `(cur, rem_len)` loop for `(&mut Windows<'_, T>).{any, all, position}(f)`: zero bounds checks
    /// on `windows(2)` (`w.len() == 2` constant-propagated!), inlines `f`, writes updated `(cur, rem_len)` ONCE on exit!
    pub(super) fn windows_iter_pred_fast(
        &mut self,
        v0: V,
        t0: u32,
        v1: V,
        t1: u32,
        ret: u32,
        kind: IterPredKind,
    ) -> R<Option<V>> {
        if !matches!(kind, IterPredKind::Any | IterPredKind::All | IterPredKind::Position) || !self.is_thin_ptr_ty(t0)? {
            return Ok(None);
        }
        let Some(win_ty) = self.cx.pointee(t0) else { return Ok(None) };
        let Some((v_off, sz_off, slice_ref_ty, elem_sz)) = self.slice_windows_layout(win_ty)? else { return Ok(None) };
        if self.cx.tkind(t1) == tk::CLOSURE {
            let cargs_id = self.cx.ent(t1)[2];
            let cargs = self.cx.list(cargs_id);
            if cargs.len() < 3 || cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                return Ok(None);
            }
        }
        let bool_ty = self.cx.tcx().mk(tk::BOOL, 0, 0);
        if !self.is_direct_callable_ty(t1, 1, bool_ty)? {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        match kind {
            IterPredKind::Any | IterPredKind::All => {
                if rtl.sc != Some(TY_I8) {
                    return Ok(None);
                }
            }
            IterPredKind::Position => {
                if rtl.l.size > 16 || !matches!(&rtl.l.variants, Variants::Multiple { variants, .. } if variants.len() == 2)
                {
                    return Ok(None);
                }
            }
            IterPredKind::Find => return Ok(None),
        }

        let clo_pl = if self.cx.tkind(t1) == tk::CLOSURE {
            let ctl = self.tl(t1)?;
            Some(self.v_place(v1, &ctl))
        } else {
            None
        };
        let wp = self.sc(v0, TY_PTR)?;
        let (init_cur, init_rem) = self.load_fat(Pl::ptr(wp).at(v_off));
        let win_sz = self.ld(Pl::ptr(wp).at(sz_off), TY_I64);
        let (cur, rem) = (self.b.slot(TY_PTR), self.b.slot(TY_I64));
        self.b.copy(TY_PTR, cur, init_cur);
        self.b.copy(TY_I64, rem, init_rem);
        let pos_idx = (kind == IterPredKind::Position).then(|| {
            let s = self.b.slot(TY_I64);
            let z = self.konst(TY_I64, 0);
            self.b.copy(TY_I64, s, z);
            s
        });
        let step_ty = self.step_ty();
        let step_k = (elem_sz >= 4096).then(|| self.konst(TY_I64, elem_sz as u64));
        let (head, hit_blk, exhaust_blk, done_blk) =
            (self.b.new_block(), self.b.new_block(), self.b.new_block(), self.b.new_block());
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(OP_JMP_ULT, TY_I64, rem, win_sz, exhaust_blk);
        let w_ptr = self.tmp(TY_PTR);
        self.b.copy(TY_PTR, w_ptr, cur);
        if let Some(k) = step_k {
            self.b.bin(OP_ADD, step_ty, cur, cur, k);
        } else {
            self.b.imm(OP_ADDI, step_ty, cur, cur, elem_sz);
        }
        self.b.imm(OP_SUBI, TY_I64, rem, rem, 1);

        let win_v = self.fat_v(w_ptr, win_sz);
        let pred_v = if let Some(pl) = clo_pl {
            let e = self.cx.ent(t1);
            let cargs = self.cx.list(e[2]);
            let key_args = cargs[..cargs.len() - 3].to_vec();
            self.emit_closure_call(e[1], key_args, t1, pl, None, vec![(win_v, slice_ref_ty)], bool_ty)?
        } else {
            let Some(rv) = self.try_invoke_callable_direct(v1, t1, &[(win_v, slice_ref_ty)], bool_ty)? else {
                return Ok(None);
            };
            rv
        };
        let pred_b = self.sc(pred_v, TY_I8)?;
        if kind == IterPredKind::All {
            self.jmp_eq_imm(TY_I8, pred_b, 0, hit_blk);
        } else {
            self.jmp_ne_imm(TY_I8, pred_b, 0, hit_blk);
        }
        if let Some(idx) = pos_idx {
            self.b.imm(OP_ADDI, TY_I64, idx, idx, 1);
        }
        self.goto(head);

        self.b.place(hit_blk);
        self.store_fat(Pl::ptr(wp).at(v_off), cur, rem);
        match kind {
            IterPredKind::Any | IterPredKind::All => {
                let out = self.b.slot(TY_I8);
                let hit_k = self.konst(TY_I8, if kind == IterPredKind::Any { 1 } else { 0 });
                self.b.copy(TY_I8, out, hit_k);
                self.goto(done_blk);
                self.b.place(exhaust_blk);
                self.store_fat(Pl::ptr(wp).at(v_off), cur, rem);
                let miss_k = self.konst(TY_I8, if kind == IterPredKind::Any { 0 } else { 1 });
                self.b.copy(TY_I8, out, miss_k);
                self.goto(done_blk);
                self.b.place(done_blk);
                Ok(Some(V::Sc(out, TY_I8)))
            }
            IterPredKind::Position => {
                let dst = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
                let payload_dst = self.field_pl_raw(dst, ret, 1, 0)?;
                self.st(payload_dst, TY_I64, pos_idx.unwrap());
                self.set_variant(dst, ret, 1)?;
                self.goto(done_blk);
                self.b.place(exhaust_blk);
                self.store_fat(Pl::ptr(wp).at(v_off), cur, rem);
                self.set_variant(dst, ret, 0)?;
                self.goto(done_blk);
                self.b.place(done_blk);
                Ok(Some(self.load_v(dst, &rtl)))
            }
            IterPredKind::Find => unreachable!(),
        }
    }

    /// Direct 2-pointer `(cur, end)` loop for `slice.windows(k).{fold(init, f), for_each(f)}`: zero `Windows` struct
    /// spill, zero bounds checks on `windows(2)` (`w.len() == 2` constant-propagated!), SSA register accumulators!
    pub(super) fn windows_iter_fold_or_for_each_fast(
        &mut self,
        iter: (V, u32),
        init: Option<(V, u32)>,
        func: (V, u32),
        ret: u32,
    ) -> R<Option<V>> {
        let (iter_v, iter_ty) = iter;
        let (f_v, f_ty) = func;
        let Some((v_off, sz_off, slice_ref_ty, elem_sz)) = self.slice_windows_layout(iter_ty)? else { return Ok(None) };
        if self.cx.tkind(f_ty) == tk::CLOSURE {
            let cargs_id = self.cx.ent(f_ty)[2];
            let cargs = self.cx.list(cargs_id);
            if cargs.len() < 3 || cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                return Ok(None);
            }
        }
        let n_args = if init.is_some() { 2 } else { 1 };
        if !self.is_direct_callable_ty(f_ty, n_args, ret)? {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        if let Some((_, init_ty)) = init {
            if init_ty != ret || self.cx.needs_drop(ret) || rtl.l.size > 16 {
                return Ok(None);
            }
        } else if rtl.l.size != 0 {
            return Ok(None);
        }

        let clo_pl = if self.cx.tkind(f_ty) == tk::CLOSURE {
            let ctl = self.tl(f_ty)?;
            Some(self.v_place(f_v, &ctl))
        } else {
            None
        };
        let itl = self.tl(iter_ty)?;
        let wp = self.v_place(iter_v, &itl);
        let (base, v_len) = self.load_fat(wp.at(v_off));
        let win_sz = self.ld(wp.at(sz_off), TY_I64);
        self.consume_built_arg(iter_v);

        let has = self.b.cmp_new(OP_ICMP_ULE, TY_I64, win_sz, v_len);
        let diff = self.b.bin_new(OP_SUB, TY_I64, v_len, win_sz);
        let raw_n = self.tmp(TY_I64);
        self.b.imm(OP_ADDI, TY_I64, raw_n, diff, 1);
        let n_iters = self.tmp(TY_I64);
        self.b.op(OP_SELECT, TY_I64, 1, n_iters, has, raw_n);
        let end_p = self.scaled_ptr(base, n_iters, elem_sz);
        let cur = self.b.slot(TY_PTR);
        self.b.copy(TY_PTR, cur, base);

        enum AccState {
            None,
            Zst,
            Scalar(Slot, u8),
            Mem(Pl),
        }
        let acc_state = match init {
            None => AccState::None,
            Some(_) if rtl.l.size == 0 => AccState::Zst,
            Some((init_v, _)) => match rtl.sc {
                Some(sc) if sc != TY_I128 => {
                    let s = self.b.slot(sc);
                    let iv = self.sc(init_v, sc)?;
                    self.b.copy(sc, s, iv);
                    AccState::Scalar(s, sc)
                }
                _ => {
                    let pl = self.obj(rtl.size, rtl.align);
                    self.consume_built_arg(init_v);
                    self.store_v(pl, init_v, &rtl);
                    AccState::Mem(pl)
                }
            },
        };

        let step_ty = self.step_ty();
        let step_k = (elem_sz >= 4096).then(|| self.konst(TY_I64, elem_sz as u64));
        let (head, done_blk) = (self.b.new_block(), self.b.new_block());
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end_p, done_blk);
        let w_ptr = self.tmp(TY_PTR);
        self.b.copy(TY_PTR, w_ptr, cur);
        if let Some(k) = step_k {
            self.b.bin(OP_ADD, step_ty, cur, cur, k);
        } else {
            self.b.imm(OP_ADDI, step_ty, cur, cur, elem_sz);
        }

        let win_v = self.fat_v(w_ptr, win_sz);
        let call_args = match acc_state {
            AccState::None => vec![(win_v, slice_ref_ty)],
            AccState::Zst => vec![(V::Zst, ret), (win_v, slice_ref_ty)],
            AccState::Scalar(s, sc) => vec![(V::Sc(s, sc), ret), (win_v, slice_ref_ty)],
            AccState::Mem(pl) => vec![(self.load_v(pl, &rtl), ret), (win_v, slice_ref_ty)],
        };
        let next_v = if let Some(pl) = clo_pl {
            let e = self.cx.ent(f_ty);
            let cargs = self.cx.list(e[2]);
            let key_args = cargs[..cargs.len() - 3].to_vec();
            self.emit_closure_call(e[1], key_args, f_ty, pl, None, call_args, ret)?
        } else {
            let Some(rv) = self.try_invoke_callable_direct(f_v, f_ty, &call_args, ret)? else {
                return Ok(None);
            };
            rv
        };
        match acc_state {
            AccState::None | AccState::Zst => {}
            AccState::Scalar(s, sc) => {
                let ns = self.sc(next_v, sc)?;
                self.b.copy(sc, s, ns);
            }
            AccState::Mem(pl) => {
                self.store_v(pl, next_v, &rtl);
            }
        }
        self.goto(head);

        self.b.place(done_blk);
        Ok(Some(match acc_state {
            AccState::None | AccState::Zst => V::Zst,
            AccState::Scalar(s, sc) => V::Sc(s, sc),
            AccState::Mem(pl) => self.load_v(pl, &rtl),
        }))
    }

    /// Dynamically reads `alloc::vec::drain::Drain<'_, T, A>` layout from `AdtTable` (`tail_start`, `tail_len`,
    /// `iter: slice::Iter<T>`, `vec: NonNull<Vec<T, A>>`) for non-ZST `T`.
    pub(crate) fn vec_drain_layout(&mut self, drain_ty: u32) -> R<Option<VecDrainOffs>> {
        if !self.is_adt_path(drain_ty, "alloc::vec::drain::Drain") {
            return Ok(None);
        }
        let ftys = self.field_tys(drain_ty, 0)?;
        if ftys.len() != 4
            || self.cx.tkind(ftys[0]) != tk::UINT
            || self.tl(ftys[0])?.sc != Some(TY_I64)
            || self.cx.tkind(ftys[1]) != tk::UINT
            || self.tl(ftys[1])?.sc != Some(TY_I64)
            || !self.is_adt_path(ftys[3], "core::ptr::non_null::NonNull")
            || !self.is_thin_ptr_ty(ftys[3])?
        {
            return Ok(None);
        }
        let Some((iter_ptr_off, iter_end_off, elem_ty, elem_sz)) = self.slice_iter_layout(ftys[2])? else {
            return Ok(None);
        };
        let nn_args_id = self.cx.ent(ftys[3])[2];
        let Some(&vec_ty) = self.cx.list(nn_args_id).first() else { return Ok(None) };
        let Some(voffs) = self.vec_layout_offsets(vec_ty)? else { return Ok(None) };
        if voffs.elem_ty != elem_ty || voffs.elem_sz != elem_sz as u64 {
            return Ok(None);
        }
        let dtl = self.tl(drain_ty)?;
        let tail_start_off = self.field_off(&dtl, 0, 0)?;
        let tail_len_off = self.field_off(&dtl, 0, 1)?;
        let iter_off = self.field_off(&dtl, 0, 2)?;
        let vec_off = self.field_off(&dtl, 0, 3)?;
        Ok(Some(VecDrainOffs {
            tail_start_off,
            tail_len_off,
            iter_ptr_off: iter_off + iter_ptr_off,
            iter_end_off: iter_off + iter_end_off,
            vec_off,
            vec_ptr_off: voffs.ptr_off,
            vec_len_off: voffs.len_off,
            elem_ty,
            elem_sz,
        }))
    }

    /// Direct 0-call, 0-bounds-check `Vec::<T, A>::drain(&mut self, ..)` (`RangeFull`): clears `vec.len = 0` immediately
    /// and constructs `Drain { tail_start: len, tail_len: 0, iter: { ptr, ptr + len * elem_sz }, vec: vp }`. Combined
    /// with [`Self::vec_drain_drop_inline`], `vec.drain(..);` (`!needs_drop(T)`) folds at `O2` to a single `clear` store!
    pub(super) fn vec_drain_full_fast(&mut self, v0: V, t0: u32, t1: u32, ret: u32) -> R<Option<V>> {
        if !self.is_thin_ptr_ty(t0)? || !self.is_adt_path(t1, "core::ops::range::RangeFull") {
            return Ok(None);
        }
        let Some(doffs) = self.vec_drain_layout(ret)? else { return Ok(None) };
        let Some((base_off, voffs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        if base_off != 0 || voffs.elem_ty != doffs.elem_ty || voffs.elem_sz != doffs.elem_sz as u64 {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        let vp = self.sc(v0, TY_PTR)?;
        let ptr = self.ld(Pl::ptr(vp).at(doffs.vec_ptr_off), TY_PTR);
        let len = self.ld(Pl::ptr(vp).at(doffs.vec_len_off), TY_I64);
        let z0 = self.konst(TY_I64, 0);
        self.st(Pl::ptr(vp).at(doffs.vec_len_off), TY_I64, z0);
        let end = self.scaled_ptr(ptr, len, doffs.elem_sz);
        let out = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        self.st(out.at(doffs.tail_start_off), TY_I64, len);
        self.st(out.at(doffs.tail_len_off), TY_I64, z0);
        self.st(out.at(doffs.iter_ptr_off), TY_PTR, ptr);
        self.st(out.at(doffs.iter_end_off), TY_PTR, end);
        self.st(out.at(doffs.vec_off), TY_PTR, vp);
        Ok(Some(V::Mem(out)))
    }

    /// Inline drop lowering for `alloc::vec::drain::Drain<'_, T, A>` when `!needs_drop(T)` and non-ZST `T`:
    /// - `tail_len == 0` (`vec.drain(..)`, `vec.drain(k..)`): 0-call no-op (`O2` SROA + SCCP collapses `vec.drain(..);`
    ///   straight into `vec.clear()` = 1 store!!).
    /// - `tail_len > 0` (`vec.drain(a..b)`): 1 `memmove` (skipped if `tail_start == start`) + `vec.len = start + tail_len`.
    pub(crate) fn vec_drain_drop_inline(&mut self, pl: Pl, drain_ty: u32) -> R<bool> {
        let Some(doffs) = self.vec_drain_layout(drain_ty)? else { return Ok(false) };
        if self.cx.needs_drop(doffs.elem_ty) {
            return Ok(false);
        }
        let tail_len = self.ld(pl.at(doffs.tail_len_off), TY_I64);
        let (after_copy, done) = (self.b.new_block(), self.b.new_block());
        self.jmp_eq_imm(TY_I64, tail_len, 0, done);
        let vp = self.ld(pl.at(doffs.vec_off), TY_PTR);
        let start = self.ld(Pl::ptr(vp).at(doffs.vec_len_off), TY_I64);
        let tail_start = self.ld(pl.at(doffs.tail_start_off), TY_I64);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, tail_start, start, after_copy);
        let vec_ptr = self.ld(Pl::ptr(vp).at(doffs.vec_ptr_off), TY_PTR);
        let dst = self.scaled_ptr(vec_ptr, start, doffs.elem_sz);
        let src = self.scaled_ptr(vec_ptr, tail_start, doffs.elem_sz);
        let byte_len = if doffs.elem_sz == 1 {
            tail_len
        } else if doffs.elem_sz.is_power_of_two() {
            let bl = self.tmp(TY_I64);
            self.b.imm(OP_SHLI, TY_I64, bl, tail_len, doffs.elem_sz.trailing_zeros());
            bl
        } else {
            let k = self.konst(TY_I64, doffs.elem_sz as u64);
            self.b.bin_new(OP_MUL, TY_I64, tail_len, k)
        };
        let imp = self.import_c("memmove");
        self.b.call_ext(imp, &[(TY_PTR, dst), (TY_PTR, src), (TY_I64, byte_len)], None);
        self.goto(after_copy);

        self.b.place(after_copy);
        let new_len = self.b.bin_new(OP_ADD, TY_I64, start, tail_len);
        self.st(Pl::ptr(vp).at(doffs.vec_len_off), TY_I64, new_len);
        self.goto(done);

        self.b.place(done);
        Ok(true)
    }

    /// Applies peeled `Skip(n)` / `Take(n)` / `Rev` bounds inner-to-outer (in the exact order chained by the user!) to
    /// `(ptr, end)`, clamping every step to `len = (end - ptr) / elem_sz` so `skip(usize::MAX)` / `take(usize::MAX)`
    /// never overflow and exposing `.skip(a).take(b).{sum, fold, filter().count, ...}` straight to `128 B/iter` SIMD!
    pub(crate) fn apply_slice_bound_ops(
        &mut self,
        ip: Pl,
        mut ptr: Slot,
        mut end: Slot,
        elem_sz: u32,
        ops: &[SliceBoundOp],
    ) -> (Slot, Slot) {
        let mut cur_rev = false;
        for &op in ops.iter().rev() {
            match op {
                SliceBoundOp::Rev => cur_rev = !cur_rev,
                SliceBoundOp::Skip(n_off) | SliceBoundOp::Take(n_off) => {
                    let diff = self.b.bin_new(OP_SUB, TY_I64, end, ptr);
                    let len = if elem_sz == 1 {
                        diff
                    } else if elem_sz.is_power_of_two() {
                        let l = self.tmp(TY_I64);
                        self.b.imm(OP_LSHRI, TY_I64, l, diff, elem_sz.trailing_zeros());
                        l
                    } else {
                        let k = self.konst(TY_I64, elem_sz as u64);
                        self.b.bin_new(OP_UDIV, TY_I64, diff, k)
                    };
                    let n = self.ld(ip.at(n_off), TY_I64);
                    let lt = self.b.cmp_new(OP_ICMP_ULT, TY_I64, n, len);
                    let step = self.select_scalar(TY_I64, lt, n, len);
                    let is_skip = matches!(op, SliceBoundOp::Skip(_));
                    if !cur_rev {
                        let p = self.scaled_ptr(ptr, step, elem_sz);
                        if is_skip {
                            ptr = p;
                        } else {
                            end = p;
                        }
                    } else {
                        let byte_step = if elem_sz == 1 {
                            step
                        } else if elem_sz.is_power_of_two() {
                            let bs = self.tmp(TY_I64);
                            self.b.imm(OP_SHLI, TY_I64, bs, step, elem_sz.trailing_zeros());
                            bs
                        } else {
                            let k = self.konst(TY_I64, elem_sz as u64);
                            self.b.bin_new(OP_MUL, TY_I64, step, k)
                        };
                        let p = self.tmp(TY_PTR);
                        self.b.bin(OP_SUB, TY_I64, p, end, byte_step);
                        if is_skip {
                            end = p;
                        } else {
                            ptr = p;
                        }
                    }
                }
            }
        }
        (ptr, end)
    }

    /// 0-call `Iterator::skip(self, n) -> Skip<Self>` and `Iterator::take(self, n) -> Take<Self>` construction on slice
    /// iterator chains so SROA + [`Self::apply_slice_bound_ops`] eliminate `Skip`/`Take` structs completely!
    pub(super) fn iter_skip_or_take_new_fast(
        &mut self,
        v0: V,
        t0: u32,
        v1: V,
        t1: u32,
        ret: u32,
        is_skip: bool,
    ) -> R<Option<V>> {
        let expect_path = if is_skip { "core::iter::adapters::skip::Skip" } else { "core::iter::adapters::take::Take" };
        if !self.is_adt_path(ret, expect_path)
            || !self.is_fast_iter_chain(t0, false)?
            || self.cx.tkind(t1) != tk::UINT
            || self.tl(t1)?.sc != Some(TY_I64)
        {
            return Ok(None);
        }
        let ftys = self.field_tys(ret, 0)?;
        if ftys.len() != 2 || ftys[0] != t0 || ftys[1] != t1 {
            return Ok(None);
        }
        let (v0tl, rtl) = (self.tl(t0)?, self.tl(ret)?);
        let iter_off = self.field_off(&rtl, 0, 0)?;
        let n_off = self.field_off(&rtl, 0, 1)?;
        let n = self.sc(v1, TY_I64)?;
        let out = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        self.consume_built_arg(v0);
        self.store_v(out.at(iter_off), v0, &v0tl);
        self.st(out.at(n_off), TY_I64, n);
        Ok(Some(V::Mem(out)))
    }

    /// Dynamically verifies `core::slice::iter::{ChunksExact, ChunksExactMut, RChunksExact, RChunksExactMut}` for
    /// non-ZST `T`, reading `(v, rem, chunk_size)` offsets from `AdtTable`.
    pub(crate) fn slice_chunks_exact_layout(&mut self, ty: u32) -> R<Option<ChunksExactOffs>> {
        if self.cx.tkind(ty) != tk::ADT {
            return Ok(None);
        }
        let def = self.cx.ent(ty)[1];
        let is_rev = match self.cx.path_str(def) {
            "core::slice::iter::ChunksExact" | "core::slice::iter::ChunksExactMut" => false,
            "core::slice::iter::RChunksExact" | "core::slice::iter::RChunksExactMut" => true,
            _ => return Ok(None),
        };
        let ftys = self.field_tys(ty, 0)?;
        if ftys.len() != 3
            || !matches!(self.cx.tkind(ftys[0]), tk::REF | tk::REF_MUT)
            || ftys[1] != ftys[0]
            || self.tl(ftys[0])?.l.size != 16
            || self.cx.tkind(ftys[2]) != tk::UINT
            || self.tl(ftys[2])?.sc != Some(TY_I64)
        {
            return Ok(None);
        }
        let Some(sl_ty) = self.cx.pointee(ftys[0]) else { return Ok(None) };
        if self.cx.tkind(sl_ty) != tk::SLICE {
            return Ok(None);
        }
        let elem_ty = self.cx.ent(sl_ty)[1];
        let etl = self.tl(elem_ty)?;
        if etl.l.size == 0 || etl.l.size > u32::MAX as u64 {
            return Ok(None);
        }
        let ctl = self.tl(ty)?;
        Ok(Some(ChunksExactOffs {
            v_off: self.field_off(&ctl, 0, 0)?,
            rem_off: self.field_off(&ctl, 0, 1)?,
            cs_off: self.field_off(&ctl, 0, 2)?,
            slice_ref_ty: ftys[0],
            elem_sz: etl.l.size as u32,
            is_rev,
        }))
    }

    /// Direct `<[T]>::{chunks_exact, chunks_exact_mut, rchunks_exact, rchunks_exact_mut}(&self, chunk_size)` construction:
    /// cold `chunk_size == 0` panic (`def + OP_TRAP`, folded away by `O2` SCCP for constant `k` like `4`/`16`!), zero
    /// `split_at_unchecked` calls!
    pub(super) fn slice_chunks_exact_new_fast(
        &mut self,
        def: u32,
        args: &[u32],
        vals: &[(V, u32)],
        ret: u32,
    ) -> R<Option<V>> {
        let ((v0, t0), (v1, t1)) = (vals[0], vals[1]);
        if self.tl(t0)?.l.size != 16 || self.cx.tkind(t1) != tk::UINT || self.tl(t1)?.sc != Some(TY_I64) {
            return Ok(None);
        }
        let Some(coffs) = self.slice_chunks_exact_layout(ret)? else { return Ok(None) };
        if coffs.slice_ref_ty != t0 {
            return Ok(None);
        }
        let (base, Some(len)) = self.ptr_parts(v0, t0)? else { return Ok(None) };
        let cs = self.sc(v1, TY_I64)?;
        let rtl = self.tl(ret)?;
        let out = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        let (panic_blk, done_blk) = (self.b.new_block(), self.b.new_block());
        self.jmp_eq_imm(TY_I64, cs, 0, panic_blk);
        let rem_len = self.b.bin_new(OP_UREM, TY_I64, len, cs);
        let exact_len = self.b.bin_new(OP_SUB, TY_I64, len, rem_len);
        if coffs.is_rev {
            let v_ptr = self.scaled_ptr(base, rem_len, coffs.elem_sz);
            self.store_fat(out.at(coffs.v_off), v_ptr, exact_len);
            self.store_fat(out.at(coffs.rem_off), base, rem_len);
        } else {
            let rem_ptr = self.scaled_ptr(base, exact_len, coffs.elem_sz);
            self.store_fat(out.at(coffs.v_off), base, exact_len);
            self.store_fat(out.at(coffs.rem_off), rem_ptr, rem_len);
        }
        self.st(out.at(coffs.cs_off), TY_I64, cs);
        self.goto(done_blk);

        self.b.place(panic_blk);
        let _ = self.emit_direct_item_call(def, args, vals, ret)?;
        self.b.trap();

        self.b.place(done_blk);
        Ok(Some(V::Mem(out)))
    }

    /// Direct O(1) `v.len() / chunk_size` for `{ChunksExact, ChunksExactMut, RChunksExact, RChunksExactMut}::{count, len, is_empty}`.
    pub(super) fn chunks_exact_count_or_len_fast(&mut self, v0: V, t0: u32, by_ref: bool) -> R<Option<Slot>> {
        let ce_ty = if by_ref {
            if !self.is_thin_ptr_ty(t0)? {
                return Ok(None);
            }
            let Some(pt) = self.cx.pointee(t0) else { return Ok(None) };
            pt
        } else {
            t0
        };
        let Some(coffs) = self.slice_chunks_exact_layout(ce_ty)? else { return Ok(None) };
        let cp = if by_ref {
            Pl::ptr(self.sc(v0, TY_PTR)?)
        } else {
            let ctl = self.tl(ce_ty)?;
            self.v_place(v0, &ctl)
        };
        let (_, v_len) = self.load_fat(cp.at(coffs.v_off));
        let cs = self.ld(cp.at(coffs.cs_off), TY_I64);
        if !by_ref {
            self.consume_built_arg(v0);
        }
        Ok(Some(self.b.bin_new(OP_UDIV, TY_I64, v_len, cs)))
    }

    /// Direct 0-call `{ChunksExact, RChunksExact}::remainder(&self)` & `{ChunksExactMut, RChunksExactMut}::into_remainder(self)`.
    pub(super) fn chunks_exact_remainder_fast(&mut self, v0: V, t0: u32, ret: u32, by_val: bool) -> R<Option<V>> {
        let ce_ty = if by_val {
            t0
        } else {
            if !self.is_thin_ptr_ty(t0)? {
                return Ok(None);
            }
            let Some(pt) = self.cx.pointee(t0) else { return Ok(None) };
            pt
        };
        let Some(coffs) = self.slice_chunks_exact_layout(ce_ty)? else { return Ok(None) };
        if ret != coffs.slice_ref_ty || self.tl(ret)?.l.size != 16 {
            return Ok(None);
        }
        let cp = if by_val {
            let ctl = self.tl(ce_ty)?;
            self.v_place(v0, &ctl)
        } else {
            Pl::ptr(self.sc(v0, TY_PTR)?)
        };
        let (rptr, rlen) = self.load_fat(cp.at(coffs.rem_off));
        if by_val {
            self.consume_built_arg(v0);
        }
        Ok(Some(self.fat_v(rptr, rlen)))
    }

    /// Direct 2-pointer `(cur, end)` loop for `{ChunksExact, ChunksExactMut, RChunksExact, RChunksExactMut}::{fold, for_each}`:
    /// zero struct spill, zero bounds checks, SSA register accumulators!
    pub(super) fn chunks_exact_fold_or_for_each_fast(
        &mut self,
        iter: (V, u32),
        init: Option<(V, u32)>,
        func: (V, u32),
        ret: u32,
    ) -> R<Option<V>> {
        let (iter_v, iter_ty) = iter;
        let (f_v, f_ty) = func;
        let Some(coffs) = self.slice_chunks_exact_layout(iter_ty)? else { return Ok(None) };
        if self.cx.tkind(f_ty) == tk::CLOSURE {
            let cargs_id = self.cx.ent(f_ty)[2];
            let cargs = self.cx.list(cargs_id);
            if cargs.len() < 3 || cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                return Ok(None);
            }
        }
        let n_args = if init.is_some() { 2 } else { 1 };
        if !self.is_direct_callable_ty(f_ty, n_args, ret)? {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        if let Some((_, init_ty)) = init {
            if init_ty != ret || self.cx.needs_drop(ret) || rtl.l.size > 16 {
                return Ok(None);
            }
        } else if rtl.l.size != 0 {
            return Ok(None);
        }

        let clo_pl = if self.cx.tkind(f_ty) == tk::CLOSURE {
            let ctl = self.tl(f_ty)?;
            Some(self.v_place(f_v, &ctl))
        } else {
            None
        };
        let itl = self.tl(iter_ty)?;
        let cp = self.v_place(iter_v, &itl);
        let (base, v_len) = self.load_fat(cp.at(coffs.v_off));
        let cs = self.ld(cp.at(coffs.cs_off), TY_I64);
        self.consume_built_arg(iter_v);

        let end = self.scaled_ptr(base, v_len, coffs.elem_sz);
        let step_bytes = if coffs.elem_sz == 1 {
            cs
        } else if coffs.elem_sz.is_power_of_two() {
            let d = self.tmp(TY_I64);
            self.b.imm(OP_SHLI, TY_I64, d, cs, coffs.elem_sz.trailing_zeros());
            d
        } else {
            let k = self.konst(TY_I64, coffs.elem_sz as u64);
            self.b.bin_new(OP_MUL, TY_I64, cs, k)
        };
        let (cur, stop) = (self.b.slot(TY_PTR), self.b.slot(TY_PTR));
        if coffs.is_rev {
            self.b.copy(TY_PTR, cur, end);
            self.b.copy(TY_PTR, stop, base);
        } else {
            self.b.copy(TY_PTR, cur, base);
            self.b.copy(TY_PTR, stop, end);
        }

        enum AccState {
            None,
            Zst,
            Scalar(Slot, u8),
            Mem(Pl),
        }
        let acc_state = match init {
            None => AccState::None,
            Some(_) if rtl.l.size == 0 => AccState::Zst,
            Some((init_v, _)) => match rtl.sc {
                Some(sc) if sc != TY_I128 => {
                    let s = self.b.slot(sc);
                    let iv = self.sc(init_v, sc)?;
                    self.b.copy(sc, s, iv);
                    AccState::Scalar(s, sc)
                }
                _ => {
                    let pl = self.obj(rtl.size, rtl.align);
                    self.consume_built_arg(init_v);
                    self.store_v(pl, init_v, &rtl);
                    AccState::Mem(pl)
                }
            },
        };

        let step_ty = self.step_ty();
        let (head, done_blk) = (self.b.new_block(), self.b.new_block());
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, stop, done_blk);
        let chunk_ptr = if coffs.is_rev {
            self.b.bin(OP_SUB, TY_I64, cur, cur, step_bytes);
            cur
        } else {
            let cp = self.tmp(TY_PTR);
            self.b.copy(TY_PTR, cp, cur);
            self.b.bin(OP_ADD, step_ty, cur, cur, step_bytes);
            cp
        };
        let chunk_v = self.fat_v(chunk_ptr, cs);
        let call_args = match acc_state {
            AccState::None => vec![(chunk_v, coffs.slice_ref_ty)],
            AccState::Zst => vec![(V::Zst, ret), (chunk_v, coffs.slice_ref_ty)],
            AccState::Scalar(s, sc) => vec![(V::Sc(s, sc), ret), (chunk_v, coffs.slice_ref_ty)],
            AccState::Mem(pl) => vec![(self.load_v(pl, &rtl), ret), (chunk_v, coffs.slice_ref_ty)],
        };
        let next_v = if let Some(pl) = clo_pl {
            let e = self.cx.ent(f_ty);
            let cargs = self.cx.list(e[2]);
            let key_args = cargs[..cargs.len() - 3].to_vec();
            self.emit_closure_call(e[1], key_args, f_ty, pl, None, call_args, ret)?
        } else {
            let Some(rv) = self.try_invoke_callable_direct(f_v, f_ty, &call_args, ret)? else {
                return Ok(None);
            };
            rv
        };
        match acc_state {
            AccState::None | AccState::Zst => {}
            AccState::Scalar(s, sc) => {
                let ns = self.sc(next_v, sc)?;
                self.b.copy(sc, s, ns);
            }
            AccState::Mem(pl) => {
                self.store_v(pl, next_v, &rtl);
            }
        }
        self.goto(head);

        self.b.place(done_blk);
        Ok(Some(match acc_state {
            AccState::None | AccState::Zst => V::Zst,
            AccState::Scalar(s, sc) => V::Sc(s, sc),
            AccState::Mem(pl) => self.load_v(pl, &rtl),
        }))
    }

    /// Direct `Vec::<T, A>::append(&mut self, other: &mut Self)` for non-ZST `!needs_drop(T)`:
    /// 1-op empty `other` exit, fast `avail >= add_len` check -> slow `RawVec::reserve` -> single `memcpy` +
    /// `self.len += add_len` + `other.len = 0` (100% panic-safe since `other.len` is zeroed only after reserve!).
    pub(super) fn vec_append_fast(
        &mut self,
        def: u32,
        args: &[u32],
        vals: &[(V, u32)],
        ret: u32,
    ) -> R<Option<V>> {
        let ((v0, t0), (v1, t1)) = (vals[0], vals[1]);
        if self.tl(ret)?.l.size != 0 || t0 != t1 || !self.is_thin_ptr_ty(t0)? {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        if base_off != 0
            || offs.elem_sz == 0
            || offs.elem_sz > u32::MAX as u64
            || self.cx.needs_drop(offs.elem_ty)
        {
            return Ok(None);
        }
        let vp0_slot = self.sc(v0, TY_PTR)?;
        let vp1_slot = self.sc(v1, TY_PTR)?;
        let (vp0, vp1) = (Pl::ptr(vp0_slot), Pl::ptr(vp1_slot));
        let (copy_blk, slow, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
        let add_len = self.ld(vp1.at(offs.len_off), TY_I64);
        self.jmp_eq_imm(TY_I64, add_len, 0, done);
        let len = self.ld(vp0.at(offs.len_off), TY_I64);
        let cap = self.ld(vp0.at(offs.cap_off), TY_I64);
        let avail = self.b.bin_new(OP_SUB, TY_I64, cap, len);
        self.b.jmp_cmp(OP_JMP_ULT, TY_I64, avail, add_len, slow);
        self.goto(copy_blk);

        self.b.place(slow);
        let reserve_opt = if self.optimizing() { self.raw_vec_reserve_def(offs.buf_ty) } else { None };
        let buf_args_id = self.cx.ent(offs.buf_ty)[2];
        let buf_args = self.cx.list(buf_args_id);
        if let Some(res_def) = reserve_opt
            && buf_args.len() == 2
        {
            let buf_ptr = if offs.buf_off == 0 {
                vp0_slot
            } else {
                let d = self.tmp(TY_PTR);
                let step_ty = self.step_ty();
                self.b.imm(OP_ADDI, step_ty, d, vp0_slot, offs.buf_off);
                d
            };
            let buf_mref = self.cx.tcx().mk(tk::REF_MUT, offs.buf_ty, 0);
            let usize_ty = concorde_ty::consts::ty::UINT0 + 5;
            let unit_ty = concorde_ty::consts::ty::UNIT;
            let _ = self.emit_direct_item_call(
                res_def,
                &buf_args,
                &[(V::Sc(buf_ptr, TY_PTR), buf_mref), (V::Sc(len, TY_I64), usize_ty), (V::Sc(add_len, TY_I64), usize_ty)],
                unit_ty,
            )?;
            self.goto(copy_blk);
        } else {
            let _ = self.emit_direct_item_call(def, args, vals, ret)?;
            self.goto(done);
        }

        self.b.place(copy_blk);
        let ptr = self.ld(vp0.at(offs.ptr_off), TY_PTR);
        let src = self.ld(vp1.at(offs.ptr_off), TY_PTR);
        let elem_sz = offs.elem_sz as u32;
        let dst = self.scaled_ptr(ptr, len, elem_sz);
        let byte_len = if elem_sz == 1 {
            add_len
        } else if elem_sz.is_power_of_two() {
            let bl = self.tmp(TY_I64);
            self.b.imm(OP_SHLI, TY_I64, bl, add_len, elem_sz.trailing_zeros());
            bl
        } else {
            let k = self.konst(TY_I64, elem_sz as u64);
            self.b.bin_new(OP_MUL, TY_I64, add_len, k)
        };
        let imp = self.import_c("memcpy");
        self.b.call_ext(imp, &[(TY_PTR, dst), (TY_PTR, src), (TY_I64, byte_len)], None);
        let new_len = self.b.bin_new(OP_ADD, TY_I64, len, add_len);
        self.st(vp0.at(offs.len_off), TY_I64, new_len);
        let z0 = self.konst(TY_I64, 0);
        self.st(vp1.at(offs.len_off), TY_I64, z0);
        self.goto(done);

        self.b.place(done);
        Ok(Some(V::Zst))
    }

    /// Direct `<[T]>::contains(&self, x: &T) -> bool` for `Copy` bitwise-eq scalar `T` (`INT`/`UINT`/`BOOL`/`CHAR`,
    /// `1/2/4/8 B`): loads `*x` ONCE before the loop into a tight 2-pointer `(cur, end)` search loop (ZERO `Iterator`/
    /// `PartialEq` dispatch) — exposing straight to `128 B/iter` `VecAnyTrue` SIMD search & `Rodata` bitmask folding!
    pub(super) fn slice_contains_fast(&mut self, v0: V, t0: u32, v1: V, t1: u32, ret: u32) -> R<Option<V>> {
        if self.tl(ret)?.sc != Some(TY_I8)
            || self.tl(t0)?.l.size != 16
            || !self.is_thin_ptr_ty(t1)?
        {
            return Ok(None);
        }
        let (Some(sl_ty), Some(x_ty)) = (self.cx.pointee(t0), self.cx.pointee(t1)) else { return Ok(None) };
        if self.cx.tkind(sl_ty) != tk::SLICE {
            return Ok(None);
        }
        let elem_ty = self.cx.ent(sl_ty)[1];
        if elem_ty != x_ty || !matches!(self.cx.tkind(elem_ty), tk::INT | tk::UINT | tk::BOOL | tk::CHAR) {
            return Ok(None);
        }
        let etl = self.tl(elem_ty)?;
        let Some(ety) = etl.sc else { return Ok(None) };
        if !matches!(etl.l.size, 1 | 2 | 4 | 8) || ety == TY_I128 {
            return Ok(None);
        }
        let (base, Some(len)) = self.ptr_parts(v0, t0)? else { return Ok(None) };
        let xp = self.sc(v1, TY_PTR)?;
        let needle = self.ld(Pl::ptr(xp), ety);
        let elem_sz = etl.l.size as u32;
        let end = self.scaled_ptr(base, len, elem_sz);
        let cur = self.b.slot(TY_PTR);
        self.b.copy(TY_PTR, cur, base);
        let step_ty = self.step_ty();
        let (head, hit_blk, miss_blk, done_blk) =
            (self.b.new_block(), self.b.new_block(), self.b.new_block(), self.b.new_block());
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end, miss_blk);
        let elem = self.ld(Pl::ptr(cur), ety);
        self.b.imm(OP_ADDI, step_ty, cur, cur, elem_sz);
        self.b.jmp_cmp(OP_JMP_EQ, ety, elem, needle, hit_blk);
        self.goto(head);

        let out = self.b.slot(TY_I8);
        self.b.place(hit_blk);
        let t1 = self.konst(TY_I8, 1);
        self.b.copy(TY_I8, out, t1);
        self.goto(done_blk);

        self.b.place(miss_blk);
        let f0 = self.konst(TY_I8, 0);
        self.b.copy(TY_I8, out, f0);
        self.goto(done_blk);

        self.b.place(done_blk);
        Ok(Some(V::Sc(out, TY_I8)))
    }

    /// Direct `<[T]>::reverse(&mut self)` for `<= 16 B` `T` (and ZST -> 0 ops): tight 2-pointer `lo < hi` in-place
    /// swap loop with 0 bounds checks!
    pub(super) fn slice_reverse_fast(&mut self, v0: V, t0: u32, ret: u32) -> R<Option<V>> {
        if self.tl(ret)?.l.size != 0 || self.cx.tkind(t0) != tk::REF_MUT || self.tl(t0)?.l.size != 16 {
            return Ok(None);
        }
        let Some(sl_ty) = self.cx.pointee(t0) else { return Ok(None) };
        if self.cx.tkind(sl_ty) != tk::SLICE {
            return Ok(None);
        }
        let elem_ty = self.cx.ent(sl_ty)[1];
        let etl = self.tl(elem_ty)?;
        if etl.l.size == 0 {
            return Ok(Some(V::Zst));
        }
        if etl.l.size > 16 {
            return Ok(None);
        }
        let (base, Some(len)) = self.ptr_parts(v0, t0)? else { return Ok(None) };
        let elem_sz = etl.l.size as u32;
        let (head, done_blk) = (self.b.new_block(), self.b.new_block());
        let k1 = self.konst(TY_I64, 1);
        self.b.jmp_cmp(OP_JMP_ULE, TY_I64, len, k1, done_blk);
        let last_idx = self.tmp(TY_I64);
        self.b.imm(OP_SUBI, TY_I64, last_idx, len, 1);
        let init_hi = self.scaled_ptr(base, last_idx, elem_sz);
        let (lo, hi) = (self.b.slot(TY_PTR), self.b.slot(TY_PTR));
        self.b.copy(TY_PTR, lo, base);
        self.b.copy(TY_PTR, hi, init_hi);
        let sc = etl.sc.filter(|&s| s != TY_I128);
        let tmp_pl = sc.is_none().then(|| self.obj(etl.size, etl.align));
        let step_ty = self.step_ty();
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(OP_JMP_ULE, TY_I64, hi, lo, done_blk);
        if let Some(s) = sc {
            let va = self.ld(Pl::ptr(lo), s);
            let vb = self.ld(Pl::ptr(hi), s);
            self.st(Pl::ptr(lo), s, vb);
            self.st(Pl::ptr(hi), s, va);
        } else {
            let tp = tmp_pl.unwrap();
            self.copy(tp, Pl::ptr(lo), etl.size);
            self.copy(Pl::ptr(lo), Pl::ptr(hi), etl.size);
            self.copy(Pl::ptr(hi), tp, etl.size);
        }
        self.b.imm(OP_ADDI, step_ty, lo, lo, elem_sz);
        self.b.imm(OP_SUBI, TY_I64, hi, hi, elem_sz);
        self.goto(head);

        self.b.place(done_blk);
        Ok(Some(V::Zst))
    }

    /// Direct `Vec::<T, A>::dedup(&mut self)` for `!needs_drop(T) && is_copy(T)` bitwise-eq `INT`/`UINT`/`BOOL`/`CHAR`
    /// scalars (`1/2/4/8 B`): tight 2-pointer `(rd, wr)` in-place consecutive-dedup loop with 0 bounds checks!
    pub(super) fn vec_dedup_fast(&mut self, v0: V, t0: u32, ret: u32) -> R<Option<V>> {
        if self.tl(ret)?.l.size != 0 || !self.is_thin_ptr_ty(t0)? {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        if base_off != 0
            || !matches!(offs.elem_sz, 1 | 2 | 4 | 8)
            || self.cx.needs_drop(offs.elem_ty)
            || !self.cx.is_copy(offs.elem_ty)
            || !matches!(self.cx.tkind(offs.elem_ty), tk::INT | tk::UINT | tk::BOOL | tk::CHAR)
        {
            return Ok(None);
        }
        let etl = self.tl(offs.elem_ty)?;
        let Some(ety) = etl.sc else { return Ok(None) };
        if ety == TY_I128 {
            return Ok(None);
        }
        let elem_sz = offs.elem_sz as u32;
        let vp = Pl::ptr(self.sc(v0, TY_PTR)?);
        let len = self.ld(vp.at(offs.len_off), TY_I64);
        let (head, finish_blk, done_blk) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
        let k1 = self.konst(TY_I64, 1);
        self.b.jmp_cmp(OP_JMP_ULE, TY_I64, len, k1, done_blk);
        let ptr = self.ld(vp.at(offs.ptr_off), TY_PTR);
        let end = self.scaled_ptr(ptr, len, elem_sz);
        let prev = self.b.slot(ety);
        let first = self.ld(Pl::ptr(ptr), ety);
        self.b.copy(ety, prev, first);
        let step_ty = self.step_ty();
        let (rd, wr) = (self.b.slot(TY_PTR), self.b.slot(TY_PTR));
        self.b.imm(OP_ADDI, step_ty, rd, ptr, elem_sz);
        self.b.copy(TY_PTR, wr, rd);
        self.goto(head);

        self.b.place(head);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, rd, end, finish_blk);
        let x = self.ld(Pl::ptr(rd), ety);
        self.b.imm(OP_ADDI, step_ty, rd, rd, elem_sz);
        self.b.jmp_cmp(OP_JMP_EQ, ety, x, prev, head);
        self.st(Pl::ptr(wr), ety, x);
        self.b.imm(OP_ADDI, step_ty, wr, wr, elem_sz);
        self.b.copy(ety, prev, x);
        self.goto(head);

        self.b.place(finish_blk);
        let diff = self.b.bin_new(OP_SUB, TY_I64, wr, ptr);
        let new_len = if elem_sz == 1 {
            diff
        } else {
            let l = self.tmp(TY_I64);
            self.b.imm(OP_LSHRI, TY_I64, l, diff, elem_sz.trailing_zeros());
            l
        };
        self.st(vp.at(offs.len_off), TY_I64, new_len);
        self.goto(done_blk);

        self.b.place(done_blk);
        Ok(Some(V::Zst))
    }

    /// 0-call `Iterator::step_by(self, step) -> StepBy<Self>` on slice iterators (cold `step == 0` panic folded away
    /// at `O2` for constant `step`, stores `step_minus_one = step - 1`, `first_take = true`).
    pub(super) fn iter_step_by_new_fast(
        &mut self,
        def: u32,
        args: &[u32],
        vals: &[(V, u32)],
        ret: u32,
    ) -> R<Option<V>> {
        let ((v0, t0), (v1, t1)) = (vals[0], vals[1]);
        if !self.is_adt_path(ret, "core::iter::adapters::step_by::StepBy")
            || !self.is_fast_iter_chain(t0, false)?
            || self.cx.tkind(t1) != tk::UINT
            || self.tl(t1)?.sc != Some(TY_I64)
        {
            return Ok(None);
        }
        let ftys = self.field_tys(ret, 0)?;
        if ftys.len() != 3 || ftys[0] != t0 || ftys[1] != t1 || self.tl(ftys[2])?.sc != Some(TY_I8) {
            return Ok(None);
        }
        let (v0tl, rtl) = (self.tl(t0)?, self.tl(ret)?);
        let iter_off = self.field_off(&rtl, 0, 0)?;
        let smo_off = self.field_off(&rtl, 0, 1)?;
        let ft_off = self.field_off(&rtl, 0, 2)?;
        let step = self.sc(v1, TY_I64)?;
        let out = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
        let (panic_blk, done_blk) = (self.b.new_block(), self.b.new_block());
        self.jmp_eq_imm(TY_I64, step, 0, panic_blk);
        let smo = self.tmp(TY_I64);
        self.b.imm(OP_SUBI, TY_I64, smo, step, 1);
        let t1b = self.konst(TY_I8, 1);
        self.store_v(out.at(iter_off), v0, &v0tl);
        self.st(out.at(smo_off), TY_I64, smo);
        self.st(out.at(ft_off), TY_I8, t1b);
        self.goto(done_blk);

        self.b.place(panic_blk);
        let _ = self.emit_direct_item_call(def, args, vals, ret)?;
        self.b.trap();

        self.b.place(done_blk);
        self.consume_built_arg(v0);
        Ok(Some(V::Mem(out)))
    }

    /// Peels `StepBy<Inner>` wrapping a slice iterator chain (`Iter`/`IterMut`/`Bytes`/`Copied`/`Cloned`/`Rev`/`Skip`/`Take`),
    /// returning `(inner_info_with_shifted_offsets, smo_off, ft_off)`.
    pub(crate) fn peel_slice_iter_step_by(&mut self, iter_ty: u32) -> R<Option<SliceStepByInfo>> {
        if !self.is_adt_path(iter_ty, "core::iter::adapters::step_by::StepBy") {
            return Ok(None);
        }
        let ftys = self.field_tys(iter_ty, 0)?;
        if ftys.len() != 3
            || self.cx.tkind(ftys[1]) != tk::UINT
            || self.tl(ftys[1])?.sc != Some(TY_I64)
            || self.tl(ftys[2])?.sc != Some(TY_I8)
        {
            return Ok(None);
        }
        let Some(info) = self.peel_slice_iter_or_map(ftys[0])? else { return Ok(None) };
        if info.map.is_some() {
            return Ok(None);
        }
        let stl = self.tl(iter_ty)?;
        let iter_off = self.field_off(&stl, 0, 0)?;
        let smo_off = self.field_off(&stl, 0, 1)?;
        let ft_off = self.field_off(&stl, 0, 2)?;
        let bound_ops = info
            .bound_ops
            .into_iter()
            .map(|op| match op {
                SliceBoundOp::Rev => SliceBoundOp::Rev,
                SliceBoundOp::Skip(o) => SliceBoundOp::Skip(iter_off + o),
                SliceBoundOp::Take(o) => SliceBoundOp::Take(iter_off + o),
            })
            .collect();
        Ok(Some(SliceStepByInfo {
            ptr_off: iter_off + info.ptr_off,
            end_off: iter_off + info.end_off,
            elem_ty: info.elem_ty,
            elem_sz: info.elem_sz,
            is_mut: info.is_mut,
            rev: info.rev,
            by_val: info.by_val,
            smo_off,
            ft_off,
            bound_ops,
        }))
    }

    /// Computes exact `(first_ptr, rem_iters, step_bytes)` for a peeled `StepBy<SliceIter>`, handling BOTH
    /// `first_take == true` (0 pre-skip, folded away at `O2`!) AND `first_take == false` (pre-skip `step_minus_one`),
    /// with 100% overflow-free trip count `n_iters = (len == 0) ? 0 : (len - 1) / step + 1`!
    pub(crate) fn emit_step_by_setup(&mut self, ip: Pl, info: &SliceStepByInfo) -> (Slot, Slot, Slot) {
        let raw_ptr = self.ld(ip.at(info.ptr_off), TY_PTR);
        let raw_end = self.ld(ip.at(info.end_off), TY_PTR);
        let (mut ptr, mut end) = self.apply_slice_bound_ops(ip, raw_ptr, raw_end, info.elem_sz, &info.bound_ops);
        let smo = self.ld(ip.at(info.smo_off), TY_I64);
        let ft = self.ld(ip.at(info.ft_off), TY_I8);
        let step = self.tmp(TY_I64);
        self.b.imm(OP_ADDI, TY_I64, step, smo, 1);

        let diff0 = self.b.bin_new(OP_SUB, TY_I64, end, ptr);
        let len0 = if info.elem_sz == 1 {
            diff0
        } else if info.elem_sz.is_power_of_two() {
            let l = self.tmp(TY_I64);
            self.b.imm(OP_LSHRI, TY_I64, l, diff0, info.elem_sz.trailing_zeros());
            l
        } else {
            let k = self.konst(TY_I64, info.elem_sz as u64);
            self.b.bin_new(OP_UDIV, TY_I64, diff0, k)
        };
        // Pre-skip `step_minus_one` if `!first_take` (folded away completely by `O2` SCCP when `first_take == true`!):
        let not_first = self.cmp_eq_imm(TY_I8, ft, 0);
        let skip_req = self.tmp(TY_I64);
        self.b.op(OP_SELECT, TY_I64, 1, skip_req, not_first, smo);
        let lt = self.b.cmp_new(OP_ICMP_ULT, TY_I64, skip_req, len0);
        let skip_cnt = self.select_scalar(TY_I64, lt, skip_req, len0);
        let len = self.b.bin_new(OP_SUB, TY_I64, len0, skip_cnt);
        let step_bytes = if info.elem_sz == 1 {
            step
        } else if info.elem_sz.is_power_of_two() {
            let sb = self.tmp(TY_I64);
            self.b.imm(OP_SHLI, TY_I64, sb, step, info.elem_sz.trailing_zeros());
            sb
        } else {
            let k = self.konst(TY_I64, info.elem_sz as u64);
            self.b.bin_new(OP_MUL, TY_I64, step, k)
        };
        if !info.rev {
            ptr = self.scaled_ptr(ptr, skip_cnt, info.elem_sz);
        } else {
            let skip_bytes = if info.elem_sz == 1 {
                skip_cnt
            } else if info.elem_sz.is_power_of_two() {
                let sb = self.tmp(TY_I64);
                self.b.imm(OP_SHLI, TY_I64, sb, skip_cnt, info.elem_sz.trailing_zeros());
                sb
            } else {
                let k = self.konst(TY_I64, info.elem_sz as u64);
                self.b.bin_new(OP_MUL, TY_I64, skip_cnt, k)
            };
            let ne = self.tmp(TY_PTR);
            self.b.bin(OP_SUB, TY_I64, ne, end, skip_bytes);
            end = ne;
        }
        // `n_iters = (len == 0) ? 0 : (len - 1) / step + 1` (exact for ALL `step` in `1..=usize::MAX`!):
        let non_empty = self.cmp_ne_imm(TY_I64, len, 0);
        let len_m1 = self.tmp(TY_I64);
        self.b.imm(OP_SUBI, TY_I64, len_m1, len, 1);
        let q = self.b.bin_new(OP_UDIV, TY_I64, len_m1, step);
        let raw_n = self.tmp(TY_I64);
        self.b.imm(OP_ADDI, TY_I64, raw_n, q, 1);
        let n_iters = self.tmp(TY_I64);
        self.b.op(OP_SELECT, TY_I64, 1, n_iters, non_empty, raw_n);

        let first_ptr = if info.rev {
            let fp = self.tmp(TY_PTR);
            if info.elem_sz >= 4096 {
                let k = self.konst(TY_I64, info.elem_sz as u64);
                self.b.bin(OP_SUB, TY_I64, fp, end, k);
            } else {
                self.b.imm(OP_SUBI, TY_I64, fp, end, info.elem_sz);
            }
            fp
        } else {
            ptr
        };
        (first_ptr, n_iters, step_bytes)
    }

    /// Direct O(1) `StepBy<SliceIter>::{count, len, is_empty}` -> `(len == 0) ? 0 : (len - 1) / step + 1`.
    pub(super) fn slice_step_by_count_or_len_fast(&mut self, v0: V, t0: u32, by_ref: bool) -> R<Option<Slot>> {
        let iter_ty = if by_ref {
            if !self.is_thin_ptr_ty(t0)? {
                return Ok(None);
            }
            let Some(pt) = self.cx.pointee(t0) else { return Ok(None) };
            pt
        } else {
            t0
        };
        let Some(info) = self.peel_slice_iter_step_by(iter_ty)? else { return Ok(None) };
        let ip = if by_ref {
            Pl::ptr(self.sc(v0, TY_PTR)?)
        } else {
            let itl = self.tl(iter_ty)?;
            self.v_place(v0, &itl)
        };
        let (_, n_iters, _) = self.emit_step_by_setup(ip, &info);
        if !by_ref {
            self.consume_built_arg(v0);
        }
        Ok(Some(n_iters))
    }

    /// Direct strided pointer loop for `slice.iter().step_by(k).{sum, product}` (zero `first_take` branch inside loop,
    /// exact IEEE-754 `-0.0`/`1.0` float init, `!self.cx.ovf` integer guard, overflow-free for `k = usize::MAX`!).
    pub(super) fn slice_step_by_sum_or_product_fast(
        &mut self,
        v0: V,
        t0: u32,
        ret: u32,
        is_product: bool,
    ) -> R<Option<V>> {
        let rtk = self.cx.tkind(ret);
        let is_float = rtk == tk::FLOAT;
        if !matches!(rtk, tk::INT | tk::UINT | tk::FLOAT) {
            return Ok(None);
        }
        if !is_float && self.cx.ovf {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        let Some(rty) = rtl.sc else { return Ok(None) };
        if is_float {
            if !matches!(rty, TY_F32 | TY_F64) {
                return Ok(None);
            }
        } else if !matches!(rty, TY_I8 | TY_I16 | TY_I32 | TY_I64) {
            return Ok(None);
        }
        let Some(info) = self.peel_slice_iter_step_by(t0)? else { return Ok(None) };
        if info.is_mut || info.elem_ty != ret {
            return Ok(None);
        }
        let itl = self.tl(t0)?;
        let ip = self.v_place(v0, &itl);
        let (first_ptr, n_iters, step_bytes) = self.emit_step_by_setup(ip, &info);
        self.consume_built_arg(v0);

        let (cur, rem, acc) = (self.b.slot(TY_PTR), self.b.slot(TY_I64), self.b.slot(rty));
        let init_bits: u64 = match (is_float, is_product, rty) {
            (false, false, _) => 0,
            (false, true, _) => 1,
            (true, false, TY_F32) => (-0.0f32).to_bits() as u64,
            (true, false, _) => (-0.0f64).to_bits(),
            (true, true, TY_F32) => 1.0f32.to_bits() as u64,
            (true, true, _) => 1.0f64.to_bits(),
        };
        let init_k = self.konst(rty, init_bits);
        self.b.copy(rty, acc, init_k);
        let (head, done_blk) = (self.b.new_block(), self.b.new_block());
        self.jmp_eq_imm(TY_I64, n_iters, 0, done_blk);
        self.b.copy(TY_PTR, cur, first_ptr);
        self.b.copy(TY_I64, rem, n_iters);
        let step_ty = self.step_ty();
        let op = match (is_float, is_product) {
            (false, false) => OP_ADD,
            (false, true) => OP_MUL,
            (true, false) => OP_FADD,
            (true, true) => OP_FMUL,
        };
        self.goto(head);

        self.b.place(head);
        let val = self.ld(Pl::ptr(cur), rty);
        let next_acc = self.b.bin_new(op, rty, acc, val);
        self.b.copy(rty, acc, next_acc);
        self.b.imm(OP_SUBI, TY_I64, rem, rem, 1);
        self.jmp_eq_imm(TY_I64, rem, 0, done_blk);
        if info.rev {
            self.b.bin(OP_SUB, TY_I64, cur, cur, step_bytes);
        } else {
            self.b.bin(OP_ADD, step_ty, cur, cur, step_bytes);
        }
        self.goto(head);

        self.b.place(done_blk);
        Ok(Some(V::Sc(acc, rty)))
    }

    /// Direct strided pointer loop for `slice.iter().step_by(k).{fold(init, f), for_each(f)}`: zero `first_take` branch
    /// inside loop, zero `StepBy` struct spill, SSA register accumulators!
    pub(super) fn slice_step_by_fold_or_for_each_fast(
        &mut self,
        iter: (V, u32),
        init: Option<(V, u32)>,
        func: (V, u32),
        ret: u32,
    ) -> R<Option<V>> {
        let (iter_v, iter_ty) = iter;
        let (f_v, f_ty) = func;
        let Some(info) = self.peel_slice_iter_step_by(iter_ty)? else { return Ok(None) };
        if self.cx.tkind(f_ty) == tk::CLOSURE {
            let cargs_id = self.cx.ent(f_ty)[2];
            let cargs = self.cx.list(cargs_id);
            if cargs.len() < 3 || cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                return Ok(None);
            }
        }
        let n_args = if init.is_some() { 2 } else { 1 };
        if !self.is_direct_callable_ty(f_ty, n_args, ret)? {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        if let Some((_, init_ty)) = init {
            if init_ty != ret || self.cx.needs_drop(ret) || rtl.l.size > 16 {
                return Ok(None);
            }
        } else if rtl.l.size != 0 {
            return Ok(None);
        }

        let item_ty = if info.by_val {
            info.elem_ty
        } else {
            self.cx.tcx().mk(if info.is_mut { tk::REF_MUT } else { tk::REF }, info.elem_ty, 0)
        };
        let clo_pl = if self.cx.tkind(f_ty) == tk::CLOSURE {
            let ctl = self.tl(f_ty)?;
            Some(self.v_place(f_v, &ctl))
        } else {
            None
        };
        let etl = self.tl(info.elem_ty)?;
        let by_val_sc = if info.by_val { etl.sc.filter(|&sc| sc != TY_I128) } else { None };
        let by_val_tmp_pl = (info.by_val && by_val_sc.is_none()).then(|| self.obj(etl.size, etl.align));

        let itl = self.tl(iter_ty)?;
        let ip = self.v_place(iter_v, &itl);
        let (first_ptr, n_iters, step_bytes) = self.emit_step_by_setup(ip, &info);
        self.consume_built_arg(iter_v);

        enum AccState {
            None,
            Zst,
            Scalar(Slot, u8),
            Mem(Pl),
        }
        let acc_state = match init {
            None => AccState::None,
            Some(_) if rtl.l.size == 0 => AccState::Zst,
            Some((init_v, _)) => match rtl.sc {
                Some(sc) if sc != TY_I128 => {
                    let s = self.b.slot(sc);
                    let iv = self.sc(init_v, sc)?;
                    self.b.copy(sc, s, iv);
                    AccState::Scalar(s, sc)
                }
                _ => {
                    let pl = self.obj(rtl.size, rtl.align);
                    self.consume_built_arg(init_v);
                    self.store_v(pl, init_v, &rtl);
                    AccState::Mem(pl)
                }
            },
        };

        let (head, done_blk) = (self.b.new_block(), self.b.new_block());
        self.jmp_eq_imm(TY_I64, n_iters, 0, done_blk);
        let (cur, rem) = (self.b.slot(TY_PTR), self.b.slot(TY_I64));
        self.b.copy(TY_PTR, cur, first_ptr);
        self.b.copy(TY_I64, rem, n_iters);
        let step_ty = self.step_ty();
        self.goto(head);

        self.b.place(head);
        let elem_ptr = self.tmp(TY_PTR);
        self.b.copy(TY_PTR, elem_ptr, cur);
        let item_v = if !info.by_val {
            V::Sc(elem_ptr, TY_PTR)
        } else if let Some(sc) = by_val_sc {
            V::Sc(self.ld(Pl::ptr(elem_ptr), sc), sc)
        } else {
            let tmp_pl = by_val_tmp_pl.unwrap();
            self.copy(tmp_pl, Pl::ptr(elem_ptr), etl.size);
            self.load_v(tmp_pl, &etl)
        };
        let call_args = match acc_state {
            AccState::None => vec![(item_v, item_ty)],
            AccState::Zst => vec![(V::Zst, ret), (item_v, item_ty)],
            AccState::Scalar(s, sc) => vec![(V::Sc(s, sc), ret), (item_v, item_ty)],
            AccState::Mem(pl) => vec![(self.load_v(pl, &rtl), ret), (item_v, item_ty)],
        };
        let next_v = if let Some(pl) = clo_pl {
            let e = self.cx.ent(f_ty);
            let cargs = self.cx.list(e[2]);
            let key_args = cargs[..cargs.len() - 3].to_vec();
            self.emit_closure_call(e[1], key_args, f_ty, pl, None, call_args, ret)?
        } else {
            let Some(rv) = self.try_invoke_callable_direct(f_v, f_ty, &call_args, ret)? else {
                return Ok(None);
            };
            rv
        };
        match acc_state {
            AccState::None | AccState::Zst => {}
            AccState::Scalar(s, sc) => {
                let ns = self.sc(next_v, sc)?;
                self.b.copy(sc, s, ns);
            }
            AccState::Mem(pl) => {
                self.store_v(pl, next_v, &rtl);
            }
        }
        self.b.imm(OP_SUBI, TY_I64, rem, rem, 1);
        self.jmp_eq_imm(TY_I64, rem, 0, done_blk);
        if info.rev {
            self.b.bin(OP_SUB, TY_I64, cur, cur, step_bytes);
        } else {
            self.b.bin(OP_ADD, step_ty, cur, cur, step_bytes);
        }
        self.goto(head);

        self.b.place(done_blk);
        Ok(Some(match acc_state {
            AccState::None | AccState::Zst => V::Zst,
            AccState::Scalar(s, sc) => V::Sc(s, sc),
            AccState::Mem(pl) => self.load_v(pl, &rtl),
        }))
    }

    pub(super) fn vec_len_fast(&mut self, v: V, ty: u32) -> R<Option<Slot>> {
        if !self.is_thin_ptr_ty(ty)? {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(ty)? else { return Ok(None) };
        let p = self.sc(v, TY_PTR)?;
        Ok(Some(self.ld(Pl::ptr(p).at(base_off + offs.len_off), TY_I64)))
    }

    pub(super) fn slice_get_fast(&mut self, slice: (V, u32), index: (V, u32), ret: u32, checked: bool) -> R<Option<V>> {
        let Some(sl_ty) = self.cx.pointee(slice.1) else { return Ok(None) };
        if self.cx.tkind(sl_ty) != tk::SLICE || self.tl(slice.1)?.l.size != 16 {
            return Ok(None);
        }
        let elem_ty = self.cx.ent(sl_ty)[1];
        let etl = self.tl(elem_ty)?;
        if etl.l.size > u32::MAX as u64 {
            return Ok(None);
        }
        let (idx_tl, rtl) = (self.tl(index.1)?, self.tl(ret)?);
        if checked && !is_niche_some_at_0(&rtl, true) {
            return Ok(None);
        }
        let elem_sz = etl.l.size as u32;
        if self.cx.tkind(index.1) == tk::UINT && idx_tl.l.size == 8 && idx_tl.sc == Some(TY_I64) && is_thin_ptr(&rtl) {
            let (base, len_opt) = self.ptr_parts(slice.0, slice.1)?;
            if checked {
                let Some(len) = len_opt else { return Ok(None) };
                let idx = self.sc(index.0, TY_I64)?;
                let in_b = self.b.cmp_new(OP_ICMP_ULT, TY_I64, idx, len);
                let elem_ptr = if elem_sz == 0 { base } else { self.scaled_ptr_wrapping(base, idx, elem_sz) };
                return Ok(Some(V::Sc(self.mask_ptr_by_bool(elem_ptr, in_b), TY_PTR)));
            }
            if elem_sz == 0 {
                return Ok(Some(V::Sc(base, TY_PTR)));
            }
            let idx = self.sc(index.0, TY_I64)?;
            return Ok(Some(V::Sc(self.scaled_ptr(base, idx, elem_sz), TY_PTR)));
        }
        let range_ret_ok = rtl.l.size == 16
            && if checked {
                matches!(&rtl.l.fields, FieldsShape::Arbitrary { offsets, .. } if offsets.first() == Some(&0))
            } else {
                self.cx.pointee(ret) == Some(sl_ty)
            };
        if self.cx.tkind(index.1) != tk::ADT || !range_ret_ok {
            return Ok(None);
        }
        let idx_e = self.cx.ent(index.1);
        match self.cx.path_str(idx_e[1]) {
            "core::ops::range::Range" if idx_tl.l.size == 16 => {
                let aargs = self.cx.list(idx_e[2]);
                if aargs.len() != 1
                    || self.cx.tkind(aargs[0]) != tk::UINT
                    || !self.tl(aargs[0]).is_ok_and(|tl| tl.l.size == 8)
                {
                    return Ok(None);
                }
                let FieldsShape::Arbitrary { offsets, .. } = &idx_tl.l.fields else { return Ok(None) };
                if offsets.len() != 2 {
                    return Ok(None);
                }
                let (base, len_opt) = self.ptr_parts(slice.0, slice.1)?;
                if checked && len_opt.is_none() {
                    return Ok(None);
                }
                let rp = self.v_place(index.0, &idx_tl);
                let (start, end) = (self.ld(rp.at(offsets[0] as u32), TY_I64), self.ld(rp.at(offsets[1] as u32), TY_I64));
                let mut ptr = if elem_sz == 0 {
                    base
                } else if checked {
                    self.scaled_ptr_wrapping(base, start, elem_sz)
                } else {
                    self.scaled_ptr(base, start, elem_sz)
                };
                if let Some(len) = len_opt.filter(|_| checked) {
                    let ok1 = self.b.cmp_new(OP_ICMP_ULE, TY_I64, start, end);
                    let ok2 = self.b.cmp_new(OP_ICMP_ULE, TY_I64, end, len);
                    let in_b = self.b.bin_new(OP_AND, TY_I8, ok1, ok2);
                    ptr = self.mask_ptr_by_bool(ptr, in_b);
                }
                let new_len = self.b.bin_new(OP_SUB, TY_I64, end, start);
                return Ok(Some(self.fat_v(ptr, new_len)));
            }
            "core::ops::range::RangeTo" if idx_tl.l.size == 8 && idx_tl.sc == Some(TY_I64) => {
                let (base, len_opt) = self.ptr_parts(slice.0, slice.1)?;
                if checked && len_opt.is_none() {
                    return Ok(None);
                }
                let end = self.sc(index.0, TY_I64)?;
                let mut ptr = base;
                if let Some(len) = len_opt.filter(|_| checked) {
                    let in_b = self.b.cmp_new(OP_ICMP_ULE, TY_I64, end, len);
                    ptr = self.mask_ptr_by_bool(ptr, in_b);
                }
                return Ok(Some(self.fat_v(ptr, end)));
            }
            "core::ops::range::RangeFrom" if idx_tl.l.size == 8 && idx_tl.sc == Some(TY_I64) => {
                let (base, Some(len)) = self.ptr_parts(slice.0, slice.1)? else { return Ok(None) };
                let start = self.sc(index.0, TY_I64)?;
                let mut ptr = if elem_sz == 0 {
                    base
                } else if checked {
                    self.scaled_ptr_wrapping(base, start, elem_sz)
                } else {
                    self.scaled_ptr(base, start, elem_sz)
                };
                if checked {
                    let in_b = self.b.cmp_new(OP_ICMP_ULE, TY_I64, start, len);
                    ptr = self.mask_ptr_by_bool(ptr, in_b);
                }
                let new_len = self.b.bin_new(OP_SUB, TY_I64, len, start);
                return Ok(Some(self.fat_v(ptr, new_len)));
            }
            _ => {}
        }
        Ok(None)
    }

    pub(super) fn prim_ref_info(&mut self, ty: u32) -> R<Option<(u8, bool, u8)>> {
        if self.cx.tkind(ty) != tk::REF || !self.is_thin_ptr_ty(ty)? {
            return Ok(None);
        }
        let Some(mut inner) = self.cx.pointee(ty) else { return Ok(None) };
        let mut derefs = 1u8;
        if self.cx.tkind(inner) == tk::REF {
            if !self.is_thin_ptr_ty(inner)? {
                return Ok(None);
            }
            let Some(inner2) = self.cx.pointee(inner) else { return Ok(None) };
            inner = inner2;
            derefs = 2;
        }
        if !matches!(self.cx.tkind(inner), tk::INT | tk::UINT | tk::BOOL | tk::CHAR) {
            return Ok(None);
        }
        let Some((ety, signed)) = self.cx.tint(inner) else { return Ok(None) };
        Ok((ety != TY_I128).then_some((ety, signed, derefs)))
    }

    pub(super) fn load_prim_ref(&mut self, v: V, ety: u8, derefs: u8) -> R<Slot> {
        let mut p = self.sc(v, TY_PTR)?;
        if derefs == 2 {
            p = self.ld(Pl::ptr(p), TY_PTR);
        }
        Ok(self.ld(Pl::ptr(p), ety))
    }
}

pub(crate) struct VecOffs {
    pub(crate) buf_off: u32,
    pub(crate) buf_ty: u32,
    pub(crate) ptr_off: u32,
    pub(crate) cap_off: u32,
    pub(crate) len_off: u32,
    pub(crate) elem_ty: u32,
    pub(crate) elem_sz: u64,
}

#[derive(Clone, Copy)]
pub(crate) enum SliceBoundOp {
    Rev,
    Skip(u32),
    Take(u32),
}

struct SliceIterMapInfo {
    ptr_off: u32,
    end_off: u32,
    elem_ty: u32,
    elem_sz: u32,
    is_mut: bool,
    rev: bool,
    by_val: bool,
    map: Option<(u32, u32)>,
    bound_ops: Vec<SliceBoundOp>,
}

struct SliceIterFilterInfo {
    ptr_off: u32,
    end_off: u32,
    elem_ty: u32,
    elem_sz: u32,
    is_mut: bool,
    rev: bool,
    by_val: bool,
    pred_off: u32,
    pred_ty: u32,
    bound_ops: Vec<SliceBoundOp>,
}

pub(crate) struct ChunksExactOffs {
    pub(crate) v_off: u32,
    pub(crate) rem_off: u32,
    pub(crate) cs_off: u32,
    pub(crate) slice_ref_ty: u32,
    pub(crate) elem_sz: u32,
    pub(crate) is_rev: bool,
}

pub(crate) struct SliceStepByInfo {
    pub(crate) ptr_off: u32,
    pub(crate) end_off: u32,
    pub(crate) elem_ty: u32,
    pub(crate) elem_sz: u32,
    pub(crate) is_mut: bool,
    pub(crate) rev: bool,
    pub(crate) by_val: bool,
    pub(crate) smo_off: u32,
    pub(crate) ft_off: u32,
    pub(crate) bound_ops: Vec<SliceBoundOp>,
}

struct RangeIterMapInfo {
    start_off: u32,
    end_off: u32,
    elem_ty: u32,
    ety: u8,
    signed: bool,
    map: Option<(u32, u32)>,
}

pub(crate) struct VecDrainOffs {
    pub(crate) tail_start_off: u32,
    pub(crate) tail_len_off: u32,
    pub(crate) iter_ptr_off: u32,
    pub(crate) iter_end_off: u32,
    pub(crate) vec_off: u32,
    pub(crate) vec_ptr_off: u32,
    pub(crate) vec_len_off: u32,
    pub(crate) elem_ty: u32,
    pub(crate) elem_sz: u32,
}

#[inline]
pub(super) fn is_thin_ptr(tl: &crate::ty::TL) -> bool {
    tl.l.size == 8 && tl.sc == Some(TY_PTR)
}

#[inline]
pub(super) fn is_niche_some_at_0(tl: &crate::ty::TL, zero_niche_only: bool) -> bool {
    matches!(
        &tl.l.variants,
        Variants::Multiple {
            tag_encoding: TagEncoding::Niche { untagged_variant: 1, niche_variants, niche_start },
            variants,
            ..
        } if variants.len() == 2
            && variants[1].field_offsets.first() == Some(&0)
            && (!zero_niche_only || (*niche_variants == (0, 0) && *niche_start == 0))
    )
}

/// For a 2-variant scalar enum (`<= 8 B`, non-float) whose `untagged_var` payload lives unshifted at offset 0 and
/// whose sole niche variant `niche_var` (ZST) is encoded by a single full-width niche value `niche_start` at offset 0,
/// returns `Some((scalar_ir_ty, niche_start_u64))`.
/// - `Option<T>`: `untagged_var = 1` (`Some`), `niche_var = 0` (`None`).
/// - `Result<T, ZstErr>` (e.g. `Result<Ty<'tcx>, ErrorGuaranteed>`, `Result<&T, ()>`): `untagged_var = 0` (`Ok`),
///   `niche_var = 1` (`Err`).
#[inline]
pub(crate) fn niche_untagged_scalar(tl: &crate::ty::TL, untagged_var: usize, niche_var: usize) -> Option<(u8, u64)> {
    let sc = tl.sc?;
    if !matches!(sc, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR) {
        return None;
    }
    let tag_at_0 = match &tl.l.fields {
        FieldsShape::Arbitrary { offsets, .. } => offsets.first().copied().unwrap_or(0) == 0,
        _ => true,
    };
    if !tag_at_0 {
        return None;
    }
    match &tl.l.variants {
        Variants::Multiple {
            tag,
            tag_encoding: TagEncoding::Niche { untagged_variant, niche_variants, niche_start },
            variants,
        } if variants.len() == 2
            && *untagged_variant == untagged_var
            && *niche_variants == (niche_var, niche_var)
            && variants[niche_var].size == 0
            && variants[untagged_var].field_offsets.first() == Some(&0)
            && tag.size() == tl.l.size
            && *niche_start <= u64::MAX as u128 =>
        {
            Some((sc, *niche_start as u64))
        }
        _ => None,
    }
}

/// Specialization of [`niche_untagged_scalar`] for `Option<T>` (`Some` = 1, `None` = 0).
#[inline]
pub(crate) fn niche_none_scalar(tl: &crate::ty::TL) -> Option<(u8, u64)> {
    niche_untagged_scalar(tl, 1, 0)
}

/// Specialization of [`niche_untagged_scalar`] for `Result<T, ZstErr>` (`Ok` = 0, `Err` = 1).
#[inline]
pub(crate) fn niche_err_scalar(tl: &crate::ty::TL) -> Option<(u8, u64)> {
    niche_untagged_scalar(tl, 0, 1)
}

/// Scalar encoding of `core::ops::control_flow::ControlFlow<B, C>` (`Continue` = variant 0, `Break` = variant 1):
/// - `ContinueNiche`: `Continue(Zst)` is encoded as `cont_val`, `Break(B)` is the untagged scalar (e.g. `ControlFlow<&T>`).
/// - `BreakNiche`: `Continue(C)` is the untagged scalar, `Break(Zst)` is encoded as `brk_val` (e.g. `ControlFlow<(), &T>`).
/// - `UnitBool`: `ControlFlow<Zst, Zst>` (`TY_I8` `{0, 1}` with `Continue = 0`, `Break = 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ControlFlowScalar {
    ContinueNiche { ty: u8, cont_val: u64 },
    BreakNiche { ty: u8, brk_val: u64 },
    UnitBool,
}

/// Returns whether `tl` is a 2-variant ZST-payload direct-tagged `{0, 1}` `TY_I8` enum (`Option<()>`, `ControlFlow<(), ()>`).
#[inline]
pub(crate) fn is_unit_bool_enum(tl: &crate::ty::TL) -> bool {
    tl.size == 1
        && tl.sc == Some(TY_I8)
        && crate::nonnull::is_bool01_scalar(tl)
        && matches!(
            &tl.l.variants,
            Variants::Multiple { tag_encoding: TagEncoding::Direct, variants, .. }
                if variants.len() == 2 && variants[0].size == 0 && variants[1].size == 0
        )
}

/// Classifies scalar `ControlFlow<B, C>` layouts for zero-spill `?`, `is_break`, `is_continue`, `break_value`, `continue_value`.
#[inline]
pub(crate) fn control_flow_scalar(tl: &crate::ty::TL) -> Option<ControlFlowScalar> {
    if let Some((ty, cont_val)) = niche_untagged_scalar(tl, 1, 0) {
        return Some(ControlFlowScalar::ContinueNiche { ty, cont_val });
    }
    if let Some((ty, brk_val)) = niche_untagged_scalar(tl, 0, 1) {
        return Some(ControlFlowScalar::BreakNiche { ty, brk_val });
    }
    if is_unit_bool_enum(tl) {
        return Some(ControlFlowScalar::UnitBool);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::niche_none_scalar;
    use crate::ty::TL;
    use concorde_codegen::opcodes::{TY_F64, TY_I8, TY_I32, TY_I64, TY_PTR};
    use concorde_layout::abi::{Integer, Primitive, Scalar, WrappingRange};
    use concorde_layout::data::{BackendRepr, FieldsShape, Layout, TagEncoding, VariantLayout, Variants};
    use std::sync::Arc;

    fn mk_niche_opt_tl(
        sc: Option<u8>,
        size: u64,
        tag_prim: Primitive,
        niche_start: u128,
        niche_variants: (usize, usize),
        some_field_off: u64,
    ) -> TL {
        let tag = Scalar::Initialized { value: tag_prim, valid_range: WrappingRange { start: 0, end: u128::MAX } };
        let mut l = Layout::scalar(tag);
        l.size = size;
        l.align = size.clamp(1, 8);
        l.fields = FieldsShape::Arbitrary { offsets: vec![0], in_memory_order: vec![0] };
        l.variants = Variants::Multiple {
            tag,
            tag_encoding: TagEncoding::Niche { untagged_variant: 1, niche_variants, niche_start },
            variants: vec![
                VariantLayout {
                    size: 0,
                    backend_repr: BackendRepr::Memory { sized: true },
                    field_offsets: vec![],
                    fields_in_memory_order: vec![],
                    largest_niche: None,
                    uninhabited: false,
                },
                VariantLayout {
                    size,
                    backend_repr: BackendRepr::Scalar(tag),
                    field_offsets: vec![some_field_off],
                    fields_in_memory_order: vec![0],
                    largest_niche: None,
                    uninhabited: false,
                },
            ],
        };
        TL { ty: 0, l: Arc::new(l), sc, size: size as u32, align: size.clamp(1, 8) as u32 }
    }

    #[test]
    fn wave117_niche_none_scalar_classifies_option_layouts_and_rejects_invalid() {
        // `Option<&T>`: 8B `TY_PTR` with `None` encoded as `0` and `Some` payload at offset 0.
        let opt_ref = mk_niche_opt_tl(Some(TY_PTR), 8, Primitive::Pointer, 0, (0, 0), 0);
        assert_eq!(niche_none_scalar(&opt_ref), Some((TY_PTR, 0)));

        // `Option<bool>`: 1B `TY_I8` with `None` encoded as `2`.
        let opt_bool = mk_niche_opt_tl(Some(TY_I8), 1, Primitive::Int(Integer::I8, false), 2, (0, 0), 0);
        assert_eq!(niche_none_scalar(&opt_bool), Some((TY_I8, 2)));

        // `Option<NonZero<u32>>`: 4B `TY_I32` with `None` encoded as `0`.
        let opt_nz32 = mk_niche_opt_tl(Some(TY_I32), 4, Primitive::Int(Integer::I32, false), 0, (0, 0), 0);
        assert_eq!(niche_none_scalar(&opt_nz32), Some((TY_I32, 0)));

        // Reject float scalars, memory-only (16B tagged `Option<u64>`), multi-niche enums, and non-zero payload offset.
        let opt_f64 = mk_niche_opt_tl(Some(TY_F64), 8, Primitive::Int(Integer::I64, false), 0, (0, 0), 0);
        assert_eq!(niche_none_scalar(&opt_f64), None);

        let mut opt_tagged = mk_niche_opt_tl(None, 16, Primitive::Int(Integer::I8, false), 0, (0, 0), 8);
        Arc::make_mut(&mut opt_tagged.l).backend_repr = BackendRepr::Memory { sized: true };
        assert_eq!(niche_none_scalar(&opt_tagged), None);

        let multi_niche = mk_niche_opt_tl(Some(TY_I8), 1, Primitive::Int(Integer::I8, false), 2, (0, 2), 0);
        assert_eq!(niche_none_scalar(&multi_niche), None);

        let shifted_payload = mk_niche_opt_tl(Some(TY_I64), 8, Primitive::Int(Integer::I64, false), 0, (0, 0), 4);
        assert_eq!(niche_none_scalar(&shifted_payload), None);
    }

    #[test]
    fn wave118_niche_err_scalar_classifies_result_zst_err_and_rejects_non_zst_or_option() {
        use super::niche_err_scalar;

        let mk_res = |sc: Option<u8>, size: u64, prim: Primitive, ns: u128, err_sz: u64| -> TL {
            let tag = Scalar::Initialized { value: prim, valid_range: WrappingRange { start: 0, end: u128::MAX } };
            let mut l = Layout::scalar(tag);
            l.size = size;
            l.align = size.clamp(1, 8);
            l.fields = FieldsShape::Arbitrary { offsets: vec![0], in_memory_order: vec![0] };
            l.variants = Variants::Multiple {
                tag,
                tag_encoding: TagEncoding::Niche { untagged_variant: 0, niche_variants: (1, 1), niche_start: ns },
                variants: vec![
                    VariantLayout {
                        size,
                        backend_repr: BackendRepr::Scalar(tag),
                        field_offsets: vec![0],
                        fields_in_memory_order: vec![0],
                        largest_niche: None,
                        uninhabited: false,
                    },
                    VariantLayout {
                        size: err_sz,
                        backend_repr: BackendRepr::Memory { sized: true },
                        field_offsets: vec![],
                        fields_in_memory_order: vec![],
                        largest_niche: None,
                        uninhabited: false,
                    },
                ],
            };
            TL { ty: 0, l: Arc::new(l), sc, size: size as u32, align: size.clamp(1, 8) as u32 }
        };

        // `Result<Ty<'tcx>, ErrorGuaranteed>` / `Result<&T, ()>`: 8B `TY_PTR` with `Ok` = 0, `Err` = 1 (`niche_start = 0`).
        let res_ref = mk_res(Some(TY_PTR), 8, Primitive::Pointer, 0, 0);
        assert_eq!(niche_err_scalar(&res_ref), Some((TY_PTR, 0)));
        assert_eq!(niche_none_scalar(&res_ref), None, "Result layout must never match Option niche_none_scalar");

        // `Result<bool, ErrorGuaranteed>`: 1B `TY_I8` with `Err` = `2`.
        let res_bool = mk_res(Some(TY_I8), 1, Primitive::Int(Integer::I8, false), 2, 0);
        assert_eq!(niche_err_scalar(&res_bool), Some((TY_I8, 2)));

        // Reject non-ZST `Err` payload (e.g. `err_sz = 1`) and `Option` (`untagged_variant = 1`).
        let non_zst_err = mk_res(Some(TY_PTR), 8, Primitive::Pointer, 0, 1);
        assert_eq!(niche_err_scalar(&non_zst_err), None);
        let opt_ref = mk_niche_opt_tl(Some(TY_PTR), 8, Primitive::Pointer, 0, (0, 0), 0);
        assert_eq!(niche_err_scalar(&opt_ref), None);
    }

    #[test]
    fn wave119_control_flow_scalar_classifies_continue_niche_break_niche_and_unit_bool() {
        use super::{ControlFlowScalar, control_flow_scalar};

        // `ControlFlow<&T, ()>`: `Continue(())` = niche 0, `Break(&T)` = untagged `TY_PTR`.
        let cf_brk_ref = mk_niche_opt_tl(Some(TY_PTR), 8, Primitive::Pointer, 0, (0, 0), 0);
        assert_eq!(control_flow_scalar(&cf_brk_ref), Some(ControlFlowScalar::ContinueNiche { ty: TY_PTR, cont_val: 0 }));

        // `ControlFlow<(), &T>`: `Continue(&T)` = untagged `TY_PTR` (variant 0), `Break(())` = niche 0 (variant 1).
        let tag = Scalar::Initialized {
            value: Primitive::Pointer,
            valid_range: WrappingRange { start: 0, end: u128::MAX },
        };
        let mut l = Layout::scalar(tag);
        l.size = 8;
        l.align = 8;
        l.fields = FieldsShape::Arbitrary { offsets: vec![0], in_memory_order: vec![0] };
        l.variants = Variants::Multiple {
            tag,
            tag_encoding: TagEncoding::Niche { untagged_variant: 0, niche_variants: (1, 1), niche_start: 0 },
            variants: vec![
                VariantLayout {
                    size: 8,
                    backend_repr: BackendRepr::Scalar(tag),
                    field_offsets: vec![0],
                    fields_in_memory_order: vec![0],
                    largest_niche: None,
                    uninhabited: false,
                },
                VariantLayout {
                    size: 0,
                    backend_repr: BackendRepr::Memory { sized: true },
                    field_offsets: vec![],
                    fields_in_memory_order: vec![],
                    largest_niche: None,
                    uninhabited: false,
                },
            ],
        };
        let cf_cont_ref = TL { ty: 0, l: Arc::new(l), sc: Some(TY_PTR), size: 8, align: 8 };
        assert_eq!(control_flow_scalar(&cf_cont_ref), Some(ControlFlowScalar::BreakNiche { ty: TY_PTR, brk_val: 0 }));

        // `ControlFlow<(), ()>`: 1B Direct `{0, 1}` -> `UnitBool`.
        let btag = Scalar::Initialized {
            value: Primitive::Int(Integer::I8, false),
            valid_range: WrappingRange { start: 0, end: 1 },
        };
        let mut bl = Layout::scalar(btag);
        bl.size = 1;
        bl.align = 1;
        bl.fields = FieldsShape::Arbitrary { offsets: vec![0], in_memory_order: vec![0] };
        bl.variants = Variants::Multiple {
            tag: btag,
            tag_encoding: TagEncoding::Direct,
            variants: vec![
                VariantLayout {
                    size: 0,
                    backend_repr: BackendRepr::Memory { sized: true },
                    field_offsets: vec![],
                    fields_in_memory_order: vec![],
                    largest_niche: None,
                    uninhabited: false,
                },
                VariantLayout {
                    size: 0,
                    backend_repr: BackendRepr::Memory { sized: true },
                    field_offsets: vec![],
                    fields_in_memory_order: vec![],
                    largest_niche: None,
                    uninhabited: false,
                },
            ],
        };
        let cf_unit = TL { ty: 0, l: Arc::new(bl), sc: Some(TY_I8), size: 1, align: 1 };
        assert_eq!(control_flow_scalar(&cf_unit), Some(ControlFlowScalar::UnitBool));
    }
}
