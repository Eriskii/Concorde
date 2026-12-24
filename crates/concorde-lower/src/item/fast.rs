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
    pub(super) fn consume_built_arg(&mut self, v: V) -> bool {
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

    /// Branchless `if bit64 != 0 { ptr } else { null }` via `ptr & -bit64`.
    pub(super) fn mask_ptr_by_bit64(&mut self, ptr: Slot, bit64: Slot) -> Slot {
        let mask = self.tmp(TY_I64);
        self.b.op(OP_NEG, TY_I64, 0, mask, bit64, 0);
        let out = self.tmp(TY_PTR);
        self.b.bin(OP_AND, TY_I64, out, ptr, mask);
        out
    }

    pub(super) fn mask_ptr_by_bool(&mut self, ptr: Slot, bit8: Slot) -> Slot {
        let b64 = self.zext64(bit8, TY_I8);
        self.mask_ptr_by_bit64(ptr, b64)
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

    pub(super) fn is_adt_path(&mut self, ty: u32, path: &str) -> bool {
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

    /// Dynamically verifies `core::slice::iter::{Iter, IterMut}`'s `(ptr, end_or_len, _marker)` layout from `AdtTable`,
    /// returning `(ptr_off, end_off, elem_ty, elem_sz)` strictly for non-ZST `T` (`elem_sz > 0`).
    pub(super) fn slice_iter_layout(&mut self, iter_ty: u32) -> R<Option<(u32, u32, u32, u32)>> {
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
        Ok(Some(V::Sc(self.mask_ptr_by_bit64(out_ptr, has64), TY_PTR)))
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
            ptr_off: buf_off + inner_off + raw_ptr_off,
            cap_off: buf_off + inner_off + raw_cap_off,
            len_off,
            elem_ty,
            elem_sz,
        }))
    }

    /// Resolves `(base_off, VecOffs)` for `&Vec<T, A>`, `&mut Vec<T, A>`, `&String`, or `&mut String`.
    pub(super) fn vec_or_string_offs(&mut self, ref_ty: u32) -> R<Option<(u32, VecOffs)>> {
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
        self.callee_nounwind = self.unwinds && self.cx.cannot_unwind(def);
        self.emit_call(crate::call::Target::Direct(f), &call_vals, ret)
    }

    /// Inline fast path for `Vec::<T>::push` (`!needs_drop`, non-ZST `size <= 16`) and ASCII `String::push`,
    /// falling back to the real `def` on reallocation / non-ASCII so growth, OOM, and panic frames stay exact.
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
        if !is_string_char
            && (t1 != offs.elem_ty
                || offs.elem_sz == 0
                || offs.elem_sz > 16
                || self.cx.needs_drop(offs.elem_ty))
        {
            return Ok(None);
        }
        let vp = Pl::ptr(self.sc(v0, TY_PTR)?);
        let (len, cap) = (self.ld(vp.at(base_off + offs.len_off), TY_I64), self.ld(vp.at(base_off + offs.cap_off), TY_I64));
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

    /// Inline fast path for `Vec::<u8>::extend_from_slice` and `String::push_str` when `cap - len >= slice.len()`.
    pub(super) fn vec_or_string_extend_bytes_fast(&mut self, def: u32, args: &[u32], vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let ((v0, t0), (v1, t1)) = (vals[0], vals[1]);
        if self.tl(ret)?.l.size != 0 || !self.is_thin_ptr_ty(t0)? || self.tl(t1)?.l.size != 16 {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        if offs.elem_sz != 1 || self.cx.tkind(offs.elem_ty) != tk::UINT {
            return Ok(None);
        }
        let Some(p1) = self.cx.pointee(t1) else { return Ok(None) };
        match self.cx.tkind(p1) {
            tk::STR => {}
            tk::SLICE if self.cx.ent(p1)[1] == offs.elem_ty => {}
            _ => return Ok(None),
        }
        let (src, Some(add_len)) = self.ptr_parts(v1, t1)? else { return Ok(None) };
        let vp = Pl::ptr(self.sc(v0, TY_PTR)?);
        let (len, cap) = (self.ld(vp.at(base_off + offs.len_off), TY_I64), self.ld(vp.at(base_off + offs.cap_off), TY_I64));
        let avail = self.b.bin_new(OP_SUB, TY_I64, cap, len);
        let (slow, done) = (self.b.new_block(), self.b.new_block());
        self.b.jmp_cmp(OP_JMP_ULT, TY_I64, avail, add_len, slow);
        let zero = self.konst(TY_I64, 0);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, add_len, zero, done);
        let ptr = self.ld(vp.at(base_off + offs.ptr_off), TY_PTR);
        let (dst, ty) = (self.tmp(TY_PTR), self.step_ty());
        self.b.bin(OP_ADD, ty, dst, ptr, len);
        let imp = self.import_c("memcpy");
        self.b.call_ext(imp, &[(TY_PTR, dst), (TY_PTR, src), (TY_I64, add_len)], None);
        let new_len = self.b.bin_new(OP_ADD, TY_I64, len, add_len);
        self.st(vp.at(base_off + offs.len_off), TY_I64, new_len);
        self.goto(done);
        self.b.place(slow);
        let _ = self.emit_direct_item_call(def, args, vals, ret)?;
        self.goto(done);
        self.b.place(done);
        Ok(Some(V::Zst))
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
                let elem_ptr = if elem_sz == 0 { base } else { self.scaled_ptr(base, idx, elem_sz) };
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
                let mut ptr = if elem_sz == 0 { base } else { self.scaled_ptr(base, start, elem_sz) };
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
                let mut ptr = if elem_sz == 0 { base } else { self.scaled_ptr(base, start, elem_sz) };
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

pub(super) struct VecOffs {
    pub(super) ptr_off: u32,
    pub(super) cap_off: u32,
    pub(super) len_off: u32,
    pub(super) elem_ty: u32,
    pub(super) elem_sz: u64,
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
