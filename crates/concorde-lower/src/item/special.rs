//! Fast-path lowering dispatch for common `core`/`alloc` library items (`Fx::special_item`).

use crate::R;
use crate::expr::V;
use crate::fx::{Fx, Pl};
use concorde_codegen::opcodes::*;
use concorde_layout::data::Variants;
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;

use super::fast::{is_niche_some_at_0, is_thin_ptr};

impl Fx<'_, '_, '_> {
    /// Calls lowered in place. `core::mem::zeroed::<T>()` (`#[inline(always)]`: `MaybeUninit::zeroed().assume_init()`)
    /// zeroes the result's place (`sret_dst` when the caller gives one): unoptimized, the call holds two copies of
    /// the value on the stack (`init-large-type`, a `[u8; 1 << 20]` in a thread of 2 MiB; `vec![zeroed::<[u8; N]>()]`
    /// on a smaller stack than the array). Its body's `assert_zero_valid::<T>()` runs first, as there (`init_check`:
    /// rustc's panic for a type zeroes do not make valid, `mem::zeroed::<&i32>()`).
    pub fn special_item(&mut self, def: u32, args: &[u32], vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        if self.in_coro() {
            return Ok(None);
        }
        if vals.is_empty() && args.len() == 1 {
            let zeroed = *self.cx.zeroed_def.get_or_insert_with(|| {
                let d = self.cx.f.def("core::mem::zeroed");
                d.filter(|&d| self.cx.w.kind(d) == dk::FN)
            });
            if Some(def) == zeroed {
                self.init_check("assert_zero_valid", ret)?;
                let tl = self.tl(ret)?;
                if tl.size == 0 {
                    return Ok(Some(V::Zst));
                }
                let p = match self.sret_dst {
                    Some((t, d)) if t == ret => {
                        self.sret_dst = None;
                        d
                    }
                    _ => self.obj(tl.size, tl.align),
                };
                self.zero(p, tl.size);
                return Ok(Some(self.load_v(p, &tl)));
            }
            if !self.cx.ceval.mode && self.cx.in_core_or_alloc(def) && self.cx.opt_policy().inline_max_depth > 0 {
                let name = self.cx.name_str(def);
                if matches!(name, "size_of" | "align_of") {
                    let path = self.cx.path_str(def);
                    if (path == "core::mem::size_of" || path == "core::mem::align_of")
                        && self.tl(ret)?.sc == Some(TY_I64)
                    {
                        if let Ok(etl) = self.tl(args[0]) {
                            // Use 64-bit `etl.l.size` (arrays >= 4 GiB like `[u8; 1 << 33]` overflow `u32` `TL::size`).
                            let v = if name == "size_of" { etl.l.size } else { etl.align.max(1) as u64 };
                            return Ok(Some(V::Sc(self.konst(TY_I64, v), TY_I64)));
                        }
                    }
                } else if name == "needs_drop"
                    && self.cx.path_str(def) == "core::mem::needs_drop"
                    && self.tl(ret)?.sc == Some(TY_I8)
                {
                    let nd = self.cx.needs_drop(args[0]);
                    return Ok(Some(V::Sc(self.konst(TY_I8, nd as u64), TY_I8)));
                }
            }
            return Ok(None);
        }
        // Depth-independent 0-block fast paths for zero-panic transparent `core` primitives (`NonNull`, `slice`,
        // `str`, `ptr::{metadata, read}`, `Borrow`, `IntoIterator`, `ManuallyDrop`, `MaybeUninit`, `From<narrow>`,
        // scalar `Clone`, `Option::unwrap_unchecked`, branchless primitive `Ord::cmp`/`PartialEq`/`PartialOrd`/
        // `min`/`max`, and `SliceIndex::get_unchecked(_mut)`): eliminates `bl` calls and `OP_FRAMEADDR` poisoning
        // inside deeply inlined iterators (`BTreeMap`, `regex`, `slice::Iter`, `hashbrown`, `indexmap`).
        if self.cx.ceval.mode
            || !self.cx.in_core_or_alloc(def)
            || self.cx.opt_policy().inline_max_depth == 0
        {
            return Ok(None);
        }
        let name = self.cx.name_str(def);
        if vals.len() == 1 {
            let (v0, t0) = vals[0];
            let path = self.cx.path_str(def);
            match name {
                "as_ptr" | "as_mut_ptr" => {
                    if name == "as_ptr" && path.starts_with("core::ptr::non_null::") {
                        return self.fast_transparent_id(v0, t0, ret);
                    }
                    if path.starts_with("core::mem::maybe_uninit::") {
                        return self.fast_ptr_id(v0, t0, ret, false);
                    }
                    if (path.starts_with("core::slice::") && self.is_pointee_kind(t0, tk::SLICE))
                        || (name == "as_ptr" && path.starts_with("core::str::") && self.is_pointee_kind(t0, tk::STR))
                    {
                        if self.tl(t0)?.l.size == 16 && self.is_thin_ptr_ty(ret)? {
                            return Ok(Some(V::Sc(self.ptr_parts(v0, t0)?.0, TY_PTR)));
                        }
                    }
                    if (path.starts_with("alloc::vec::") || path.starts_with("alloc::string::"))
                        && self.is_thin_ptr_ty(t0)?
                        && self.is_thin_ptr_ty(ret)?
                        && let Some((base_off, offs)) = self.vec_or_string_offs(t0)?
                    {
                        let vp = self.sc(v0, TY_PTR)?;
                        return Ok(Some(V::Sc(self.ld(Pl::ptr(vp).at(base_off + offs.ptr_off), TY_PTR), TY_PTR)));
                    }
                }
                "as_ref" | "as_mut" => {
                    if path.starts_with("core::ptr::non_null::")
                        && self.is_thin_ptr_ty(t0)?
                        && self.is_thin_ptr_ty(ret)?
                        && self.cx.pointee(t0).is_some_and(|pt| self.tl(pt).is_ok_and(|ptl| ptl.l.size == 8))
                    {
                        let p = self.sc(v0, TY_PTR)?;
                        return Ok(Some(V::Sc(self.ld(Pl::ptr(p), TY_PTR), TY_PTR)));
                    } else if path.starts_with("core::pin::") {
                        if let Some(v) = self.pin_as_ref_mut_fast(v0, t0, ret)? {
                            return Ok(Some(v));
                        }
                    } else if path.starts_with("core::option::")
                        && let rtl = self.tl(ret)?
                        && self.is_thin_ptr_ty(t0)?
                        && is_thin_ptr(&rtl)
                        && is_niche_some_at_0(&rtl, true)
                        && let Some(opt_ty) = self.cx.pointee(t0)
                        && let opt_tl = self.tl(opt_ty)?
                        && matches!(&opt_tl.l.variants, Variants::Multiple { .. })
                    {
                        let p = self.sc(v0, TY_PTR)?;
                        let vi = self.variant_index(Pl::ptr(p), opt_ty)?;
                        let off = self.field_off(&opt_tl, 1, 0)?;
                        let payload_ptr = if off == 0 {
                            p
                        } else {
                            let (d, ty) = (self.tmp(TY_PTR), self.step_ty());
                            self.b.imm(OP_ADDI, ty, d, p, off);
                            d
                        };
                        return Ok(Some(V::Sc(self.mask_ptr_by_bit64(payload_ptr, vi), TY_PTR)));
                    }
                }
                "cast"
                    if path.starts_with("core::ptr::non_null::")
                        || path.starts_with("core::ptr::const_ptr::")
                        || path.starts_with("core::ptr::mut_ptr::") =>
                {
                    return self.fast_ptr_id(v0, t0, ret, false);
                }
                "cast_const" | "cast_mut"
                    if path.starts_with("core::ptr::const_ptr::") || path.starts_with("core::ptr::mut_ptr::") =>
                {
                    return self.fast_ptr_id(v0, t0, ret, true);
                }
                "is_null"
                    if (path.starts_with("core::ptr::const_ptr::") || path.starts_with("core::ptr::mut_ptr::"))
                        && self.is_thin_ptr_ty(t0)?
                        && self.tl(ret)?.sc == Some(TY_I8) =>
                {
                    let p = self.sc(v0, TY_PTR)?;
                    let z = self.konst(TY_I64, 0);
                    return Ok(Some(V::Sc(self.b.cmp_new(OP_ICMP_EQ, TY_I64, p, z), TY_I8)));
                }
                "addr"
                    if (path.starts_with("core::ptr::const_ptr::") || path.starts_with("core::ptr::mut_ptr::"))
                        && self.is_thin_ptr_ty(t0)?
                        && self.tl(ret)?.sc == Some(TY_I64) =>
                {
                    return Ok(Some(V::Sc(self.sc(v0, TY_PTR)?, TY_I64)));
                }
                "from_ref" | "from_mut"
                    if path.starts_with("core::ptr::non_null::")
                        || path == "core::ptr::from_ref"
                        || path == "core::ptr::from_mut" =>
                {
                    return self.fast_transparent_id(v0, t0, ret);
                }
                "without_provenance" | "without_provenance_mut"
                    if path == "core::ptr::without_provenance"
                        || path == "core::ptr::without_provenance_mut"
                        || (name == "without_provenance" && path.starts_with("core::ptr::non_null::")) =>
                {
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if vtl.l.size == 8 && vtl.sc == Some(TY_I64) && is_thin_ptr(&rtl) {
                        return Ok(Some(V::Sc(self.sc(v0, TY_I64)?, TY_PTR)));
                    }
                }
                "new_unchecked" if path.starts_with("core::ptr::non_null::") || path.starts_with("core::pin::") => {
                    return self.fast_transparent_id(v0, t0, ret);
                }
                "into_inner_unchecked" | "get_ref" | "get_mut" | "get_unchecked_mut" if path.starts_with("core::pin::") => {
                    return self.fast_transparent_id(v0, t0, ret);
                }
                "deref" | "deref_mut" => {
                    if path.starts_with("core::mem::manually_drop::") {
                        return self.fast_ptr_id(v0, t0, ret, true);
                    }
                    if path.starts_with("alloc::vec::") || path.starts_with("alloc::string::") {
                        return self.vec_or_string_fat_slice(v0, t0, ret);
                    }
                }
                "as_slice" | "as_mut_slice" | "as_str"
                    if path.starts_with("alloc::vec::") || path.starts_with("alloc::string::") =>
                {
                    return self.vec_or_string_fat_slice(v0, t0, ret);
                }
                "capacity"
                    if (path.starts_with("alloc::vec::") || path.starts_with("alloc::string::"))
                        && self.is_thin_ptr_ty(t0)?
                        && self.tl(ret)?.sc == Some(TY_I64)
                        && let Some((base_off, offs)) = self.vec_or_string_offs(t0)?
                        && offs.elem_sz > 0 =>
                {
                    let vp = self.sc(v0, TY_PTR)?;
                    return Ok(Some(V::Sc(self.ld(Pl::ptr(vp).at(base_off + offs.cap_off), TY_I64), TY_I64)));
                }
                "borrow" | "borrow_mut" if t0 == ret && path.starts_with("core::borrow::") => {
                    return self.fast_ptr_id(v0, t0, ret, true);
                }
                "assume_init_ref" | "assume_init_mut" if path.starts_with("core::mem::maybe_uninit::") => {
                    return self.fast_ptr_id(v0, t0, ret, true);
                }
                "len" | "is_empty" => {
                    let is_empty = name == "is_empty";
                    let rtl = self.tl(ret)?;
                    let ret_ok = if is_empty { rtl.l.size == 1 && rtl.sc == Some(TY_I8) } else { rtl.l.size == 8 && rtl.sc == Some(TY_I64) };
                    if ret_ok {
                        let len_slot = if (path.starts_with("core::slice::") && self.is_pointee_kind(t0, tk::SLICE))
                            || (path.starts_with("core::str::") && self.is_pointee_kind(t0, tk::STR))
                        {
                            (self.tl(t0)?.l.size == 16).then(|| self.ptr_parts(v0, t0).map(|(_, m)| m)).transpose()?.flatten()
                        } else if path.starts_with("alloc::vec::") || path.starts_with("alloc::string::") {
                            self.vec_len_fast(v0, t0)?
                        } else {
                            None
                        };
                        if let Some(len) = len_slot {
                            return Ok(Some(if is_empty {
                                let z = self.konst(TY_I64, 0);
                                V::Sc(self.b.cmp_new(OP_ICMP_EQ, TY_I64, len, z), TY_I8)
                            } else {
                                V::Sc(len, TY_I64)
                            }));
                        }
                    }
                }
                "as_bytes" | "from_utf8_unchecked" => {
                    if name == "as_bytes" && path.starts_with("alloc::string::") {
                        return self.vec_or_string_fat_slice(v0, t0, ret);
                    }
                    let ok = if name == "as_bytes" {
                        path.starts_with("core::str::") && self.is_pointee_kind(t0, tk::STR) && self.is_pointee_kind(ret, tk::SLICE)
                    } else {
                        path == "core::str::converts::from_utf8_unchecked"
                            && self.is_pointee_kind(t0, tk::SLICE)
                            && self.is_pointee_kind(ret, tk::STR)
                    };
                    if ok && self.tl(t0)?.l.size == 16 && self.tl(ret)?.l.size == 16 && let (d, Some(m)) = self.ptr_parts(v0, t0)? {
                        return Ok(Some(self.fat_v(d, m)));
                    }
                }
                "to_le" | "from_le" if t0 == ret && path.starts_with("core::num::") => {
                    // All Concorde targets (`aarch64-*`, `x86_64-*`) are little-endian: 0-op identity.
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if vtl.size == rtl.size && vtl.sc == rtl.sc && let Some(ty) = vtl.sc {
                        return Ok(Some(V::Sc(self.sc(v0, ty)?, ty)));
                    }
                }
                "to_be" | "from_be" | "swap_bytes"
                    if t0 == ret
                        && path.starts_with("core::num::")
                        && matches!(self.cx.tkind(t0), tk::INT | tk::UINT)
                        && let Some((ty, _)) = self.cx.tint(t0) =>
                {
                    let s = self.sc(v0, ty)?;
                    return Ok(Some(V::Sc(self.bswap_scalar(s, ty), ty)));
                }
                "leading_zeros" | "trailing_zeros" | "reverse_bits"
                    if path.starts_with("core::num::")
                        && matches!(self.cx.tkind(t0), tk::INT | tk::UINT)
                        && let Some((ty, _)) = self.cx.tint(t0)
                        && ty != TY_I128 =>
                {
                    let intr = match name {
                        "leading_zeros" => "ctlz",
                        "trailing_zeros" => "cttz",
                        _ => "bitreverse",
                    };
                    return self.intrinsic_bits(intr, vals, ret);
                }
                "from_le_bytes" | "from_ne_bytes" | "from_be_bytes"
                    if path.starts_with("core::num::")
                        && self.cx.tkind(t0) == tk::ARRAY
                        && matches!(self.cx.tkind(ret), tk::INT | tk::UINT | tk::FLOAT) =>
                {
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if vtl.l.size == rtl.l.size && let Some(rty) = rtl.sc {
                        if name != "from_be_bytes" || matches!(self.cx.tkind(ret), tk::INT | tk::UINT) {
                            let p = self.v_place(v0, &vtl);
                            let mut val = self.ld(p, rty);
                            if name == "from_be_bytes" {
                                val = self.bswap_scalar(val, rty);
                            }
                            return Ok(Some(V::Sc(val, rty)));
                        }
                    }
                }
                "to_le_bytes" | "to_ne_bytes" | "to_be_bytes"
                    if path.starts_with("core::num::")
                        && matches!(self.cx.tkind(t0), tk::INT | tk::UINT | tk::FLOAT)
                        && self.cx.tkind(ret) == tk::ARRAY =>
                {
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if vtl.l.size == rtl.l.size && let Some(vty) = vtl.sc {
                        if name != "to_be_bytes" || matches!(self.cx.tkind(t0), tk::INT | tk::UINT) {
                            let mut val = self.sc(v0, vty)?;
                            if name == "to_be_bytes" {
                                val = self.bswap_scalar(val, vty);
                            }
                            let out = self.obj(rtl.size, rtl.align);
                            self.st(out, vty, val);
                            return Ok(Some(self.load_v(out, &rtl)));
                        }
                    }
                }
                "next" | "next_back" if path.starts_with("core::slice::iter::") => {
                    if let Some(v) = self.slice_iter_next_fast(v0, t0, ret, name == "next_back")? {
                        return Ok(Some(v));
                    }
                }
                "iter" | "iter_mut" if path.starts_with("core::slice::") && self.is_pointee_kind(t0, tk::SLICE) => {
                    if let Some(v) = self.slice_iter_new_fast(v0, t0, ret)? {
                        return Ok(Some(v));
                    }
                }
                "len_utf8" if path.starts_with("core::char::") && matches!(self.cx.tkind(t0), tk::CHAR | tk::UINT) => {
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if vtl.l.size == 4 && vtl.sc == Some(TY_I32) && rtl.l.size == 8 && rtl.sc == Some(TY_I64) {
                        let c = self.sc(v0, TY_I32)?;
                        let [k1, k2, k3] = [0x80, 0x800, 0x10000].map(|k| self.konst(TY_I32, k));
                        let [g1, g2, g3] = [k1, k2, k3].map(|k| self.b.cmp_new(OP_ICMP_ULE, TY_I32, k, c));
                        let s12 = self.b.bin_new(OP_ADD, TY_I8, g1, g2);
                        let s123 = self.b.bin_new(OP_ADD, TY_I8, s12, g3);
                        let one = self.konst(TY_I8, 1);
                        let total = self.b.bin_new(OP_ADD, TY_I8, s123, one);
                        return Ok(Some(V::Sc(self.zext64(total, TY_I8), TY_I64)));
                    }
                }
                "metadata"
                    if path == "core::ptr::metadata::metadata"
                        && self.cx.pointee(t0).is_some_and(|p| matches!(self.cx.tkind(p), tk::SLICE | tk::STR)) =>
                {
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if vtl.l.size == 16 && rtl.l.size == 8 && rtl.sc == Some(TY_I64) && let (_, Some(m)) = self.ptr_parts(v0, t0)? {
                        return Ok(Some(V::Sc(m, TY_I64)));
                    }
                }
                "read"
                    if path == "core::ptr::read"
                        || path.starts_with("core::ptr::const_ptr::")
                        || path.starts_with("core::ptr::mut_ptr::")
                        || path.starts_with("core::ptr::non_null::") =>
                {
                    return self.fast_ptr_load(v0, t0, ret, (crate::place::HUGE - 1) as u64);
                }
                "clone"
                    if path.starts_with("core::clone::")
                        && self.cx.pointee(t0) == Some(ret)
                        && matches!(self.cx.tkind(ret), tk::INT | tk::UINT | tk::BOOL | tk::CHAR | tk::FLOAT | tk::PTR_CONST | tk::PTR_MUT) =>
                {
                    return self.fast_ptr_load(v0, t0, ret, 0);
                }
                "into_iter" if t0 == ret && path.starts_with("core::iter::traits::collect::") => {
                    return self.fast_transparent_id(v0, t0, ret);
                }
                "new" | "into_inner" | "assume_init"
                    if path.starts_with("core::mem::manually_drop::")
                        || path.starts_with("core::pin::")
                        || (matches!(name, "new" | "assume_init") && path.starts_with("core::mem::maybe_uninit::"))
                        || (name == "new" && path.starts_with("core::mem::maybe_dangling::")) =>
                {
                    return self.fast_transparent_id(v0, t0, ret);
                }
                "new"
                    if path.starts_with("core::ptr::non_null::")
                        && self.is_thin_ptr_ty(t0)?
                        && let rtl = self.tl(ret)?
                        && is_thin_ptr(&rtl)
                        && is_niche_some_at_0(&rtl, true) =>
                {
                    return Ok(Some(V::Sc(self.sc(v0, TY_PTR)?, TY_PTR)));
                }
                "likely" | "unlikely"
                    if path.starts_with("core::hint::") && t0 == ret && self.tl(ret)?.sc == Some(TY_I8) =>
                {
                    return Ok(Some(V::Sc(self.sc(v0, TY_I8)?, TY_I8)));
                }
                "wrapping_neg"
                    if t0 == ret
                        && path.starts_with("core::num::")
                        && matches!(self.cx.tkind(ret), tk::INT | tk::UINT)
                        && let Some((ety, _)) = self.cx.tint(ret)
                        && ety != TY_I128 =>
                {
                    let a = self.sc(v0, ety)?;
                    let d = self.tmp(ety);
                    self.b.op(OP_NEG, ety, 0, d, a, 0);
                    return Ok(Some(V::Sc(d, ety)));
                }
                "from" => {
                    if path.starts_with("core::ptr::non_null::") {
                        return self.fast_ptr_id(v0, t0, ret, true);
                    }
                    if (path.starts_with("core::convert::num::") || path.starts_with("core::char::convert::"))
                        && matches!(self.cx.tkind(t0), tk::INT | tk::UINT | tk::BOOL | tk::CHAR)
                        && matches!(self.cx.tkind(ret), tk::INT | tk::UINT)
                        && let (Some((from_ty, signed)), Some((to_ty, _))) = (self.cx.tint(t0), self.cx.tint(ret))
                        && crate::place::tsize(from_ty) <= crate::place::tsize(to_ty)
                        && from_ty != TY_I128
                        && to_ty != TY_I128
                    {
                        let s = self.sc(v0, from_ty)?;
                        return Ok(Some(V::Sc(self.int_conv(s, from_ty, to_ty, signed), to_ty)));
                    }
                }
                "is_some" | "is_none" | "is_ok" | "is_err" => {
                    let ok = (matches!(name, "is_some" | "is_none") && path.starts_with("core::option::"))
                        || (matches!(name, "is_ok" | "is_err") && path.starts_with("core::result::"));
                    if ok && self.is_thin_ptr_ty(t0)? && self.tl(ret)?.sc == Some(TY_I8)
                        && let Some(adt_ty) = self.cx.pointee(t0)
                        && !self.tl(adt_ty)?.l.uninhabited
                    {
                        let p = self.sc(v0, TY_PTR)?;
                        let vi = self.variant_index(Pl::ptr(p), adt_ty)?;
                        let z = self.konst(TY_I64, 0);
                        let op = if matches!(name, "is_none" | "is_ok") { OP_ICMP_EQ } else { OP_ICMP_NE };
                        return Ok(Some(V::Sc(self.b.cmp_new(op, TY_I64, vi, z), TY_I8)));
                    }
                }
                "get" if path.starts_with("core::cell::") && self.is_thin_ptr_ty(t0)?
                    && let Some(cell_ty) = self.cx.pointee(t0)
                    && self.cx.tkind(cell_ty) == tk::ADT =>
                {
                    let cd = self.cx.ent(cell_ty)[1];
                    let cpath = self.cx.path_str(cd);
                    if cpath == "core::cell::UnsafeCell" {
                        return self.fast_ptr_id(v0, t0, ret, false);
                    }
                    if cpath == "core::cell::Cell" && !self.cx.needs_drop(ret) && self.tl(cell_ty)?.l.size == self.tl(ret)?.l.size {
                        return self.fast_ptr_load(v0, t0, ret, 32);
                    }
                }
                "unwrap_unchecked" if path.starts_with("core::option::") => {
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if vtl.size == rtl.size && vtl.sc == rtl.sc && is_niche_some_at_0(&vtl, false) && let Some(ty) = vtl.sc {
                        return Ok(Some(V::Sc(self.sc(v0, ty)?, ty)));
                    }
                }
                _ => {}
            }
            return Ok(None);
        }
        if vals.len() == 2 {
            let ((v0, t0), (v1, t1)) = (vals[0], vals[1]);
            let path = self.cx.path_str(def);
            match name {
                "rotate_left" | "rotate_right"
                    if t0 == ret
                        && path.starts_with("core::num::")
                        && matches!(self.cx.tkind(t0), tk::INT | tk::UINT)
                        && matches!(self.cx.tkind(t1), tk::INT | tk::UINT)
                        && let Some((ty, _)) = self.cx.tint(t0)
                        && ty != TY_I128 =>
                {
                    return self.intrinsic_bits(name, vals, ret);
                }
                "cmp" | "partial_cmp" if t0 == t1 && path.starts_with("core::cmp::") => {
                    let rtl = self.tl(ret)?;
                    if rtl.size == 1 && rtl.sc == Some(TY_I8) && (name == "cmp" || is_niche_some_at_0(&rtl, false))
                        && let Some((ety, signed, derefs)) = self.prim_ref_info(t0)?
                    {
                        let (a, b) = (self.load_prim_ref(v0, ety, derefs)?, self.load_prim_ref(v1, ety, derefs)?);
                        let lt_op = if signed { OP_ICMP_SLT } else { OP_ICMP_ULT };
                        let (gt, lt) = (self.b.cmp_new(lt_op, ety, b, a), self.b.cmp_new(lt_op, ety, a, b));
                        return Ok(Some(V::Sc(self.b.bin_new(OP_SUB, TY_I8, gt, lt), TY_I8)));
                    }
                }
                "eq" | "ne" | "lt" | "le" | "gt" | "ge" if t0 == t1 && path.starts_with("core::cmp::") => {
                    let rtl = self.tl(ret)?;
                    if rtl.size == 1 && rtl.sc == Some(TY_I8) && let Some((ety, signed, derefs)) = self.prim_ref_info(t0)? {
                        let (a, b) = (self.load_prim_ref(v0, ety, derefs)?, self.load_prim_ref(v1, ety, derefs)?);
                        let (op, swap) = match name {
                            "eq" => (OP_ICMP_EQ, false),
                            "ne" => (OP_ICMP_NE, false),
                            "lt" => (if signed { OP_ICMP_SLT } else { OP_ICMP_ULT }, false),
                            "le" => (if signed { OP_ICMP_SLE } else { OP_ICMP_ULE }, false),
                            "gt" => (if signed { OP_ICMP_SLT } else { OP_ICMP_ULT }, true),
                            _ => (if signed { OP_ICMP_SLE } else { OP_ICMP_ULE }, true),
                        };
                        let (lhs, rhs) = if swap { (b, a) } else { (a, b) };
                        return Ok(Some(V::Sc(self.b.cmp_new(op, ety, lhs, rhs), TY_I8)));
                    }
                }
                "min" | "max"
                    if t0 == ret
                        && t1 == ret
                        && path.starts_with("core::cmp::")
                        && matches!(self.cx.tkind(ret), tk::INT | tk::UINT | tk::BOOL | tk::CHAR)
                        && let Some((ety, signed)) = self.cx.tint(ret)
                        && ety != TY_I128 =>
                {
                    let (a, b) = (self.sc(v0, ety)?, self.sc(v1, ety)?);
                    let lt_op = if signed { OP_ICMP_SLT } else { OP_ICMP_ULT };
                    let (l, r) = if name == "min" { (b, a) } else { (a, b) };
                    let take_b = self.b.cmp_new(lt_op, ety, l, r);
                    let ext = self.int_conv(take_b, TY_I8, ety, false);
                    return Ok(Some(V::Sc(self.select_by_bit(ext, b, a, ety, ety), ety)));
                }
                "get" | "get_mut" | "get_unchecked" | "get_unchecked_mut" => {
                    let checked = matches!(name, "get" | "get_mut");
                    let pair = if path.starts_with("core::slice::index::") {
                        Some((vals[1], vals[0]))
                    } else if path.starts_with("core::slice::") {
                        Some((vals[0], vals[1]))
                    } else {
                        None
                    };
                    if let Some((sl, idx)) = pair && let Some(v) = self.slice_get_fast(sl, idx, ret, checked)? {
                        return Ok(Some(v));
                    }
                }
                "replace"
                    if t1 == ret
                        && (path == "core::mem::replace"
                            || path == "core::ptr::replace"
                            || (path.starts_with("core::cell::") && self.is_cell_ref(t0, ret)?))
                        && self.is_thin_ptr_ty(t0)? =>
                {
                    let rtl = self.tl(ret)?;
                    if rtl.l.size == 0 {
                        self.consume_built_arg(v1);
                        return Ok(Some(V::Zst));
                    }
                    let pl = Pl::ptr(self.sc(v0, TY_PTR)?);
                    if let Some(rty) = rtl.sc && rty != TY_I128 {
                        let new_v = self.sc(v1, rty)?;
                        let old = self.ld(pl, rty);
                        self.st(pl, rty, new_v);
                        return Ok(Some(V::Sc(old, rty)));
                    }
                    let max_sz = if path != "core::ptr::replace" || self.cx.needs_drop(ret) || self.is_built_arg(v1) {
                        (crate::place::HUGE - 1) as u64
                    } else {
                        32
                    };
                    if rtl.l.size <= max_sz {
                        let old_obj = self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align));
                        self.consume_built_arg(v1);
                        self.copy(old_obj, pl, rtl.size);
                        self.store_v(pl, v1, &rtl);
                        return Ok(Some(self.load_v(old_obj, &rtl)));
                    }
                }
                "set" if path.starts_with("core::cell::") && !self.cx.needs_drop(t1) && self.is_cell_ref(t0, t1)? => {
                    return self.fast_ptr_store(v0, t0, v1, t1, ret, 32);
                }
                "write"
                    if path == "core::ptr::write"
                        || path.starts_with("core::ptr::mut_ptr::")
                        || path.starts_with("core::ptr::non_null::") =>
                {
                    // `ptr::write` never drops `*dst` or `src`; `!Copy` (`needs_drop`) or freshly constructed
                    // `built_args` cannot overlap `dst`, eliminating monomorphizations and double-memcpy chains
                    // (`TypedArena::alloc` -> `ptr::write`).
                    let max_copy = if self.cx.needs_drop(t1) || self.is_built_arg(v1) {
                        (crate::place::HUGE - 1) as u64
                    } else {
                        16
                    };
                    return self.fast_ptr_store(v0, t0, v1, t1, ret, max_copy);
                }
                "unwrap_or" if path.starts_with("core::option::") && t1 == ret && !self.cx.needs_drop(ret) => {
                    let (v0tl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if matches!(&v0tl.l.variants, Variants::Multiple { .. })
                        && v0tl.l.size <= 16
                        && !v0tl.l.uninhabited
                        && let Some(rty) = rtl.sc
                        && matches!(rty, TY_I8..=TY_I64 | TY_PTR)
                    {
                        let p = self.v_place(v0, &v0tl);
                        let vi = self.variant_index(p, t0)?;
                        let some_pl = self.field_pl(p, t0, 1, 0)?;
                        let some_v = self.ld(some_pl, rty);
                        let def_v = self.sc(v1, rty)?;
                        let op_ty = if rty == TY_PTR { TY_I64 } else { rty };
                        let vi_r = self.int_conv(vi, TY_I64, op_ty, false);
                        return Ok(Some(V::Sc(self.select_by_bit(vi_r, some_v, def_v, op_ty, rty), rty)));
                    }
                }
                "swap" if t0 == t1 && path == "core::mem::swap"
                    && self.tl(ret)?.l.size == 0
                    && self.is_thin_ptr_ty(t0)?
                    && let Some(elem) = self.cx.pointee(t0) =>
                {
                    let etl = self.tl(elem)?;
                    if etl.l.size == 0 {
                        return Ok(Some(V::Zst));
                    }
                    if let Some(ety) = etl.sc && ety != TY_I128 {
                        let (pla, plb) = (Pl::ptr(self.sc(v0, TY_PTR)?), Pl::ptr(self.sc(v1, TY_PTR)?));
                        let (va, vb) = (self.ld(pla, ety), self.ld(plb, ety));
                        self.st(pla, ety, vb);
                        self.st(plb, ety, va);
                        return Ok(Some(V::Zst));
                    }
                }
                "from_raw_parts" | "from_raw_parts_mut" | "slice_from_raw_parts" | "slice_from_raw_parts_mut"
                    if (path.starts_with("core::slice::raw::") || path.starts_with("core::ptr::"))
                        && self.is_pointee_kind(ret, tk::SLICE) =>
                {
                    let (v1tl, rtl) = (self.tl(t1)?, self.tl(ret)?);
                    if self.is_thin_ptr_ty(t0)? && v1tl.l.size == 8 && v1tl.sc == Some(TY_I64) && rtl.l.size == 16 {
                        let (p, l) = (self.sc(v0, TY_PTR)?, self.sc(v1, TY_I64)?);
                        return Ok(Some(self.fat_v(p, l)));
                    }
                }
                "add" | "sub" | "byte_add" | "byte_sub"
                    if (path.starts_with("core::ptr::const_ptr::")
                        || path.starts_with("core::ptr::mut_ptr::")
                        || path.starts_with("core::ptr::non_null::"))
                        && self.is_thin_ptr_ty(t0)?
                        && self.is_thin_ptr_ty(ret)?
                        && self.tl(t1)?.sc == Some(TY_I64) =>
                {
                    if let Some(v) = self.ptr_arith_fast(name, v0, t0, v1)? {
                        return Ok(Some(v));
                    }
                }
                "wrapping_add" | "wrapping_sub" | "wrapping_mul"
                    if t0 == ret
                        && t1 == ret
                        && path.starts_with("core::num::")
                        && matches!(self.cx.tkind(ret), tk::INT | tk::UINT)
                        && let Some((ety, _)) = self.cx.tint(ret)
                        && ety != TY_I128 =>
                {
                    let (a, b) = (self.sc(v0, ety)?, self.sc(v1, ety)?);
                    let op = match name {
                        "wrapping_add" => OP_ADD,
                        "wrapping_sub" => OP_SUB,
                        _ => OP_MUL,
                    };
                    return Ok(Some(V::Sc(self.b.bin_new(op, ety, a, b), ety)));
                }
                "push" if self.tb.def != def && (path.starts_with("alloc::vec::") || path.starts_with("alloc::string::")) => {
                    if let Some(v) = self.vec_or_string_push_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                }
                "extend_from_slice" | "push_str"
                    if self.tb.def != def && (path.starts_with("alloc::vec::") || path.starts_with("alloc::string::")) =>
                {
                    if let Some(v) = self.vec_or_string_extend_bytes_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                }
                _ => {}
            }
        }
        Ok(None)
    }
}
