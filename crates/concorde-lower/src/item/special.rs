//! Fast-path lowering dispatch for common `core`/`alloc` library items (`Fx::special_item`).

use crate::R;
use crate::expr::V;
use crate::fx::{Fx, Pl};
use concorde_codegen::opcodes::*;
use concorde_layout::data::Variants;
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;

use super::fast::{
    ControlFlowScalar, IterPredKind, control_flow_scalar, is_niche_some_at_0, is_thin_ptr, is_unit_bool_enum,
    niche_err_scalar, niche_none_scalar, niche_untagged_scalar,
};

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
            if self.cx.in_core_or_alloc(def) {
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
                } else if !self.cx.ceval.mode
                    && self.cx.prov.is_none()
                    && name == "of"
                    && self.cx.path_str(def) == "core::any::TypeId::of"
                {
                    let rtl = self.tl(ret)?;
                    if rtl.size == 16 {
                        let out = self.obj(rtl.size, rtl.align);
                        self.zero(out, rtl.size);
                        let h = crate::canon::type_hash(&self.cx.lc.tcx.solver.tcx, args[0]);
                        for (i, at) in (0..rtl.size.min(16)).step_by(8).enumerate() {
                            let w = self.konst(TY_I64, (h >> (64 * i)) as u64);
                            self.st(out.at(at), TY_I64, w);
                        }
                        return Ok(Some(self.load_v(out, &rtl)));
                    }
                }
            }
            return Ok(None);
        }
        // `-O0` (`!self.optimizing()`, where `inline_max_depth == 0`): `core::hint::black_box::<T>(x)` is an identity
        // identical to `intrinsics.rs:248`, avoiding an unnecessary monomorphized callee (and keeping `-O0` incremental
        // body-only patches from introducing a brand-new `black_box::<T>` instance).
        if vals.len() == 1
            && !self.cx.ceval.mode
            && !self.optimizing()
            && self.cx.in_core_or_alloc(def)
            && self.cx.name_str(def) == "black_box"
            && vals[0].1 == ret
            && self.cx.path_str(def).starts_with("core::hint::")
        {
            return Ok(Some(vals[0].0));
        }
        // `-O0` fast path for `Vec::<T>::push` (`!needs_drop`, `<= 16 B`, non-ZST) & ASCII `String::push`:
        // falls back to `def` on reallocation (zero new callees, incremental-safe) while eliminating 99% of `Vec::push` calls!
        if vals.len() == 2
            && !self.cx.ceval.mode
            && !self.optimizing()
            && self.cx.in_core_or_alloc(def)
            && self.tb.def != def
            && self.cx.name_str(def) == "push"
            && {
                let p = self.cx.path_str(def);
                p.starts_with("alloc::vec::") || p.starts_with("alloc::string::")
            }
        {
            if let Some(v) = self.vec_or_string_push_fast(def, args, vals, ret)? {
                return Ok(Some(v));
            }
        }
        // Direct SSE2/AVX2 128-bit lane lowering for Rust 1.99 `core::core_arch::x86` widening/saturating
        // `const fn` intrinsics (`pavgb`/`pmulhuw`/`paddusb`/`psubusb`/`psubsb`): avoids 250+ scalar ops when
        // AST-inlined into wrappers (`vsimd::Scalable::u8xn_avgr`, user code).
        if vals.len() == 2
            && args.is_empty()
            && !self.cx.ceval.mode
            && self.cx.target.arch == concorde_load::Arch::X86_64
            && self.cx.in_core_or_alloc(def)
            && self.tb.def != def
        {
            let sub = match self.cx.name_str(def) {
                "_mm_subs_epu8" | "_mm256_subs_epu8" => Some(1u16),
                "_mm_avg_epu8" | "_mm256_avg_epu8" => Some(4u16),
                "_mm_mulhi_epu16" | "_mm256_mulhi_epu16" => Some(5u16),
                "_mm_adds_epu8" | "_mm256_adds_epu8" => Some(6u16),
                "_mm_subs_epi8" | "_mm256_subs_epi8" => Some(7u16),
                _ => None,
            };
            if let Some(sub) = sub
                && self.cx.path_str(def).starts_with("core::core_arch::x86")
            {
                let (rtl, at0, at1) = (self.tl(ret)?, self.tl(vals[0].1)?, self.tl(vals[1].1)?);
                if rtl.size == at0.size && rtl.size == at1.size && matches!(rtl.size, 16 | 32) {
                    let (ap, bp) = (self.v_place(vals[0].0, &at0), self.v_place(vals[1].0, &at1));
                    let out = self.obj(rtl.size, rtl.align);
                    if let Some(v) = self.emit_x86_simd128_bin(sub, ap, bp, out, &rtl) {
                        return Ok(Some(v));
                    }
                }
            }
        }
        // Depth-independent 0-block fast paths for zero-panic transparent `core` primitives (`NonNull`, `slice`,
        // `str`, `ptr::{metadata, read}`, `Borrow`, `IntoIterator`, `ManuallyDrop`, `MaybeUninit`, `From<narrow>`,
        // scalar `Clone`, `Option::unwrap_unchecked`, branchless primitive `Ord::cmp`/`PartialEq`/`PartialOrd`/
        // `min`/`max`, and `SliceIndex::get_unchecked(_mut)`): eliminates `bl` calls and `OP_FRAMEADDR` poisoning
        // inside deeply inlined iterators (`BTreeMap`, `regex`, `slice::Iter`, `hashbrown`, `indexmap`).
        if self.cx.ceval.mode
            || !self.cx.in_special_crate(def)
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
                    if (path.starts_with("alloc::vec::")
                        || path.starts_with("alloc::string::")
                        || path.starts_with("rustc_index::vec::"))
                        && self.is_thin_ptr_ty(t0)?
                        && self.is_thin_ptr_ty(ret)?
                        && let Some((base_off, offs)) = self.vec_or_string_offs(t0)?
                    {
                        let vp = self.sc(v0, TY_PTR)?;
                        return Ok(Some(V::Sc(self.ld(Pl::ptr(vp).at(base_off + offs.ptr_off), TY_PTR), TY_PTR)));
                    }
                }
                "as_ref" | "as_mut" => {
                    if path.starts_with("alloc::vec::") || path.starts_with("alloc::string::") {
                        return self.vec_or_string_fat_slice(v0, t0, ret);
                    }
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
                        if let Some((vty, ns)) = niche_none_scalar(&opt_tl) {
                            let raw = self.ld(Pl::ptr(p), vty);
                            let is_some = self.cmp_ne_imm(vty, raw, ns);
                            return Ok(Some(V::Sc(self.mask_ptr_by_bool(p, is_some), TY_PTR)));
                        }
                        let vi = self.variant_index(Pl::ptr(p), opt_ty)?;
                        let off = self.field_off(&opt_tl, 1, 0)?;
                        let payload_ptr = if off == 0 {
                            p
                        } else {
                            let (d, ty) = (self.tmp(TY_PTR), self.step_ty());
                            self.b.imm(OP_ADDI, ty, d, p, off);
                            d
                        };
                        let is_some = self.cmp_ne_imm(TY_I64, vi, 0);
                        return Ok(Some(V::Sc(self.mask_ptr_by_bool(payload_ptr, is_some), TY_PTR)));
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
                    return Ok(Some(V::Sc(self.cmp_eq_imm(TY_PTR, p, 0), TY_I8)));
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
                    if path.starts_with("alloc::boxed::")
                        && self.is_thin_ptr_ty(t0)?
                        && let Some(box_ty) = self.cx.pointee(t0)
                        && self.is_adt_path(box_ty, "alloc::boxed::Box")
                        && matches!(self.cx.tkind(ret), tk::REF | tk::REF_MUT)
                        && self.tl(box_ty)?.l.size == self.tl(ret)?.l.size
                    {
                        return self.fast_ptr_load(v0, t0, ret, 16);
                    }
                }
                "as_slice" | "as_mut_slice" | "as_str"
                    if path.starts_with("alloc::vec::") || path.starts_with("alloc::string::") =>
                {
                    return self.vec_or_string_fat_slice(v0, t0, ret);
                }
                "capacity"
                    if (path.starts_with("alloc::vec::")
                        || path.starts_with("alloc::string::")
                        || path.starts_with("rustc_index::vec::"))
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
                        } else if path.starts_with("alloc::vec::")
                            || path.starts_with("alloc::string::")
                            || path.starts_with("rustc_index::vec::")
                        {
                            self.vec_len_fast(v0, t0)?
                        } else if path.starts_with("core::iter::traits::exact_size::")
                            || path.starts_with("core::slice::iter::")
                            || path.starts_with("core::iter::adapters::")
                            || path.starts_with("core::str::iter::")
                        {
                            if let Some(len) = self.slice_iter_count_or_len_fast(v0, t0, true)? {
                                Some(len)
                            } else if let Some(len) = self.windows_iter_count_or_len_fast(v0, t0, true)? {
                                Some(len)
                            } else if let Some(len) = self.chunks_exact_count_or_len_fast(v0, t0, true)? {
                                Some(len)
                            } else {
                                self.slice_step_by_count_or_len_fast(v0, t0, true)?
                            }
                        } else {
                            None
                        };
                        if let Some(len) = len_slot {
                            return Ok(Some(if is_empty {
                                V::Sc(self.cmp_eq_imm(TY_I64, len, 0), TY_I8)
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
                "bytes" if path.starts_with("core::str::") && self.is_pointee_kind(t0, tk::STR) => {
                    if let Some(v) = self.str_bytes_new_fast(v0, t0, ret)? {
                        return Ok(Some(v));
                    }
                }
                "first" | "first_mut" | "last" | "last_mut"
                    if (path.starts_with("core::slice::") && self.is_pointee_kind(t0, tk::SLICE))
                        || path.starts_with("alloc::vec::")
                        || path.starts_with("rustc_index::vec::") =>
                {
                    if let Some(v) = self.slice_first_last_fast(v0, t0, ret, matches!(name, "last" | "last_mut"))? {
                        return Ok(Some(v));
                    }
                }
                "pop" if path.starts_with("alloc::vec::") || path.starts_with("rustc_index::vec::") => {
                    if let Some(v) = self.vec_pop_fast(v0, t0, ret)? {
                        return Ok(Some(v));
                    }
                }
                "clear"
                    if path.starts_with("alloc::vec::")
                        || path.starts_with("alloc::string::")
                        || path.starts_with("rustc_index::vec::") =>
                {
                    if let Some(v) = self.vec_clear_fast(v0, t0, ret)? {
                        return Ok(Some(v));
                    }
                }
                "reverse" if self.tb.def != def && path.starts_with("core::slice::") => {
                    if let Some(v) = self.slice_reverse_fast(v0, t0, ret)? {
                        return Ok(Some(v));
                    }
                }
                "dedup" if self.tb.def != def && path.starts_with("alloc::vec::") => {
                    if let Some(v) = self.vec_dedup_fast(v0, t0, ret)? {
                        return Ok(Some(v));
                    }
                }
                "with_capacity"
                    if self.tb.def != def
                        && (path.starts_with("alloc::vec::")
                            || path.starts_with("alloc::string::")
                            || path.starts_with("rustc_index::vec::")) =>
                {
                    if let Some(v) = self.vec_or_string_with_capacity_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                }
                "to_vec" if self.tb.def != def && path.starts_with("alloc::slice::") => {
                    if let Some(v) = self.slice_or_str_to_vec_fast(v0, t0, ret)? {
                        return Ok(Some(v));
                    }
                }
                "to_owned"
                    if self.tb.def != def && (path.starts_with("alloc::slice::") || path.starts_with("alloc::str::")) =>
                {
                    if let Some(v) = self.slice_or_str_to_vec_fast(v0, t0, ret)? {
                        return Ok(Some(v));
                    }
                }
                "rev" if path.starts_with("core::iter::traits::iterator::")
                    && self.is_adt_path(ret, "core::iter::adapters::rev::Rev")
                    && self.is_fast_iter_chain(t0, true)? =>
                {
                    return self.fast_transparent_id(v0, t0, ret);
                }
                "copied" | "cloned" => {
                    if path.starts_with("core::iter::traits::iterator::")
                        && self.is_adt_path(
                            ret,
                            if name == "copied" {
                                "core::iter::adapters::copied::Copied"
                            } else {
                                "core::iter::adapters::cloned::Cloned"
                            },
                        )
                        && self.is_fast_iter_chain(t0, false)?
                    {
                        return self.fast_transparent_id(v0, t0, ret);
                    }
                    if path.starts_with("core::option::") || path.starts_with("core::result::") {
                        if let Some(v) =
                            self.option_copied_fast(v0, t0, ret, name == "cloned", path.starts_with("core::result::"))?
                        {
                            return Ok(Some(v));
                        }
                    }
                }
                "count"
                    if self.tb.def != def
                        && self.tl(ret)?.sc == Some(TY_I64)
                        && (path.starts_with("core::iter::traits::iterator::")
                            || path.starts_with("core::slice::iter::")
                            || path.starts_with("core::iter::adapters::")
                            || path.starts_with("core::str::iter::")) =>
                {
                    if let Some(len) = self.slice_iter_count_or_len_fast(v0, t0, false)? {
                        return Ok(Some(V::Sc(len, TY_I64)));
                    }
                    if let Some(cnt) = self.slice_iter_filter_count_fast(v0, t0)? {
                        return Ok(Some(V::Sc(cnt, TY_I64)));
                    }
                    if let Some(len) = self.windows_iter_count_or_len_fast(v0, t0, false)? {
                        return Ok(Some(V::Sc(len, TY_I64)));
                    }
                    if let Some(len) = self.chunks_exact_count_or_len_fast(v0, t0, false)? {
                        return Ok(Some(V::Sc(len, TY_I64)));
                    }
                    if let Some(len) = self.slice_step_by_count_or_len_fast(v0, t0, false)? {
                        return Ok(Some(V::Sc(len, TY_I64)));
                    }
                }
                "remainder" | "into_remainder" if path.starts_with("core::slice::iter::") => {
                    if let Some(v) = self.chunks_exact_remainder_fast(v0, t0, ret, name == "into_remainder")? {
                        return Ok(Some(v));
                    }
                }
                "sum" | "product" if self.tb.def != def && path.starts_with("core::iter::traits::iterator::") => {
                    let is_prod = name == "product";
                    if let Some(v) = self.slice_iter_sum_or_product_fast(v0, t0, ret, is_prod)? {
                        return Ok(Some(v));
                    }
                    if let Some(v) = self.slice_step_by_sum_or_product_fast(v0, t0, ret, is_prod)? {
                        return Ok(Some(v));
                    }
                    if let Some(v) = self.range_iter_sum_or_product_fast(v0, t0, ret, is_prod)? {
                        return Ok(Some(v));
                    }
                }
                "min" | "max" if self.tb.def != def && path.starts_with("core::iter::traits::iterator::") => {
                    if let Some(v) = self.slice_iter_min_or_max_fast(v0, t0, ret, name == "max")? {
                        return Ok(Some(v));
                    }
                }
                "collect" if self.tb.def != def && path.starts_with("core::iter::traits::iterator::") => {
                    if let Some(v) = self.slice_iter_collect_vec_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                    if let Some(v) = self.range_iter_collect_vec_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                }
                "split_first" | "split_first_mut" | "split_last" | "split_last_mut"
                    if path.starts_with("core::slice::") && self.is_pointee_kind(t0, tk::SLICE) =>
                {
                    if let Some(v) =
                        self.slice_split_first_last_fast(v0, t0, ret, matches!(name, "split_last" | "split_last_mut"))?
                    {
                        return Ok(Some(v));
                    }
                }
                "take" if path.starts_with("core::option::") => {
                    if let Some(v) = self.option_take_replace_fast(v0, t0, None, ret)? {
                        return Ok(Some(v));
                    }
                }
                "take" if path == "core::mem::take" && self.is_thin_ptr_ty(t0)? && self.cx.pointee(t0) == Some(ret) => {
                    if self.is_adt_path(ret, "core::option::Option") {
                        if let Some(v) = self.option_take_replace_fast(v0, t0, None, ret)? {
                            return Ok(Some(v));
                        }
                    } else if self.cx.tkind(ret) == tk::TUPLE && self.tl(ret)?.l.size == 0 {
                        return Ok(Some(V::Zst));
                    } else if matches!(
                        self.cx.tkind(ret),
                        tk::INT | tk::UINT | tk::BOOL | tk::CHAR | tk::FLOAT
                    ) && let Some(rty) = self.tl(ret)?.sc
                        && rty != TY_I128
                    {
                        let p = self.sc(v0, TY_PTR)?;
                        let old = self.ld(Pl::ptr(p), rty);
                        let z = self.konst(rty, 0);
                        self.st(Pl::ptr(p), rty, z);
                        return Ok(Some(V::Sc(old, rty)));
                    }
                }
                "unwrap" if path.starts_with("core::option::") || path.starts_with("core::result::") => {
                    if let Some(v) =
                        self.option_result_unwrap_expect_fast(def, args, vals, ret, path.starts_with("core::result::"))?
                    {
                        return Ok(Some(v));
                    }
                }
                "enumerate" if path.starts_with("core::iter::traits::iterator::") => {
                    if let Some(v) = self.iter_enumerate_new_fast(v0, t0, ret)? {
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
                "new"
                    if self.tb.def != def && (path.starts_with("alloc::boxed::") || path.starts_with("alloc::sync::")) =>
                {
                    if let Some(v) = self.box_or_arc_new_fast(v0, t0, ret)? {
                        return Ok(Some(v));
                    }
                }
                "err" if path.starts_with("core::result::") => {
                    if let Some(v) = self.result_err_fast(v0, t0, ret)? {
                        return Ok(Some(v));
                    }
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
                    if path.starts_with("alloc::string::") || path.starts_with("alloc::vec::") {
                        if let Some(v) = self.slice_or_str_to_vec_fast(v0, t0, ret)? {
                            return Ok(Some(v));
                        }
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
                    let is_opt = matches!(name, "is_some" | "is_none") && path.starts_with("core::option::");
                    let is_res = matches!(name, "is_ok" | "is_err") && path.starts_with("core::result::");
                    if (is_opt || is_res)
                        && self.is_thin_ptr_ty(t0)?
                        && self.tl(ret)?.sc == Some(TY_I8)
                        && let Some(adt_ty) = self.cx.pointee(t0)
                    {
                        let adt_tl = self.tl(adt_ty)?;
                        if !adt_tl.l.uninhabited {
                            let p = self.sc(v0, TY_PTR)?;
                            let (ok_var, err_var) = if is_opt { (1, 0) } else { (0, 1) };
                            if let Some((vty, ns)) = niche_untagged_scalar(&adt_tl, ok_var, err_var) {
                                let raw = self.ld(Pl::ptr(p), vty);
                                let want_ok = matches!(name, "is_some" | "is_ok");
                                let res = if want_ok {
                                    self.cmp_ne_imm(vty, raw, ns)
                                } else {
                                    self.cmp_eq_imm(vty, raw, ns)
                                };
                                return Ok(Some(V::Sc(res, TY_I8)));
                            }
                            let vi = self.variant_index(Pl::ptr(p), adt_ty)?;
                            let z = self.konst(TY_I64, 0);
                            let op = if matches!(name, "is_none" | "is_ok") { OP_ICMP_EQ } else { OP_ICMP_NE };
                            return Ok(Some(V::Sc(self.b.cmp_new(op, TY_I64, vi, z), TY_I8)));
                        }
                    }
                }
                "is_break" | "is_continue"
                    if path.starts_with("core::ops::control_flow::")
                        && self.is_thin_ptr_ty(t0)?
                        && self.tl(ret)?.sc == Some(TY_I8)
                        && let Some(cf_ty) = self.cx.pointee(t0) =>
                {
                    let cf_tl = self.tl(cf_ty)?;
                    if !cf_tl.l.uninhabited {
                        let p = self.sc(v0, TY_PTR)?;
                        let want_cont = name == "is_continue";
                        if let Some(kind) = control_flow_scalar(&cf_tl) {
                            let res = match kind {
                                ControlFlowScalar::ContinueNiche { ty, cont_val } => {
                                    let raw = self.ld(Pl::ptr(p), ty);
                                    if want_cont {
                                        self.cmp_eq_imm(ty, raw, cont_val)
                                    } else {
                                        self.cmp_ne_imm(ty, raw, cont_val)
                                    }
                                }
                                ControlFlowScalar::BreakNiche { ty, brk_val } => {
                                    let raw = self.ld(Pl::ptr(p), ty);
                                    if want_cont {
                                        self.cmp_ne_imm(ty, raw, brk_val)
                                    } else {
                                        self.cmp_eq_imm(ty, raw, brk_val)
                                    }
                                }
                                ControlFlowScalar::UnitBool => {
                                    let raw = self.ld(Pl::ptr(p), TY_I8);
                                    if want_cont { self.cmp_eq_imm(TY_I8, raw, 0) } else { raw }
                                }
                            };
                            return Ok(Some(V::Sc(res, TY_I8)));
                        }
                        let vi = self.variant_index(Pl::ptr(p), cf_ty)?;
                        let res = if want_cont {
                            self.cmp_eq_imm(TY_I64, vi, 0)
                        } else {
                            self.cmp_ne_imm(TY_I64, vi, 0)
                        };
                        return Ok(Some(V::Sc(res, TY_I8)));
                    }
                }
                "break_value" | "continue_value"
                    if path.starts_with("core::ops::control_flow::")
                        && self.cx.tkind(t0) == tk::ADT
                        && self.cx.tkind(ret) == tk::ADT =>
                {
                    let want_brk = name == "break_value";
                    let args_id = self.cx.ent(t0)[2];
                    let args0 = self.cx.list(args_id);
                    // `ControlFlow<B, C>`: `break_value` drops `C` (`args0[1]`); `continue_value` drops `B` (`args0[0]`).
                    let dropped_ty = if want_brk { args0.get(1) } else { args0.first() };
                    if args0.len() == 2 && dropped_ty.is_some_and(|&dt| !self.cx.needs_drop(dt)) {
                        let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                        if let Some(kind) = control_flow_scalar(&vtl) {
                            match (kind, want_brk) {
                                (ControlFlowScalar::ContinueNiche { ty: vty, cont_val }, true)
                                | (ControlFlowScalar::BreakNiche { ty: vty, brk_val: cont_val }, false) => {
                                    if let Some((rty, ns1)) = niche_none_scalar(&rtl)
                                        && vtl.size == rtl.size
                                        && (rty == vty
                                            || (matches!(vty, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64)))
                                    {
                                        let raw = self.sc(v0, vty)?;
                                        if cont_val == ns1 {
                                            return Ok(Some(V::Sc(raw, rty)));
                                        }
                                        let has_val = self.cmp_ne_imm(vty, raw, cont_val);
                                        let out = if ns1 == 0 {
                                            let d = self.tmp(rty);
                                            self.b.op(OP_SELECT, rty, 1, d, has_val, raw);
                                            d
                                        } else {
                                            let ns1_c = self.konst(rty, ns1);
                                            self.select_scalar(rty, has_val, raw, ns1_c)
                                        };
                                        return Ok(Some(V::Sc(out, rty)));
                                    }
                                }
                                (ControlFlowScalar::ContinueNiche { ty: vty, cont_val }, false)
                                | (ControlFlowScalar::BreakNiche { ty: vty, brk_val: cont_val }, true)
                                    if is_unit_bool_enum(&rtl) =>
                                {
                                    let raw = self.sc(v0, vty)?;
                                    return Ok(Some(V::Sc(self.cmp_eq_imm(vty, raw, cont_val), TY_I8)));
                                }
                                (ControlFlowScalar::UnitBool, true) if is_unit_bool_enum(&rtl) => {
                                    // `Continue(()) = 0 -> None = 0`, `Break(()) = 1 -> Some(()) = 1`: 0-op identity!
                                    return Ok(Some(V::Sc(self.sc(v0, TY_I8)?, TY_I8)));
                                }
                                (ControlFlowScalar::UnitBool, false) if is_unit_bool_enum(&rtl) => {
                                    let raw = self.sc(v0, TY_I8)?;
                                    return Ok(Some(V::Sc(self.cmp_eq_imm(TY_I8, raw, 0), TY_I8)));
                                }
                                _ => {}
                            }
                        }
                    }
                }
                "ok" if path.starts_with("core::result::")
                    && self.cx.tkind(t0) == tk::ADT
                    && self.cx.tkind(ret) == tk::ADT =>
                {
                    let args_id = self.cx.ent(t0)[2];
                    let args0 = self.cx.list(args_id);
                    if args0.len() == 2 && !self.cx.needs_drop(args0[1]) {
                        let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                        if let (Some((vty, ns0)), Some((rty, ns1))) =
                            (niche_err_scalar(&vtl), niche_none_scalar(&rtl))
                            && vtl.size == rtl.size
                            && (rty == vty || (matches!(vty, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64)))
                        {
                            let raw = self.sc(v0, vty)?;
                            if ns0 == ns1 {
                                return Ok(Some(V::Sc(raw, rty)));
                            }
                            let is_ok = self.cmp_ne_imm(vty, raw, ns0);
                            let out = if ns1 == 0 {
                                let d = self.tmp(rty);
                                self.b.op(OP_SELECT, rty, 1, d, is_ok, raw);
                                d
                            } else {
                                let ns1_c = self.konst(rty, ns1);
                                self.select_scalar(rty, is_ok, raw, ns1_c)
                            };
                            return Ok(Some(V::Sc(out, rty)));
                        }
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
                "unwrap_unchecked" if path.starts_with("core::option::") || path.starts_with("core::result::") => {
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    let is_res = path.starts_with("core::result::");
                    let niche_ok = if is_res { niche_err_scalar(&vtl).is_some() } else { is_niche_some_at_0(&vtl, false) };
                    if vtl.size == rtl.size && vtl.sc == rtl.sc && niche_ok && let Some(ty) = vtl.sc {
                        return Ok(Some(V::Sc(self.sc(v0, ty)?, ty)));
                    }
                }
                "unwrap_or_default" if path.starts_with("core::option::") || path.starts_with("core::result::") => {
                    if let Some(v) =
                        self.option_result_unwrap_or_default_fast(v0, t0, ret, path.starts_with("core::result::"))?
                    {
                        return Ok(Some(v));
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
                "zip"
                    if path.starts_with("core::iter::traits::iterator::")
                        || path == "core::iter::adapters::zip::zip" =>
                {
                    if let Some(v) = self.iter_zip_new_fast(v0, t0, v1, t1, ret)? {
                        return Ok(Some(v));
                    }
                }
                "map" | "and_then"
                    if (path.starts_with("core::option::")
                        || (name == "map" && path.starts_with("core::result::"))) =>
                {
                    if let Some(v) = self.option_result_map_fast(
                        v0,
                        t0,
                        v1,
                        t1,
                        ret,
                        path.starts_with("core::result::"),
                        name == "and_then",
                    )? {
                        return Ok(Some(v));
                    }
                }
                "map" if path.starts_with("core::iter::traits::iterator::") => {
                    if let Some(v) = self.iter_map_new_fast(v0, t0, v1, t1, ret)? {
                        return Ok(Some(v));
                    }
                }
                "filter" if path.starts_with("core::iter::traits::iterator::") => {
                    if let Some(v) = self.iter_filter_new_fast(v0, t0, v1, t1, ret)? {
                        return Ok(Some(v));
                    }
                }
                "skip" | "take" if path.starts_with("core::iter::traits::iterator::") => {
                    if let Some(v) = self.iter_skip_or_take_new_fast(v0, t0, v1, t1, ret, name == "skip")? {
                        return Ok(Some(v));
                    }
                }
                "step_by" if self.tb.def != def && path.starts_with("core::iter::traits::iterator::") => {
                    if let Some(v) = self.iter_step_by_new_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                }
                "contains" if self.tb.def != def && path.starts_with("core::slice::") => {
                    if let Some(v) = self.slice_contains_fast(v0, t0, v1, t1, ret)? {
                        return Ok(Some(v));
                    }
                }
                "from_elem" if self.tb.def != def && path == "alloc::vec::from_elem" => {
                    if let Some(v) = self.vec_from_elem_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                }
                "windows" if self.tb.def != def && path.starts_with("core::slice::") => {
                    if let Some(v) = self.slice_windows_new_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                }
                "chunks_exact" | "chunks_exact_mut" | "rchunks_exact" | "rchunks_exact_mut"
                    if self.tb.def != def && path.starts_with("core::slice::") =>
                {
                    if let Some(v) = self.slice_chunks_exact_new_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                }
                "drain" if self.tb.def != def && path.starts_with("alloc::vec::") => {
                    if let Some(v) = self.vec_drain_full_fast(v0, t0, t1, ret)? {
                        return Ok(Some(v));
                    }
                }
                "append" if self.tb.def != def && path.starts_with("alloc::vec::") => {
                    if let Some(v) = self.vec_append_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                }
                "unwrap_or_else" if path.starts_with("core::option::") => {
                    if let Some(v) = self.option_unwrap_or_else_fast(v0, t0, v1, t1, ret)? {
                        return Ok(Some(v));
                    }
                }
                "unwrap_or"
                    if (path.starts_with("core::option::") || path.starts_with("core::result::"))
                        && t1 == ret
                        && !self.cx.needs_drop(t0)
                        && !self.cx.needs_drop(ret) =>
                {
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    let niche = if path.starts_with("core::result::") {
                        niche_err_scalar(&vtl)
                    } else {
                        niche_none_scalar(&vtl)
                    };
                    if let Some((vty, ns)) = niche
                        && rtl.size == vtl.size
                        && let Some(rty) = rtl.sc
                        && (rty == vty || (matches!(vty, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64)))
                    {
                        let raw = self.sc(v0, vty)?;
                        let def_v = self.sc(v1, rty)?;
                        let is_ok = self.cmp_ne_imm(vty, raw, ns);
                        return Ok(Some(V::Sc(self.select_scalar(rty, is_ok, raw, def_v), rty)));
                    }
                }
                "or"
                    if path.starts_with("core::option::")
                        && t0 == t1
                        && t0 == ret
                        && !self.cx.needs_drop(ret) =>
                {
                    let vtl = self.tl(t0)?;
                    if let Some((vty, ns)) = niche_none_scalar(&vtl) {
                        let a = self.sc(v0, vty)?;
                        let b = self.sc(v1, vty)?;
                        let is_some = self.cmp_ne_imm(vty, a, ns);
                        return Ok(Some(V::Sc(self.select_scalar(vty, is_some, a, b), vty)));
                    }
                }
                "and"
                    if path.starts_with("core::option::")
                        && t1 == ret
                        && !self.cx.needs_drop(t0)
                        && !self.cx.needs_drop(ret) =>
                {
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if let (Some((vty, ns0)), Some((rty, ns1))) = (niche_none_scalar(&vtl), niche_none_scalar(&rtl)) {
                        let a = self.sc(v0, vty)?;
                        let b = self.sc(v1, rty)?;
                        let is_some = self.cmp_ne_imm(vty, a, ns0);
                        let out = if ns1 == 0 {
                            let d = self.tmp(rty);
                            self.b.op(OP_SELECT, rty, 1, d, is_some, b);
                            d
                        } else {
                            let ns1_c = self.konst(rty, ns1);
                            self.select_scalar(rty, is_some, b, ns1_c)
                        };
                        return Ok(Some(V::Sc(out, rty)));
                    }
                }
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
                "replace" if path.starts_with("core::option::") => {
                    if let Some(v) = self.option_take_replace_fast(v0, t0, Some((v1, t1)), ret)? {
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
                        let is_built = self.is_built_arg(v1);
                        let old_obj = if is_built || !matches!(v1, V::Mem(_)) {
                            self.take_sret_dst(ret).unwrap_or_else(|| self.obj(rtl.size, rtl.align))
                        } else {
                            self.obj(rtl.size, rtl.align)
                        };
                        let v1 = if path == "core::ptr::replace" {
                            self.snapshot_ptr_arg(v1, &rtl)
                        } else {
                            v1
                        };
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
                "expect" if path.starts_with("core::option::") || path.starts_with("core::result::") => {
                    if let Some(v) =
                        self.option_result_unwrap_expect_fast(def, args, vals, ret, path.starts_with("core::result::"))?
                    {
                        return Ok(Some(v));
                    }
                }
                "ok_or" | "ok_or_else" if path.starts_with("core::option::") => {
                    if let Some(v) = self.option_ok_or_fast(v0, t0, v1, t1, ret, name == "ok_or_else")? {
                        return Ok(Some(v));
                    }
                }
                "map_err" if path.starts_with("core::result::") => {
                    if let Some(v) = self.result_map_err_fast(v0, t0, v1, t1, ret)? {
                        return Ok(Some(v));
                    }
                }
                "xor" if path.starts_with("core::option::") => {
                    if let Some(v) = self.option_xor_fast(v0, t0, v1, t1, ret)? {
                        return Ok(Some(v));
                    }
                }
                "swap_remove" | "remove" if self.tb.def != def && path.starts_with("alloc::vec::") => {
                    if let Some(v) = self.vec_remove_fast(def, args, vals, ret, name == "swap_remove")? {
                        return Ok(Some(v));
                    }
                }
                "retain" | "retain_mut" if self.tb.def != def && path.starts_with("alloc::vec::") => {
                    if let Some(v) = self.vec_retain_fast(v0, t0, v1, t1, ret, name == "retain_mut")? {
                        return Ok(Some(v));
                    }
                }
                "split_at" | "split_at_mut" if self.tb.def != def && path.starts_with("core::slice::") => {
                    if let Some(v) = self.slice_split_at_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                }
                "copy_from_slice" | "clone_from_slice" if self.tb.def != def && path.starts_with("core::slice::") => {
                    if let Some(v) = self.slice_copy_or_clone_from_slice_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                }
                "fill" if self.tb.def != def && path.starts_with("core::slice::") => {
                    if let Some(v) = self.slice_fill_fast(v0, t0, v1, t1, ret)? {
                        return Ok(Some(v));
                    }
                }
                "starts_with" | "ends_with" if path.starts_with("core::slice::") || path.starts_with("core::str::") => {
                    if let Some(v) = self.slice_or_str_starts_ends_with_fast(v0, t0, v1, t1, ret, name == "ends_with")? {
                        return Ok(Some(v));
                    }
                }
                "reserve"
                    if self.tb.def != def
                        && (path.starts_with("alloc::vec::")
                            || path.starts_with("alloc::string::")
                            || path.starts_with("rustc_index::vec::")) =>
                {
                    if let Some(v) = self.vec_reserve_fast(v0, t0, v1, t1, ret)? {
                        return Ok(Some(v));
                    }
                }
                "swap"
                    if t0 == t1
                        && (path == "core::mem::swap"
                            || path == "core::ptr::swap"
                            || path == "core::ptr::swap_nonoverlapping")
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
                "any" | "all" | "position" | "find"
                    if self.tb.def != def
                        && (path.starts_with("core::iter::traits::iterator::")
                            || path.starts_with("core::slice::iter::")
                            || path.starts_with("core::iter::adapters::")
                            || path.starts_with("core::str::iter::")
                            || path.starts_with("core::iter::range::")) =>
                {
                    let kind = match name {
                        "any" => IterPredKind::Any,
                        "all" => IterPredKind::All,
                        "position" => IterPredKind::Position,
                        _ => IterPredKind::Find,
                    };
                    if let Some(v) = self.slice_iter_pred_fast(v0, t0, v1, t1, ret, kind)? {
                        return Ok(Some(v));
                    }
                    if matches!(kind, IterPredKind::Any | IterPredKind::All | IterPredKind::Position)
                        && let Some(v) = self.windows_iter_pred_fast(v0, t0, v1, t1, ret, kind)?
                    {
                        return Ok(Some(v));
                    }
                    if matches!(kind, IterPredKind::Any | IterPredKind::All)
                        && let Some(v) = self.range_iter_pred_fast(v0, t0, v1, t1, ret, kind == IterPredKind::All)?
                    {
                        return Ok(Some(v));
                    }
                }
                "for_each"
                    if self.tb.def != def
                        && (path.starts_with("core::iter::traits::iterator::")
                            || path.starts_with("core::slice::iter::")
                            || path.starts_with("core::iter::adapters::")
                            || path.starts_with("core::str::iter::")
                            || path.starts_with("core::iter::range::")) =>
                {
                    if let Some(v) = self.slice_iter_fold_or_for_each_fast(vals[0], None, vals[1], ret)? {
                        return Ok(Some(v));
                    }
                    if let Some(v) = self.slice_iter_filter_fold_or_for_each_fast(vals[0], None, vals[1], ret)? {
                        return Ok(Some(v));
                    }
                    if let Some(v) = self.windows_iter_fold_or_for_each_fast(vals[0], None, vals[1], ret)? {
                        return Ok(Some(v));
                    }
                    if let Some(v) = self.chunks_exact_fold_or_for_each_fast(vals[0], None, vals[1], ret)? {
                        return Ok(Some(v));
                    }
                    if let Some(v) = self.slice_step_by_fold_or_for_each_fast(vals[0], None, vals[1], ret)? {
                        return Ok(Some(v));
                    }
                    if let Some(v) = self.range_iter_fold_or_for_each_fast(vals[0], None, vals[1], ret)? {
                        return Ok(Some(v));
                    }
                }
                "truncate" if path.starts_with("alloc::vec::") || path.starts_with("rustc_index::vec::") => {
                    if let Some(v) = self.vec_truncate_fast(v0, t0, v1, t1, ret)? {
                        return Ok(Some(v));
                    }
                }
                "push" if self.tb.def != def && path.starts_with("rustc_index::vec::") => {
                    if let Some(v) = self.index_vec_push_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                }
                "push" if self.tb.def != def && (path.starts_with("alloc::vec::") || path.starts_with("alloc::string::")) => {
                    if let Some(v) = self.vec_or_string_push_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                }
                "extend_from_slice" | "push_str"
                    if self.tb.def != def && (path.starts_with("alloc::vec::") || path.starts_with("alloc::string::")) =>
                {
                    if let Some(v) = self.vec_or_string_extend_slice_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                }
                _ => {}
            }
        }
        if vals.len() == 3 {
            let path = self.cx.path_str(def);
            if name == "fold"
                && self.tb.def != def
                && (path.starts_with("core::iter::traits::iterator::")
                    || path.starts_with("core::slice::iter::")
                    || path.starts_with("core::iter::adapters::")
                    || path.starts_with("core::str::iter::")
                    || path.starts_with("core::iter::range::"))
            {
                if let Some(v) = self.slice_iter_fold_or_for_each_fast(vals[0], Some(vals[1]), vals[2], ret)? {
                    return Ok(Some(v));
                }
                if let Some(v) = self.slice_iter_filter_fold_or_for_each_fast(vals[0], Some(vals[1]), vals[2], ret)? {
                    return Ok(Some(v));
                }
                if let Some(v) = self.windows_iter_fold_or_for_each_fast(vals[0], Some(vals[1]), vals[2], ret)? {
                    return Ok(Some(v));
                }
                if let Some(v) = self.chunks_exact_fold_or_for_each_fast(vals[0], Some(vals[1]), vals[2], ret)? {
                    return Ok(Some(v));
                }
                if let Some(v) = self.slice_step_by_fold_or_for_each_fast(vals[0], Some(vals[1]), vals[2], ret)? {
                    return Ok(Some(v));
                }
                if let Some(v) = self.range_iter_fold_or_for_each_fast(vals[0], Some(vals[1]), vals[2], ret)? {
                    return Ok(Some(v));
                }
            } else if name == "resize" && self.tb.def != def && path.starts_with("alloc::vec::") {
                let ((v0, t0), (v1, t1), (v2, t2)) = (vals[0], vals[1], vals[2]);
                if let Some(v) = self.vec_resize_fast(v0, t0, v1, t1, v2, t2, ret)? {
                    return Ok(Some(v));
                }
            }
        }
        Ok(None)
    }
}
