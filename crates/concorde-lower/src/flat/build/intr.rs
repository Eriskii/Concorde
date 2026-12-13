//! The intrinsics the walk covers (`intrinsics.rs` of the lowerer): sizes, hints, `transmute`, unchecked arithmetic,
//! pointer offsets, metadata and raw-pointer reads and writes. Any other intrinsic stops the walk before its call's
//! arguments (`callee_covered`).

use super::{B, Fb, O, Sv, bail, vk};
use crate::expr_ops::int_info;
use crate::flat::prog::{NO_SC, op};
use concorde_codegen::opcodes::*;
use concorde_resolve::consts::dk;

/// What `intrinsic` covers.
const COVERED: &[&str] = &[
    "size_of",
    "align_of",
    "min_align_of",
    "pref_align_of",
    "needs_drop",
    "abort",
    "unreachable",
    "assume",
    "cold_path",
    "assert_inhabited",
    "assert_zero_valid",
    "assert_mem_uninitialized_valid",
    "overflow_checks",
    "black_box",
    "likely",
    "unlikely",
    "forget",
    "ub_checks",
    "transmute",
    "transmute_unchecked",
    "wrapping_add",
    "wrapping_sub",
    "wrapping_mul",
    "unchecked_add",
    "unchecked_sub",
    "unchecked_mul",
    "offset",
    "arith_offset",
    "ptr_metadata",
    "aggregate_raw_ptr",
    "read_via_copy",
    "volatile_load",
    "unaligned_volatile_load",
    "write_via_move",
    "volatile_store",
    "unaligned_volatile_store",
];

impl Fb<'_, '_, '_> {
    /// The name of the intrinsic `def` is (`call_def`'s test: under `core::intrinsics`, not a trait's or impl's item).
    pub(super) fn intrinsic_name(&self, def: u32) -> Option<&'static str> {
        let w = self.cx.w;
        let path = self.cx.f.paths.get(def as usize)?;
        let name = path.strip_prefix("core::intrinsics::").or_else(|| path.strip_prefix("alloc::intrinsics::"))?;
        if matches!(w.kind(w.parent(def)), dk::TRAIT | dk::IMPL) {
            return None;
        }
        COVERED.iter().copied().find(|&c| c == name).or(Some(""))
    }

    /// `Fx::sc` of intrinsic argument `i` (its layout's scalar class).
    fn arg_sc(&mut self, vals: &[Sv], i: usize) -> B<u32> {
        let v = *vals.get(i).ok_or(bail!())?;
        let ty = self.tl(v.t)?.sc;
        if ty == NO_SC {
            return Err(bail!());
        }
        self.sc(v.i, ty)
    }

    /// `Fx::intrinsic` for the names in `COVERED`.
    pub(super) fn intrinsic(&mut self, name: &str, targs: &[u32], vals: &[Sv], ret: u32) -> B<u32> {
        let rtl = self.tl(ret)?;
        match name {
            "size_of" | "align_of" | "min_align_of" | "pref_align_of" => {
                let l = self.tl(*targs.first().ok_or(bail!())?)?;
                self.konst(TY_I64, if name == "size_of" { l.size } else { l.align } as u64)
            }
            "needs_drop" => {
                let nd = self.cx.needs_drop(*targs.first().ok_or(bail!())?);
                self.konst(TY_I8, nd as u64)
            }
            "abort" | "unreachable" => {
                self.op(OP_TRAP, TY_I8, 0, O::L(0), O::L(0), O::L(0))?;
                self.ins(op::BLOCK, &[], 0)?;
                self.ins(op::ZST, &[], 0)
            }
            "assume" | "cold_path" => self.ins(op::ZST, &[], 0),
            // (`Fx::init_check`: a type that fails panics, not covered.)
            "assert_inhabited" | "assert_zero_valid" | "assert_mem_uninitialized_valid" => {
                let t = *targs.first().ok_or(bail!())?;
                match self.cx.init_check_msg(name, t) {
                    Ok(None) => self.ins(op::ZST, &[], 0),
                    _ => Err(bail!()),
                }
            }
            "overflow_checks" => self.konst(TY_I8, 1),
            "ub_checks" => self.konst(TY_I8, 0),
            "black_box" | "likely" | "unlikely" | "forget" => match vals.first() {
                Some(v) => Ok(v.i),
                None => self.ins(op::ZST, &[], 0),
            },
            "transmute" | "transmute_unchecked" => {
                let v = *vals.first().ok_or(bail!())?;
                let sl = self.tl(v.t)?;
                let p = self.ins(op::V_PLACE, &[v.i, sl.size, sl.align], 48)?;
                self.ins(op::LOAD_V, &[p, rtl.size, rtl.sc], 32)
            }
            "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "unchecked_add" | "unchecked_sub" | "unchecked_mul" => {
                let (a, b) = (self.arg_sc(vals, 0)?, self.arg_sc(vals, 1)?);
                let ty = self.tl(vals[0].t)?.sc;
                let code = if name.ends_with("add") {
                    OP_ADD
                } else if name.ends_with("sub") {
                    OP_SUB
                } else {
                    OP_MUL
                };
                self.bin_new(code, ty as u8, a, b)
            }
            "offset" | "arith_offset" => {
                let v0 = *vals.first().ok_or(bail!())?;
                let pt = self.cx.pointee(v0.t).ok_or(bail!())?;
                let l = self.tl(pt)?;
                let (p, n) = (self.arg_sc(vals, 0)?, self.arg_sc(vals, 1)?);
                let (kd, e) = (self.cx.tkind(vals[1].t), self.cx.ent(vals[1].t));
                let (ty, signed) = int_info(kd, e).ok_or(bail!())?;
                let n64 = self.ins(op::INT_CONV, &[n, ty as u32, TY_I64 as u32, signed as u32], 32)?;
                self.scaled_ptr(p, n64, l.size)
            }
            "ptr_metadata" => {
                if rtl.size == 0 {
                    return self.ins(op::ZST, &[], 0);
                }
                let v = *vals.first().ok_or(bail!())?;
                if !self.cx.is_fat(v.t) {
                    return Err(bail!());
                }
                let pt = self.cx.pointee(v.t).ok_or(bail!())?;
                let pl = self.deref_place(v, pt)?;
                self.ins(op::META, &[pl.i], 0)
            }
            "aggregate_raw_ptr" => {
                let d = self.arg_sc(vals, 0)?;
                let mv = *vals.get(1).ok_or(bail!())?;
                if self.sc.kinds.get(mv.i as usize) == Some(&vk::ZST) {
                    return Ok(d);
                }
                let m = self.sc(mv.i, TY_I64 as u32)?;
                self.ins(op::FAT, &[d, m], 72)
            }
            "read_via_copy" | "volatile_load" | "unaligned_volatile_load" => {
                let p = self.arg_sc(vals, 0)?;
                let l = self.tl(ret)?;
                let src = self.ins(op::DEREF, &[p, 0], 0)?;
                let dst = self.ins(op::OBJ, &[l.size, l.align], 32)?;
                self.ins(op::STORE_V, &[dst, src, l.size], 32)?;
                self.ins(op::LOAD_V, &[dst, l.size, l.sc], 32)
            }
            "write_via_move" | "volatile_store" | "unaligned_volatile_store" => {
                let p = self.arg_sc(vals, 0)?;
                let v = *vals.get(1).ok_or(bail!())?;
                let l = self.tl(v.t)?;
                let dst = self.ins(op::DEREF, &[p, 0], 0)?;
                self.ins(op::STORE_V, &[dst, v.i, l.size], 32)?;
                self.ins(op::ZST, &[], 0)
            }
            _ => Err(bail!()),
        }
    }

    /// `Fx::scaled_ptr`: `base + idx * size`.
    fn scaled_ptr(&mut self, base: u32, idx: u32, size: u32) -> B<u32> {
        let d = self.tmp(TY_PTR)?;
        if size.is_power_of_two() && size <= 16 {
            self.op(OP_PTRIDX, TY_I64, size.trailing_zeros() as u16, O::I(d), O::I(base), O::I(idx))?;
        } else {
            let sz = self.konst(TY_I64, size as u64)?;
            let off = self.tmp(TY_I64)?;
            self.op(OP_MUL, TY_I64, 0, O::I(off), O::I(idx), O::I(sz))?;
            self.op(OP_ADD, TY_I64, 0, O::I(d), O::I(base), O::I(off))?;
        }
        Ok(d)
    }
}
