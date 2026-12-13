//! The walk's calls: direct and method calls resolved to items, constructors and unit values (`build_ctor`,
//! `set_variant`), consts, `#[track_caller]` locations, and the panic blocks of checks (`call.rs`, `adt.rs`,
//! `caller.rs`, `panic.rs` of the lowerer).

use super::{B, Fb, PanicSite, Sv, bail};
use crate::flat::prog::{NONE, op};
use crate::inst::Key;
use crate::ty::prim_ir;
use concorde_check::ast::k;
use concorde_codegen::opcodes::*;
use concorde_layout::data::{FieldsShape, TagEncoding, Variants};
use concorde_layout::tycx::Kind;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{tk, ty};
use concorde_ty::solve_cpu::Instance;

impl Fb<'_, '_, '_> {
    pub(super) fn call(&mut self, n: u32) -> B<u32> {
        let tb = self.tb;
        let ret = self.nty(n)?;
        // `Fx::call_node`: where `expr_dest` wants the result. (Left in `dest` unless the constructor below makes the
        // value there: the walk stops at the other uses, `emit_call_to`, and `expr_dest` tells by it whether the value
        // is that place.)
        let rdst = match self.dest {
            Some((m, d, sz)) if m == n => (sz == self.tl(ret)?.size).then_some(d),
            _ => None,
        };
        if self.nk(n) == k::E_METHOD {
            let (def, a) = tb.callee.get(&n).ok_or(bail!())?;
            let mut args = Vec::with_capacity(a.len());
            for &x in a {
                args.push(self.mono(x)?);
            }
            self.callee_covered(*def)?;
            self.not_splat(*def)?;
            let mut vals = Vec::with_capacity(4);
            for c in tb.body.children(n) {
                let ck = self.nk(c);
                if ck != k::ATTR && ck != k::PATH_SEG {
                    self.not_built(c)?;
                    vals.push(self.expr_t(c)?);
                }
            }
            self.args_covered(&vals)?;
            // rustc's `fn_span` of a method call starts at the method name.
            if let Some(seg) = tb.body.children(n).find(|&c| self.nk(c) == k::PATH_SEG) {
                self.site = seg;
            }
            return self.final_call(*def, args, vals, ret, rdst);
        }
        let callee = self.kid(n, 0)?;
        let ct = self.nty(callee)?;
        if self.cx.tkind(ct) != tk::FN_DEF {
            return Err(bail!());
        }
        let e = self.cx.ent(ct);
        let args = self.cx.list(e[2]);
        self.callee_covered(e[1])?;
        self.not_splat(e[1])?;
        // `#[rustc_legacy_const_generics]` arguments (`Fx::call`: evaluated into const generic arguments).
        let nargs = tb.body.children(n).filter(|&c| tb.body.kind[c as usize] != k::ATTR).count() - 1;
        if self.cx.legacy_const_generics(e[1]).is_some_and(|l| l.iter().all(|&p| p < nargs)) {
            return Err(bail!());
        }
        if let Some(d) = rdst
            && matches!(self.cx.w.kind(e[1]), dk::STRUCT | dk::VARIANT)
        {
            self.dest = None;
            return self.ctor_into(e[1], ret, n, d);
        }
        // (`Fx::write_box_via_move`, which makes the value in the box: not covered.)
        if nargs == 2
            && self.cx.f.paths.get(e[1] as usize).is_some_and(|p| p.ends_with("intrinsics::write_box_via_move"))
        {
            return Err(bail!());
        }
        let mut vals = Vec::with_capacity(4);
        for c in tb.body.children(n).filter(|&c| tb.body.kind[c as usize] != k::ATTR).skip(1) {
            self.not_built(c)?;
            vals.push(self.expr_t(c)?);
        }
        self.args_covered(&vals)?;
        self.final_call(e[1], args, vals, ret, rdst)
    }

    /// `Fx::final_call`.
    fn final_call(&mut self, def: u32, args: Vec<u32>, vals: Vec<Sv>, ret: u32, rdst: Option<u32>) -> B<u32> {
        self.sret_dst = rdst.map(|_| ret);
        let r = self.call_def(def, args, vals, ret);
        self.sret_dst = None;
        r
    }

    /// `Fx::arg_value` makes an argument passed by pointer that is no place in the callee's copy: the call instruction
    /// copies every such argument, so the walk stops there.
    fn not_built(&mut self, a: u32) -> B<()> {
        if !crate::expr::dest_on() || !self.takes_dest(a) {
            return Ok(());
        }
        let t = self.nty(a)?;
        let l = self.tl(t)?;
        if Self::abi(l.size) == 3 && self.tb.adj.get(&a).is_none_or(|x| x.is_empty()) {
            return Err(bail!());
        }
        Ok(())
    }

    /// `Fx::ctor_into`: the call of constructor `def` (node `n`) with its result's place `dst` given, each field made
    /// in its place.
    fn ctor_into(&mut self, def: u32, t: u32, n: u32, dst: u32) -> B<u32> {
        let vi = self.variant_of_def(def);
        let l = self.tl(t)?;
        self.set_variant(dst, t, vi)?;
        let tb = self.tb;
        let argn: Vec<u32> = tb.body.children(n).filter(|&c| tb.body.kind[c as usize] != k::ATTR).skip(1).collect();
        let nf = match self.cx.kind_of(t) {
            Kind::Adt(a) => a.variants.get(vi).map_or(usize::MAX, |v| v.len()),
            _ => usize::MAX,
        };
        if nf != argn.len() {
            return Err(bail!());
        }
        for (i, &a) in argn.iter().enumerate() {
            let off = self.field_off_static(t, vi, i as u32)?;
            let fp = self.ins(op::FIELD, &[dst, off, 0], 0)?;
            let (v, taken) = self.expr_dest(a, fp)?;
            self.part_covered(v.t, i + 1 == argn.len())?;
            if !taken {
                let fl = self.tl(v.t)?;
                self.ins(op::STORE_V, &[fp, v.i, fl.size], 32)?;
            }
        }
        self.ins(op::LOAD_V, &[dst, l.size, l.sc], 32)
    }

    /// `Fx::eval_args` makes an argument but the last a drop entry when it needs drop and the program unwinds: the walk
    /// stops there.
    fn args_covered(&mut self, vals: &[Sv]) -> B<()> {
        if self.m.personality.is_some()
            && vals.len() > 1
            && vals[..vals.len() - 1].iter().any(|v| self.cx.needs_drop(v.t))
        {
            return Err(bail!());
        }
        Ok(())
    }

    /// Whether `call_def` of `def` takes a path the walk covers, as far as `def` alone tells (foreign fns, intrinsics
    /// other than `intr.rs`'s and drop glue do not): checked before the arguments, it stops the walk early.
    pub(super) fn callee_covered(&self, def: u32) -> B<()> {
        if matches!(self.cx.w.kind(def), dk::STRUCT | dk::VARIANT) {
            return Ok(());
        }
        if self.cx.is_foreign(def) {
            return Err(bail!());
        }
        match self.intrinsic_name(def) {
            Some("") => return Err(bail!()),
            Some(_) => return Ok(()),
            None => {}
        }
        if self.cx.f.paths.get(def as usize).is_some_and(|p| {
            p == "core::ptr::drop_glue" || (p.starts_with("core::any::") && p.ends_with("::trait_info_of"))
        }) {
            return Err(bail!());
        }
        Ok(())
    }

    pub(super) fn call_def(&mut self, def: u32, args: Vec<u32>, mut vals: Vec<Sv>, ret: u32) -> B<u32> {
        if matches!(self.cx.w.kind(def), dk::STRUCT | dk::VARIANT) {
            return self.build_ctor(def, ret, &vals);
        }
        self.callee_covered(def)?;
        if let Some(name) = self.intrinsic_name(def) {
            return self.intrinsic(name, &args, &vals, ret);
        }
        let (d, a) = match self.cx.lc.tcx.solver.resolve_instance(def, &args, 0) {
            Instance::Item { def, args } => (def, args),
            // (A method whose trait declaration tracks takes a location through the vtable: not covered.)
            Instance::Virtual { .. } if self.cx.track_caller(def) => return Err(bail!()),
            Instance::Virtual { slot, .. } => return self.virtual_call(slot, vals, ret),
            Instance::Shim { builtin, method, .. } => return self.shim_call(method, builtin, &vals, ret),
            _ => return Err(bail!()),
        };
        // (`Fx::special_item`: `mem::zeroed` lowered in place.)
        if vals.is_empty() && a.len() == 1 && crate::expr::dest_on() {
            let zeroed = *self.cx.zeroed_def.get_or_insert_with(|| {
                let z = self.cx.f.def("core::mem::zeroed");
                z.filter(|&z| self.cx.w.kind(z) == dk::FN)
            });
            if Some(d) == zeroed {
                return Err(bail!());
            }
        }
        if self.cx.track_caller(d) {
            let loc = self.caller_arg()?;
            let lt = self.cx.loc_ref_ty().map_err(|_| bail!())?;
            vals.push(Sv { i: loc, t: lt, place: false });
        }
        let f = self.cx.func_id(self.m, Key::item(d, a));
        self.emit_call(f.0, &vals, ret)
    }

    /// A call through the receiver's vtable (slot `slot`), the receiver's data pointer as `*mut ()`.
    fn virtual_call(&mut self, slot: u32, mut vals: Vec<Sv>, ret: u32) -> B<u32> {
        let recv = *vals.first().ok_or(bail!())?;
        if !self.cx.is_fat(recv.t) {
            return Err(bail!());
        }
        let pt = self.cx.pointee(recv.t).ok_or(bail!())?;
        let pl = self.deref_place(recv, pt)?;
        let thin = self.ins(op::FIELD, &[pl.i, 0, 0], 0)?;
        let data = self.ins(op::BORROW, &[thin], 0)?;
        let vt = self.ins(op::META, &[pl.i], 0)?;
        let fp = self.tmp(TY_PTR)?;
        self.op(OP_LOAD, TY_PTR, 0, super::O::I(fp), super::O::I(vt), super::O::L(slot * 8))?;
        let unit_ptr = self.cx.tcx().mk(tk::PTR_MUT, ty::UNIT, 0);
        vals[0] = Sv { i: data, t: unit_ptr, place: false };
        self.emit_call_to(op::CALL_IND, fp, &vals, ret)
    }

    /// A callee with a `#[rustc_splat]` input (its arguments are grouped into a tuple: `Fx::splat_args`) stops the walk.
    fn not_splat(&mut self, def: u32) -> B<()> {
        let t = self.cx.w.ty_of.get(def as usize).copied().unwrap_or(0);
        if t != 0 && self.cx.tkind(t) == tk::FN_PTR {
            let lid = self.cx.ent(t)[1];
            let hdr = self.cx.tcx().list(lid)[0];
            if concorde_ty::consts::fnh::splat(hdr).is_some() {
                return Err(bail!());
            }
        }
        Ok(())
    }

    /// The builtin shims the walk covers: `Clone::clone` of a `Copy` type is a copy of the bytes.
    fn shim_call(&mut self, method: u32, builtin: &str, vals: &[Sv], ret: u32) -> B<u32> {
        if builtin != "clone" || self.cx.name_of(method) != "clone" {
            return Err(bail!());
        }
        let v = *vals.first().ok_or(bail!())?;
        let pt = self.cx.pointee(v.t).ok_or(bail!())?;
        let pl = self.deref_place(v, pt)?;
        let src = self.ins(op::FIELD, &[pl.i, 0, 0], 0)?;
        let l = self.tl(ret)?;
        let dst = self.ins(op::OBJ, &[l.size, l.align], 32)?;
        self.ins(op::STORE_V, &[dst, src, l.size], 32)?;
        self.ins(op::LOAD_V, &[dst, l.size, l.sc], 32)
    }

    /// `Fx::emit_call` of function `fid` with arguments `vals` and a result of type `ret`.
    pub(super) fn emit_call(&mut self, fid: u32, vals: &[Sv], ret: u32) -> B<u32> {
        self.emit_call_to(op::CALL, fid, vals, ret)
    }

    /// `emit_call` of a direct (`op::CALL`, a function id) or indirect target (`op::CALL_IND`, an instruction).
    fn emit_call_to(&mut self, opc: u32, fid: u32, vals: &[Sv], ret: u32) -> B<u32> {
        if vals.len() >= crate::flat::twin::MAX_ARGS as usize {
            return Err(bail!());
        }
        let r = self.tl(ret)?;
        // (The lowerer's call writes the result where `sret_dst` says.)
        if self.sret_dst == Some(ret) && Self::abi(r.size) == 3 {
            return Err(bail!());
        }
        let mut w: Vec<u32> = Vec::with_capacity(6 + 3 * vals.len());
        w.extend_from_slice(&[fid, r.size, r.align, r.sc, 0, vals.len() as u32]);
        for v in vals {
            let l = self.tl(v.t)?;
            w.extend_from_slice(&[v.i, l.size, l.align]);
        }
        w[4] = (self.cx.tkind(ret) == tk::NEVER) as u32;
        self.ins(opc, &w, 64 + 64 * vals.len() as u32)
    }

    /// `Fx::const_inst`: the value evaluated at compile time (`Fx::const_evaluated`; a constant, else not covered),
    /// or a call of the initializer when the evaluation fails.
    pub(super) fn const_inst(&mut self, def: u32, args: Vec<u32>, t: u32) -> B<u32> {
        let (d, a) = match self.cx.lc.tcx.solver.resolve_instance(def, &args, 0) {
            Instance::Item { def, args } => (def, args),
            _ => return Err(bail!()),
        };
        let key = Key::item(d, a);
        if let Ok(cv) = self.cx.eval_key(key.clone(), t) {
            let l = self.tl(t)?;
            if l.size == 0 {
                return self.ins(op::ZST, &[], 0);
            }
            if cv.bytes.len() != l.size as usize {
                // (The lowerer calls the initializer.)
            } else if l.sc != super::NO_SC && l.sc != TY_I128 as u32 && cv.ptrs.is_empty() {
                let mut b = [0u8; 8];
                b[..cv.bytes.len().min(8)].copy_from_slice(&cv.bytes[..cv.bytes.len().min(8)]);
                return self.konst(l.sc as u8, u64::from_le_bytes(b));
            } else {
                return Err(bail!());
            }
        }
        let f = self.cx.func_id(self.m, key);
        self.emit_call(f.0, &[], t)
    }

    // Constructors (`adt.rs`).

    fn variant_of_def(&self, d: u32) -> usize {
        if self.cx.w.kind(d) == dk::VARIANT {
            let en = self.cx.w.parent(d);
            self.cx.f.variants.get(&en).and_then(|v| v.iter().position(|&x| x == d)).unwrap_or(0)
        } else {
            0
        }
    }

    /// `Fx::build_ctor`: a tuple struct or variant built in a frame object, then loaded.
    fn build_ctor(&mut self, def: u32, t: u32, vals: &[Sv]) -> B<u32> {
        let vi = self.variant_of_def(def);
        let l = self.tl(t)?;
        let p = self.ins(op::OBJ, &[l.size, l.align], 32)?;
        self.set_variant(p, t, vi)?;
        for (i, v) in vals.iter().enumerate() {
            let off = self.field_off_static(t, vi, i as u32)?;
            let fp = self.ins(op::FIELD, &[p, off, 0], 0)?;
            let fl = self.tl(v.t)?;
            self.ins(op::STORE_V, &[fp, v.i, fl.size], 32)?;
        }
        self.ins(op::LOAD_V, &[p, l.size, l.sc], 32)
    }

    /// `Fx::unit_ctor_or_fn`: a unit struct or variant, or a constructor named as a fn item (zero-sized).
    pub(super) fn unit_ctor_or_fn(&mut self, d: u32, t: u32) -> B<u32> {
        if self.cx.tkind(t) == tk::FN_DEF {
            return self.ins(op::ZST, &[], 0);
        }
        let vi = self.variant_of_def(d);
        let l = self.tl(t)?;
        let p = self.ins(op::OBJ, &[l.size, l.align], 32)?;
        self.set_variant(p, t, vi)?;
        self.ins(op::LOAD_V, &[p, l.size, l.sc], 32)
    }

    /// `Fx::set_variant`: the tag (or niche value) of variant `vi`, written into the value at place `p`.
    fn set_variant(&mut self, p: u32, t: u32, vi: usize) -> B<()> {
        let tl = self.cx.tl(t).map_err(|_| bail!())?;
        let Variants::Multiple { tag, tag_encoding, .. } = &tl.l.variants else { return Ok(()) };
        let toff = match &tl.l.fields {
            FieldsShape::Arbitrary { offsets, .. } if !offsets.is_empty() => offsets[0] as u32,
            _ => 0,
        };
        let ir = match prim_ir(tag.primitive()) {
            TY_PTR => TY_I64,
            x => x,
        };
        let val = match *tag_encoding {
            TagEncoding::Direct => {
                let Kind::Adt(adt) = self.cx.kind_of(t) else { return Err(bail!()) };
                *adt.discrs.get(vi).ok_or(bail!())? as u64
            }
            TagEncoding::Niche { untagged_variant, niche_variants: (lo, _), niche_start } => {
                if vi == untagged_variant {
                    return Ok(());
                }
                niche_start.wrapping_add((vi - lo) as u128) as u64
            }
        };
        let c = self.konst(ir, val)?;
        let tp = self.ins(op::FIELD, &[p, toff, 0], 0)?;
        self.st(tp, ir, c)
    }

    // Caller locations and panics (`caller.rs`, `panic.rs`).

    /// `Fx::caller_arg`: the incoming location in a `#[track_caller]` instance, else a `Location` constant for the
    /// current site.
    fn caller_arg(&mut self) -> B<u32> {
        if let Some(s) = self.caller_loc {
            return Ok(s);
        }
        let n = self.site;
        let body = &self.tb.body;
        let byte = if n != NONE && (n as usize) < body.len() {
            match body.tok.get(n as usize).copied() {
                Some(t) if t != NONE && t != 0 => self.cx.site_byte(t),
                _ => body.span[n as usize][0],
            }
        } else {
            NONE
        };
        let off = match self.sc.locs.get(&byte) {
            Some(&o) => o,
            None => {
                let (file, line, col) = self.cx.line_col(byte).unwrap_or_else(|| ("<unknown>".to_string(), 0, 0));
                let o = self.cx.location_data(self.m, &file, line, col).map_err(|_| bail!())?;
                self.sc.locs.insert(byte, o);
                o
            }
        };
        self.ins(op::GADDR, &[off, 0], 16)
    }

    /// `Fx::panic_block`: a block the check jumps to, emitted at the end with the site of now.
    pub(super) fn panic_block(&mut self, lang: &'static str, args: &[u32]) -> B<u32> {
        let blk = self.new_block()?;
        self.panics.push(PanicSite { blk, lang, args: args.to_vec(), site: self.site });
        Ok(blk)
    }

    /// `Fx::emit_panics`: each check's block calls `core::panicking::<lang>(args.., location)`.
    pub(super) fn emit_panics(&mut self) -> B<()> {
        for p in std::mem::take(&mut self.panics) {
            self.place(p.blk)?;
            self.site = p.site;
            let path = format!("core::panicking::{}", p.lang);
            let def = self.cx.f.def(&path).ok_or(bail!())?;
            let usize_ty = ty::UINT0 + 5;
            let vals: Vec<Sv> = p.args.iter().map(|&s| Sv { i: s, t: usize_ty, place: false }).collect();
            self.call_def(def, vec![], vals, ty::NEVER)?;
        }
        Ok(())
    }
}
