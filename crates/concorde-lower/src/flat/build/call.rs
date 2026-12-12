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
        if self.nk(n) == k::E_METHOD {
            let (def, a) = tb.callee.get(&n).ok_or(bail!())?;
            let mut args = Vec::with_capacity(a.len());
            for &x in a {
                args.push(self.mono(x)?);
            }
            let mut vals = Vec::with_capacity(4);
            for c in tb.body.children(n) {
                let ck = self.nk(c);
                if ck != k::ATTR && ck != k::PATH_SEG {
                    vals.push(self.expr_t(c)?);
                }
            }
            // rustc's `fn_span` of a method call starts at the method name.
            if let Some(seg) = tb.body.children(n).find(|&c| self.nk(c) == k::PATH_SEG) {
                self.site = seg;
            }
            return self.call_def(*def, args, vals, ret);
        }
        let callee = self.kid(n, 0)?;
        let ct = self.nty(callee)?;
        if self.cx.tkind(ct) != tk::FN_DEF {
            return Err(bail!());
        }
        let e = self.cx.ent(ct);
        let args = self.cx.list(e[2]);
        let mut vals = Vec::with_capacity(4);
        for c in tb.body.children(n).filter(|&c| tb.body.kind[c as usize] != k::ATTR).skip(1) {
            vals.push(self.expr_t(c)?);
        }
        self.call_def(e[1], args, vals, ret)
    }

    pub(super) fn call_def(&mut self, def: u32, args: Vec<u32>, mut vals: Vec<Sv>, ret: u32) -> B<u32> {
        let w = self.cx.w;
        if matches!(w.kind(def), dk::STRUCT | dk::VARIANT) {
            return self.build_ctor(def, ret, &vals);
        }
        if self.cx.is_foreign(def) {
            return Err(bail!());
        }
        if let Some(path) = self.cx.f.paths.get(def as usize)
            && (path.starts_with("core::intrinsics::")
                || path.starts_with("alloc::intrinsics::")
                || path == "core::ptr::drop_glue")
        {
            return Err(bail!());
        }
        let (d, a) = match self.cx.lc.tcx.solver.resolve_instance(def, &args, 0) {
            Instance::Item { def, args } => (def, args),
            _ => return Err(bail!()),
        };
        if self.cx.track_caller(d) {
            let loc = self.caller_arg()?;
            let lt = self.cx.loc_ref_ty().map_err(|_| bail!())?;
            vals.push(Sv { i: loc, t: lt, place: false });
        }
        let f = self.cx.func_id(self.m, Key::item(d, a));
        self.emit_call(f.0, &vals, ret)
    }

    /// `Fx::emit_call` of function `fid` with arguments `vals` and a result of type `ret`.
    pub(super) fn emit_call(&mut self, fid: u32, vals: &[Sv], ret: u32) -> B<u32> {
        if vals.len() >= crate::flat::twin::MAX_ARGS as usize {
            return Err(bail!());
        }
        let r = self.tl(ret)?;
        let mut w: Vec<u32> = Vec::with_capacity(6 + 3 * vals.len());
        w.extend_from_slice(&[fid, r.size, r.align, r.sc, 0, vals.len() as u32]);
        for v in vals {
            let l = self.tl(v.t)?;
            w.extend_from_slice(&[v.i, l.size, l.align]);
        }
        w[4] = (self.cx.tkind(ret) == tk::NEVER) as u32;
        self.ins(op::CALL, &w, 64 + 64 * vals.len() as u32)
    }

    pub(super) fn const_inst(&mut self, def: u32, args: Vec<u32>, t: u32) -> B<u32> {
        let (d, a) = match self.cx.lc.tcx.solver.resolve_instance(def, &args, 0) {
            Instance::Item { def, args } => (def, args),
            _ => return Err(bail!()),
        };
        let f = self.cx.func_id(self.m, Key::item(d, a));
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
        let (file, line, col) = self.cx.line_col(byte).unwrap_or_else(|| ("<unknown>".to_string(), 0, 0));
        let off = self.cx.location_data(self.m, &file, line, col).map_err(|_| bail!())?;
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
