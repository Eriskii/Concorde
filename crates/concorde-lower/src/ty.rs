//! Type queries over the solver's interner: substitution, normalization, layout classes, drop needs.

use crate::R;
use crate::cx::Cx;
use concorde_codegen::opcodes::*;
use concorde_layout::TyCx;
use concorde_layout::abi::{Integer, Primitive};
use concorde_layout::data::{BackendRepr, Layout};
use concorde_layout::tycx::Kind;
use concorde_ty::consts::{CONST_TAG, tf, tk, ty};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::goal::Status;
use std::rc::Rc;

/// A concrete type with its layout.
pub struct TL {
    pub ty: u32,
    pub l: Rc<Layout>,
    pub size: u32,
    pub align: u32,
    /// The IR type when the layout is a single scalar.
    pub sc: Option<u8>,
}

impl TL {
    pub fn zst(&self) -> bool {
        self.size == 0
    }
}

pub fn prim_ir(p: Primitive) -> u8 {
    match p {
        Primitive::Int(i, _) => match i {
            Integer::I8 => TY_I8,
            Integer::I16 => TY_I16,
            Integer::I32 => TY_I32,
            Integer::I64 => TY_I64,
            Integer::I128 => TY_I128,
        },
        // `f16` and `f128` move as their bits (the IR has no arithmetic for them; the ops that would need it fail).
        Primitive::Float(f) => match f.size() {
            2 => TY_I16,
            4 => TY_F32,
            8 => TY_F64,
            _ => TY_I128,
        },
        Primitive::Pointer => TY_PTR,
    }
}

impl Cx<'_> {
    pub fn tcx(&mut self) -> &mut Tcx {
        &mut self.lc.tcx.solver.tcx
    }
    /// A pattern type's synthetic id (a field of a niche type, from the layout's shapes) answers as its base type.
    pub fn tkind(&mut self, t: u32) -> u32 {
        let t = self.lc.tcx.unpat(t);
        if t == 0 || t == u32::MAX || t & CONST_TAG != 0 { 0 } else { self.tcx().kind(t) }
    }
    pub fn ent(&mut self, t: u32) -> [u32; 4] {
        let t = self.lc.tcx.unpat(t);
        self.tcx().ent(t)
    }
    pub fn list(&mut self, l: u32) -> Vec<u32> {
        self.tcx().list(l).to_vec()
    }
    /// Arguments of an ADT, fn def or closure type.
    pub fn targs(&mut self, t: u32) -> Vec<u32> {
        let e = self.ent(t);
        self.list(e[2])
    }

    /// Substitutes `args` into `t`, normalizes the projections that appear and evaluates const lengths.
    pub fn mono(&mut self, t: u32, args: &[u32]) -> R<u32> {
        let s = self.tcx().subst(t, args);
        let s = self.norm(s)?;
        self.eval_consts(s, args)
    }

    /// Replaces opaque `impl Trait` types by the hidden type of their defining fn's body: the part of the body's return
    /// type at the opaque's position in the declared one (`Option<impl Write>` against `Option<Stderr>`).
    pub fn reveal(&mut self, t: u32) -> R<u32> {
        if t == 0 || t & CONST_TAG != 0 || self.tcx().arg_flags(t) & tf::HAS_OPAQUE == 0 {
            return Ok(t);
        }
        let e = self.ent(t);
        if e[0] == tk::ALIAS_OPAQUE {
            let f = self.w.parent(e[1]);
            let tb = self.body_of(f)?;
            let decl = self.w.ty_of[f as usize];
            let mut hidden = tb.ret;
            if decl != 0 && self.tkind(decl) == tk::FN_PTR {
                let dl = self.ent(decl)[1];
                let l = self.list(dl);
                if let Some(h) = self.opaque_at(l[l.len() - 1], tb.ret, e[1]) {
                    hidden = h;
                }
            }
            let args = self.list(e[2]);
            let h = self.tcx().subst(hidden, &args);
            return self.reveal(h);
        }
        let mut kids = vec![];
        self.tcx().kids(t, &mut kids);
        let mut new = vec![];
        for k in kids {
            new.push(self.reveal(k)?);
        }
        Ok(self.tcx().rebuild(t, &new))
    }

    /// Field types that hold an opaque type (only a type alias `impl Trait` can: `Inner::Captured(LazyLock<Capture,
    /// LazyResolve>)` in `std::backtrace`) get its hidden type in the ADT table, which the layout reads without the
    /// typed bodies. Before the lowering shards share the table.
    pub fn reveal_field_opaques(&mut self) -> R<()> {
        let mut todo: Vec<(u32, usize, usize, u32)> = vec![];
        for (&def, info) in self.lc.tcx.table().adts.iter() {
            for (vi, v) in info.variants.iter().enumerate() {
                for (fi, f) in v.iter().enumerate() {
                    if let concorde_layout::Field::Ty(t) = *f
                        && t != 0
                        && t & CONST_TAG == 0
                        && self.lc.tcx.solver.tcx.arg_flags(t) & tf::HAS_OPAQUE != 0
                    {
                        todo.push((def, vi, fi, t));
                    }
                }
            }
        }
        // In def order: the types the reveal interns do not depend on the table's hash order.
        todo.sort_unstable();
        let mut done = vec![];
        for (def, vi, fi, t) in todo {
            // A field whose defining body does not check keeps the opaque (its layout fails as before).
            if let Ok(r) = self.reveal(t) {
                done.push((def, vi, fi, r));
            }
        }
        let Some(table) = self.lc.tcx.table_mut() else { return Err("the ADT table is shared already".into()) };
        for (def, vi, fi, r) in done {
            if let Some(f) = table.adts.get_mut(&def).and_then(|a| a.variants.get_mut(vi)).and_then(|v| v.get_mut(fi)) {
                *f = concorde_layout::Field::Ty(r);
            }
        }
        Ok(())
    }

    /// The part of `body` (a body's return type) at the position of the opaque `op` in `decl` (its declared one).
    fn opaque_at(&mut self, decl: u32, body: u32, op: u32) -> Option<u32> {
        if decl == 0 || decl & CONST_TAG != 0 || self.tcx().arg_flags(decl) & tf::HAS_OPAQUE == 0 {
            return None;
        }
        let e = self.ent(decl);
        if e[0] == tk::ALIAS_OPAQUE {
            return (e[1] == op).then_some(body);
        }
        if body == 0 || body & CONST_TAG != 0 || self.tkind(body) != e[0] {
            return None;
        }
        let (mut dk, mut bk) = (vec![], vec![]);
        self.tcx().kids(decl, &mut dk);
        self.tcx().kids(body, &mut bk);
        if dk.len() != bk.len() {
            return None;
        }
        dk.into_iter().zip(bk).find_map(|(d, b)| self.opaque_at(d, b, op))
    }

    pub fn norm(&mut self, s: u32) -> R<u32> {
        let s = self.reveal(s)?;
        if s == 0 || s & CONST_TAG != 0 || self.tcx().arg_flags(s) & (tf::HAS_PROJ | tf::HAS_OPAQUE) == 0 {
            return Ok(s);
        }
        let sol = self.lc.tcx.solver.normalize(s, 0);
        match sol.ans.status {
            Status::Ok | Status::Rigid if sol.ans.term != u32::MAX && sol.ans.term != 0 => {
                Ok(self.lc.tcx.solver.term(&sol))
            }
            st => Err(format!("cannot normalize {}: {st:?}", self.show(s))),
        }
    }

    pub fn show(&mut self, t: u32) -> String {
        let f = self.f;
        let view = self.lc.tcx.solver.tcx.view();
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| concorde_ty::print::Printer::new(view, f).ty(t)))
            .unwrap_or_else(|_| format!("type#{t}"))
    }

    pub fn tl(&mut self, t: u32) -> R<Rc<TL>> {
        if let Some(x) = self.tls.get(&t) {
            return Ok(x.clone());
        }
        self.fix_shapes(t)?;
        self.measure_coros(t)?;
        // `&[]` whose element type the checker left open (`[_; 0]`): no bytes, and the strictest alignment, so the
        // pointer suits any element the slice is used as.
        if self.tkind(t) == tk::ARRAY {
            let e = self.ent(t);
            let len = self.list(e[2]);
            if self.tkind(e[1]) == tk::INFER
                && len.len() >= 3
                && len[0] == concorde_ty::consts::ck::VALUE
                && len[2] == 0
            {
                let z = self.tcx().mk(tk::ARRAY, ty::UINT0 + 4, e[2]);
                let x = self.tl(z)?;
                self.tls.insert(t, x.clone());
                return Ok(x);
            }
        }
        let l = self.lc.layout_of(t).map_err(|e| format!("layout of {}: {e:?}", self.show(t)))?;
        let sc = match l.backend_repr {
            BackendRepr::Scalar(s) => Some(prim_ir(s.primitive())),
            _ => None,
        };
        let x = Rc::new(TL { ty: t, size: l.size as u32, align: l.align as u32, l, sc });
        self.tls.insert(t, x.clone());
        Ok(x)
    }

    pub fn is_unit(&mut self, t: u32) -> bool {
        t == ty::UNIT
    }

    /// `(pointee, mutable)` of a reference or raw pointer.
    pub fn pointee(&mut self, t: u32) -> Option<u32> {
        match self.tkind(t) {
            tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT => Some(self.ent(t)[1]),
            _ => None,
        }
    }

    /// The pointee of a `Box<T, A>`.
    pub fn box_inner(&mut self, t: u32) -> Option<u32> {
        if self.tkind(t) != tk::ADT || self.ent(t)[1] != self.sess.lang.boxed {
            return None;
        }
        self.targs(t).first().copied()
    }

    /// Whether pointers to `t` carry metadata (slices, `str`, `dyn`).
    pub fn is_unsized(&mut self, t: u32) -> bool {
        match self.tkind(t) {
            tk::SLICE | tk::STR | tk::DYN => true,
            tk::ADT | tk::TUPLE => self.tl(t).map(|x| !x.l.is_sized()).unwrap_or(false),
            _ => false,
        }
    }

    pub fn is_fat(&mut self, ptr_ty: u32) -> bool {
        match self.pointee(ptr_ty) {
            Some(p) => self.is_unsized(p),
            None => false,
        }
    }

    pub fn kind_of(&mut self, t: u32) -> Kind<u32> {
        self.lc.tcx.kind(t)
    }

    /// Does dropping a value of `t` run any code?
    pub fn needs_drop(&mut self, t: u32) -> bool {
        if let Some(&r) = self.nd.get(&t) {
            return r;
        }
        self.nd.insert(t, false);
        let r = match self.kind_of(t) {
            Kind::Dyn => true,
            Kind::Array(e, n) => n != Some(0) && self.needs_drop(e),
            Kind::Slice(e) => self.needs_drop(e),
            Kind::Tuple(v) | Kind::Closure(v) => v.into_iter().any(|x| self.needs_drop(x)),
            // A coroutine's drop runs its body's drop path (`coro.rs`).
            Kind::Coroutine(..) => true,
            Kind::Adt(a) => {
                let e = self.ent(t);
                if self.f.paths.get(e[1] as usize).is_some_and(|p| p == "core::mem::manually_drop::ManuallyDrop") {
                    false
                } else {
                    self.has_drop_impl(t) || a.variants.iter().flatten().any(|&x| self.needs_drop(x))
                }
            }
            _ => false,
        };
        self.nd.insert(t, r);
        r
    }

    pub fn has_drop_impl(&mut self, t: u32) -> bool {
        let drop_tr = self.w.lang_def[concorde_ty::solve_cpu::consts::lk::DROP as usize - 1];
        if drop_tr == u32::MAX {
            return false;
        }
        let sol = self.lc.tcx.solver.select(drop_tr, &[t], 0);
        sol.ans.status == Status::Ok
    }
}
