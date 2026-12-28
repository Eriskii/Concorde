//! Casts, references, adjusted types and enum discriminants.

use crate::R;
use crate::expr::{St, V};
use crate::expr_ops::bits;
use crate::fx::{Fx, Pl, Under};
use crate::inst::Key;
use concorde_check::ast::k;
use concorde_check::cx::Adj;
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_layout::data::Variants;
use concorde_layout::tycx::Kind;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::tk;

impl Fx<'_, '_, '_> {
    /// The type of `n` after adjustments.
    pub fn ety(&mut self, n: u32) -> R<u32> {
        let mut t = self.nty(n)?;
        if let Some(adjs) = self.tb.adj.get(&n).cloned() {
            for a in adjs {
                t = match a {
                    concorde_check::cx::Adj::Deref { overloaded: false } => {
                        self.cx.pointee(t).or_else(|| self.cx.box_inner(t)).ok_or("deref type")?
                    }
                    concorde_check::cx::Adj::Deref { overloaded: true } => self.overloaded_deref_ty(t)?,
                    concorde_check::cx::Adj::Borrow { mutable } => {
                        self.cx.tcx().mk(if mutable { tk::REF_MUT } else { tk::REF }, t, 0)
                    }
                    _ => match self.tb.coerce_to.get(&n).copied() {
                        Some(x) => self.mono(x)?,
                        None => t,
                    },
                };
            }
        }
        Ok(t)
    }

    /// Whether the `&` expression `n` gives a raw pointer: `&raw`, and `&mut x as *mut T` or a `&mut x` where a `*mut T`
    /// is expected, whose pointer may leave its field as well.
    pub fn gives_raw(&mut self, n: u32) -> bool {
        if self.fl(n) & k::F_REF_RAW != 0 {
            return true;
        }
        let mut e = n;
        loop {
            if self.tb.adj.get(&e).is_some_and(|a| a.contains(&Adj::MutToConst)) {
                return true;
            }
            let up = self.tb.body.parent[e as usize];
            match if up == u32::MAX { k::E_REF } else { self.nk(up) } {
                k::E_PAREN => e = up,
                k::E_CAST => {
                    let to = self.tb.ty[up as usize];
                    return matches!(self.cx.tkind(to), tk::PTR_CONST | tk::PTR_MUT);
                }
                _ => return false,
            }
        }
    }

    pub fn ref_expr(&mut self, n: u32) -> R<V> {
        let op = self.kids(n)[0];
        let saved = self.extending;
        let promoted = self.fl(n) & k::F_REF_MUT == 0 && self.promotable(op)?;
        // `&CONST[i]`: the constant array is promoted and indexed in place (the element outlives the frame).
        if !promoted && self.fl(n) & k::F_REF_MUT == 0 {
            let mut e = op;
            while self.nk(e) == k::E_PAREN {
                e = self.kids(e)[0];
            }
            if self.nk(e) == k::E_INDEX {
                let base = self.kids(e)[0];
                let bt = self.nty(base)?;
                self.promote_base = self.cx.tkind(bt) == tk::ARRAY && self.promotable(base)?;
            }
        }
        let min_align = if promoted || self.promote { self.promoted_proj_align(op)? } else { 1 };
        let pc = if promoted {
            let t = self.ety(op)?;
            self.promoted_const_aligned(op, t, min_align)?.map(|pl| (pl, t))
        } else {
            None
        };
        let (pl, t) = match pc {
            Some(x) => x,
            None => {
                let pe = std::mem::replace(&mut self.place_ext, Under::Ref(n));
                let r = self.ref_operand(op, promoted, min_align);
                self.place_ext = pe;
                r?
            }
        };
        if self.fl(n) & (k::F_REF_MUT | k::F_REF_RAW) != 0 {
            self.reinit_variants(op);
        }
        self.extending = saved;
        let _ = t;
        let pl = self.raw_base(pl, n);
        Ok(self.ptr_v(pl))
    }

    /// Effective minimum alignment of a promoted place `&op` inherited from enclosing field/tuple containers
    /// (e.g. `&ALIGNED_TAGS.tags` where `ALIGNED_TAGS` has `align = 16` via `_align: [__m128i; 0]` and `.tags` is at
    /// offset `0`, while `[Tag; 16]` itself has `align = 1`).
    pub(crate) fn promoted_proj_align(&mut self, mut e: u32) -> R<u32> {
        let mut cum_off = 0u64;
        let mut best = 1u32;
        loop {
            match self.nk(e) {
                k::E_PAREN => e = self.kids(e)[0],
                k::E_FIELD | k::E_TUPLE_FIELD => {
                    let base = self.kids(e)[0];
                    if self.tb.adj.get(&base).is_some_and(|a| !a.is_empty()) {
                        break;
                    }
                    let Ok(bt) = self.nty(base) else { break };
                    let Ok(fi) = self.field_index(e, bt) else { break };
                    let Ok(btl) = self.tl(bt) else { break };
                    let Ok(foff) = self.field_off(&btl, 0, fi) else { break };
                    cum_off = cum_off.saturating_add(foff as u64);
                    let ba = btl.align.max(1);
                    best = best.max(offset_align(ba, cum_off));
                    e = base;
                }
                _ => break,
            }
        }
        Ok(best)
    }

    /// The place `&op` borrows, lowered where it stands.
    fn ref_operand(&mut self, op: u32, promoted: bool, min_align: u32) -> R<(Pl, u32)> {
        Ok(match self.adjusted(op)? {
            St::Vl(v, t) if self.promote || promoted => (self.promoted_place_aligned(v, t, min_align)?, t),
            St::P(pl, t) if promoted => {
                let tl = self.tl(t)?;
                let v = self.load_v(pl, &tl);
                (self.promoted_place_aligned(v, t, min_align)?, t)
            }
            st => self.into_place(st)?,
        })
    }

    fn install_promoted(
        &mut self,
        cv: &std::rc::Rc<crate::ceval::CVal>,
        size: u32,
        min_align: u32,
        allow_rodata: bool,
    ) -> R<Option<Pl>> {
        if cv.bytes.len() != size as usize {
            return Ok(None);
        }
        let (in_ro, off) = self.cx.install_rodata_or_data(self.b.m, cv, min_align, allow_rodata)?;
        let p = self.tmp(TY_PTR);
        self.b.global_addr(p, in_ro, off);
        Ok(Some(Pl { b: crate::fx::Base::Ptr(p), off: 0, meta: None }))
    }

    /// Evaluates and installs promoted constant `op` once per content in rodata (when freeze + reloc-free) or data.
    pub(crate) fn promoted_const(&mut self, op: u32, t: u32) -> R<Option<Pl>> {
        let min_align = self.promoted_proj_align(op)?;
        self.promoted_const_aligned(op, t, min_align)
    }

    pub(crate) fn promoted_const_aligned(&mut self, op: u32, t: u32, min_align: u32) -> R<Option<Pl>> {
        if self.promote || self.cx.ceval.mode {
            return Ok(None);
        }
        let tl = self.tl(t)?;
        if tl.size == 0 {
            return Ok(None);
        }
        let args = self.args.clone();
        let Ok(cv) = self.cx.eval_promoted(self.tb.def, op, &args, t) else { return Ok(None) };
        let freeze = self.cx.freeze(t);
        self.install_promoted(&cv, tl.size, min_align, freeze)
    }

    /// Promotes a borrowed constant item into the data image rather than copying it into the frame.
    pub(crate) fn promoted_borrowed_const(&mut self, n: u32) -> R<Option<(Pl, u32)>> {
        if self.promote || self.cx.ceval.mode || self.nk(n) != k::E_PATH {
            return Ok(None);
        }
        let def = match self.tb.callee.get(&n) {
            Some(&(d, _)) => d,
            None => {
                let r = self.tb.body.res[n as usize];
                if res::class(r) != res::DEF {
                    return Ok(None);
                }
                res::payload(r)
            }
        };
        if !matches!(self.cx.w.kind(def), dk::CONST | dk::ASSOC_CONST) {
            return Ok(None);
        }
        let t = self.nty(n)?;
        let derefs = self.tb.adj.get(&n).is_some_and(|a| a.iter().any(|x| matches!(x, Adj::Deref { .. })));
        let size = self.tl(t)?.size;
        if (derefs && self.cx.tkind(t) != tk::ARRAY) || self.cx.needs_drop(t) || !self.cx.freeze(t) || size == 0 {
            return Ok(None);
        }
        let args = self.mono_callee(n)?.map_or_else(Vec::new, |(_, a)| a);
        if args.is_empty() && self.cx.w.kind(self.cx.w.parent(def)) == dk::TRAIT {
            return Ok(None);
        }
        let concorde_ty::solve_cpu::Instance::Item { def: d, args: a } = self.cx.resolve_instance(def, &args) else {
            return Ok(None);
        };
        let Ok(cv) = self.cx.eval_key(Key::item(d, a), t) else { return Ok(None) };
        Ok(self.install_promoted(&cv, size, 1, true)?.map(|pl| (pl, t)))
    }

    /// Promotes a constant item or promotable constant rvalue borrowed by an immutable autoref adjustment (e.g.
    /// `[SpaceId::Initial, SpaceId::Handshake, SpaceId::Data].iter()` returning a `&'static` slice iterator) directly
    /// into rodata/data so the borrowed temporary never dangles on the caller's stack frame.
    pub(crate) fn promoted_borrowed_rvalue(&mut self, n: u32, adjs: &[Adj]) -> R<Option<(Pl, u32)>> {
        if let Some(hit) = self.promoted_borrowed_const(n)? {
            return Ok(Some(hit));
        }
        if self.promote || self.cx.ceval.mode {
            return Ok(None);
        }
        let t = self.nty(n)?;
        let derefs = adjs.iter().any(|x| matches!(x, Adj::Deref { .. }));
        if derefs && self.cx.tkind(t) != tk::ARRAY {
            return Ok(None);
        }
        if !self.promotable_autoref(n)? {
            return Ok(None);
        }
        let tl = self.tl(t)?;
        if tl.size == 0 {
            return Ok(None);
        }
        let args = self.args.clone();
        let Ok(cv) = self.cx.eval_promoted_raw(self.tb.def, n, &args, t) else { return Ok(None) };
        let min_align = self.promoted_proj_align(n)?;
        let freeze = self.cx.freeze(t);
        Ok(self.install_promoted(&cv, tl.size, min_align, freeze)?.map(|pl| (pl, t)))
    }

    /// `x.use` (ergonomic_clones, rustc's `ExprKind::ByUse`): a copy of a `Copy` operand, `Clone::clone(&x)` of a
    /// `UseCloned` one, else the operand moved.
    pub fn use_expr(&mut self, n: u32) -> R<V> {
        let op = self.kids(n)[0];
        let t = self.nty(op)?;
        if !self.use_clones(t) {
            return self.expr(op);
        }
        let (pl, _) = {
            let st = self.adjusted(op)?;
            self.into_place(st)?
        };
        let a = self.addr(pl);
        self.clone_at(V::Sc(a, TY_PTR), t)
    }

    /// Whether a by-use of a `t` (`x.use`, a `use ||` capture) is a clone: `t: UseCloned` and not `Copy`.
    pub fn use_clones(&mut self, t: u32) -> bool {
        let holds = |s: &mut Self, path: &str| {
            let tr = s.cx.f.lookup(path);
            tr != u32::MAX && s.cx.lc.tcx.solver.select(tr, &[t], 0).ans.status == concorde_ty::solve_cpu::Status::Ok
        };
        holds(self, "core::clone::UseCloned") && !holds(self, "core::marker::Copy")
    }

    /// `Clone::clone(addr)` of the `t` at `addr`.
    pub fn clone_at(&mut self, addr: V, t: u32) -> R<V> {
        let clone_tr = self.cx.f.lookup("core::clone::Clone");
        let clone = self.cx.trait_fn(clone_tr, "clone")?;
        let rt = self.cx.tcx().mk(tk::REF, t, 0);
        self.call_def(clone, vec![t], vec![(addr, rt)], t)
    }

    pub(crate) fn promoted_place(&mut self, v: V, t: u32) -> R<Pl> {
        self.promoted_place_aligned(v, t, 1)
    }

    pub(crate) fn promoted_place_aligned(&mut self, v: V, t: u32, min_align: u32) -> R<Pl> {
        let tl = self.tl(t)?;
        let align = tl.align.max(min_align).max(1);
        // A zero-sized constant has no allocation: its address is its alignment (rustc's dangling well-aligned
        // pointer: `&() as *const () as usize` is 1, `&[] as &[u32]` points at 4).
        // In const evaluation it is an allocation of its own (`interp::ZST_BASE`), which its value turns back into the
        // alignment.
        if tl.size == 0 {
            let base = if self.cx.ceval.mode { crate::interp::ZST_BASE } else { 0 };
            let p = self.konst(TY_I64, base + align as u64);
            return Ok(Pl { b: crate::fx::Base::Ptr(p), off: 0, meta: None });
        }
        let off = self.b.m.add_data(&vec![0u8; tl.size.max(1) as usize], align as usize);
        let f = self.cx.cur_fn;
        self.cx.log_item(off, tl.size.max(1) as usize, align as usize, crate::merge::ik::OWNED, f);
        let p = self.tmp(TY_PTR);
        self.b.global_addr(p, false, off);
        let pl = Pl { b: crate::fx::Base::Ptr(p), off: 0, meta: None };
        self.store_v(pl, v, &tl);
        Ok(pl)
    }

    pub fn cast(&mut self, n: u32) -> R<V> {
        let e = self.kids(n)[0];
        let tt = self.nty(n)?;
        let (v, st) = match self.captured_reborrow_cast(e, tt)? {
            Some(vs) => vs,
            None => self.expr_t(e)?,
        };
        // Types that differ only in their binders (`Box<for<'a> fn(&'a u8)> as Box<fn(&'static u8)>`, subtyping in
        // rustc) are the same value.
        if st == tt || self.cx.tcx().same_mod_binders(st, tt) {
            return Ok(v);
        }
        let (sk, tk_) = (self.cx.tkind(st), self.cx.tkind(tt));
        if sk == tk::NEVER {
            return Ok(V::Zst);
        }
        // Pointer casts (an array pointer to a slice pointer is an unsizing).
        if matches!(sk, tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT)
            && matches!(tk_, tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT)
        {
            let (fp, tp) = (self.cx.pointee(st).unwrap(), self.cx.pointee(tt).unwrap());
            if matches!(sk, tk::REF | tk::REF_MUT)
                && let Some(v) = self.deref_cast(v, st, fp, tp, tk_ == tk::REF_MUT)?
            {
                return Ok(v);
            }
            if self.cx.is_unsized(tp) && !self.cx.is_unsized(fp) || self.cx.is_upcast(fp, tp) {
                let (d, old) = self.ptr_parts(v, st)?;
                let meta = self.unsize_meta(fp, tp, old)?;
                return Ok(self.fat_v(d, meta));
            }
            let (fat_s, fat_t) = (self.cx.is_fat(st), self.cx.is_fat(tt));
            if fat_s && !fat_t {
                let (d, _) = self.ptr_parts(v, st)?;
                return Ok(V::Sc(d, TY_PTR));
            }
            return Ok(v);
        }
        // `Box<[T; N]> as Box<[T]>`: an unsizing cast of a `CoerceUnsized` struct.
        if sk == tk::ADT && tk_ == tk::ADT {
            return self.unsize_value(v, st, tt);
        }
        if sk == tk::ADT {
            // Fieldless enum to integer: the discriminant.
            let (ty, _) = self.cx.tint(tt).ok_or("enum cast target")?;
            let tl = self.tl(st)?;
            let pl = self.v_place(v, &tl);
            let (d, dty) = self.discr_value(pl, st)?;
            // A signed discriminant type's value (sign-extended to 64 bits) widens with its sign (`-1 as i128`).
            let signed = matches!(self.cx.kind_of(st), Kind::Adt(a) if a.repr.discr_type().is_signed());
            return Ok(V::Sc(self.int_conv(d, dty, ty, signed), ty));
        }
        if matches!(sk, tk::FN_DEF) {
            let p = self.fn_item_ptr(st)?;
            return Ok(V::Sc(p, TY_PTR));
        }
        self.scalar_cast(v, st, tt)
    }

    /// Reborrow cast inside a closure (`m as &mut str`, `m as &T`, `m as *mut T`, `m as *const T` for `m: &mut T`):
    /// `capture_use` captures `*m` (`[PK::Deref]`) instead of moving `m`, and `E_CAST` carries no `Adj::Deref` on `e`,
    /// so reconstruct `m`'s pointer value directly from the captured dereferenced place (`anyhow` `test_ensure::test_as`).
    fn captured_reborrow_cast(&mut self, e: u32, tt: u32) -> R<Option<(V, u32)>> {
        if self.clo.is_none()
            || !matches!(self.cx.tkind(tt), tk::PTR_MUT | tk::PTR_CONST | tk::REF | tk::REF_MUT)
            || self.tb.adj.get(&e).is_some_and(|a| !a.is_empty())
        {
            return Ok(None);
        }
        let st = self.nty(e)?;
        if self.cx.tkind(st) != tk::REF_MUT {
            return Ok(None);
        }
        let Some((var, mut projs)) = self.chain_of_named(e) else { return Ok(None) };
        let var = self.binding_root(var);
        if projs.is_empty() && self.locals.contains_key(&var) {
            return Ok(None);
        }
        if self.capture_prefix(var, &projs)?.is_some() {
            return Ok(None);
        }
        projs.push(concorde_check::capture_place::PK::Deref);
        let Some((pl, _)) = self.capture_place(var, &projs)? else { return Ok(None) };
        Ok(Some((self.ptr_v(pl), st)))
    }

    /// `&x as &U` where the reference coerces by dereferencing its pointee (`&String as &str`, `&Box<[i32]> as &[_]`):
    /// rustc's coercion autoderefs (through boxes, references and `Deref` impls) to `U`, or to what unsizes to it,
    /// and reborrows; the checker leaves the steps out of the operand's adjustments (and `_` in the target). `None`
    /// for the other pointer casts: an unsizing of the pointee itself (an array, a trait object, a struct's tail) or
    /// of a pointee that is not a box, a reference or an ADT.
    fn deref_cast(&mut self, v: V, st: u32, fp: u32, tp: u32, want_mut: bool) -> R<Option<V>> {
        let first = self.cx.tkind(fp);
        if self.fits_ty(fp, tp)
            || self.cx.tkind(tp) == tk::DYN
            || !matches!(first, tk::ADT | tk::REF | tk::REF_MUT)
            || (first == tk::ADT && self.cx.tkind(tp) == tk::ADT && self.cx.ent(fp)[1] == self.cx.ent(tp)[1])
        {
            return Ok(None);
        }
        let (d, m) = self.ptr_parts(v, st)?;
        let (mut pl, mut t) = (Pl { b: crate::fx::Base::Ptr(d), off: 0, meta: m }, fp);
        for _ in 0..8 {
            if self.cx.box_inner(t).is_some() {
                (pl, t) = self.box_deref(pl, t)?;
            } else if matches!(self.cx.tkind(t), tk::REF | tk::REF_MUT) {
                let pt = self.cx.pointee(t).unwrap();
                let tl = self.tl(t)?;
                let pv = self.load_v(pl, &tl);
                let (d, m) = self.ptr_parts(pv, t)?;
                (pl, t) = (Pl { b: crate::fx::Base::Ptr(d), off: 0, meta: m }, pt);
            } else if self.cx.tkind(t) == tk::ADT {
                let (target, p2) = self.overloaded_deref(pl, t, want_mut)?;
                (pl, t) = (p2, target);
            } else {
                return Ok(None);
            }
            if self.fits_ty(t, tp) {
                return Ok(Some(self.ptr_v(pl)));
            }
            // `[T; N]` reached for a `[T]` target.
            if self.cx.tkind(t) == tk::ARRAY && self.cx.tkind(tp) == tk::SLICE {
                let (et, n) = self.array_parts(t)?;
                let te = self.cx.ent(tp)[1];
                if self.fits_ty(et, te) {
                    let a = self.addr(pl);
                    let m = self.konst(TY_I64, n);
                    return Ok(Some(self.fat_v(a, m)));
                }
            }
        }
        Ok(None)
    }

    /// Whether `t` is `want`, where `want` may hold `_` (anything there).
    fn fits_ty(&mut self, t: u32, want: u32) -> bool {
        use concorde_ty::consts::CONST_TAG;
        if (t | want) & CONST_TAG != 0 {
            return t == want;
        }
        if t == want || self.cx.tcx().same_mod_binders(t, want) || self.cx.tkind(want) == tk::INFER {
            return true;
        }
        let k = self.cx.tkind(t);
        if k != self.cx.tkind(want) {
            return false;
        }
        match k {
            tk::SLICE | tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT => {
                let (a, b) = (self.cx.ent(t)[1], self.cx.ent(want)[1]);
                self.fits_ty(a, b)
            }
            tk::ADT | tk::TUPLE => {
                let (et, ew) = (self.cx.ent(t), self.cx.ent(want));
                let i = if k == tk::ADT { 2 } else { 1 };
                if k == tk::ADT && et[1] != ew[1] {
                    return false;
                }
                let (la, lb) = (self.cx.list(et[i]), self.cx.list(ew[i]));
                la.len() == lb.len() && la.iter().zip(&lb).all(|(&a, &b)| self.fits_ty(a, b))
            }
            _ => false,
        }
    }

    /// `v as tt` between integers and floats of any width.
    pub fn scalar_cast(&mut self, v: V, st: u32, tt: u32) -> R<V> {
        if self.is_f128(st) || self.is_f128(tt) {
            return self.cast_f128(v, st, tt);
        }
        if self.is_f16(st) || self.is_f16(tt) {
            return self.cast_f16(v, st, tt);
        }
        self.num_cast(v, st, tt)
    }

    /// `v as tt` between integers and floats (`f32`, `f64`).
    pub fn num_cast(&mut self, v: V, st: u32, tt: u32) -> R<V> {
        if st == tt {
            return Ok(v);
        }
        // A wide pointer to an integer (no such cast in Rust: a `_` the checker made a slice, `&l as *const _ as
        // usize`): its address, as the thin pointer rustc infers.
        if self.cx.is_fat(st) && self.cx.tint(tt).is_some() {
            let (d, _) = self.ptr_parts(v, st)?;
            let usize_t = concorde_ty::consts::ty::UINT0 + 5;
            return self.num_cast(V::Sc(d, TY_PTR), usize_t, tt);
        }
        let (sfl, tfl) = (self.cx.tfloat(st), self.cx.tfloat(tt));
        let sint = self.cx.tint(st);
        let tint = self.cx.tint(tt);
        let src = self.tl(st)?.sc.ok_or("cast source")?;
        let s = self.sc(v, src)?;
        match (sint, sfl, tint, tfl) {
            (Some((a, sg)), _, Some((b, _)), _) => Ok(V::Sc(self.int_conv(s, a, b, sg), b)),
            (Some((TY_I128, sg)), _, _, Some(f)) => Ok(V::Sc(self.wide_to_float(s, sg, f), f)),
            (_, Some(f), Some((TY_I128, sg)), _) => Ok(V::Sc(self.float_to_wide(s, f, sg), TY_I128)),
            (Some((a, sg)), _, _, Some(f)) => {
                let d = self.tmp(f);
                let s2 = if a == TY_I8 || a == TY_I16 || a == TY_I32 { self.int_conv(s, a, TY_I64, sg) } else { s };
                self.b.op(if sg { OP_SITOFP } else { OP_UITOFP }, f, TY_I64 as u16, d, s2, 0);
                Ok(V::Sc(d, f))
            }
            (_, Some(f), Some((b, sg)), _) => {
                let w = if matches!(b, TY_I8 | TY_I16 | TY_I32) { TY_I64 } else { b };
                let d = self.tmp(w);
                self.b.op(if sg { OP_FPTOSI } else { OP_FPTOUI }, w, (f == TY_F64) as u16, d, s, 0);
                if w == b {
                    return Ok(V::Sc(d, b));
                }
                Ok(V::Sc(self.saturate_int_narrow(d, w, b, sg), b))
            }
            (_, Some(a), _, Some(b)) => {
                let d = self.tmp(b);
                self.b.op(if b == TY_F64 { OP_FPEXT } else { OP_FPTRUNC }, b, 0, d, s, 0);
                let _ = a;
                Ok(V::Sc(d, b))
            }
            _ => Err(format!("cast from {} to {}", self.cx.show(st), self.cx.show(tt))),
        }
    }

    /// Saturates a wider integer slot `d` (of IR type `w`: `TY_I32` or `TY_I64`) into the narrower integer range
    /// `b` (`TY_I8`/`TY_I16`/`TY_I32`) and truncates to `b` (for Rust's saturating `float as int` casts).
    pub(crate) fn saturate_int_narrow(&mut self, d: Slot, w: u8, b: u8, sg: bool) -> Slot {
        let nb = bits(b);
        let (mx, mn): (u64, u64) = if sg {
            let lo = (-(1i64 << (nb - 1))) as u64;
            let lo = if w == TY_I32 { lo as u32 as u64 } else { lo };
            ((1u64 << (nb - 1)) - 1, lo)
        } else {
            ((1u64 << nb) - 1, 0)
        };
        let (cmx, cmn) = (self.konst(w, mx), self.konst(w, mn));
        let lt = if sg { OP_JMP_SLT } else { OP_JMP_ULT };
        let (hi, lo, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
        self.b.jmp_cmp(lt, w, cmx, d, hi);
        if sg {
            self.b.jmp_cmp(lt, w, d, cmn, lo);
        }
        self.goto(done);
        self.b.place(hi);
        self.b.copy(w, d, cmx);
        self.goto(done);
        self.b.place(lo);
        self.b.copy(w, d, cmn);
        self.goto(done);
        self.b.place(done);
        self.int_conv(d, w, b, sg)
    }

    /// The discriminant value of the enum at `pl` and its IR type: `I64` (signed values sign-extended), or `I128` for a
    /// 128-bit discriminant type (`repr(u128)`).
    pub fn discr_value(&mut self, pl: Pl, t: u32) -> R<(Slot, u8)> {
        // A coroutine's discriminant is its tag (`coro.rs`: rustc's numbering, the smallest unsigned integer).
        if let Kind::Coroutine(caps, _) = self.cx.kind_of(t) {
            let tl = self.tl(t)?;
            let off = self.field_off(&tl, 0, caps.len())?;
            let tag = self.coro_tag_ty(t)?;
            let s = self.ld(pl.at(off), tag);
            let w = self.tmp(TY_I64);
            self.b.op(OP_ZEXT, TY_I64, tag as u16, w, s, 0);
            return Ok((w, TY_I64));
        }
        let Kind::Adt(adt) = self.cx.kind_of(t) else { return Err("discriminant of a non-ADT".into()) };
        let vi = self.variant_index(pl, t)?;
        let tl = self.tl(t)?;
        // The table keeps each discriminant truncated to the discriminant type (`Ordering::Less` of `repr(i8)` is
        // 0xff): a signed type's value is sign-extended (`discriminant_value` is -1, `Less as i32` -1).
        let dt = adt.repr.discr_type();
        let wide = dt.integer().size() == 16;
        let sh = 128 - 8 * dt.integer().size() as u32;
        let val = |d: u128| -> u128 { if dt.is_signed() && sh > 0 { (((d << sh) as i128) >> sh) as u128 } else { d } };
        let ty = if wide { TY_I128 } else { TY_I64 };
        let k = |s: &mut Self, v: u128| if wide { s.konst128(v) } else { s.konst(TY_I64, v as u64) };
        if let Variants::Single { index } = tl.l.variants {
            let d = adt.discrs.get(index).copied().unwrap_or(0);
            return Ok((k(self, val(d)), ty));
        }
        // Discriminants equal to the variant indices (after sign-extension for signed reprs): the index is the value.
        if !wide && adt.discrs.iter().enumerate().all(|(i, &d)| val(d) == i as u128) {
            return Ok((vi, ty));
        }
        // Chain over the variants' discriminants.
        let res = self.tmp(ty);
        let done = self.b.new_block();
        for (i, &d) in adt.discrs.iter().enumerate() {
            let next = self.b.new_block();
            let ci = self.konst(TY_I64, i as u64);
            self.b.jmp_cmp(OP_JMP_NE, TY_I64, vi, ci, next);
            let cd = k(self, val(d));
            self.b.copy(ty, res, cd);
            self.goto(done);
            self.b.place(next);
        }
        self.enter(done);
        Ok((res, ty))
    }
}

#[inline]
fn offset_align(base_align: u32, off: u64) -> u32 {
    let ba = base_align.max(1);
    if off == 0 { ba } else { ba.min(1u32 << off.trailing_zeros().min(31)) }
}

/// Whether the cast `n` of `op` (types `ty` per node) turns a pointer, reference or fn into an integer.
pub(crate) fn exposes_address(tcx: &concorde_ty::solve_cpu::tcx::Tcx, ty: &[u32], n: u32, op: u32) -> bool {
    let kind = |c: u32| tcx.kind(ty[c as usize]);
    matches!(kind(n), tk::INT | tk::UINT)
        && matches!(kind(op), tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::FN_PTR | tk::FN_DEF)
}

#[cfg(test)]
mod tests {
    use super::offset_align;

    #[test]
    fn promoted_field_offset_align_preserves_container_alignment() {
        assert_eq!(offset_align(16, 0), 16);
        assert_eq!(offset_align(16, 16), 16);
        assert_eq!(offset_align(16, 8), 8);
        assert_eq!(offset_align(16, 4), 4);
        assert_eq!(offset_align(16, 3), 1);
        assert_eq!(offset_align(64, 32), 32);
        assert_eq!(offset_align(1, 0), 1);
    }
}
