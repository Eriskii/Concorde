//! Place expressions: locals, captures, statics, fields, indexing, dereferences.

use crate::R;
use crate::expr::{St, V};
use crate::fx::{Base, Fx, Pl, Under};
use concorde_check::ast::k;
use concorde_check::capture_place::{PK, VALUE};
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::tk;

impl Fx<'_, '_, '_> {
    pub fn place_raw(&mut self, n: u32) -> R<(Pl, u32)> {
        match self.nk(n) {
            k::E_PAREN => {
                let st = self.adjusted(self.kids(n)[0])?;
                self.into_place(st)
            }
            k::E_PATH | k::E_FIELD_INIT => {
                let r = self.tb.body.res[n as usize];
                match res::class(r) {
                    res::LOCAL => self.local_place(res::payload(r)),
                    res::DEF if self.cx.w.kind(res::payload(r)) == dk::STATIC => self.static_place(res::payload(r)),
                    _ => Err("path is not a place".into()),
                }
            }
            k::E_FIELD | k::E_TUPLE_FIELD => {
                if let Some(c) = self.capture_exact(n)? {
                    return Ok(c);
                }
                let base = self.kids(n)[0];
                let (bp, bt) = self.base_place(base)?;
                let ft = self.nty(n)?;
                let fi = self.field_index(n, bt)?;
                // (`field_pl`: a `dyn` tail's offset is rounded up to the vtable's alignment.)
                let p = self.field_pl(bp, bt, 0, fi)?;
                // A field of a (possibly unsized) tail keeps the metadata.
                let p = if self.cx.is_unsized(ft) { Pl { meta: bp.meta, ..p } } else { p };
                Ok((p, ft))
            }
            k::E_INDEX => self.index_place(n),
            k::E_UNARY => {
                if let Some(c) = self.capture_exact(n)? {
                    return Ok(c);
                }
                let op = self.kids(n)[0];
                let st = self.adjusted(op)?;
                let (St::P(_, t) | St::Vl(_, t)) = st;
                if self.cx.box_inner(t).is_some() {
                    // `*gbox(x)`: a move out of the temporary box frees it without dropping its contents.
                    return self.deref_box_state(st);
                }
                if let Some(pt) = self.cx.pointee(t) {
                    let (v, t) = self.state_value(st, Some(op))?;
                    let (d, m) = self.ptr_parts(v, t)?;
                    return Ok((Pl { b: Base::Ptr(d), off: 0, meta: m }, pt));
                }
                // `Deref::deref(&op)`: a place is borrowed where it is (`*guard` leaves the guard in its local), a value
                // becomes a temporary that is dropped with the statement's (`match *LOCK.read().unwrap()` releases the
                // lock, which std's `set_hook` after a caught panic waits for).
                // In a mutable context (`&mut *x`, `*x = v`, a `&mut self` receiver) it is `DerefMut::deref_mut`.
                let (pl, t) = self.into_place(st)?;
                let want_mut = self.is_mut_context(n);
                let (target, p2) = self.overloaded_deref(pl, t, want_mut)?;
                Ok((p2, target))
            }
            kd => Err(format!("{} is not a place", concorde_check::ast::k::kind_name(kd))),
        }
    }

    pub fn field_index(&mut self, n: u32, bt: u32) -> R<usize> {
        if self.nk(n) == k::E_TUPLE_FIELD {
            return Ok(self.tb.body.litval[n as usize] as usize);
        }
        let name = self.tb.body.payload[n as usize];
        if self.cx.tkind(bt) != tk::ADT {
            return Err("named field of a non-ADT".into());
        }
        let def = self.cx.ent(bt)[1];
        let fields = self.cx.f.fields.get(&def).cloned().unwrap_or_default();
        fields
            .iter()
            .position(|&f| self.cx.w.defs[f as usize].name == name)
            .ok_or_else(|| format!("no field in {}", self.cx.show(bt)))
    }

    pub fn local_place(&mut self, var: u32) -> R<(Pl, u32)> {
        let var = self.binding_root(var);
        if let Some(&(p, t)) = self.locals.get(&var) {
            return Ok((p, t));
        }
        if self.clo.is_some()
            && let Some(c) = self.capture_place(var, &[])?
        {
            return Ok(c);
        }
        Err(format!("unbound local (node {var})"))
    }

    /// The path of a place expression made of a local, fields and builtin dereferences.
    pub fn chain_of_named(&mut self, n: u32) -> Option<(u32, Vec<PK>)> {
        match self.nk(n) {
            k::E_PATH | k::E_FIELD_INIT => {
                let r = self.tb.body.res[n as usize];
                (res::class(r) == res::LOCAL).then(|| (res::payload(r), vec![]))
            }
            k::E_PAREN => {
                let c = self.kids(n)[0];
                self.chain_of_named(c)
            }
            k::E_FIELD | k::E_TUPLE_FIELD => {
                let base = self.kids(n)[0];
                let (v, mut p) = self.chain_of_named(base)?;
                for a in self.tb.adj.get(&base).into_iter().flatten() {
                    match a {
                        concorde_check::cx::Adj::Deref { overloaded: false } => p.push(PK::Deref),
                        _ => return None,
                    }
                }
                let idx = if self.nk(n) == k::E_TUPLE_FIELD {
                    self.tb.body.litval[n as usize] as usize
                } else {
                    let bt = self.ety(base).ok()?;
                    self.field_index(n, bt).ok()?
                };
                p.push(PK::Field(idx as u32, 0));
                Some((v, p))
            }
            k::E_UNARY if self.fl(n) & 3 == k::U_DEREF => {
                let c = self.kids(n)[0];
                // An overloaded deref (`*ctx.sections` of an `Arc`) is a call on the place below it, not a projection
                // a capture can hold: the chain ends there.
                let ct = self.ety(c).ok()?;
                if self.cx.pointee(ct).is_none() && self.cx.box_inner(ct).is_none() {
                    return None;
                }
                let (v, mut p) = self.chain_of_named(c)?;
                p.push(PK::Deref);
                Some((v, p))
            }
            _ => None,
        }
    }

    /// A capture of the enclosing closure that is the place `n`, or a prefix of it (`self.has_fields` when `*self`
    /// was captured as a whole): the rest of the projections are applied to the captured place.
    fn capture_exact(&mut self, n: u32) -> R<Option<(Pl, u32)>> {
        if self.clo.is_none() {
            return Ok(None);
        }
        let Some((var, projs)) = self.chain_of_named(n) else { return Ok(None) };
        self.capture_prefix(var, &projs)
    }

    /// The place `var` with `projs` through the enclosing closure's capture of it or of a prefix of it.
    pub fn capture_prefix(&mut self, var: u32, projs: &[PK]) -> R<Option<(Pl, u32)>> {
        for k in (0..=projs.len()).rev() {
            let Some((mut pl, mut t)) = self.capture_place(var, &projs[..k])? else { continue };
            for p in &projs[k..] {
                match *p {
                    PK::Deref if self.cx.box_inner(t).is_some() => (pl, t) = self.box_deref(pl, t)?,
                    PK::Deref => {
                        let pt = self.cx.pointee(t).ok_or("capture projection: deref of a non-pointer")?;
                        let tl = self.tl(t)?;
                        let v = self.load_v(pl, &tl);
                        let (d, m) = self.ptr_parts(v, t)?;
                        pl = Pl { b: Base::Ptr(d), off: 0, meta: m };
                        t = pt;
                    }
                    PK::Field(fi, vi) => {
                        let ft = *self.field_tys(t, vi as usize)?.get(fi as usize).ok_or("capture projection field")?;
                        pl = self.field_pl(pl, t, vi as usize, fi as usize)?;
                        t = ft;
                    }
                    _ => return Ok(None),
                }
            }
            return Ok(Some((pl, t)));
        }
        Ok(None)
    }

    /// The place of the capture of `var` with exactly `projs`.
    pub fn capture_place(&mut self, var: u32, projs: &[PK]) -> R<Option<(Pl, u32)>> {
        let Some(clo) = &self.clo else { return Ok(None) };
        let Some(i) = clo.info.caps.iter().position(|c| c.var == var && c.projs == projs) else { return Ok(None) };
        let (kind, place_ty, field_ty) = (clo.info.caps[i].kind, clo.info.caps[i].place_ty, clo.info.caps[i].field_ty);
        let (env, offs) = (clo.env_ptr, clo.offs.clone());
        let pt = self.mono(place_ty)?;
        // An `async fn`'s parameter lives in a local of the body (`own_captures_in`).
        if kind == VALUE
            && let Some(&local) = self.coro.as_ref().and_then(|c| c.cap_local.get(&i))
        {
            return Ok(Some((local, pt)));
        }
        let field = self.cap_field(env, &offs, i);
        if kind == VALUE {
            Ok(Some((field, pt)))
        } else if self.cx.is_unsized(pt) {
            let from = self.b.m.n_ops;
            let (d, m) = self.load_fat(field);
            if matches!(field.b, Base::Ptr(_)) {
                self.note_ptr(from, d);
            }
            Ok(Some((Pl { b: Base::Ptr(d), off: 0, meta: Some(m) }, pt)))
        } else {
            let _ = field_ty;
            let from = self.b.m.n_ops;
            let p = self.ld(field, TY_PTR);
            if matches!(field.b, Base::Ptr(_)) {
                self.note_ptr(from, p);
            }
            Ok(Some((Pl::ptr(p), pt)))
        }
    }

    pub fn static_place(&mut self, def: u32) -> R<(Pl, u32)> {
        let t = self.cx.static_ty(def)?;
        if self.cx.is_foreign(def) && self.cx.exported_static(def).is_none() && !self.cx.item_attr(def, "thread_local") {
            if let Some(off) = self.cx.link_section_bound_offset(def) {
                if !self.cx.ceval.mode {
                    let p = self.tmp(TY_PTR);
                    self.b.global_addr(p, false, off);
                    return Ok((Pl::ptr(p), t));
                }
            } else {
                let raw = self.cx.link_name(def).unwrap_or_else(|| self.cx.name_of(def));
                let imp = self.import_c(&raw);
                if self.cx.import_linkage(def).as_deref() == Some("extern_weak") {
                    self.b.m.weaken_import(imp);
                }
                let p = self.tmp(TY_PTR);
                self.b.got_addr(p, imp);
                if self.cx.import_linkage(def).is_some() {
                    return Ok((self.linkage_static(def, t, p)?, t));
                }
                return Ok((Pl::ptr(p), t));
            }
        }
        let off = self.cx.static_data(self.b.m, def, t)?;
        let p = if off & crate::item::TLV != 0 {
            self.b.tls_addr(off & !crate::item::TLV)
        } else {
            let p = self.tmp(TY_PTR);
            self.b.global_addr(p, false, off);
            p
        };
        Ok((Pl::ptr(p), t))
    }

    /// The place of the extern static `def` with a `#[linkage = ".."]` (std's `weak!`), whose symbol is at `addr`: the
    /// static is not what the symbol names but a pointer to it, null when an `extern_weak` symbol is missing (rustc's
    /// `_rust_extern_with_linkage_*` global). Every use fills it in, always with the same value.
    fn linkage_static(&mut self, def: u32, t: u32, addr: Slot) -> R<Pl> {
        if self.tl(t)?.size != 8 {
            return Err(format!("extern static {} with `#[linkage]` is not pointer-sized", self.cx.path(def)));
        }
        let off = self.cx.linkage_static_data(self.b.m, def);
        let p = self.tmp(TY_PTR);
        self.b.global_addr(p, false, off);
        if self.cx.ceval.mode {
            self.b.store(TY_PTR, p, addr, 0);
        } else {
            // Relaxed atomic store avoids a formal non-atomic data race across concurrent readers (`L6`).
            self.b.atomic_store(TY_PTR, ORD_RELAXED, p, addr);
        }
        Ok(Pl::ptr(p))
    }

    /// The place of a field's or index's base `base`, a temporary for a value: extended only when the place is under a
    /// `&` of an extending context (`place_ext`: `let x = &temp().1`), not when it is read by value (`let v =
    /// (temp().1, 77)` in a `let`-`else` kept `temp()` to the end of the block, tests/ui
    /// `let-else/let-else-drop-order.rs`).
    fn base_place(&mut self, base: u32) -> R<(Pl, u32)> {
        let ext = self.extending;
        self.extending = ext && self.place_ext != Under::Value;
        let r = self.adjusted(base).and_then(|st| self.into_place(st));
        self.extending = ext;
        r
    }

    fn index_place(&mut self, n: u32) -> R<(Pl, u32)> {
        let kids = self.kids(n);
        let promote = std::mem::take(&mut self.promote_base);
        let pc = if promote {
            let t = self.ety(kids[0])?;
            self.promoted_const(kids[0], t)?.map(|pl| (pl, t))
        } else {
            None
        };
        let (bp, bt) = match pc {
            Some(x) => x,
            None if promote => match self.adjusted(kids[0])? {
                St::Vl(v, t) => (self.promoted_place(v, t)?, t),
                st => self.into_place(st)?,
            },
            None => self.base_place(kids[0])?,
        };
        let it = self.ety(kids[1])?;
        let usize_idx = self.cx.tkind(it) == tk::UINT && self.cx.ent(it)[1] == 5;
        let bk = self.cx.tkind(bt);
        if usize_idx && matches!(bk, tk::ARRAY | tk::SLICE) {
            let (iv, _) = self.expr_t(kids[1])?;
            let idx = self.sc(iv, TY_I64)?;
            let et = self.nty(n)?;
            let len = if bk == tk::ARRAY {
                let (_, l) = self.array_parts(bt)?;
                self.konst(TY_I64, l)
            } else {
                bp.meta.ok_or("slice place without a length")?
            };
            let pb = self.panic_block("panic_bounds_check", &[idx, len]);
            self.b.jmp_cmp(OP_JMP_ULE, TY_I64, len, idx, pb);
            let tl = self.tl(et)?;
            let bp = if let Under::Ref(n) = self.place_ext { self.raw_base(bp, n) } else { bp };
            let base = self.addr(bp);
            let p = self.scaled_ptr(base, idx, tl.size);
            return Ok((Pl::ptr(p), et));
        }
        // Overloaded: `*Index::index(&base, idx)`, located at the brackets (the token before the index).
        let (iv, _) = self.expr_t(kids[1])?;
        let et = self.nty(n)?;
        let want_mut = self.is_mut_context(n);
        let t = self.tb.body.tok[kids[1] as usize];
        self.site_tok = (t > 0 && t != concorde_check::ast::NONE).then(|| t - 1);
        let bp = if let Under::Ref(n) = self.place_ext { self.raw_base(bp, n) } else { bp };
        let r = self.index_call(bp, bt, iv, it, et, want_mut);
        self.site_tok = None;
        Ok((r?, et))
    }

    /// Whether the place expression `n` is being written or mutably borrowed (decides `IndexMut` and `DerefMut`).
    pub fn is_mut_context(&mut self, n: u32) -> bool {
        let p = self.tb.body.parent[n as usize];
        if p == u32::MAX {
            return false;
        }
        match self.nk(p) {
            k::E_ASSIGN | k::E_ASSIGN_OP => self.kids(p)[0] == n,
            k::E_REF => self.fl(p) & k::F_REF_MUT != 0,
            // A scrutinee or initializer that a `ref mut` binding borrows (`match *b { ref mut n => .. }`, `let (ref mut
            // z, ref a) = *y;`).
            k::E_MATCH if self.kids(p)[0] == n => self.kids(p)[1..]
                .iter()
                .any(|&arm| self.kids(arm).first().is_some_and(|&pat| self.pat_has_ref_mut(pat))),
            k::STMT_LET | k::E_LET if self.kids(p)[0] != n => self.pat_has_ref_mut(self.kids(p)[0]),
            k::E_FIELD | k::E_TUPLE_FIELD | k::E_INDEX | k::E_PAREN => self.kids(p)[0] == n && self.is_mut_context(p),
            // Chained deref (`**find += 1000` through `FindMut<Box<u32>>`, `*v[0] = 5` through `Vec<&mut u32>`):
            // propagates mutability unless `n` is a raw pointer or `&T` (which dereferences by copying the pointer).
            k::E_UNARY if self.fl(p) & 3 == k::U_DEREF && self.kids(p)[0] == n => {
                let raw_or_shared = self
                    .ety(n)
                    .is_ok_and(|t| matches!(self.cx.tkind(t), tk::REF | tk::PTR_CONST | tk::PTR_MUT));
                !raw_or_shared && self.is_mut_context(p)
            }
            _ => self
                .tb
                .adj
                .get(&n)
                .is_some_and(|a| a.iter().any(|x| matches!(x, concorde_check::cx::Adj::Borrow { mutable: true }))),
        }
    }

    /// Whether the pattern `pat` has a `ref mut` binding.
    fn pat_has_ref_mut(&self, pat: u32) -> bool {
        let b = &self.tb.body;
        (pat..b.end(pat)).any(|c| {
            matches!(b.kind[c as usize], k::PAT_IDENT | k::PAT_FIELD)
                && b.fl(c) & k::F_PAT_REF != 0
                && b.fl(c) & k::F_PAT_MUT != 0
        })
    }

    /// `base + idx * size` for any `idx`, wrapping around: `arith_offset`. The optimizer takes `OP_PTRIDX` for a step
    /// inside of an object, which never ends at null, so this is plain arithmetic for it.
    pub fn wrapping_ptr(&mut self, base: Slot, idx: Slot, size: u32) -> Slot {
        if !self.nonnull {
            return self.scaled_ptr(base, idx, size);
        }
        let d = self.tmp(TY_PTR);
        let by = self.konst(TY_I64, size as u64);
        let off = self.b.bin_new(OP_MUL, TY_I64, idx, by);
        self.b.bin(OP_ADD, TY_I64, d, base, off);
        d
    }

    /// The address of element `idx` behind `base`, which is in the same object as `base` or at its end.
    pub fn scaled_ptr(&mut self, base: Slot, idx: Slot, size: u32) -> Slot {
        let d = self.tmp(TY_PTR);
        if size.is_power_of_two() && size <= 16 {
            self.b.op(OP_PTRIDX, TY_I64, size.trailing_zeros() as u16, d, base, idx);
        } else {
            let sz = self.konst(TY_I64, size as u64);
            let off = self.b.bin_new(OP_MUL, TY_I64, idx, sz);
            let ty = self.step_ty();
            self.b.bin(OP_ADD, ty, d, base, off);
        }
        d
    }

    pub fn path_value(&mut self, n: u32) -> R<V> {
        let r = self.tb.body.res[n as usize];
        let t = self.nty(n)?;
        if let Some(&(d, _)) = self.tb.callee.get(&n) {
            if matches!(self.cx.w.kind(d), dk::CONST | dk::ASSOC_CONST) {
                let (_, args) = self.mono_callee(n)?.unwrap();
                return self.const_inst(d, args, t);
            }
            // A fn item through a type-relative path (`T::lt`): a zero-sized value.
            if matches!(self.cx.w.kind(d), dk::FN | dk::ASSOC_FN) {
                return Ok(V::Zst);
            }
            // A variant through a type-relative path (`Self::A`, `Alias::B`): a unit value or a constructor fn item.
            if matches!(self.cx.w.kind(d), dk::VARIANT | dk::STRUCT) {
                return self.unit_ctor_or_fn(d, t);
            }
        }
        match res::class(r) {
            res::DEF => {
                let d = res::payload(r);
                match self.cx.w.kind(d) {
                    dk::FN | dk::ASSOC_FN => Ok(V::Zst),
                    dk::CONST | dk::ASSOC_CONST => self.const_value(d, n, t),
                    dk::STRUCT | dk::VARIANT => self.unit_ctor_or_fn(d, t),
                    dk::CONST_PARAM => self.const_param_value(d, t),
                    kd => Err(format!("path to def kind {kd}")),
                }
            }
            res::SELF_CTOR => {
                let d = self.cx.ent(t)[1];
                self.unit_ctor_or_fn(d, t)
            }
            res::SELF_TY_ALIAS
                if self.tb.body.rest[n as usize] & 0xFF == 0
                    && matches!(self.cx.tkind(t), tk::ADT | tk::FN_DEF) =>
            {
                let d = self.cx.ent(t)[1];
                self.unit_ctor_or_fn(d, t)
            }
            c => Err(format!("path class {c}")),
        }
    }

    /// The value of const parameter `d` in this instance (its argument, evaluated by `mono`).
    fn const_param_value(&mut self, d: u32, t: u32) -> R<V> {
        let idx = self.cx.f.param_index.get(&d).copied().ok_or("const parameter without an index")? as usize;
        let c = self.args.get(idx).copied().ok_or("const parameter out of range")?;
        let c = self.cx.mono(c, &[])?;
        let l = if c & concorde_ty::consts::CONST_TAG != 0 {
            self.cx.list(c & !concorde_ty::consts::CONST_TAG)
        } else {
            vec![]
        };
        // A const of a type other than a word (`adt_const_params`: `&'static str`) is evaluated here (`kept_const`).
        if l.len() == 4 && l[0] == concorde_ty::consts::ck::UNEVAL {
            let mut cv = self.cx.kept_const(c & !concorde_ty::consts::CONST_TAG, t)?;
            if !self.cx.optimize() {
                cv = self.cx.valtree_copy(&cv, 0)?;
            }
            return self
                .cval_value(&cv, t)?
                .ok_or_else(|| format!("const parameter {} of another size", self.cx.path(d)));
        }
        if l.len() < 4 || l[0] != concorde_ty::consts::ck::VALUE {
            return Err(format!("const parameter {} has no value here", self.cx.path(d)));
        }
        let tl = self.tl(t)?;
        let ty = tl.sc.ok_or("const parameter of a non-scalar type")?;
        if ty == TY_I128 {
            let v = if l.len() >= 6 {
                (l[2] as u128) | ((l[3] as u128) << 32) | ((l[4] as u128) << 64) | ((l[5] as u128) << 96)
            } else {
                let n = l[2] as u64 | (l[3] as u64) << 32;
                if self.cx.tkind(t) == tk::INT { (n as i64) as i128 as u128 } else { n as u128 }
            };
            return Ok(V::Sc(self.konst128(v), TY_I128));
        }
        Ok(V::Sc(self.konst(ty, l[2] as u64 | (l[3] as u64) << 32), ty))
    }

    /// A unit struct / variant value; a tuple constructor used as a fn item is a zero-sized value.
    fn unit_ctor_or_fn(&mut self, d: u32, t: u32) -> R<V> {
        if self.cx.tkind(t) == tk::FN_DEF {
            return Ok(V::Zst);
        }
        let (adt_t, vi) = (t, self.cx.variant_of_def(d));
        let tl = self.tl(adt_t)?;
        let p = self.obj(tl.size, tl.align);
        self.set_variant(p, adt_t, vi)?;
        Ok(self.load_v(p, &tl))
    }
}
