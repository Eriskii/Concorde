//! Expressions: values and states (place or value), adjustments, literals, paths, aggregates.

use crate::R;
use crate::fx::{Base, Fx, Pl};
use crate::ty::TL;
use concorde_check::ast::k;
use concorde_check::cx::Adj;
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{tk, ty};
use std::rc::Rc;

/// Whether `a` and `b` are the same place (the same base and offset; a coroutine object never is: its copy is an
/// event of the analysis, `coro_live.rs`).
pub fn same_pl(a: Pl, b: Pl) -> bool {
    match (a.b, b.b) {
        (Base::Fr(x), Base::Fr(y)) | (Base::Far(x), Base::Far(y)) => x + a.off == y + b.off,
        (Base::Ptr(x), Base::Ptr(y)) | (Base::Huge(x), Base::Huge(y)) => x == y && a.off == b.off,
        _ => false,
    }
}

/// The value of an expression.
#[derive(Clone, Copy, Debug)]
pub enum V {
    Zst,
    Sc(Slot, u8),
    Mem(Pl),
}

/// An expression's result before it is consumed: a place (with its type) or a value.
#[derive(Clone, Copy, Debug)]
pub enum St {
    P(Pl, u32),
    Vl(V, u32),
}

impl Fx<'_, '_, '_> {
    pub fn nk(&self, n: u32) -> u16 {
        self.tb.body.kind[n as usize]
    }
    pub fn fl(&self, n: u32) -> u32 {
        self.tb.body.flags[n as usize]
    }
    /// The children of `n` but its attributes, inline up to eight (a `Vec` each cost an allocation per node).
    pub fn kids(&self, n: u32) -> concorde_check::ast::Kids {
        self.tb.body.kid_list(n)
    }
    pub fn mono(&mut self, t: u32) -> R<u32> {
        if t <= ty::UNIT {
            return Ok(t);
        }
        // O(1) lock-free fast-exit for concrete types with zero params/projections/opaques and known `!has_uneval`:
        // avoids `self.tmemo` hash lookup & insertion on ~85% of AST node types across all 14–16 lowering shards.
        if t & concorde_ty::consts::CONST_TAG == 0 {
            let need_mask = if self.args.is_empty() {
                concorde_ty::consts::tf::HAS_PROJ | concorde_ty::consts::tf::HAS_OPAQUE
            } else {
                concorde_ty::consts::tf::HAS_PARAM
                    | concorde_ty::consts::tf::HAS_PROJ
                    | concorde_ty::consts::tf::HAS_OPAQUE
            };
            if self.cx.tcx().arg_flags(t) & need_mask == 0 && self.cx.is_known_no_uneval(t) {
                return Ok(t);
            }
        }
        if let Some(&r) = self.tmemo.get(&t) {
            return Ok(r);
        }
        let r = self.cx.mono(t, &self.args)?;
        self.tmemo.insert(t, r);
        Ok(r)
    }
    /// The type of node `n` before adjustments.
    pub fn nty(&mut self, n: u32) -> R<u32> {
        let t = self.tb.ty[n as usize];
        if t == 0 {
            return Err(format!("node {n} ({}) has no type", concorde_check::ast::k::kind_name(self.nk(n))));
        }
        self.mono(t)
    }
    pub fn tl(&mut self, t: u32) -> R<Rc<TL>> {
        self.cx.tl(t)
    }

    pub fn load_v(&mut self, p: Pl, tl: &TL) -> V {
        // (An unsized value, `unsized_fn_params`' `self` of a `dyn` method, is its place, with its metadata.)
        if tl.size == 0 && !(p.meta.is_some() && tl.l.is_unsized()) {
            V::Zst
        } else if let Some(ty) = tl.sc {
            V::Sc(self.ld(p, ty), ty)
        } else {
            V::Mem(p)
        }
    }

    pub fn store_v(&mut self, dst: Pl, v: V, tl: &TL) {
        match v {
            V::Zst => {}
            V::Sc(s, ty) => self.st(dst, ty, s),
            V::Mem(src) => {
                // (When colouring, an object made in place is not copied onto itself either: the copy's write would
                // end the liveness of what was made there, `colour.rs`.)
                let same_obj = matches!((dst.b, src.b), (Base::Obj(x), Base::Obj(y)) if x == y && dst.off == src.off)
                    && self.colouring();
                if !same_pl(dst, src) && !same_obj {
                    self.copy(dst, src, tl.size);
                }
            }
        }
    }

    /// The scalar slot of a value (loads a place-held scalar).
    pub fn sc(&mut self, v: V, ty: u8) -> R<Slot> {
        match v {
            V::Sc(s, _) => Ok(s),
            V::Mem(p) => Ok(self.ld(p, ty)),
            // In a well-typed body only a diverging expression (`if (return) {}`, `true || return false`, `while break
            // 'a {}`: of type `!`, never coerced) gives no value where a scalar is used; what uses it is unreachable.
            V::Zst => Ok(self.tmp(ty)),
        }
    }

    /// The value as a place: a temp object when it lives in a scalar slot.
    pub fn v_place(&mut self, v: V, tl: &TL) -> Pl {
        match v {
            V::Mem(p) => p,
            V::Sc(s, ty) => {
                let p = self.obj(tl.size, tl.align);
                self.st(p, ty, s);
                p
            }
            V::Zst => self.obj(0, 1),
        }
    }

    pub fn fat_v(&mut self, data: Slot, meta: Slot) -> V {
        let p = self.obj(16, 8);
        self.store_fat(p, data, meta);
        V::Mem(p)
    }

    /// `(data, meta)` of a pointer value of type `t`.
    pub fn ptr_parts(&mut self, v: V, t: u32) -> R<(Slot, Option<Slot>)> {
        if self.cx.is_fat(t) {
            match v {
                V::Mem(p) => {
                    let (d, m) = self.load_fat(p);
                    Ok((d, Some(m)))
                }
                V::Sc(s, TY_I128) => {
                    let (d, m) = self.load_fat(Pl { b: Base::Fr(s), off: 0, meta: None });
                    Ok((d, Some(m)))
                }
                V::Sc(s, _) => Ok((s, Some(self.konst(TY_I64, 0)))),
                V::Zst => Ok((self.tmp(TY_PTR), Some(self.tmp(TY_I64)))),
            }
        } else {
            Ok((self.sc(v, TY_PTR)?, None))
        }
    }

    pub fn undef(&mut self, t: u32) -> R<V> {
        let tl = self.tl(t)?;
        if tl.size == 0 {
            return Ok(V::Zst);
        }
        let p = self.obj(tl.size, tl.align);
        Ok(self.load_v(p, &tl))
    }

    pub fn raw_state(&mut self, n: u32) -> R<St> {
        if self.is_place(n) {
            let (p, t) = self.place_raw(n)?;
            Ok(St::P(p, t))
        } else {
            let t = self.nty(n)?;
            Ok(St::Vl(self.expr_raw(n)?, t))
        }
    }

    pub fn adjusted(&mut self, n: u32) -> R<St> {
        // Calls and checks emitted for `n` itself (after its operands) have `n` as their site.
        let outer = std::mem::replace(&mut self.site, n);
        let r = self.adjusted_at(n);
        self.site = outer;
        r
    }

    fn adjusted_at(&mut self, n: u32) -> R<St> {
        // (Most nodes have no adjustments: then the node's state is all. The others borrow the list through their own
        // handle on the body instead of copying it.)
        if !self.tb.adj.contains_key(&n) {
            return self.raw_state(n);
        }
        let tb = std::sync::Arc::clone(&self.tb);
        let adjs: &[Adj] = tb.adj.get(&n).map_or(&[], Vec::as_slice);
        // In a closure, a local used through builtin derefs may be captured as the dereferenced place only
        // (`|f| value.fmt(f)` captures `*value`): start from that place.
        let (mut st, skip) = match self.captured_deref_base(n, adjs)? {
            Some((pl, t, k)) => (St::P(pl, t), k),
            // A const borrowed by an autoref (`Borrow`, after an array's steps to its slice): promoted.
            None if self.borrows_place(adjs) => match self.promoted_borrowed_const(n)? {
                Some((pl, t)) => (St::P(pl, t), 0),
                None => (self.raw_state(n)?, 0),
            },
            None => (self.raw_state(n)?, 0),
        };
        self.site = n;
        for (i, a) in adjs.iter().enumerate().skip(skip) {
            if i == 0 && matches!(a, Adj::Borrow { mutable: true }) {
                self.reinit_variants(n);
            }
            st = self.apply_adj(st, *a, n, &adjs[i + 1..])?;
        }
        Ok(st)
    }

    /// Whether adjustments `adjs` take a shared reference to their operand itself: a `Borrow`, before it only an array
    /// receiver's steps to its slice (`Deref`, then `Unsize`: `[T; N]` to `&[T]` in `TEST_DATA.len()`).
    pub fn borrows_place(&self, adjs: &[Adj]) -> bool {
        for a in adjs {
            match a {
                Adj::Borrow { mutable: false } => return true,
                Adj::Deref { overloaded: false } | Adj::Unsize => {}
                _ => return false,
            }
        }
        false
    }

    /// `(place, type, adjustments used)` when the place `n` (a local, or fields and derefs of one) is captured by
    /// this closure only behind the first `k` builtin derefs of its adjustments (`|f| value.fmt(f)` captures
    /// `*value`, `self.inner.fmt.write_str(..)` captures `*(*self).inner.fmt`).
    fn captured_deref_base(&mut self, n: u32, adjs: &[Adj]) -> R<Option<(Pl, u32, usize)>> {
        if self.clo.is_none() {
            return Ok(None);
        }
        let derefs = adjs.iter().take_while(|a| matches!(a, Adj::Deref { overloaded: false })).count();
        if derefs == 0 {
            return Ok(None);
        }
        let Some((var, chain)) = self.chain_of_named(n) else { return Ok(None) };
        let var = self.binding_root(var);
        if chain.is_empty() && self.locals.contains_key(&var) {
            return Ok(None);
        }
        if self.capture_place(var, &chain)?.is_some() {
            return Ok(None);
        }
        for j in (1..=derefs).rev() {
            let mut projs = chain.clone();
            projs.extend(std::iter::repeat_n(concorde_check::capture_place::PK::Deref, j));
            if let Some((pl, t)) = self.capture_place(var, &projs)? {
                return Ok(Some((pl, t, j)));
            }
        }
        Ok(None)
    }

    /// The place of a state (a temp for a value).
    pub fn into_place(&mut self, st: St) -> R<(Pl, u32)> {
        match st {
            St::P(p, t) => Ok((p, t)),
            St::Vl(v, t) => {
                let tl = self.tl(t)?;
                let p = self.v_place(v, &tl);
                if self.cx.needs_drop(t) {
                    self.reg_temp(p, t);
                }
                Ok((p, t))
            }
        }
    }

    pub fn state_value(&mut self, st: St, origin: Option<u32>) -> R<(V, u32)> {
        match st {
            St::Vl(v, t) => Ok((v, t)),
            St::P(p, t) => {
                let tl = self.tl(t)?;
                if self.cx.needs_drop(t)
                    && let Some(n) = origin
                {
                    self.note_move_at(n, p, tl.size);
                }
                if let (Some(n), Some(ty)) = (origin, tl.sc)
                    && let Some((m, s, dt)) = self.sc_dest
                    && m == n
                    && dt == ty
                {
                    self.sc_dest = None;
                    return Ok((V::Sc(self.ld_into(p, ty, s), ty), t));
                }
                Ok((self.load_v(p, &tl), t))
            }
        }
    }

    /// The contents' place of the box `st` (a builtin deref, by an adjustment or a `*`). A box value becomes a
    /// temporary here, recorded in `box_temps`: a move out of its contents frees it without dropping what moved
    /// (`note_temp_move`). A box that is all of such a temporary box's contents (`Box<Box<Vec<T>>>` by value through
    /// both) counts as that temporary (its own allocation then leaks when the innermost contents move: no double drop).
    pub fn deref_box_state(&mut self, st: St) -> R<(Pl, u32)> {
        let (St::P(_, t) | St::Vl(_, t)) = st;
        // `(record, owner)`: whether to record, and the temporary that owns it when not this box.
        let (record, owner) = match st {
            St::Vl(..) => (self.cx.needs_drop(t), None),
            St::P(pl, _) if pl.off == 0 => match self.box_temps.iter().rev().find(|&&(b, _, _)| b == pl.b) {
                Some(&(_, bp, _)) => (true, Some(bp)),
                None => (false, None),
            },
            _ => (false, None),
        };
        let (pl, t) = self.into_place(st)?;
        let (p, pt) = self.box_deref(pl, t)?;
        if record && p.meta.is_none() {
            let size = self.tl(pt)?.size;
            self.box_temps.push((p.b, owner.unwrap_or(pl), size));
        }
        Ok((p, pt))
    }

    pub fn apply_adj(&mut self, st: St, a: Adj, n: u32, rest: &[Adj]) -> R<St> {
        match a {
            Adj::Deref { overloaded: false } => {
                // The pseudo-step of an array receiver towards its slice (the `Unsize` that follows does the work).
                let (St::P(_, t) | St::Vl(_, t)) = st;
                if self.cx.tkind(t) == tk::ARRAY {
                    return Ok(st);
                }
                if self.cx.box_inner(t).is_some() {
                    let (p, pt) = self.deref_box_state(st)?;
                    return Ok(St::P(p, pt));
                }
                let (v, t) = self.state_value(st, None)?;
                let Some(pt) = self.cx.pointee(t) else { return Err(format!("deref of {}", self.cx.show(t))) };
                let (d, m) = self.ptr_parts(v, t)?;
                let pl = Pl { b: Base::Ptr(d), off: 0, meta: m };
                Ok(St::P(pl, pt))
            }
            Adj::Deref { overloaded: true } => {
                let (pl, t) = self.into_place(st)?;
                // `DerefMut` when a later adjustment borrows mutably, or, with no borrow after it, when the node is a
                // place used mutably (`&mut p.y`, `p.x += 3` through `p: impl DerefMut`: it took `Deref::deref`).
                let want_mut = match rest.iter().find_map(|x| match x {
                    Adj::Borrow { mutable } => Some(*mutable),
                    _ => None,
                }) {
                    Some(m) => m,
                    None => self.is_mut_context(n),
                };
                let (target, pl2) = self.overloaded_deref(pl, t, want_mut)?;
                Ok(St::P(pl2, target))
            }
            Adj::Borrow { mutable } => {
                // An immutable autoref of a promotable rvalue (`[A, B].iter()`, `NAME.as_str()`) uses static data, as
                // does the same rvalue behind an explicit `&` (`expr_cast.rs::ref_expr`); const/static initializers
                // keep the existing in-initializer placement path.
                let (pl, t) = match st {
                    St::Vl(v, t) if !mutable && !self.expr_needs_drop(n)? => {
                        let min_align = self.promoted_proj_align(n)?;
                        if self.promote {
                            (self.promoted_place_aligned(v, t, min_align)?, t)
                        } else if self.promotable(n)? {
                            if self.cx.ceval.mode {
                                (self.promoted_place_aligned(v, t, min_align)?, t)
                            } else if let Some(x) = self.promoted_const_raw(n, t, min_align)? {
                                x
                            } else {
                                self.into_place(st)?
                            }
                        } else {
                            self.into_place(st)?
                        }
                    }
                    _ => self.into_place(st)?,
                };
                let rt = self.cx.tcx().mk(if mutable { tk::REF_MUT } else { tk::REF }, t, 0);
                let a = self.addr(pl);
                let v = match pl.meta {
                    Some(m) => self.fat_v(a, m),
                    None => V::Sc(a, TY_PTR),
                };
                Ok(St::Vl(v, rt))
            }
            Adj::Unsize => {
                let target = self.tb.coerce_to.get(&n).copied();
                // An array value (`[1, 2].iter()`, `[1, 2].as_slice()`) is unsized in a temporary, or promoted in a
                // const/static initializer when followed by an immutable borrow.
                let st = match st {
                    St::Vl(v, t) if self.cx.tkind(t) == tk::ARRAY => {
                        let borrow = rest.iter().any(|x| matches!(x, Adj::Borrow { mutable: false }));
                        let (pl, t) = if borrow && !self.expr_needs_drop(n)? {
                            let min_align = self.promoted_proj_align(n)?;
                            if self.promote {
                                (self.promoted_place_aligned(v, t, min_align)?, t)
                            } else if self.promotable(n)? {
                                if self.cx.ceval.mode {
                                    (self.promoted_place_aligned(v, t, min_align)?, t)
                                } else if let Some(x) = self.promoted_const_raw(n, t, min_align)? {
                                    x
                                } else {
                                    self.into_place(St::Vl(v, t))?
                                }
                            } else {
                                self.into_place(St::Vl(v, t))?
                            }
                        } else {
                            self.into_place(St::Vl(v, t))?
                        };
                        St::P(pl, t)
                    }
                    s => s,
                };
                match st {
                    St::P(pl, t) if self.cx.tkind(t) == tk::ARRAY => {
                        let (et, len) = self.array_parts(t)?;
                        let m = self.konst(TY_I64, len);
                        let s = self.cx.tcx().mk(tk::SLICE, et, 0);
                        Ok(St::P(Pl { meta: Some(m), ..pl }, s))
                    }
                    other => {
                        let Some(target) = target else { return Err("unsize without a target".into()) };
                        let target = self.mono(target)?;
                        // A place unsized by value moves out of it (`let f: Box<dyn Tr> = b;`).
                        let (v, t) = self.state_value(other, Some(n))?;
                        let v = self.unsize_value(v, t, target)?;
                        Ok(St::Vl(v, target))
                    }
                }
            }
            Adj::Reify => {
                let (_, t) = self.state_value(st, None)?;
                let tgt = self.coerce_target_or(n, t)?;
                let p = self.fn_item_ptr(t)?;
                Ok(St::Vl(V::Sc(p, TY_PTR), tgt))
            }
            Adj::ClosureFnPtr => {
                let (_, t) = self.state_value(st, None)?;
                let tgt = self.tb.coerce_to.get(&n).copied().ok_or("closure to fn pointer without a target")?;
                let tgt = self.mono(tgt)?;
                let p = self.closure_fn_ptr(t)?;
                Ok(St::Vl(V::Sc(p, TY_PTR), tgt))
            }
            Adj::MutToConst => {
                let (v, t) = self.state_value(st, None)?;
                let tgt = self.coerce_target_or(n, t)?;
                Ok(St::Vl(v, tgt))
            }
            Adj::NeverToAny => {
                let tgt = self.coerce_target_or(n, ty::UNIT)?;
                let v = self.undef(tgt)?;
                Ok(St::Vl(v, tgt))
            }
        }
    }

    fn coerce_target_or(&mut self, n: u32, fallback: u32) -> R<u32> {
        match self.tb.coerce_to.get(&n).copied() {
            Some(x) => self.mono(x),
            None => Ok(fallback),
        }
    }

    pub fn array_parts(&mut self, t: u32) -> R<(u32, u64)> {
        let e = self.cx.ent(t);
        let parsed = {
            let c = self.cx.tcx().list(e[2]);
            (c.len() >= 4 && c[0] == concorde_ty::consts::ck::VALUE).then(|| c[2] as u64 | (c[3] as u64) << 32)
        };
        match parsed {
            Some(n) => Ok((e[1], n)),
            None => Err(format!("array length of {} is not a value", self.cx.show(t))),
        }
    }

    /// A value expression with its adjustments applied (moving out of places).
    pub fn expr(&mut self, n: u32) -> R<V> {
        Ok(self.expr_t(n)?.0)
    }

    pub fn expr_t(&mut self, n: u32) -> R<(V, u32)> {
        let r = self.adjusted(n).and_then(|st| self.state_value(st, Some(n)));
        r.map_err(|e| {
            if e.contains(" [in ") {
                e
            } else {
                format!(
                    "{e} [in {} at byte {:?}]",
                    concorde_check::ast::k::kind_name(self.nk(n)),
                    self.tb.body.span[n as usize]
                )
            }
        })
    }

    /// Evaluates `n` into `dst`.
    pub fn expr_to(&mut self, n: u32, dst: Pl) -> R<()> {
        let (v, t) = self.expr_dest(n, Some(dst))?;
        let tl = self.tl(t)?;
        self.store_v(dst, v, &tl);
        Ok(())
    }

    /// `expr_t` of `n`, whose value is to be stored at `dst`: an expression that makes its value in an object of its
    /// own (an aggregate, a block, `if`, `match`, a loop, a call's result) makes it at `dst` instead (`take_dest`), so
    /// the store after it copies nothing. `dst` must be the value's final place, which nothing reads or borrows
    /// before `n` is done (a binding being initialized, a result place, the callee's copy of an argument), and `n`
    /// must have no adjustments (its value has `dst`'s type). Not in coroutine bodies, whose layouts are rustc's and
    /// come from the objects the body makes, nor for scalars (they travel in slots).
    pub fn expr_dest(&mut self, n: u32, dst: Option<Pl>) -> R<(V, u32)> {
        let saved = self.dest.take();
        let saved_sc = self.sc_dest.take();
        if let Some(d) = dst
            && !self.in_coro()
            && self.tb.adj.get(&n).is_none_or(|a| a.is_empty())
        {
            let t = self.nty(n)?;
            let tl = self.tl(t)?;
            if tl.sc.is_none() && tl.size > 0 {
                self.dest = Some((n, d, tl.size));
            } else if !self.colouring()
                && let Some(ty) = tl.sc
                && let Base::Fr(o) = d.b
                && d.meta.is_none()
            {
                let slot = o + d.off;
                let sz = crate::place::tsize(ty);
                if slot.is_multiple_of(sz) && slot + sz <= crate::place::reach(ty) {
                    self.sc_dest = Some((n, slot, ty));
                }
            }
        }
        let r = self.expr_t(n);
        self.dest = saved;
        self.sc_dest = saved_sc;
        r
    }

    /// The place `expr_dest` gave node `n`'s value (once), for a value of `size` bytes.
    pub fn take_dest(&mut self, n: u32, size: u32) -> Option<Pl> {
        match self.dest {
            Some((m, p, sz)) if m == n && sz == size => {
                self.dest = None;
                Some(p)
            }
            _ => None,
        }
    }

    /// The scalar destination slot `expr_dest` gave node `n` (once), or a fresh temp slot.
    pub fn take_sc_dest(&mut self, n: u32, ty: u8) -> Slot {
        self.take_sc_dest_opt(n, ty).unwrap_or_else(|| self.tmp(ty))
    }

    /// The scalar destination slot `expr_dest` gave node `n` (once) if its IR type matches `ty`.
    pub fn take_sc_dest_opt(&mut self, n: u32, ty: u8) -> Option<Slot> {
        match self.sc_dest {
            Some((m, s, dt)) if m == n && dt == ty => {
                self.sc_dest = None;
                Some(s)
            }
            _ => None,
        }
    }

    /// Emits `OP_CONST` directly into `n`'s scalar destination slot when available, else a fresh temp slot.
    pub fn konst_for(&mut self, n: u32, ty: u8, v: u64) -> Slot {
        if ty == TY_I128 {
            return self.konst128(v as u128);
        }
        let d = self.take_sc_dest(n, ty);
        self.b.konst(ty, d, v);
        d
    }

    /// The place of `n` with adjustments (a temp for rvalues).
    pub fn place_adj(&mut self, n: u32) -> R<(Pl, u32)> {
        let st = self.adjusted(n)?;
        self.into_place(st)
    }

    /// A value expression. A temporary's lifetime is extended (`extending`) only through the extending expressions of a
    /// `let` initializer (`&`, tuples, arrays, struct literals, casts, blocks' tails, `if`/`match` arms): the receiver
    /// of a method call or a call's argument inside them is an ordinary temporary (`let v = (D(1).len(), ..)` dropped
    /// `D(1)` at the end of the scope instead of the statement).
    pub fn expr_raw(&mut self, n: u32) -> R<V> {
        let pe = std::mem::replace(&mut self.place_ext, false);
        let r = if !self.extending || self.extending_expr(n)? {
            self.expr_kind(n)
        } else {
            self.extending = false;
            let r = self.expr_kind(n);
            self.extending = true;
            r
        };
        self.place_ext = pe;
        r
    }

    /// Whether `n` is an extending expression (rustc's `record_rvalue_scope_if_borrow_expr`): `&`, tuples, arrays,
    /// struct literals and calls of tuple-struct and variant constructors, casts, blocks (their tails), `if` and
    /// `match` (their arms).
    pub fn extending_expr(&mut self, n: u32) -> R<bool> {
        Ok(match self.nk(n) {
            k::E_REF
            | k::E_TUPLE
            | k::E_ARRAY
            | k::E_STRUCT
            | k::E_FIELD_INIT
            | k::E_CAST
            | k::E_BLOCK
            | k::E_IF
            | k::E_MATCH => true,
            // Parentheses are not there for rustc (HIR has none): `(temp().1)` extends nothing, `(&temp())` does
            // (a macro's `$e:expr` comes in invisible parentheses: `let _ = $e;` kept `temp()` to the end of the
            // block, tests/ui `let-else/let-else-drop-order.rs`).
            k::E_PAREN => self.extending_expr(self.kids(n)[0])?,
            k::E_CALL => {
                let ct = self.nty(self.kids(n)[0])?;
                self.cx.tkind(ct) == tk::FN_DEF && {
                    let def = self.cx.ent(ct)[1];
                    matches!(self.cx.w.kind(def), dk::STRUCT | dk::VARIANT)
                }
            }
            _ => false,
        })
    }

    fn expr_kind(&mut self, n: u32) -> R<V> {
        match self.nk(n) {
            k::E_LIT => self.lit(n),
            k::E_FIELD_INIT if self.kids(n).is_empty() => self.path_value(n),
            k::E_PAREN | k::E_FIELD_INIT => {
                // (Where the value goes is where the inner expression's goes.)
                let c = self.kids(n)[0];
                match (self.dest, self.sc_dest) {
                    (Some((m, d, _)), _) if m == n => {
                        self.dest = None;
                        Ok(self.expr_dest(c, Some(d))?.0)
                    }
                    (_, Some((m, s, _))) if m == n => {
                        self.sc_dest = None;
                        Ok(self.expr_dest(c, Some(Pl { b: Base::Fr(s), off: 0, meta: None }))?.0)
                    }
                    _ => self.expr(c),
                }
            }
            k::E_PATH => self.path_value(n),
            k::E_UNARY => self.unary(n),
            k::E_BINARY => self.binary(n),
            k::E_ASSIGN => self.assign(n),
            k::E_ASSIGN_OP => self.assign_op(n),
            k::E_CALL | k::E_METHOD => self.call(n),
            k::E_CAST => self.cast(n),
            k::E_REF => self.ref_expr(n),
            k::E_USE => self.use_expr(n),
            // An `async` / `gen` block is a coroutine value (`coro.rs` lowers its body).
            k::E_BLOCK if self.fl(n) & (k::F_ASYNC | k::F_GEN) != 0 => self.closure_expr(n),
            k::E_BLOCK => self.block_expr(n),
            k::E_IF => self.if_expr(n),
            k::E_MATCH => self.match_expr(n),
            k::E_LOOP | k::E_WHILE | k::E_FOR => self.loop_expr(n),
            k::E_RETURN => self.return_expr(n),
            k::E_BECOME => self.become_expr(n),
            k::E_BREAK => self.break_expr(n),
            k::E_CONTINUE => self.continue_expr(n),
            k::E_TUPLE => self.tuple_expr(n),
            k::E_ARRAY => self.array_expr(n),
            k::E_REPEAT => self.repeat_expr(n),
            k::E_STRUCT => self.struct_expr(n),
            k::E_RANGE => self.range_expr(n),
            k::E_CLOSURE => self.closure_expr(n),
            k::E_YIELD => self.coro_yield(n),
            k::E_AWAIT => self.coro_await(n),
            k::E_TRY => self.try_expr(n),
            k::E_FORMAT_ARGS => self.format_args(n),
            k::E_BUILTIN
                if self.cx.f.syms.get(self.tb.body.payload[n as usize] as usize).is_some_and(|s| s == "offset_of") =>
            {
                self.offset_of_expr(n)
            }
            k::STMT_SEMI | k::STMT_LET => {
                self.stmt(n)?;
                Ok(V::Zst)
            }
            k::STMT_EXPR => match self.flatten_tail_stmts(n)? {
                Some(e) => self.expr(e),
                None => Ok(V::Zst),
            },
            k::E_LET => Err("`let` outside a condition".into()),
            kd => Err(format!("unsupported expression {}", concorde_check::ast::k::kind_name(kd))),
        }
    }
}
