//! Async drop (`#![feature(async_drop)]`, `core::future::AsyncDrop`; `LOWER.md`, "Async drop"). In an `async` body a
//! value whose type needs async drop is dropped where it goes out of scope by awaiting its async drop glue, built inline
//! in the body (rustc's `drop` terminators with an async future): `<T as AsyncDrop>::drop(Pin<&mut T>)` awaited, then
//! its parts (those that need async drop awaited the same way, the others dropped). Everywhere else (sync code, landing
//! pads, the drop path of a dropped future) it is dropped synchronously, `Drop::drop` included, as in rustc.
//! `async_drop_in_place::<T>(ptr)`'s future runs that glue on `*ptr`.

use crate::R;
use crate::call::Target;
use crate::cx::Cx;
use crate::expr::V;
use crate::fx::{Base, Fx, Pl};
use crate::inst::Key;
use concorde_codegen::opcodes::*;
use concorde_layout::data::Variants;
use concorde_layout::tycx::Kind;
use concorde_ty::consts::{coro, tk, ty};
use concorde_ty::solve_cpu::Instance;
use concorde_ty::solve_cpu::goal::Status;

const ASYNC_DROP: &str = "core::future::async_drop::AsyncDrop";
pub const ASYNC_DROP_IN_PLACE: &str = "core::future::async_drop::async_drop_in_place";

impl Cx<'_> {
    /// Whether `t` implements `AsyncDrop`.
    pub fn has_async_drop_impl(&mut self, t: u32) -> bool {
        let Some(tr) = self.f.def(ASYNC_DROP) else { return false };
        self.lc.tcx.solver.select(tr, &[t], 0).ans.status == Status::Ok
    }

    /// Whether `t` needs async drop: it implements `AsyncDrop`, or a field, an element or a box's contents does
    /// (rustc's `needs_async_drop`). A coroutine's async drop glue is not built: it is dropped synchronously.
    pub fn needs_async_drop(&mut self, t: u32) -> bool {
        if self.f.def(ASYNC_DROP).is_none() {
            return false;
        }
        if let Some(&r) = self.nad.get(&t) {
            return r;
        }
        self.nad.insert(t, false);
        let r = match self.kind_of(t) {
            Kind::Array(e, n) => n != Some(0) && self.needs_async_drop(e),
            Kind::Tuple(v) | Kind::Closure(v) => v.into_iter().any(|x| self.needs_async_drop(x)),
            Kind::Adt(a) => match self.box_inner(t) {
                // (Its contents, or its allocator.)
                Some(inner) => {
                    self.needs_async_drop(inner) || a.variants.iter().flatten().any(|&x| self.needs_async_drop(x))
                }
                None => {
                    let e = self.ent(t);
                    let md =
                        self.f.paths.get(e[1] as usize).is_some_and(|p| p == "core::mem::manually_drop::ManuallyDrop");
                    !md && (self.has_async_drop_impl(t)
                        || a.variants.iter().flatten().any(|&x| self.needs_async_drop(x)))
                }
            },
            _ => false,
        };
        self.nad.insert(t, r);
        r
    }
}

impl Fx<'_, '_, '_> {
    /// Whether a drop emitted now awaits async drops: on the normal paths of an `async` body.
    pub fn async_drops(&self) -> bool {
        self.coro.as_ref().is_some_and(|c| c.flavor == coro::ASYNC && !c.sync_drops)
    }

    /// Drops the value at `pl` of type `t` (which needs async drop) by awaiting its async drop glue, inline.
    pub fn async_drop_value(&mut self, pl: Pl, t: u32) -> R<()> {
        if self.cx.box_inner(t).is_some() {
            // The contents, then the allocation (std's `Drop for Box` only frees it), then its allocator.
            let (ip, it) = self.box_deref(pl, t)?;
            self.drop_async_or_sync(ip, it)?;
            self.drop_impl(pl, t)?;
            return self.async_drop_box_fields(pl, t);
        }
        // Its async destructor replaces its `Drop::drop` (rustc runs one of them).
        if self.cx.has_async_drop_impl(t) {
            self.await_async_drop_impl(pl, t)?;
        } else if self.cx.has_drop_impl(t) {
            self.drop_impl(pl, t)?;
        }
        match self.cx.kind_of(t) {
            Kind::Adt(a) => {
                let tl = self.tl(t)?;
                let multi = matches!(tl.l.variants, Variants::Multiple { .. });
                let idx = if multi { Some(self.variant_index(pl, t)?) } else { None };
                let end = self.b.new_block();
                for (vi, fs) in a.variants.iter().enumerate() {
                    if !fs.iter().any(|&f| self.cx.needs_drop(f)) {
                        continue;
                    }
                    let next = self.b.new_block();
                    if let Some(i) = idx {
                        let c = self.konst(TY_I64, vi as u64);
                        self.b.jmp_cmp(OP_JMP_NE, TY_I64, i, c, next);
                    }
                    for (fi, &ft) in fs.iter().enumerate() {
                        if self.cx.needs_drop(ft) {
                            let fp = self.field_pl(pl, t, vi, fi)?;
                            let fp = self.aligned_field(fp, ft, a.repr.pack)?;
                            self.drop_async_or_sync(fp, ft)?;
                        }
                    }
                    self.goto(end);
                    self.b.place(next);
                }
                self.goto(end);
                self.b.place(end);
            }
            Kind::Tuple(v) | Kind::Closure(v) => {
                for (i, ft) in v.into_iter().enumerate() {
                    if self.cx.needs_drop(ft) {
                        let fp = self.field_pl(pl, t, 0, i)?;
                        self.drop_async_or_sync(fp, ft)?;
                    }
                }
            }
            Kind::Array(e, Some(n)) => {
                let size = self.tl(e)?.size;
                let base = self.addr(pl);
                let (i, len, one) = (self.b.slot(TY_I64), self.konst(TY_I64, n), self.konst(TY_I64, 1));
                let z = self.konst(TY_I64, 0);
                self.b.copy(TY_I64, i, z);
                let (head, body, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
                self.enter(head);
                self.b.jmp_cmp(OP_JMP_ULT, TY_I64, i, len, body);
                self.goto(done);
                self.b.place(body);
                let p = self.scaled_ptr(base, i, size);
                self.drop_async_or_sync(Pl { b: Base::Ptr(p), off: 0, meta: None }, e)?;
                self.b.bin(OP_ADD, TY_I64, i, i, one);
                self.goto(head);
                self.b.place(done);
            }
            _ => {}
        }
        Ok(())
    }

    /// A box's own fields once `Drop for Box` freed it (a custom allocator: `Box::new_in(x, alloc)`), each awaited when
    /// it needs async drop, else dropped.
    pub fn async_drop_box_fields(&mut self, pl: Pl, t: u32) -> R<()> {
        let Kind::Adt(a) = self.cx.kind_of(t) else { return Ok(()) };
        for (fi, &ft) in a.variants.first().cloned().unwrap_or_default().iter().enumerate() {
            if self.cx.needs_drop(ft) {
                let fp = self.field_pl(pl, t, 0, fi)?;
                self.drop_async_or_sync(fp, ft)?;
            }
        }
        Ok(())
    }

    /// A part of a value being async-dropped: awaited when it needs async drop, else dropped.
    fn drop_async_or_sync(&mut self, pl: Pl, t: u32) -> R<()> {
        if self.cx.needs_async_drop(t) { self.async_drop_value(pl, t) } else { self.drop_value(pl, t) }
    }

    /// `<t as AsyncDrop>::drop(Pin::new_unchecked(&mut *pl)).await`.
    fn await_async_drop_impl(&mut self, pl: Pl, t: u32) -> R<()> {
        let tr = self.cx.f.def(ASYNC_DROP).ok_or("no AsyncDrop")?;
        let m = self.cx.w.trait_fns.get(&tr).and_then(|v| v.first().copied()).ok_or("AsyncDrop::drop")?;
        let Instance::Item { def, args } = self.cx.lc.tcx.solver.resolve_instance(m, &[t], 0) else {
            return Err("AsyncDrop impl not resolved".into());
        };
        // Its future: the output of the impl's `async fn drop`, revealed.
        let sig = self.cx.w.ty_of.get(def as usize).copied().unwrap_or(0);
        if sig == 0 || self.cx.tkind(sig) != tk::FN_PTR {
            return Err("AsyncDrop::drop without a signature".into());
        }
        let sig = self.cx.mono(sig, &args)?;
        let l = self.cx.ent(sig)[1];
        let out = *self.cx.tcx().list(l).last().ok_or("AsyncDrop::drop without an output")?;
        let fut = self.cx.reveal(out)?;
        let fut = self.cx.norm(fut)?;
        let pin_d = self.cx.f.def("core::pin::Pin").ok_or("no Pin")?;
        let r = self.cx.tcx().mk(tk::REF_MUT, t, 0);
        let pin_ty = self.cx.tcx().adt(pin_d, &[r]);
        let f = self.cx.func_id(self.b.m, Key::item(def, args));
        let a = self.addr(pl);
        let fv = self.emit_call(Target::Direct(f), &[(V::Sc(a, TY_PTR), pin_ty)], fut)?;
        self.coro_await_value(fv, fut, ty::UNIT)?;
        Ok(())
    }
}
