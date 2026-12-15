//! Calls: argument marshalling under the internal ABI, instance resolution, direct, indirect, virtual and C calls.

use crate::R;
use crate::abi::Abi;
use crate::expr::V;
use crate::fx::{Fx, Pl};
use crate::inst::{Key, kind};
use crate::place::tsize;
use concorde_check::ast::k;
use concorde_codegen::ir::{FuncId, Slot};
use concorde_codegen::opcodes::*;
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::Instance;

pub enum Target {
    Direct(FuncId),
    Indirect(Slot),
}

impl Fx<'_, '_, '_> {
    /// An 8-byte word holding the bytes of `v` (of `size` bytes), for the first argument register class.
    pub(crate) fn word(&mut self, v: V, size: u32) -> R<Slot> {
        match v {
            V::Sc(s, ty) if size == 8 && ty != TY_I128 => Ok(s),
            V::Sc(s, ty) if matches!(ty, TY_I8 | TY_I16 | TY_I32) => {
                // Single clean `OP_ZEXT`: avoids 8B zero-init + partial-width store (6-cycle ARM64 partial-store-
                // forwarding stall) and keeps `w` an unpoisoned 8-byte `TY_I64` slot.
                let w = self.tmp(TY_I64);
                self.b.op(OP_ZEXT, TY_I64, ty as u16, w, s, 0);
                Ok(w)
            }
            V::Sc(s, ty) => {
                let w = self.tmp(TY_I64);
                let z = self.konst(TY_I64, 0);
                self.b.copy(TY_I64, w, z);
                // Through `st`: a narrow value has a shorter direct reach than the word slot it goes into.
                self.st(Pl { b: crate::fx::Base::Fr(w), off: 0, meta: None }, ty, s);
                Ok(w)
            }
            V::Mem(p) => {
                let w = self.tmp(TY_I64);
                match size {
                    8 => {
                        // Direct scalar load/copy into `w` avoids `OP_FRAMEADDR(w)` + `OP_MEMCPY` (crucial in
                        // coroutines where `OP_FRAMEADDR` reads `w` without a preceding write in `coro_live.rs`).
                        self.ld_into(p, TY_I64, w);
                    }
                    1 | 2 | 4 => {
                        let narrow_ty = match size {
                            1 => TY_I8,
                            2 => TY_I16,
                            _ => TY_I32,
                        };
                        let s = self.ld(p, narrow_ty);
                        self.b.op(OP_ZEXT, TY_I64, narrow_ty as u16, w, s, 0);
                    }
                    _ => {
                        if size < 8 {
                            let z = self.konst(TY_I64, 0);
                            self.b.copy(TY_I64, w, z);
                        }
                        self.copy(Pl { b: crate::fx::Base::Fr(w), off: 0, meta: None }, p, size);
                    }
                }
                Ok(w)
            }
            V::Zst => Err("word of a ZST".into()),
        }
    }

    pub(crate) fn dword(&mut self, v: V, size: u32) -> R<Slot> {
        match v {
            V::Sc(s, TY_I128) => Ok(s),
            V::Mem(p) if size == 16 => {
                // Paired 8-byte `TY_I64` loads/copies into `w` and `w + 8`: avoids `OP_FRAMEADDR(w)` + `OP_MEMCPY`
                // and keeps both halves clean `TY_I64` slots (and explicitly written for `coro_live.rs`).
                let w = self.tmp(TY_I128);
                self.ld_into(p, TY_I64, w);
                self.ld_into(p.at(8), TY_I64, w + 8);
                Ok(w)
            }
            V::Mem(p) if matches!(size, 9 | 10 | 12) => {
                // Load lo 8 B directly into `w` and zero-extend hi 1/2/4 B into `w + 8` so both 8-byte halves stay
                // clean `TY_I64` slots with zero partial-store-forwarding stall (e.g. 12 B `Option<StateID>`).
                let hi_ty = match size {
                    9 => TY_I8,
                    10 => TY_I16,
                    _ => TY_I32,
                };
                let w = self.tmp(TY_I128);
                self.ld_into(p, TY_I64, w);
                let hi = self.ld(p.at(8), hi_ty);
                self.b.op(OP_ZEXT, TY_I64, hi_ty as u16, w + 8, hi, 0);
                Ok(w)
            }
            _ => {
                let w = self.tmp(TY_I128);
                if size < 16 {
                    let z = self.konst(TY_I64, 0);
                    self.b.copy(TY_I64, w, z);
                    self.b.copy(TY_I64, w + 8, z);
                }
                let dst = Pl { b: crate::fx::Base::Fr(w), off: 0, meta: None };
                match v {
                    V::Sc(s, ty) => self.st(dst, ty, s),
                    V::Mem(p) => self.copy(dst, p, size),
                    V::Zst => return Err("dword of a ZST".into()),
                }
                Ok(w)
            }
        }
    }

    /// Marshals `vals` (value, type) and calls `target`; returns the result of type `ret`.
    pub fn emit_call(&mut self, target: Target, vals: &[(V, u32)], ret: u32) -> R<V> {
        let rtl = self.tl(ret)?;
        let rabi = Abi::of(&rtl);
        // The call of a `become` (taken first: the drops below make calls of their own).
        let tail = self.become_call.is_some() && self.become_call == self.cur_call;
        if tail {
            self.become_call = None;
        }
        let mut args: Vec<(u8, Slot)> = vec![];
        let rpl = if tail
            && rabi == Abi::Ind
            && let Some(sret) = self.sret
        {
            // The callee writes the result where this function's caller wants it.
            args.push((TY_PTR, sret));
            None
        } else if rabi == Abi::Ind {
            // The callee writes the result there (`EV_DEF`: not a borrow that outlives the call): where `call_node`
            // wants it, else an object of its own.
            let p = match self.sret_dst {
                Some((t, d)) if t == ret => {
                    self.sret_dst = None;
                    d
                }
                _ => self.obj(rtl.size, rtl.align),
            };
            let a = self.addr_as(p, crate::coro_live::EV_DEF);
            args.push((TY_PTR, a));
            Some(p)
        } else {
            None
        };
        // (When colouring, the objects of by-pointer arguments and of the result: the call reads and writes them,
        // `colour.rs`.)
        let mut arg_objs: Vec<u32> = vec![];
        if let Some(Pl { b: crate::fx::Base::Obj(o), .. }) = rpl {
            arg_objs.push(o);
        }
        for &(v, t) in vals {
            let tl = self.tl(t)?;
            match Abi::of(&tl) {
                Abi::Zst => {}
                Abi::W8 => args.push((TY_I64, self.word(v, tl.size)?)),
                Abi::W16 => args.push((TY_I128, self.dword(v, tl.size)?)),
                // An argument `eval_args` built in an object of its own is the callee's copy already.
                Abi::Ind
                    if let V::Mem(q) = v
                        && let Some(i) = self.built_args.iter().position(|&b| crate::expr::same_pl(b, q)) =>
                {
                    self.built_args.swap_remove(i);
                    let a = self.addr_as(q, crate::coro_live::EV_USE);
                    args.push((TY_PTR, a));
                    if let crate::fx::Base::Obj(o) = q.b {
                        arg_objs.push(o);
                    }
                }
                Abi::Ind => {
                    // A copy the callee owns: it reads it during the call (`EV_USE`).
                    let p = self.obj(tl.size, tl.align);
                    self.store_v(p, v, &tl);
                    let a = self.addr_as(p, crate::coro_live::EV_USE);
                    args.push((TY_PTR, a));
                    if let crate::fx::Base::Obj(o) = p.b {
                        arg_objs.push(o);
                    }
                }
            }
        }
        for (i, a) in args.iter().enumerate() {
            if a.0 != TY_I8 && a.1 % tsize(a.0).min(8) != 0 {
                return Err(format!(
                    "misaligned call argument {i} (slot {}, ir type {}) of value {:?} type {}",
                    a.1,
                    a.0,
                    vals.get(i),
                    vals.get(i).map(|v| self.cx.show(v.1)).unwrap_or_default()
                ));
            }
        }
        let rty = match rabi {
            Abi::W8 => Some(match rtl.sc {
                Some(ty) if matches!(ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR) => ty,
                _ => TY_I64,
            }),
            Abi::W16 => Some(TY_I128),
            _ => None,
        };
        if tail {
            return self.tail_call(target, &args, vals, ret, rpl, &arg_objs);
        }
        // Forward GPR scalar call results (`TY_I8..=TY_I64 | TY_PTR`) directly into an alias-free `Base::Fr`
        // destination slot (set by `final_call` after argument evaluation so nested helper calls cannot steal it).
        let direct_sc = if rabi == Abi::W8
            && let Some(ty) = rtl.sc
            && matches!(ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR)
            && let Some((t, s)) = self.sc_call_dst
            && t == ret
            && s.is_multiple_of(tsize(ty))
            && s + tsize(ty) <= crate::place::reach(ty)
        {
            self.sc_call_dst = None;
            Some((s, ty))
        } else {
            None
        };
        let r = if let Some((ds, ty)) = direct_sc {
            match target {
                Target::Direct(f) => self.with_pad(|b| b.call(f, &args, None)),
                Target::Indirect(p) => self.with_pad(|b| b.call_ind(p, &args, None)),
            };
            self.b.op(OP_RETVAL, ty, 0, ds, 0, 0);
            Some(ds)
        } else {
            match target {
                Target::Direct(f) => self.with_pad(|b| b.call(f, &args, rty)),
                Target::Indirect(p) => self.with_pad(|b| b.call_ind(p, &args, rty)),
            }
        };
        if self.colouring() {
            for o in arg_objs {
                self.coro_event(crate::coro_live::EV_USE, o);
            }
        }
        if self.cx.tkind(ret) == tk::NEVER {
            self.b.trap();
            self.b.block();
            return Ok(V::Zst);
        }
        Ok(match (rabi, r) {
            (Abi::Zst, _) => V::Zst,
            (Abi::Ind, _) => V::Mem(rpl.unwrap()),
            (Abi::W8, Some(s)) | (Abi::W16, Some(s)) => match rtl.sc {
                // The result register's slot is word-sized; a narrower value read from it in place must be within
                // that narrower type's direct reach, else it moves to a slot of its own.
                Some(ty) if tsize(ty) < 8 && s + tsize(ty) > crate::place::reach(ty) => {
                    V::Sc(self.ld(Pl { b: crate::fx::Base::Fr(s), off: 0, meta: None }, ty), ty)
                }
                Some(ty) => V::Sc(s, ty),
                None => V::Mem(Pl { b: crate::fx::Base::Fr(s), off: 0, meta: None }),
            },
            _ => V::Zst,
        })
    }

    /// The call of `become f(..)`, its arguments marshalled: every live local and temporary is dropped, then the call
    /// replaces this frame (`TailCall`: the arguments in registers, the result where this function's caller wants
    /// it). When an argument lives in this frame (a by-pointer copy, a stack word) or the result would, it is an
    /// ordinary call (without a landing pad: the drops are done) whose result is returned.
    fn tail_call(
        &mut self,
        target: Target,
        args: &[(u8, Slot)],
        vals: &[(V, u32)],
        ret: u32,
        rpl: Option<Pl>,
        arg_objs: &[u32],
    ) -> R<V> {
        let tys: Vec<u8> = args.iter().map(|a| a.0).collect();
        let in_frame = rpl.is_some()
            || concorde_codegen::builder_ext::arg_places(&tys).1 > 0
            || vals.iter().any(|&(_, t)| self.tl(t).is_ok_and(|tl| Abi::of(&tl) == Abi::Ind));
        self.drop_live()?;
        if !in_frame {
            match target {
                Target::Direct(f) => self.b.tail_call(f, args),
                Target::Indirect(p) => self.b.tail_call_ind(p, args),
            }
            self.b.block();
            return self.undef(ret);
        }
        let rtl = self.tl(ret)?;
        let rabi = Abi::of(&rtl);
        let rty = match rabi {
            Abi::W8 => Some(TY_I64),
            Abi::W16 => Some(TY_I128),
            _ => None,
        };
        let saved = self.unwind_override.replace(0);
        let r = match target {
            Target::Direct(f) => self.b.call(f, args, rty),
            Target::Indirect(p) => self.b.call_ind(p, args, rty),
        };
        self.unwind_override = saved;
        // (When colouring, the call reads its arguments' objects and writes its result's: `emit_call`.)
        if self.colouring() {
            for &o in arg_objs {
                self.coro_event(crate::coro_live::EV_USE, o);
            }
        }
        let v = match (rabi, r, rpl) {
            (Abi::Ind, _, Some(p)) => V::Mem(p),
            (Abi::W8 | Abi::W16, Some(s), _) => {
                let p = Pl { b: crate::fx::Base::Fr(s), off: 0, meta: None };
                self.load_v(p, &rtl)
            }
            _ => V::Zst,
        };
        self.emit_ret_value(Some((v, ret)), false)?;
        self.undef(ret)
    }

    pub fn call(&mut self, n: u32) -> R<V> {
        let saved = self.cur_call.replace(n);
        let r = self.call_node(n);
        self.cur_call = saved;
        r
    }

    fn call_node(&mut self, n: u32) -> R<V> {
        let kids = self.kids(n);
        let ret = self.nty(n)?;
        // Where `expr_dest` wants the result: the callee writes it there (`final_call`).
        let rdst = match self.dest {
            Some((m, _, _)) if m == n => {
                let size = self.tl(ret)?.size;
                self.take_dest(n, size)
            }
            _ => None,
        };
        if self.nk(n) == k::E_METHOD {
            let (def, args) = self.tb.callee.get(&n).cloned().ok_or("method call without a callee")?;
            let args = args.iter().map(|&a| self.mono(a)).collect::<R<Vec<_>>>()?;
            let argn: Vec<u32> = kids.iter().copied().filter(|&c| self.nk(c) != k::PATH_SEG).collect();
            if let Some(v) = self.trait_info_of(def, &args, &argn, ret)? {
                return Ok(v);
            }
            let seg = kids.iter().find(|&&c| self.nk(c) == k::PATH_SEG).copied();
            if let Some(v) = self.try_fast_string_fmt(def, &args, &argn, ret, seg, rdst)? {
                return Ok(v);
            }
            let mut vals = self.eval_args(&argn)?;
            if let Some(sig) = self.splat_sig(def, &args)? {
                self.splat_args(sig, &mut vals, true)?;
            }
            // rustc's `fn_span` of a method call starts at the method name.
            if let Some(seg) = seg {
                self.site = seg;
            }
            return self.final_call(def, args, vals, ret, rdst);
        }
        let callee = kids[0];
        let ct = self.nty(callee)?;
        let argn = &kids[1..];
        match self.cx.tkind(ct) {
            tk::FN_DEF => {
                let e = self.cx.ent(ct);
                // An LLVM intrinsic of core_arch: its immediates are read from the argument nodes (`llvm.rs`).
                if let Some(v) = self.arch_call(e[1], argn, ret)? {
                    return Ok(v);
                }
                let mut args = self.cx.list(e[2]);
                // Only a call in the legacy form passes them as arguments (`f::<N>(x)` has its turbofish, which gives
                // every const argument a value: the checker leaves the legacy form's without one).
                let mut legacy = self.cx.legacy_const_generics(e[1]).unwrap_or_default();
                let open = args.iter().any(|&c| {
                    c & concorde_ty::consts::CONST_TAG != 0
                        && self.cx.list(c & !concorde_ty::consts::CONST_TAG).first()
                            != Some(&concorde_ty::consts::ck::VALUE)
                });
                if legacy.iter().any(|&p| p >= argn.len()) || !open {
                    legacy.clear();
                }
                if !legacy.is_empty() {
                    self.legacy_const_args(&legacy, argn, &mut args)?;
                }
                let rest: Vec<u32> =
                    argn.iter().enumerate().filter(|(i, _)| !legacy.contains(i)).map(|(_, &a)| a).collect();
                if let Some(d) = rdst
                    && matches!(self.cx.w.kind(e[1]), dk::STRUCT | dk::VARIANT)
                {
                    return self.ctor_into(e[1], ret, &rest, d);
                }
                if rest.len() == 2
                    && self.cx.f.paths.get(e[1] as usize).is_some_and(|p| p.ends_with("intrinsics::write_box_via_move"))
                {
                    return self.write_box_via_move(&rest);
                }
                if let Some(v) = self.try_fast_string_fmt(e[1], &args, &rest, ret, None, rdst)? {
                    return Ok(v);
                }
                let mut vals = self.eval_args(&rest)?;
                if let Some(sig) = self.splat_sig(e[1], &args)? {
                    self.splat_args(sig, &mut vals, false)?;
                }
                self.final_call(e[1], args, vals, ret, rdst)
            }
            tk::FN_PTR => {
                let (cv, _) = self.expr_t(callee)?;
                let p = self.sc(cv, TY_PTR)?;
                let mut vals = self.eval_args(argn)?;
                self.splat_args(ct, &mut vals, false)?;
                // A call through `F: Fn*` that `F = fn(..)` makes (the checked callee is not a fn pointer itself):
                // rustc's `FnPtrShim`, a function of its own (`<fn() as FnOnce<()>>::call_once` in backtraces), the
                // vtable entry's shim given the pointer's place (`lower_once_shim`).
                let raw = self.tb.ty[callee as usize];
                if self.cx.tkind(raw) != tk::FN_PTR
                    && let Some((def, a)) = self.tb.callee.get(&n).cloned()
                    && a.len() == 2
                    && matches!(self.cx.name_str(def), "call" | "call_mut" | "call_once")
                {
                    let args = a.iter().map(|&x| self.mono(x)).collect::<R<Vec<_>>>()?;
                    if args[0] == ct {
                        let f = self.cx.func_id(self.b.m, Key::new(kind::ONCE, def, args));
                        let pl = self.obj(8, 8);
                        self.st(pl, TY_PTR, p);
                        let pp = self.addr_as(pl, crate::coro_live::EV_USE);
                        vals.insert(0, (V::Sc(pp, TY_PTR), self.cx.tcx().mk(tk::PTR_MUT, ct, 0)));
                        return self.emit_call(Target::Direct(f), &vals, ret);
                    }
                }
                self.emit_call(Target::Indirect(p), &vals, ret)
            }
            _ => self.call_callable(n, callee, argn, ret),
        }
    }

    /// `call_def` of the call being lowered, its result made at `rdst` (or scalar `sc_dest`) when one is given.
    fn final_call(&mut self, def: u32, args: Vec<u32>, vals: Vec<(V, u32)>, ret: u32, rdst: Option<Pl>) -> R<V> {
        self.sret_dst = rdst.map(|d| (ret, d));
        self.sc_call_dst = self
            .cur_call
            .and_then(|cn| match self.sc_dest {
                Some((m, s, _)) if m == cn => {
                    self.sc_dest = None;
                    Some((ret, s))
                }
                _ => None,
            });
        let r = self.call_def(def, args, vals, ret);
        self.sret_dst = None;
        self.sc_call_dst = None;
        r
    }

    /// A tuple struct or variant constructor called with its result's place `dst` given: each field is made in its
    /// place (`struct_expr`).
    fn ctor_into(&mut self, def: u32, t: u32, argn: &[u32], dst: Pl) -> R<V> {
        let vi = self.cx.variant_of_def(def);
        let tl = self.tl(t)?;
        self.set_variant(dst, t, vi)?;
        let ftys = self.field_tys(t, vi)?;
        if ftys.len() != argn.len() {
            return Err(format!("constructor of {} fields called with {} arguments", ftys.len(), argn.len()));
        }
        let mark = self.arg_ents.len();
        for (i, &a) in argn.iter().enumerate() {
            let fp = self.field_pl(dst, t, vi, i)?;
            let (v, _) = self.expr_dest(a, Some(fp))?;
            let ftl = self.tl(ftys[i])?;
            self.store_v(fp, v, &ftl);
            self.hold_part(fp, ftys[i], i + 1 == argn.len());
        }
        self.arg_ents.truncate(mark);
        Ok(self.load_v(dst, &tl))
    }

    /// alloc's `write_box_via_move(b, x)` (`vec![..]`): the box first, then `x` made in it (rustc's MIR building writes
    /// the value straight into the box: a large `vec![[0; N]]` never is on the stack); returns the box.
    fn write_box_via_move(&mut self, argn: &[u32]) -> R<V> {
        let mark = self.arg_ents.len();
        let (bv, bt) = self.expr_t(argn[0])?;
        let btl = self.tl(bt)?;
        let bp = self.v_place(bv, &btl);
        // (Freed when `x` unwinds.)
        self.hold_part(bp, bt, false);
        let (dst, _) = self.box_deref(bp, bt)?;
        let (xv, xt) = self.expr_dest(argn[1], Some(dst))?;
        self.arg_ents.truncate(mark);
        let xtl = self.tl(xt)?;
        self.store_v(dst, xv, &xtl);
        Ok(self.load_v(bp, &btl))
    }

    /// `#[rustc_splat]` (`fnh::SPLAT_SHIFT` in the callee's signature `sig`, a `FN_PTR` type): the arguments at the
    /// splatted input's place, one per element of its tuple, become that tuple, which the callee takes. A method call's
    /// splatted `self` is its receiver itself (`method`).
    /// The signature of fn `def` with `args` when it has a `#[rustc_splat]` input (`None`, without substituting, for
    /// the others).
    fn splat_sig(&mut self, def: u32, args: &[u32]) -> R<Option<u32>> {
        let t = self.cx.w.ty_of.get(def as usize).copied().unwrap_or(0);
        if t == 0 || self.cx.tkind(t) != tk::FN_PTR {
            return Ok(None);
        }
        let lid = self.cx.ent(t)[1];
        if concorde_ty::consts::fnh::splat(self.cx.tcx().list(lid)[0]).is_none() {
            return Ok(None);
        }
        self.cx.mono(t, args).map(Some)
    }

    fn splat_args(&mut self, sig: u32, vals: &mut Vec<(V, u32)>, method: bool) -> R<()> {
        if sig == 0 || self.cx.tkind(sig) != tk::FN_PTR {
            return Ok(());
        }
        let lid = self.cx.ent(sig)[1];
        let Some(k) = concorde_ty::consts::fnh::splat(self.cx.tcx().list(lid)[0]) else { return Ok(()) };
        let l = self.cx.list(lid);
        let ins = &l[1..l.len() - 1];
        if (method && k == 0) || k >= ins.len() || vals.len() + 1 < ins.len() {
            return Ok(());
        }
        let n = vals.len() + 1 - ins.len();
        let tt = ins[k];
        let tl = self.tl(tt)?;
        let p = self.obj(tl.size, tl.align);
        let fts = self.field_tys(tt, 0)?;
        if fts.len() != n {
            return Err(format!("splatted tuple {} for {n} arguments", self.cx.show(tt)));
        }
        for (i, ((v, _), ft)) in vals.drain(k..k + n).zip(fts).enumerate() {
            let fp = self.field_pl(p, tt, 0, i)?;
            let ftl = self.tl(ft)?;
            self.store_v(fp, v, &ftl);
        }
        let tv = self.load_v(p, &tl);
        vals.insert(k, (tv, tt));
        Ok(())
    }

    /// `f(args)` where `f` is a closure, a reference to one, or a `dyn Fn*` object.
    fn call_callable(&mut self, n: u32, callee: u32, argn: &[u32], ret: u32) -> R<V> {
        let (mut pl, mut t) = match self.callee_capture(callee)? {
            Some(x) => x,
            None => match self.adjusted(callee)? {
                crate::expr::St::P(p, t) => (p, t),
                other => self.into_place(other)?,
            },
        };
        // An owned box callee (`Box<dyn FnOnce()>`): a `call_once` moves its contents out.
        let owned_box = self.cx.box_inner(t).is_some().then_some(pl);
        let (pl0, t0) = (pl, t);
        // A reference whose own `Fn*` impl the checker named (`impl FnMut<(usize,)> for &mut Drain<'_, '_, T, F>`, the
        // callee of `generator(i)` in `try_from_fn_erased` once `F` is `&mut Drain`): the call goes to that impl, on
        // the reference itself (peeled, it would reach `Drain`, which has none: `[T; N]::map`).
        let own_ref_impl = match self.tb.callee.get(&n).cloned() {
            Some((_, a)) if !a.is_empty() && matches!(self.cx.tkind(t), tk::REF | tk::REF_MUT) => {
                let s = self.mono(a[0])?;
                s == t && self.cx.pointee(t).is_some_and(|p| self.cx.tkind(p) == tk::ADT)
            }
            _ => false,
        };
        // Peel references and boxes (the checker autoderefs the callee).
        loop {
            if own_ref_impl {
                break;
            }
            if matches!(self.cx.tkind(t), tk::REF | tk::REF_MUT) {
                let pt = self.cx.pointee(t).unwrap();
                let tl = self.tl(t)?;
                let v = self.load_v(pl, &tl);
                let (d, m) = self.ptr_parts(v, t)?;
                pl = Pl { b: crate::fx::Base::Ptr(d), off: 0, meta: m };
                t = pt;
            } else if self.cx.box_inner(t).is_some() {
                (pl, t) = self.box_deref(pl, t)?;
            } else {
                break;
            }
        }
        match self.cx.tkind(t) {
            // An `async` closure called through `Fn*` / `AsyncFnOnce`: its by-move future.
            tk::CLOSURE if self.is_by_move(ret) => {
                let by_value = match self.tb.callee.get(&n) {
                    Some(&(d, _)) => matches!(self.cx.name_str(d), "call_once" | "async_call_once"),
                    None => false,
                };
                let vals = self.eval_args(argn)?;
                if by_value && t == t0 {
                    let size = self.tl(t)?.size;
                    self.note_move_at(callee, pl0, size);
                }
                self.by_move_value(ret, pl, t, &vals)
            }
            tk::CLOSURE => {
                let e = self.cx.ent(t);
                let cargs = self.cx.list(e[2]);
                let key_args = cargs[..cargs.len() - 3].to_vec();
                // Preserve exact pre-arg `EV_BORROW` ordering in coroutines (where closure inlining is disabled).
                let coro_env = self.coro.is_some().then(|| self.addr(pl));
                let arg_vals = self.eval_args(argn)?;
                // A `FnOnce` closure's body owns its environment (a temporary callee too: `make()()`).
                if cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                    if t == t0 {
                        let size = self.tl(t)?.size;
                        self.note_move_at(callee, pl0, size);
                    } else {
                        self.note_move(callee);
                    }
                }
                if let Some(v) = self.try_inline_closure(e[1], &key_args, t, pl, &arg_vals, ret)? {
                    return Ok(v);
                }
                let key = Key::new(kind::CLOSURE, e[1], key_args);
                let f = self.cx.func_id(self.b.m, key);
                let env = coro_env.unwrap_or_else(|| self.addr(pl));
                let mut vals = vec![(V::Sc(env, TY_PTR), self.cx.tcx().mk(tk::PTR_MUT, t, 0))];
                vals.extend(arg_vals);
                self.emit_call(Target::Direct(f), &vals, ret)
            }
            tk::FN_DEF => {
                let e = self.cx.ent(t);
                let args = self.cx.list(e[2]);
                let mut vals = self.eval_args(argn)?;
                if let Some(sig) = self.splat_sig(e[1], &args)? {
                    self.splat_args(sig, &mut vals, false)?;
                }
                self.call_def(e[1], args, vals, ret)
            }
            tk::FN_PTR => {
                let p = self.ld(pl, TY_PTR);
                let mut vals = self.eval_args(argn)?;
                self.splat_args(t, &mut vals, false)?;
                self.emit_call(Target::Indirect(p), &vals, ret)
            }
            tk::DYN => {
                let (def, args) = self.tb.callee.get(&n).cloned().ok_or("dyn call without a callee")?;
                let mut args = args.iter().map(|&a| self.mono(a)).collect::<R<Vec<_>>>()?;
                // The checker may name the call on a box or reference of the object (`<Box<dyn Fn()> as Fn>::call`),
                // which forwards to the object's method: call that one directly.
                if let Some(a0) = args.first_mut() {
                    *a0 = t;
                }
                let def = self.dyn_call_method(t, def)?;
                if let Some(bp) = owned_box
                    && self.cx.name_str(def) == "call_once"
                {
                    self.note_box_contents_moved(callee, bp);
                }
                let slot = match self.cx.resolve_instance(def, &args) {
                    Instance::Virtual { method, slot } => {
                        self.cx.sh.mark_virt_called(method);
                        slot
                    }
                    other => {
                        let a: Vec<String> = args.iter().map(|&x| self.cx.show(x)).collect();
                        return Err(format!(
                            "dyn call of {} <{}> is not virtual: {other:?}",
                            self.cx.path(def),
                            a.join(", ")
                        ));
                    }
                };
                let data = self.addr(pl);
                let meta = pl.meta.ok_or("dyn place without a vtable")?;
                let mut vals = vec![(V::Sc(data, TY_PTR), 0)];
                vals[0].1 = self.cx.tcx().mk(tk::PTR_MUT, ty_unit(), 0);
                vals.extend(self.eval_args(argn)?);
                let fp = self.vtable_fn(meta, slot);
                self.emit_call(Target::Indirect(fp), &vals, ret)
            }
            // A type with its own `Fn*` impls (`IsWhitespace`, by `impl_fn_for_zst!`; a reference, above): the impl's
            // `extern "rust-call"` method, the arguments as one tuple.
            tk::ADT | tk::REF | tk::REF_MUT if own_ref_impl || self.cx.tkind(t) == tk::ADT => {
                let (def, args) = self.tb.callee.get(&n).cloned().ok_or("call of a struct without a callee")?;
                let mut args = args.iter().map(|&a| self.mono(a)).collect::<R<Vec<_>>>()?;
                if let Some(a0) = args.first_mut() {
                    *a0 = t;
                }
                let tup_t = *args.get(1).ok_or("Fn* call without an argument tuple")?;
                let recv = match self.cx.name_str(def) {
                    "call_once" => {
                        let tl = self.tl(t)?;
                        self.note_move(callee);
                        (self.load_v(pl, &tl), t)
                    }
                    name => {
                        let rt = self.cx.tcx().mk(if name == "call_mut" { tk::REF_MUT } else { tk::REF }, t, 0);
                        (V::Sc(self.addr(pl), TY_PTR), rt)
                    }
                };
                let ttl = self.tl(tup_t)?;
                let tp = self.obj(ttl.size, ttl.align);
                for (i, &a) in argn.iter().enumerate() {
                    let (v, at) = self.expr_t(a)?;
                    let fp = self.field_pl(tp, tup_t, 0, i)?;
                    let atl = self.tl(at)?;
                    self.store_v(fp, v, &atl);
                }
                let tv = self.load_v(tp, &ttl);
                self.call_def(def, args, vec![recv, (tv, tup_t)], ret)
            }
            _ => Err(format!("call of a value of type {}", self.cx.show(t))),
        }
    }

    /// In a closure, a callee `f: &mut F` of the enclosing fn that the closure captured only behind the reference
    /// (the call reborrows `*f`, so the capture is `*f`): the place of the `F`.
    fn callee_capture(&mut self, callee: u32) -> R<Option<(Pl, u32)>> {
        if self.clo.is_none() {
            return Ok(None);
        }
        let Some((var, chain)) = self.chain_of_named(callee) else { return Ok(None) };
        if self.locals.contains_key(&var) || self.capture_place(var, &chain)?.is_some() {
            return Ok(None);
        }
        let mut projs = chain;
        projs.push(concorde_check::capture_place::PK::Deref);
        self.capture_place(var, &projs)
    }

    /// The method a call of the object `t` (`dyn Fn*`) goes through: its own trait's (`call` of `dyn Fn`, `call_mut`
    /// of `dyn FnMut`), as rustc's overloaded call picks it by autoderef, whatever trait the checker named for the
    /// callee (`F: FnOnce` with `F = &dyn Fn()` in `catch_unwind::do_call` names `FnOnce::call_once`, whose vtable
    /// slot holds a by-value shim).
    fn dyn_call_method(&mut self, t: u32, def: u32) -> R<u32> {
        use concorde_ty::solve_cpu::consts::lk;
        let lid = self.cx.ent(t)[1];
        let l = self.cx.list(lid);
        let principal = concorde_ty::solve_cpu::tcx::dyn_parts(&l).principal;
        match self.cx.w.lk(principal) {
            lk::FN => self.cx.trait_fn(principal, "call"),
            lk::FN_MUT => self.cx.trait_fn(principal, "call_mut"),
            _ => Ok(def),
        }
    }

    /// The data pointer and vtable of the receiver of a virtual call: a reference or raw pointer to the object, or a
    /// smart pointer to it (`self: Box<Self>`, `Rc<Self>`, `Pin<&mut Self>`: rustc's `DispatchFromDyn` receivers), whose
    /// one non-zero-sized field leads, field by field, to the pointer. The vtable's fn takes the data pointer in its
    /// place (`Box<T>` and the like of a sized `T` are that pointer).
    fn dyn_receiver(&mut self, v: V, t: u32) -> R<(Slot, Slot)> {
        if self.cx.pointee(t).is_some() {
            let (d, m) = self.ptr_parts(v, t)?;
            return Ok((d, m.ok_or("virtual call on a thin pointer")?));
        }
        // The object by value (`self` of a method of `dyn Tr`, `unsized_fn_params`): its place; the slot is a vtable
        // shim that moves the value out of it (`kind::VSHIM`).
        if let V::Mem(p) = v
            && let Some(m) = p.meta
            && self.cx.tkind(t) == tk::DYN
        {
            return Ok((self.addr(p), m));
        }
        let tl = self.tl(t)?;
        let mut p = match v {
            V::Mem(p) => p,
            other => {
                let p = self.obj(tl.size, tl.align);
                self.store_v(p, other, &tl);
                p
            }
        };
        let mut ty = t;
        for _ in 0..16 {
            if self.cx.is_fat(ty) {
                return Ok(self.load_fat(p));
            }
            if self.cx.tkind(ty) != tk::ADT {
                break;
            }
            let tys = self.field_tys(ty, 0)?;
            let mut next = None;
            for (i, &ft) in tys.iter().enumerate() {
                if self.tl(ft)?.size != 0 {
                    next = Some((i, ft));
                    break;
                }
            }
            let Some((i, ft)) = next else { break };
            p = self.field_pl(p, ty, 0, i)?;
            ty = ft;
        }
        Err(format!("virtual call on a receiver of type {} without a vtable", self.cx.show(t)))
    }

    /// `simd_shuffle_const_generic::<T, U, I>(a, b)`: `simd_shuffle(a, b, I)` with the indices of the const argument
    /// `I` (a `&'static [u32]`, kept unevaluated by `eval_consts`).
    fn shuffle_const_generic(&mut self, c: u32, vals: &[(V, u32)], ret: u32) -> R<V> {
        use concorde_ty::consts::{CONST_TAG, ty};
        let tcx = self.cx.tcx();
        let st = tcx.mk(tk::SLICE, ty::UINT0 + 2, 0);
        let it = tcx.mk(tk::REF, st, 0);
        if c & CONST_TAG == 0 {
            return Err("simd_shuffle_const_generic without its indices".into());
        }
        let cv = self.cx.kept_const(c & !CONST_TAG, it)?;
        let (Some((0, target, add)), Some(n)) = (cv.ptrs.first(), cv.bytes.get(8..16)) else {
            return Err("simd_shuffle_const_generic: indices that are not a slice".into());
        };
        let n = u64::from_le_bytes(n.try_into().unwrap()) as usize;
        let bytes = match target {
            crate::ceval::CTarget::Mem(m) | crate::ceval::CTarget::Own(m) => m.bytes.clone(),
            crate::ceval::CTarget::Ro(b) => b.to_vec(),
            _ => return Err("simd_shuffle_const_generic: indices in a static".into()),
        };
        let idx = bytes.get(*add as usize..*add as usize + 4 * n).ok_or("simd_shuffle_const_generic: short indices")?;
        let len = self.cx.tcx().intern_list(&[concorde_ty::consts::ck::VALUE, ty::UINT0 + 5, n as u32, 0]);
        let at = self.cx.tcx().mk(tk::ARRAY, ty::UINT0 + 2, len);
        let p = self.obj(4 * n as u32, 4);
        for (i, w) in idx.chunks(4).enumerate() {
            let k = self.konst(TY_I32, u32::from_le_bytes(w.try_into().unwrap()) as u64);
            self.st(p.at(4 * i as u32), TY_I32, k);
        }
        let v = vec![vals[0], vals[1], (V::Mem(p), at)];
        self.simd_intrinsic("simd_shuffle", &v, ret)?.ok_or_else(|| "simd_shuffle of these types".into())
    }

    /// The function pointer in slot `slot` of the vtable at `vt`.
    pub fn vtable_fn(&mut self, vt: Slot, slot: u32) -> Slot {
        let d = self.tmp(TY_PTR);
        self.b.load(TY_PTR, d, vt, slot * 8);
        d
    }

    /// Calls the fn `def` with the (monomorphic) full generic arguments `args`.
    pub fn call_def(&mut self, def: u32, args: Vec<u32>, vals: Vec<(V, u32)>, ret: u32) -> R<V> {
        let w = self.cx.w;
        if matches!(w.kind(def), dk::STRUCT | dk::VARIANT) {
            return self.build_ctor(def, ret, &vals);
        }
        // A program's own declaration of an intrinsic with its indices as a const parameter
        // (`#[rustc_intrinsic] unsafe fn simd_shuffle_const_generic<T, U, const I: &'static [u32]>(a: T, b: T) -> U`).
        if self.cx.name_str(def) == "simd_shuffle_const_generic"
            && self.cx.item_attr(def, "rustc_intrinsic")
            && let [_, _, c] = args[..]
        {
            return self.shuffle_const_generic(c, &vals, ret);
        }
        if self.cx.is_foreign(def) {
            if self.cx.name_str(def) == "panic_impl" {
                return self.panic_impl_call(&vals, ret);
            }
            if let Some(v) = self.allocator_shim(def, &vals, ret)? {
                return Ok(v);
            }
            if let Some(v) = self.panic_runtime(def, &vals, ret)? {
                return Ok(v);
            }
            if let Some(v) = self.llvm_intrinsic(def)? {
                return Ok(v);
            }
            if let Some(f) = self.cx.exported_fn(def) {
                return self.call_def(f, args, vals, ret);
            }
            return self.extern_call(def, &vals, ret);
        }
        let path = self.cx.path_str(def);
        // A `#[rustc_intrinsic]` fn the program or one of its libraries declares (`#![feature(intrinsics)]`) is the
        // intrinsic of its name.
        let own_name = (self.cx.in_user_crates(def) && self.cx.has_attr(def, "rustc_intrinsic"))
            .then(|| path.rsplit("::").next().unwrap_or("").to_string());
        // (Methods of the traits in `core::intrinsics`, `bounds::FloatPrimitive::to_bits`, are not intrinsics.)
        if let Some(name) = path
            .strip_prefix("core::intrinsics::")
            .or_else(|| path.strip_prefix("alloc::intrinsics::"))
            .or(own_name.as_deref())
            && !matches!(w.kind(w.parent(def)), dk::TRAIT | dk::IMPL)
        {
            // An intrinsic without bespoke lowering that has a fallback body (`fabs`: `from_bits(to_bits() & !SIGN)`) is
            // that body, called like any fn.
            match self.intrinsic(name, &args, vals.clone(), ret) {
                Err(e) if e.ends_with("is not supported yet") && self.cx.body_of(def).is_ok() => {}
                r => return r,
            }
        }
        // `ptr::drop_in_place`'s helper (lang item `drop_glue`): its body is empty, the compiler puts the type's drop
        // glue in its place.
        if path == "core::ptr::drop_glue" {
            let (v, t) = *vals.first().ok_or("drop_glue without an argument")?;
            let pt = self.cx.pointee(t).ok_or("drop_glue of a non-reference")?;
            let (d, m) = self.ptr_parts(v, t)?;
            self.drop_value(Pl { b: crate::fx::Base::Ptr(d), off: 0, meta: m }, pt)?;
            return Ok(V::Zst);
        }
        // A C-variadic fn of the program (`unsafe extern "C" fn f(x: i32, args: ...)`): the variadic arguments go
        // where its `VaList` reads them, after the named ones' stack words; it takes the named ones.
        let mut vals = vals;
        if let Some(n) = self.variadic_fixed(def)
            && vals.len() > n
        {
            let tys: Vec<u32> = vals[..n].iter().map(|v| v.1).collect();
            let stk = self.named_stack_bytes(&tys, ret)?;
            self.variadic_args(&vals[n..], stk)?;
            vals.truncate(n);
        }
        let inst = self.cx.resolve_instance(def, &args);
        match inst {
            // `Fn*::call*` of a closure named as a method (`zero.call_mut(())`, `FnOnce::call_once(c, args)`): the
            // solver answers with the closure's body (a stand-in def past the world's); the arguments tuple untupled,
            // as for the `closure_once` shim.
            Instance::Item { def: d, .. } if self.cx.sess.closures.contains_key(&d) => {
                self.shim_call(def, &args, "closure_once", vals, ret)
            }
            Instance::Item { def: d, args: a } => {
                if let Some(v) = self.special_item(d, &a, &vals, ret)? {
                    return Ok(v);
                }
                if let Some(v) = self.try_inline_leaf(d, &a, &vals, ret)? {
                    return Ok(v);
                }
                let mut vals = vals;
                if self.cx.track_caller(d) {
                    let loc = self.caller_arg()?;
                    vals.push((V::Sc(loc, TY_PTR), self.cx.loc_ref_ty()?));
                }
                let f = self.cx.func_id(self.b.m, Key::item(d, a));
                self.callee_nounwind = self.unwinds && self.cx.cannot_unwind(d);
                self.emit_call(Target::Direct(f), &vals, ret)
            }
            Instance::Virtual { method, slot } => {
                self.cx.sh.mark_virt_called(method);
                let (recv, rt) = *vals.first().ok_or("virtual call without a receiver")?;
                let (d, vt) = self.dyn_receiver(recv, rt)?;
                let fp = self.vtable_fn(vt, slot);
                let mut v2 = vals.clone();
                v2[0] = (V::Sc(d, TY_PTR), self.cx.tcx().mk(tk::PTR_MUT, ty_unit(), 0));
                // A method whose trait declaration tracks takes the caller's location through the vtable too.
                if self.cx.track_caller(def) {
                    let loc = self.caller_arg()?;
                    v2.push((V::Sc(loc, TY_PTR), self.cx.loc_ref_ty()?));
                }
                self.emit_call(Target::Indirect(fp), &v2, ret)
            }
            Instance::Shim { args: a, builtin, method } => self.shim_call(method, &a, builtin, vals, ret),
            Instance::Unresolved(st, why) => {
                let a: Vec<String> = args.iter().map(|&x| self.cx.show(x)).collect();
                Err(format!("cannot resolve {} <{}> ({st:?}, {why:?})", self.cx.path(def), a.join(", ")))
            }
        }
    }

    fn shim_call(&mut self, method: u32, args: &[u32], builtin: &str, vals: Vec<(V, u32)>, ret: u32) -> R<V> {
        let name = self.cx.name_of(method);
        match builtin {
            // `Clone::clone` of a builtin Copy type (tuples, arrays, fn pointers, closures): a bitwise copy.
            "clone" if name == "clone" => {
                let (v, rt) = vals[0];
                let (d, _) = self.ptr_parts(v, rt)?;
                let tl = self.tl(ret)?;
                let p = Pl { b: crate::fx::Base::Ptr(d), off: 0, meta: None };
                let dst = self.obj(tl.size, tl.align);
                // A tuple or closure that is not `Copy` clones its fields (a closure capturing a `String`).
                let fields = match self.cx.tkind(ret) {
                    tk::TUPLE => {
                        let l = self.cx.ent(ret)[1];
                        self.cx.list(l)
                    }
                    tk::CLOSURE if self.cx.tcx().coro_of(ret).is_none() => self.cx.coro_upvars(ret),
                    _ => vec![],
                };
                if fields.is_empty() || self.cx.is_copy(ret) {
                    self.copy(dst, p, tl.size);
                } else {
                    for (i, &ft) in fields.iter().enumerate() {
                        let (sp, dp) = (self.field_pl(p, ret, 0, i)?, self.field_pl(dst, ret, 0, i)?);
                        let a = self.addr(sp);
                        let rty = self.cx.tcx().mk(tk::REF, ft, 0);
                        let cv = self.call_def(method, vec![ft], vec![(V::Sc(a, TY_PTR), rty)], ft)?;
                        let ftl = self.tl(ft)?;
                        self.store_v(dp, cv, &ftl);
                    }
                }
                Ok(self.load_v(dst, &tl))
            }
            // `Clone::clone_from(&mut self, source: &Self)` of a builtin Copy/tuple/closure type: `*self = source.clone()`.
            "clone" if name == "clone_from" => {
                let st = args[0];
                let tl = self.tl(st)?;
                if tl.size == 0 {
                    return Ok(V::Zst);
                }
                let (dv, dt) = vals[0];
                let (sv, srt) = vals[1];
                let (dd, _) = self.ptr_parts(dv, dt)?;
                let (sd, _) = self.ptr_parts(sv, srt)?;
                let dst = Pl { b: crate::fx::Base::Ptr(dd), off: 0, meta: None };
                let src = Pl { b: crate::fx::Base::Ptr(sd), off: 0, meta: None };
                if self.cx.is_copy(st) {
                    self.copy(dst, src, tl.size);
                } else {
                    let clone_m = self.cx.trait_fn(self.cx.w.parent(method), "clone")?;
                    let cv = self.call_def(clone_m, vec![st], vec![(sv, srt)], st)?;
                    let old = self.obj(tl.size, tl.align);
                    self.copy(old, dst, tl.size);
                    self.store_v(dst, cv, &tl);
                    if self.cx.needs_drop(st) {
                        self.drop_value(old, st)?;
                    }
                }
                Ok(V::Zst)
            }
            // `FnPtr::addr` of a fn pointer (by value): the pointer itself, as `*const ()`.
            "fn_ptr_addr" if name == "addr" => {
                let v = self.sc(vals[0].0, TY_PTR)?;
                Ok(V::Sc(v, TY_PTR))
            }
            // `Fn*::call*` of a fn pointer / fn item (`f.call((x,))`, `FnOnce::call_once(f, args)`), or `call_once` of a
            // closure by value: the arguments tuple untupled.
            "fn_ptr" | "closure_once" if vals.len() == 2 => {
                let (sv, sty) = vals[0];
                let (tv, tt) = vals[1];
                let st = args[0];
                let ttl = self.tl(tt)?;
                let tp = self.v_place(tv, &ttl);
                let mut avals = vec![];
                for (i, ft) in self.field_tys(tt, 0)?.into_iter().enumerate() {
                    let fp = self.field_pl(tp, tt, 0, i)?;
                    let ftl = self.tl(ft)?;
                    avals.push((self.load_v(fp, &ftl), ft));
                }
                // The value itself, in memory (`call`/`call_mut` take it by reference).
                let by_ref = sty != st;
                let spl = if by_ref {
                    let (d, _) = self.ptr_parts(sv, sty)?;
                    Pl { b: crate::fx::Base::Ptr(d), off: 0, meta: None }
                } else {
                    let stl = self.tl(st)?;
                    self.v_place(sv, &stl)
                };
                let e = self.cx.ent(st);
                match self.cx.tkind(st) {
                    // rustc's `FnPtrShim`: a function of its own (`<fn() as FnOnce<()>>::call_once`, a frame in
                    // backtraces), the vtable entry's shim (`lower_once_shim`), given the pointer's place.
                    tk::FN_PTR => {
                        let f = self.cx.func_id(self.b.m, Key::new(kind::ONCE, method, args.to_vec()));
                        let p = self.addr(spl);
                        avals.insert(0, (V::Sc(p, TY_PTR), self.cx.tcx().mk(tk::PTR_MUT, st, 0)));
                        self.emit_call(Target::Direct(f), &avals, ret)
                    }
                    tk::FN_DEF => {
                        let a = self.cx.list(e[2]);
                        self.call_def(e[1], a, avals, ret)
                    }
                    // The closure moves (or is copied) into its by-move future.
                    tk::CLOSURE if self.is_by_move(ret) => self.by_move_value(ret, spl, st, &avals),
                    tk::CLOSURE => {
                        let cl = self.cx.list(e[2]);
                        let key_args = cl[..cl.len() - 3].to_vec();
                        let v = if let Some(v) =
                            self.try_inline_closure(e[1], &key_args, st, spl, &avals, ret)?
                        {
                            v
                        } else {
                            let key = Key::new(kind::CLOSURE, e[1], key_args);
                            let f = self.cx.func_id(self.b.m, key);
                            let env = self.addr(spl);
                            avals.insert(0, (V::Sc(env, TY_PTR), self.cx.tcx().mk(tk::PTR_MUT, st, 0)));
                            self.emit_call(Target::Direct(f), &avals, ret)?
                        };
                        // (A `FnOnce` closure's body owns its environment; an `Fn` / `FnMut` one's is dropped here.)
                        if !by_ref && cl[cl.len() - 3] != concorde_ty::consts::ty::INT0 + 2 {
                            self.drop_value(spl, st)?;
                        }
                        Ok(v)
                    }
                    _ => Err(format!("shim {builtin} for {}", self.cx.show(st))),
                }
            }
            // `Coroutine::resume`, `Future::poll`, `Iterator::next` of a coroutine: its shim (`coro.rs`).
            "coroutine" => {
                let key = self.cx.coro_key(args[0], kind::CORO_SHIM);
                let f = self.cx.func_id(self.b.m, key);
                self.emit_call(Target::Direct(f), &vals, ret)
            }
            _ => Err(format!("shim {builtin} for {} ({} args)", self.cx.path(method), args.len())),
        }
    }

    /// Builds a tuple struct / variant value from constructor arguments.
    pub fn build_ctor(&mut self, def: u32, t: u32, vals: &[(V, u32)]) -> R<V> {
        let vi = self.cx.variant_of_def(def);
        let tl = self.tl(t)?;
        let p = self.obj(tl.size, tl.align);
        self.set_variant(p, t, vi)?;
        for (i, &(v, ft)) in vals.iter().enumerate() {
            let fp = self.field_pl(p, t, vi, i)?;
            let ftl = self.tl(ft)?;
            self.store_v(fp, v, &ftl);
        }
        Ok(self.load_v(p, &tl))
    }

    /// The allocator shim rustc generates. `__rust_alloc` and friends call the `#[global_allocator]` static's
    /// `GlobalAlloc` methods (with a `Layout` made from the size and alignment), or std's `__rdl_*` without one.
    /// `__rust_alloc_error_handler` is the `#[alloc_error_handler]`, std's `rust_oom` (it prints "memory allocation of N
    /// bytes failed" and aborts), or alloc's default handler without std; `__rust_no_alloc_shim_is_unstable_v2` does
    /// nothing.
    fn allocator_shim(&mut self, def: u32, vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let name = self.cx.name_of(def);
        let (rdl, method) = match name.as_str() {
            "__rust_no_alloc_shim_is_unstable_v2" => return Ok(Some(V::Zst)),
            "__rust_alloc" => ("std::alloc::__default_lib_allocator::__rdl_alloc", "alloc"),
            "__rust_dealloc" => ("std::alloc::__default_lib_allocator::__rdl_dealloc", "dealloc"),
            "__rust_realloc" => ("std::alloc::__default_lib_allocator::__rdl_realloc", "realloc"),
            "__rust_alloc_zeroed" => ("std::alloc::__default_lib_allocator::__rdl_alloc_zeroed", "alloc_zeroed"),
            "__rust_alloc_error_handler" => {
                // std's handler when std is linked (its bodies are checked), else alloc's default.
                if let Some(oom) = self.cx.f.def("std::alloc::rust_oom").filter(|&d| self.cx.body_of(d).is_ok()) {
                    let layout = self.layout_value(vals[0].0, vals[1].0)?;
                    return self.call_def(oom, vec![], vec![layout], ret).map(Some);
                }
                ("alloc::alloc::__alloc_error_handler::__rdl_alloc_error_handler", "")
            }
            _ => return Ok(None),
        };
        if !method.is_empty()
            && let Some(ga) = self.cx.global_allocator()
        {
            let t = self.cx.static_ty(ga)?;
            let ga_tr = self.cx.f.def("core::alloc::global::GlobalAlloc").ok_or("no GlobalAlloc trait")?;
            let f = self.cx.trait_fn(ga_tr, method)?;
            let (sp, _) = self.static_place(ga)?;
            let sref = self.addr(sp);
            let rt = self.cx.tcx().mk(tk::REF, t, 0);
            let mut args = vec![(V::Sc(sref, TY_PTR), rt)];
            match method {
                "dealloc" => {
                    args.push(vals[0]);
                    args.push(self.layout_value(vals[1].0, vals[2].0)?);
                }
                "realloc" => {
                    args.push(vals[0]);
                    args.push(self.layout_value(vals[1].0, vals[2].0)?);
                    args.push(vals[3]);
                }
                _ => args.push(self.layout_value(vals[0].0, vals[1].0)?),
            }
            return self.call_def(f, vec![t], args, ret).map(Some);
        }
        let Some(d) = self.cx.f.def(rdl) else {
            return Err(format!(
                "allocator shim: `{rdl}` not found (a program without std needs a `#[global_allocator]`)"
            ));
        };
        let f = self.cx.func_id(self.b.m, Key::item(d, vec![]));
        self.emit_call(Target::Direct(f), vals, ret).map(Some)
    }

    /// The panic runtime's entry points. A program that unwinds calls the definitions in `panic_unwind` and std
    /// (`internal_symbol`). Otherwise (`LOWER.md`, "Unwinding") nothing unwinds, so starting a panic (after the
    /// hook printed its message) ends the process the way an uncaught panic in `main` does under unwinding: std's
    /// cleanup (stdout is flushed), then exit status 101. `__rust_panic_cleanup` (catching a panic) is unreachable.
    fn panic_runtime(&mut self, def: u32, vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let name = self.cx.name_of(def);
        if let Some(d) = self.internal_symbol(&name) {
            return self.call_def(d, vec![], vals.to_vec(), ret).map(Some);
        }
        match name.as_str() {
            "__rust_start_panic" => {
                let exit = self.cx.f.def("std::process::exit").ok_or("no std::process::exit")?;
                let code = self.konst(TY_I32, 101);
                let i32_ty = concorde_ty::consts::ty::INT0 + 2;
                self.call_def(exit, vec![], vec![(V::Sc(code, TY_I32), i32_ty)], concorde_ty::consts::ty::NEVER)?;
                self.undef(ret).map(Some)
            }
            "__rust_panic_cleanup" => {
                self.b.trap();
                self.b.block();
                self.undef(ret).map(Some)
            }
            _ => Ok(None),
        }
    }

    /// LLVM intrinsics that `core_arch` declares in `extern "unadjusted"` blocks: the barriers. `isb` (the hint of
    /// `core::hint::spin_loop`) orders nothing a program can observe and is a no-op; `dmb` and `dsb` are full fences.
    /// Any other is unsupported, so the calling function becomes a stub here: as an import it would name a symbol
    /// libSystem lacks (the Rust name of an LLVM intrinsic), which the driver looked up only to stub the caller then
    /// (1,610 functions of std hello, 2,309 imports, 8-13 ms of lookups).
    fn llvm_intrinsic(&mut self, def: u32) -> R<Option<V>> {
        if !self.cx.is_unadjusted(def) {
            return Ok(None);
        }
        match self.cx.name_str(def) {
            "isb" => Ok(Some(V::Zst)),
            "dmb" | "dsb" => {
                self.b.fence(ORD_ACQREL);
                Ok(Some(V::Zst))
            }
            name => Err(format!(
                "LLVM intrinsic `{name}` (`{}`, extern \"unadjusted\") called other than directly",
                self.cx.link_name(def).unwrap_or_default()
            )),
        }
    }

    /// `Layout::from_size_align_unchecked(size, align)` (the alignment as a `usize` or an `Alignment`).
    fn layout_value(&mut self, size: V, align: V) -> R<(V, u32)> {
        let usize_ty = concorde_ty::consts::ty::UINT0 + 5;
        let ctor = (0..16)
            .find_map(|i| self.cx.f.def(&format!("core::alloc::layout::{{impl#{i}}}::from_size_align_unchecked")))
            .ok_or("no Layout::from_size_align_unchecked")?;
        let ld = self.cx.f.def("core::alloc::layout::Layout").ok_or("no Layout")?;
        let lt = self.cx.tcx().adt(ld, &[]);
        let v = self.call_def(ctor, vec![], vec![(size, usize_ty), (align, usize_ty)], lt)?;
        Ok((v, lt))
    }

    /// A C call through the GOT (AAPCS64 for scalars and pointers).
    /// The number of fixed parameters of a C-variadic foreign fn, `None` for others.
    fn variadic_fixed(&mut self, def: u32) -> Option<usize> {
        let t = self.cx.w.ty_of[def as usize];
        if t == 0 || self.cx.tkind(t) != tk::FN_PTR {
            return None;
        }
        let e = self.cx.ent(t);
        let l = self.cx.list(e[1]);
        (l[0] & concorde_ty::consts::fnh::VARIADIC != 0).then(|| l.len() - 2)
    }

    /// The variadic arguments of a C-variadic call, on the stack from byte `stk` of the outgoing area, 8 bytes per
    /// argument (16, aligned, for `I128`) after C's default promotions (`f32` to `f64`, narrow integers to `int`): how
    /// Apple arm64 passes them, and where a C-variadic definition's `VaList` reads them (`va_list_param`).
    fn variadic_args(&mut self, vals: &[(V, u32)], mut stk: u32) -> R<()> {
        for &(v, t) in vals {
            let tl = self.tl(t)?;
            let ty = tl.sc.ok_or("C-variadic argument of an aggregate type")?;
            let s = self.sc(v, ty)?;
            let (ty, s) = match ty {
                TY_F32 => {
                    let d = self.tmp(TY_F64);
                    self.b.op(OP_FPEXT, TY_F64, 0, d, s, 0);
                    (TY_F64, d)
                }
                TY_I8 | TY_I16 => {
                    let signed = self.cx.tkind(t) == tk::INT;
                    (TY_I32, self.int_conv(s, ty, TY_I32, signed))
                }
                _ => (ty, s),
            };
            if ty == TY_I128 {
                stk = (stk + 15) & !15;
            }
            let size = if ty == TY_I128 { 16 } else { 8 };
            if stk + size > crate::fx::OUT_ARGS {
                return Err("C-variadic call with more stack arguments than reserved".into());
            }
            self.b.op(OP_ARGSTK, ty, 0, 0, s, stk);
            stk += size;
        }
        Ok(())
    }

    /// Bytes of the outgoing stack area the named arguments of types `tys` take in the internal convention (after an
    /// sret pointer for `ret`): where a C-variadic call's variadic part starts.
    pub fn named_stack_bytes(&mut self, tys: &[u32], ret: u32) -> R<u32> {
        let mut irtys = vec![];
        if self.abi_of_ty(ret)? == Abi::Ind {
            irtys.push(TY_PTR);
        }
        for &t in tys {
            match self.abi_of_ty(t)? {
                Abi::Zst => {}
                Abi::W8 => irtys.push(TY_I64),
                Abi::W16 => irtys.push(TY_I128),
                Abi::Ind => irtys.push(TY_PTR),
            }
        }
        Ok(concorde_codegen::builder_ext::arg_places(&irtys).1)
    }

    pub fn extern_call(&mut self, def: u32, vals: &[(V, u32)], ret: u32) -> R<V> {
        use crate::cabi::CClass;
        let name = format!("_{}", self.cx.link_name(def).unwrap_or_else(|| self.cx.name_of(def)));
        let imp = self.b.m.import(&name);
        // Every argument is made ready (loads, conversions, copies of aggregates) before the first register is set:
        // the ops that move them into registers touch only their own register (`IR.md`, "Machine instructions").
        // `(op, type, register or stack offset, slot, byte offset)`.
        let mut moves: Vec<(u8, u8, u32, Slot, u32)> = vec![];
        let (mut ni, mut nf, mut stk) = (0u32, 0u32, 0u32);
        let align_stk = |stk: u32, align: u32| (stk + align - 1) & !(align - 1);
        let fixed = self.variadic_fixed(def);
        for (i, &(v, t)) in vals.iter().enumerate() {
            if fixed.is_some_and(|n| i >= n) {
                continue;
            }
            let tl = self.tl(t)?;
            let Some(ty) = tl.sc else {
                // An aggregate (`cabi.rs`), following Apple `aarch64-apple-darwin` ABI: composites never split across
                // registers and stack; non-HFA composites on the stack are 8-byte aligned and 8-byte multiples, while
                // HFAs pack by element alignment (`4` for `f32`, `8` for `f64`).
                match self.c_class(t)? {
                    CClass::Ignore => {}
                    CClass::Words(n) => {
                        let p = self.c_copy(v, t)?;
                        if ni + n <= 8 {
                            for k in 0..n {
                                let w = self.tmp(TY_I64);
                                self.b.load(TY_I64, w, p, 8 * k);
                                moves.push((OP_ARG, TY_I64, ni, w, 0));
                                ni += 1;
                            }
                        } else {
                            ni = 8;
                            stk = align_stk(stk, 8);
                            for k in 0..n {
                                let w = self.tmp(TY_I64);
                                self.b.load(TY_I64, w, p, 8 * k);
                                moves.push((OP_ARGSTK, TY_I64, stk, w, 1));
                                stk += 8;
                            }
                        }
                    }
                    CClass::Hfa(fty, n) => {
                        let p = self.c_copy(v, t)?;
                        let w = if fty == TY_F32 { 4 } else { 8 };
                        if nf + n <= 8 {
                            for k in 0..n {
                                moves.push((OP_VLD, fty, nf, p, w * k));
                                nf += 1;
                            }
                        } else {
                            nf = 8;
                            stk = align_stk(stk, w);
                            for k in 0..n {
                                let f = self.tmp(fty);
                                self.b.load(fty, f, p, w * k);
                                moves.push((OP_ARGSTK, fty, stk, f, 1));
                                stk += w;
                            }
                        }
                    }
                    CClass::Indirect => {
                        let p = self.c_copy(v, t)?;
                        if ni < 8 {
                            moves.push((OP_ARG, TY_PTR, ni, p, 0));
                            ni += 1;
                        } else {
                            stk = align_stk(stk, 8);
                            moves.push((OP_ARGSTK, TY_PTR, stk, p, 1));
                            stk += 8;
                        }
                    }
                }
                continue;
            };
            let s = self.sc(v, ty)?;
            match ty {
                TY_F32 | TY_F64 => {
                    if nf < 8 {
                        moves.push((OP_ARGF, ty, nf, s, 0));
                        nf += 1;
                    } else {
                        let sz = if ty == TY_F32 { 4 } else { 8 };
                        stk = align_stk(stk, sz);
                        moves.push((OP_ARGSTK, ty, stk, s, 1));
                        stk += sz;
                    }
                }
                TY_I8 | TY_I16 | TY_I32 => {
                    if ni < 8 {
                        let signed = matches!(self.cx.tkind(t), tk::INT) && ty != TY_I32;
                        moves.push((if signed { OP_ARGS } else { OP_ARG }, ty, ni, s, 0));
                        ni += 1;
                    } else {
                        // On Apple `aarch64-apple-darwin`, plain scalars, C-like enums, and `#[repr(transparent)]`
                        // wrappers pack to their natural width/alignment on the stack, whereas non-transparent
                        // composite structs/tuples occupy an 8-byte-aligned 8-byte slot.
                        let composite = match self.cx.kind_of(t) {
                            concorde_layout::tycx::Kind::Adt(a) => {
                                !a.repr.transparent && a.kind != concorde_layout::AdtKind::Enum
                            }
                            concorde_layout::tycx::Kind::Tuple(_) => true,
                            _ => false,
                        };
                        if composite {
                            stk = align_stk(stk, 8);
                            moves.push((OP_ARGSTK, ty, stk, s, 0));
                            stk += 8;
                        } else {
                            let sz = tsize(ty);
                            stk = align_stk(stk, sz);
                            moves.push((OP_ARGSTK, ty, stk, s, 1));
                            stk += sz;
                        }
                    }
                }
                TY_I128 => {
                    if ni + 2 <= 8 {
                        moves.push((OP_ARG, ty, ni, s, 0));
                        ni += 2;
                    } else {
                        ni = 8;
                        stk = align_stk(stk, 16);
                        moves.push((OP_ARGSTK, ty, stk, s, 1));
                        stk += 16;
                    }
                }
                _ => {
                    if ni < 8 {
                        moves.push((OP_ARG, ty, ni, s, 0));
                        ni += 1;
                    } else {
                        stk = align_stk(stk, 8);
                        moves.push((OP_ARGSTK, ty, stk, s, 1));
                        stk += 8;
                    }
                }
            }
        }
        if stk > crate::fx::OUT_ARGS {
            return Err("C call with more stack arguments than reserved".into());
        }
        // A C-variadic fn (`printf(fmt, ...)`): Apple arm64 passes the variadic part on the stack, 8 bytes per
        // argument after C's default promotions (`f32` to `f64`, narrow integers to `int`), starting at an 8-byte
        // aligned offset after any named stack arguments.
        if let Some(n) = fixed {
            self.variadic_args(&vals[n.min(vals.len())..], align_stk(stk, 8))?;
        }
        // An aggregate result: in registers, stored to a temporary after the call, or in memory the callee writes
        // through `x8` (`OP_ARGS` with `(TY_PTR, flags = 0)` loads `x8` directly without taking a GP arg register).
        let rtl = self.tl(ret)?;
        let rclass = if rtl.sc.is_none() && self.cx.tkind(ret) != tk::NEVER { Some(self.c_class(ret)?) } else { None };
        // (Its address is taken before the call: nothing may run between the call and the moves out of its registers.)
        let rmem = match rclass {
            Some(CClass::Ignore) | None => None,
            Some(_) => {
                let m = self.obj(rtl.size.max(16).next_multiple_of(8), rtl.align.max(8));
                Some((m, self.addr_as(m, crate::coro_live::EV_DEF)))
            }
        };
        if let (Some(CClass::Indirect), Some((_, p))) = (rclass, rmem) {
            moves.push((OP_ARGS, TY_PTR, 0, p, 0));
        }
        for (op, ty, at, s, off) in moves {
            match op {
                OP_ARGSTK => self.b.op(OP_ARGSTK, ty, off as u16, 0, s, at),
                OP_VLD => self.b.vld(ty, at as u8, s, off),
                _ => self.b.op(op, ty, at as u16, 0, s, 0),
            }
        }
        // A `C-unwind` callee may unwind into this frame (a foreign exception, `_Unwind_RaiseException`): it gets a pad.
        let pad = match self.cx.abi_name(def) {
            Some("C-unwind" | "system-unwind") => self.unwind_pad(),
            _ => 0,
        };
        self.b.op(OP_CALLEXT, TY_I64, 0, 0, imp.0, pad);
        if self.cx.tkind(ret) == tk::NEVER {
            self.b.trap();
            self.b.block();
            return Ok(V::Zst);
        }
        if let (Some(class), Some((mem, p))) = (rclass, rmem) {
            match class {
                CClass::Words(n) => {
                    let ty = if n == 1 { TY_I64 } else { TY_I128 };
                    let d = self.tmp(ty);
                    self.b.op(OP_RETVAL, ty, 0, d, 0, 0);
                    self.b.store(ty, p, d, 0);
                }
                CClass::Hfa(fty, n) => {
                    let w = if fty == TY_F32 { 4 } else { 8 };
                    for k in 0..n {
                        self.b.vst(fty, k as u8, p, w * k);
                    }
                }
                CClass::Indirect | CClass::Ignore => {}
            }
            return self.c_result(mem, ret);
        }
        let Some(ty) = rtl.sc else { return Ok(V::Zst) };
        let d = self.tmp(ty);
        if ty == TY_F32 || ty == TY_F64 {
            self.b.op(OP_RETVALF, ty, 0, d, 0, 0);
        } else {
            self.b.op(OP_RETVAL, ty, 0, d, 0, 0);
        }
        Ok(V::Sc(d, ty))
    }

    /// The address of the function a fn item type names (for reification and `as` casts).
    pub fn fn_item_ptr(&mut self, t: u32) -> R<Slot> {
        if self.cx.tkind(t) != tk::FN_DEF {
            return Err("reify of a non-fn-item".into());
        }
        let e = self.cx.ent(t);
        let args = self.cx.list(e[2]);
        let def = e[1];
        let key = if matches!(self.cx.w.kind(def), dk::STRUCT | dk::VARIANT) {
            Key::new(kind::CTOR, def, args)
        } else {
            match self.cx.resolve_instance(def, &args) {
                Instance::Item { def, args } if self.cx.track_caller(def) => Key::new(kind::TRACK, def, args),
                Instance::Item { def, args } => Key::item(def, args),
                // A method of a `dyn Tr` (`<dyn Tr>::m`, `Tr::m` with `Self = dyn Tr`): a shim that calls the slot.
                Instance::Virtual { method, .. } => {
                    self.cx.sh.mark_virt_called(method);
                    Key::new(kind::VIRT, def, args)
                }
                other => return Err(format!("fn pointer to {other:?}")),
            }
        };
        let f = self.cx.func_id(self.b.m, key);
        let d = self.tmp(TY_PTR);
        self.b.func_addr(d, f);
        Ok(d)
    }
}

fn ty_unit() -> u32 {
    concorde_ty::consts::ty::UNIT
}
