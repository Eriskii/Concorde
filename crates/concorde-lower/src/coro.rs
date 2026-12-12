//! Coroutines: `#[coroutine]` closures, `async` blocks and fns, `gen` blocks (`concorde_ty::consts::coro`).
//!
//! A coroutine value is its captures, a `u32` state and a body area (`concorde_layout`'s `Kind::Coroutine`). Its body
//! is one function (`kind::CORO`) taking `(self, resume argument, mode)`:
//! - Every object of the body (locals, temporaries, awaited futures) lives in the body area, so a borrow of one
//!   survives a suspension; the frame's slots (values, drop flags) are saved into the area when the body suspends and
//!   restored when it resumes.
//! - State 0 is unresumed, 1 returned, 2 poisoned (a panic unwound out of it), `3 + k` suspended at suspend point k.
//! - Mode 0 resumes: it dispatches on the state and goes on after suspend point k (a `yield` has the resume argument as
//!   its value). Mode 1 drops: the entries live at suspend point k (unresumed: the by-value captures) are dropped, as a
//!   panic there would drop them.
//! - `yield v` returns `CoroutineState::Yielded(v)` (`Some(v)` for `gen`), the body's value `Complete(r)` (`None`,
//!   `Poll::Ready(r)`), and `.await` returns `Poll::Pending` while the awaited future is pending.
//!
//! The body area's size comes from the lowering (objects, frame), so before a shard first lays out a coroutine type it
//! lowers that coroutine's body into a scratch module to measure it (`Cx::measure_coros`); lowering is deterministic,
//! and the real lowering checks it got the same size.

use crate::R;
use crate::abi::Abi;
use crate::cx::Cx;
use crate::expr::V;
use crate::fx::{Base, CloEnv, CoroFx, DropEnt, Fx, OUT_ARGS, Pl};
use crate::inst::{Key, kind};
use concorde_check::ast::k;
use concorde_codegen::ir::{Block, FuncId, ModuleBuf};
use concorde_codegen::opcodes::*;
use concorde_ty::consts::{CONST_TAG, coro, tk, ty};
use concorde_ty::solve_cpu::tcx::{Coro, FxMap};

pub const UNRESUMED: u32 = 0;
pub const RETURNED: u32 = 1;
pub const POISONED: u32 = 2;
pub const SUSPEND0: u32 = 3;
/// `finish` patches: the `AddI` that points at the saved frame (after the objects), the `Memcpy` of the frame above
/// the parameters.
const PATCH_AREA: u8 = 0;
const PATCH_LEN: u8 = 1;

/// A shard's coroutine measurements (`Cx::coro`).
#[derive(Default)]
pub struct CoroCx {
    /// Types already scanned for coroutines (`measure_coros`).
    seen: FxMap<u32, ()>,
    /// Coroutine types being measured (a coroutine that holds itself is an error, not a loop).
    active: Vec<u32>,
    /// The body area of the coroutine body lowered last (`coro_patch`).
    last: Option<u64>,
}

fn round16(x: u32) -> u32 {
    (x + 15) & !15
}

impl Cx<'_> {
    /// Measures every coroutine type in `t` (through type arguments) whose body area this shard does not know yet: its
    /// body is lowered into a scratch module (`kind::CORO`), which records the size.
    pub fn measure_coros(&mut self, t: u32) -> R<()> {
        let mut stack = vec![t];
        let mut found = vec![];
        while let Some(x) = stack.pop() {
            if x == 0 || x == u32::MAX || x & CONST_TAG != 0 || self.coro.seen.insert(x, ()).is_some() {
                continue;
            }
            if self.tcx().coro_of(x).is_some() && !self.lc.tcx.coro_body.contains_key(&x) {
                found.push(x);
            }
            let mut kids = vec![];
            self.tcx().kids(x, &mut kids);
            stack.extend(kids.into_iter().filter(|&c| c & CONST_TAG == 0));
        }
        for x in found {
            if self.lc.tcx.coro_body.contains_key(&x) {
                continue;
            }
            if self.coro.active.contains(&x) {
                return Err(format!("the coroutine {} holds itself", self.show(x)));
            }
            let e = self.ent(x);
            let cargs = self.list(e[2]);
            let key = Key { kind: kind::CORO, def: e[1], args: cargs[..cargs.len() - 3].to_vec() };
            self.coro.active.push(x);
            self.coro.last = None;
            let r = self.scratch_lower(key);
            self.coro.active.pop();
            r.map_err(|e| format!("measuring the coroutine {}: {e}", self.show(x)))?;
            let n = self.coro.last.take().ok_or("a coroutine body that measured nothing")?;
            self.lc.tcx.coro_body.insert(x, n);
        }
        Ok(())
    }

    /// The type a coroutine's body returns to its resumer: `CoroutineState<Y, R>`, `Poll<R>` or `Option<Y>`.
    pub fn coro_state_ty(&mut self, c: Coro) -> R<u32> {
        let (path, args) = match c.flavor {
            coro::PLAIN => ("core::ops::coroutine::CoroutineState", vec![c.yield_, c.ret]),
            coro::ASYNC => ("core::task::poll::Poll", vec![c.ret]),
            coro::GEN => ("core::option::Option", vec![c.yield_]),
            _ => return Err("async gen blocks are not supported yet".into()),
        };
        let d = self.f.def(path).ok_or_else(|| format!("no {path}"))?;
        Ok(self.tcx().adt(d, &args))
    }

    /// `(def, parent args)` of a coroutine type: the key of its body and shim.
    pub fn coro_key(&mut self, t: u32, kind: u8) -> Key {
        let e = self.ent(t);
        let cargs = self.list(e[2]);
        Key { kind, def: e[1], args: cargs[..cargs.len() - 3].to_vec() }
    }
}

impl Fx<'_, '_, '_> {
    fn cf(&self) -> &CoroFx {
        self.coro.as_ref().expect("coroutine state")
    }

    fn cf_mut(&mut self) -> &mut CoroFx {
        self.coro.as_mut().expect("coroutine state")
    }

    /// A coroutine's body (`kind::CORO`).
    pub fn lower_coro(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let (owner, node) = *cx.sess.closures.get(&key.def).ok_or("unknown coroutine")?;
        let tb = cx.body_of(owner)?;
        let cl = tb.closures.iter().find(|c| c.node == node).cloned().ok_or("coroutine info")?;
        let mut fx = Fx::new(cx, m, fid, tb.clone(), key.args.clone());
        fx.edition = fx.cx.edition_of(owner);
        let cty = fx.mono(cl.ty)?;
        let c = fx.cx.tcx().coro_of(cty).ok_or("not a coroutine")?;
        let state_ty = fx.cx.coro_state_ty(c)?;
        fx.ret_ty = state_ty;
        // Parameters: [sret], self, the resume argument, the mode. The frame is saved from above them (and the
        // narrow-slot pool below them, on a retry).
        let p0 = fx.b.frame_top();
        let rabi = fx.abi_of_ty(state_ty)?;
        let aabi = fx.abi_of_ty(c.resume)?;
        let mut irtys = vec![];
        if rabi == Abi::Ind {
            irtys.push(TY_PTR);
        }
        irtys.push(TY_PTR);
        match aabi {
            Abi::Zst => {}
            Abi::W8 => irtys.push(TY_I64),
            Abi::W16 => irtys.push(TY_I128),
            Abi::Ind => irtys.push(TY_PTR),
        }
        irtys.push(TY_I64);
        let slots = fx.b.params(&irtys);
        let mut si = 0;
        if rabi == Abi::Ind {
            fx.sret = Some(slots[0]);
            si = 1;
        }
        let env = slots[si];
        si += 1;
        let arg = match aabi {
            Abi::Zst => Pl { b: Base::Ptr(env), off: 0, meta: None },
            Abi::Ind => Pl { b: Base::Ptr(slots[si]), off: 0, meta: None },
            _ => Pl { b: Base::Fr(slots[si]), off: 0, meta: None },
        };
        if aabi != Abi::Zst {
            si += 1;
        }
        let mode = slots[si];
        let stor = fx.b.slot(TY_PTR);
        let scratch = [fx.b.slot(TY_PTR), fx.b.slot(TY_PTR), fx.b.slot(TY_PTR), fx.b.slot(TY_PTR), fx.b.slot(TY_I32)];
        let p1 = fx.b.frame_top();
        // The captures in order, the state, the body area 16-aligned (`Kind::Coroutine`, a linear layout).
        let ups = {
            let e = fx.cx.ent(cty);
            let a = fx.cx.list(e[2]);
            let u = *a.last().ok_or("coroutine without captures")?;
            if fx.cx.tkind(u) == tk::TUPLE {
                let l = fx.cx.ent(u)[1];
                fx.cx.list(l)
            } else {
                vec![]
            }
        };
        let (mut off, mut offs) = (0u32, vec![]);
        for &u in &ups {
            let tl = fx.tl(u)?;
            off = off.next_multiple_of(tl.align.max(1));
            offs.push(off);
            off += tl.size;
        }
        let state_off = off.next_multiple_of(4);
        let stor_off = (state_off + 4).next_multiple_of(16);
        if offs.len() != cl.caps.len() {
            return Err("coroutine captures and upvar types differ".into());
        }
        fx.clo = Some(CloEnv { info: cl.clone(), env_ptr: env, offs: offs.clone() });
        let (dispatch, start) = (fx.b.new_block(), fx.b.new_block());
        fx.coro = Some(Box::new(CoroFx {
            flavor: c.flavor,
            env,
            stor,
            state_off,
            stor_off,
            stor_size: 0,
            too_aligned: false,
            arg,
            arg_ty: c.resume,
            mode,
            resumes: vec![],
            suspend_live: vec![],
            snap: ((OUT_ARGS + 15) & !15, p0, p1),
            patches: vec![],
            scratch,
            state_ty,
            yield_ty: c.yield_,
            value_ty: c.ret,
            dispatch,
            start,
            start_ents: vec![],
            node,
            cty,
        }));
        fx.begin_body();
        // Every entry: the body area's address, then the dispatch on the state and mode (emitted by `finish`).
        fx.b.imm(OP_ADDI, TY_I64, stor, env, stor_off);
        fx.b.br(dispatch);
        fx.b.place(start);
        // The body owns its by-value captures: it drops them at its end (after its locals, in capture order), or a
        // drop of the coroutine does. An `async fn`'s parameters are locals of its body (`let p = p;`): dropped last
        // first; unresumed, a coroutine drops its captures in order.
        let fn_body = concorde_check::coroutine::params_owner(&fx.tb.body, node).is_some();
        let mut ents = fx.own_captures(&cl, env, &offs, !fn_body)?;
        if !fn_body {
            ents.reverse();
        }
        fx.cf_mut().start_ents = ents;
        let body = if fx.nk(node) == k::E_CLOSURE {
            // The first resume argument binds the parameter (a copy: the parameter is the next resume's).
            let kids = fx.kids(node);
            if let Some(&pn) = kids.iter().find(|&&c| fx.nk(c) == k::PARAM) {
                let p = fx.coro_arg_copy()?;
                let pat = fx.kids(pn)[0];
                fx.bind_param(pat, p, c.resume)?;
            }
            *kids.last().ok_or("coroutine without a body")?
        } else {
            node
        };
        let v = if body == node { fx.block_expr(node)? } else { fx.expr(body)? };
        fx.emit_return(Some((v, c.ret)))?;
        fx.finish()
    }

    /// `Coroutine::resume`, `Future::poll`, `Iterator::next` of a coroutine (`kind::CORO_SHIM`): its body in mode 0.
    pub fn lower_coro_shim(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let (owner, node) = *cx.sess.closures.get(&key.def).ok_or("unknown coroutine")?;
        let tb = cx.body_of(owner)?;
        let cl = tb.closures.iter().find(|c| c.node == node).cloned().ok_or("coroutine info")?;
        let mut fx = Fx::new(cx, m, fid, tb, key.args.clone());
        let cty = fx.mono(cl.ty)?;
        let c = fx.cx.tcx().coro_of(cty).ok_or("not a coroutine")?;
        let st = fx.cx.coro_state_ty(c)?;
        fx.ret_ty = st;
        let pty = fx.cx.tcx().mk(tk::PTR_MUT, cty, 0);
        let pls = fx.incoming(&[pty, c.resume], st)?;
        fx.begin_body();
        let s = fx.ld(pls[0], TY_PTR);
        let atl = fx.tl(c.resume)?;
        let a = fx.load_v(pls[1], &atl);
        let zero = fx.konst(TY_I64, 0);
        let f = fx.cx.func_id(fx.b.m, Key { kind: kind::CORO, def: key.def, args: key.args });
        let vals = [(V::Sc(s, TY_PTR), pty), (a, c.resume), (V::Sc(zero, TY_I64), ty::UINT0 + 3)];
        let v = fx.emit_call(crate::call::Target::Direct(f), &vals, st)?;
        fx.emit_return(Some((v, st)))?;
        fx.finish()
    }

    /// The drop of a coroutine at `pl` of type `t`: its body in mode 1.
    pub fn coro_drop(&mut self, pl: Pl, t: u32) -> R<()> {
        let c = self.cx.tcx().coro_of(t).ok_or("not a coroutine")?;
        let st = self.cx.coro_state_ty(c)?;
        let key = self.cx.coro_key(t, kind::CORO);
        let f = self.cx.func_id(self.b.m, key);
        let pty = self.cx.tcx().mk(tk::PTR_MUT, t, 0);
        let p = self.addr(pl);
        // No resume argument: zeros of its type (mode 1 never reads it).
        let atl = self.tl(c.resume)?;
        let a = self.obj(atl.size, atl.align);
        self.zero(a, atl.size);
        let av = self.load_v(a, &atl);
        let one = self.konst(TY_I64, 1);
        let vals = [(V::Sc(p, TY_PTR), pty), (av, c.resume), (V::Sc(one, TY_I64), ty::UINT0 + 3)];
        self.emit_call(crate::call::Target::Direct(f), &vals, st)?;
        Ok(())
    }

    /// A copy of the current resume argument in the body area.
    fn coro_arg_copy(&mut self) -> R<Pl> {
        let (arg, at) = (self.cf().arg, self.cf().arg_ty);
        let tl = self.tl(at)?;
        let p = self.obj(tl.size, tl.align);
        self.copy(p, arg, tl.size);
        Ok(p)
    }

    /// Stores state `s` into the coroutine.
    pub fn coro_set_state(&mut self, s: u32) {
        let (env, off, k) = (self.cf().env, self.cf().state_off, self.cf().scratch[4]);
        self.b.konst(TY_I32, k, s as u64);
        self.st(Pl { b: Base::Ptr(env), off, meta: None }, TY_I32, k);
    }

    /// A value of the body's result type (`CoroutineState` / `Poll` / `Option`): variant `vi` with `payload`.
    fn coro_state_value(&mut self, vi: usize, payload: Option<(V, u32)>) -> R<V> {
        let st = self.cf().state_ty;
        let tl = self.tl(st)?;
        let p = self.obj(tl.size, tl.align);
        self.set_variant(p, st, vi)?;
        if let Some((v, t)) = payload {
            let fp = self.field_pl(p, st, vi, 0)?;
            let ftl = self.tl(t)?;
            self.store_v(fp, v, &ftl);
        }
        Ok(self.load_v(p, &tl))
    }

    /// Copies the frame (above the parameters, and the narrow-slot pool below them) into the body area (`save`) or
    /// back. The area's offset and the second range's length are known at `finish` (`coro_patch`).
    fn coro_snapshot(&mut self, save: bool) {
        let (stor, (lo0, hi0, lo1), [area, f, a2, f2, _]) = (self.cf().stor, self.cf().snap, self.cf().scratch);
        let i = self.b.m.n_ops;
        self.b.imm(OP_ADDI, TY_I64, area, stor, 0);
        self.cf_mut().patches.push((i, PATCH_AREA));
        if hi0 > lo0 {
            self.b.frame_addr(f, lo0);
            let (d, s) = if save { (area, f) } else { (f, area) };
            self.b.op(OP_MEMCPY, TY_I8, 0, d, s, hi0 - lo0);
        }
        self.b.imm(OP_ADDI, TY_I64, a2, area, hi0 - lo0);
        self.b.frame_addr(f2, lo1);
        let (d, s) = if save { (a2, f2) } else { (f2, a2) };
        let i = self.b.m.n_ops;
        self.b.op(OP_MEMCPY, TY_I8, 0, d, s, 0);
        self.cf_mut().patches.push((i, PATCH_LEN));
    }

    /// Suspends: records the live entries (the drop path of this point), stores state `3 + k`, saves the frame and
    /// returns `rv`; code emitted next runs when the coroutine is resumed there.
    fn coro_suspend(&mut self, rv: V) -> R<()> {
        let live = self.live_ents();
        let resume = self.b.new_block();
        let k = {
            let c = self.cf_mut();
            c.resumes.push(resume);
            c.suspend_live.push(live);
            c.resumes.len() as u32 - 1
        };
        self.coro_set_state(SUSPEND0 + k);
        self.coro_snapshot(true);
        let st = self.cf().state_ty;
        self.emit_ret_value(Some((rv, st)), false)?;
        self.b.place(resume);
        Ok(())
    }

    /// `yield v`: suspends with `Yielded(v)` (`Some(v)`); its value is the next resume argument.
    pub fn coro_yield(&mut self, n: u32) -> R<V> {
        if self.coro.is_none() {
            return Err("yield outside a coroutine body".into());
        }
        let (flavor, yty) = (self.cf().flavor, self.cf().yield_ty);
        if flavor != coro::PLAIN && flavor != coro::GEN {
            return Err("yield in an async block".into());
        }
        let val = self.kids(n).into_iter().find(|&c| self.nk(c) != k::LIFETIME);
        let v = match val {
            Some(e) => self.expr(e)?,
            None => V::Zst,
        };
        let vi = if flavor == coro::GEN { 1 } else { 0 };
        let rv = self.coro_state_value(vi, Some((v, yty)))?;
        self.coro_suspend(rv)?;
        let p = self.coro_arg_copy()?;
        let at = self.cf().arg_ty;
        let tl = self.tl(at)?;
        Ok(self.load_v(p, &tl))
    }

    /// `e.await`: `match IntoFuture::into_future(e) { mut f => loop { match Future::poll(Pin::new_unchecked(&mut f),
    /// cx) { Ready(v) => break v, Pending => {} } cx = yield () } }`, with `cx` the current resume argument.
    pub fn coro_await(&mut self, n: u32) -> R<V> {
        if self.coro.as_ref().is_none_or(|c| c.flavor != coro::ASYNC) {
            return Err("await outside an async body".into());
        }
        let def = |s: &Self, p: &str| s.cx.f.def(p).ok_or_else(|| format!("no {p}"));
        let into_future = def(self, "core::future::into_future::IntoFuture::into_future")?;
        let into_ty = def(self, "core::future::into_future::IntoFuture::IntoFuture")?;
        let poll = def(self, "core::future::future::Future::poll")?;
        let (pin_d, ctx_d, poll_d) = (
            def(self, "core::pin::Pin")?,
            def(self, "core::task::wake::Context")?,
            def(self, "core::task::poll::Poll")?,
        );
        let e = *self.kids(n).first().ok_or("await without an operand")?;
        let (v, et) = self.expr_t(e)?;
        let out = self.nty(n)?;
        let alias = self.cx.tcx().alias(into_ty, &[et]);
        let fut = self.cx.norm(alias)?;
        let fv = self.call_def(into_future, vec![et], vec![(v, et)], fut)?;
        // The awaited future: a local of the `await` expression, dropped when it is done.
        self.push_scope();
        let ftl = self.tl(fut)?;
        let aw = self.obj(ftl.size, ftl.align);
        self.store_v(aw, fv, &ftl);
        if self.cx.needs_drop(fut) {
            let flag = self.flag_slot();
            let one = self.konst(TY_I8, 1);
            self.b.copy(TY_I8, flag, one);
            let ent = self.new_ent(aw, fut, flag);
            self.scopes.last_mut().unwrap().push(ent);
        }
        let pin_ty = {
            let r = self.cx.tcx().mk(tk::REF_MUT, fut, 0);
            self.cx.tcx().adt(pin_d, &[r])
        };
        let cx_ty = {
            let c = self.cx.tcx().adt(ctx_d, &[]);
            self.cx.tcx().mk(tk::REF_MUT, c, 0)
        };
        let poll_ty = self.cx.tcx().adt(poll_d, &[out]);
        let otl = self.tl(out)?;
        let res = self.obj(otl.size, otl.align);
        let (top, ready) = (self.b.new_block(), self.b.new_block());
        self.enter(top);
        let pa = self.addr(aw);
        let arg = self.cf().arg;
        let cxp = self.ld(arg, TY_PTR);
        let r =
            self.call_def(poll, vec![fut], vec![(V::Sc(pa, TY_PTR), pin_ty), (V::Sc(cxp, TY_PTR), cx_ty)], poll_ty)?;
        let ptl = self.tl(poll_ty)?;
        let rp = self.v_place(r, &ptl);
        let vi = self.variant_index(rp, poll_ty)?;
        let zero = self.konst(TY_I64, 0);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, vi, zero, ready);
        let pending = self.coro_state_value(1, None)?;
        self.coro_suspend(pending)?;
        self.goto(top);
        self.b.place(ready);
        let fp = self.field_pl(rp, poll_ty, 0, 0)?;
        self.copy(res, fp, otl.size);
        self.pop_scope()?;
        Ok(self.load_v(res, &otl))
    }

    /// The body's value `v`: completes the coroutine with `Complete(v)` (`Ready(v)`, `None`), after its live entries are
    /// dropped (a `return` in the body comes here too).
    pub fn coro_complete(&mut self, v: Option<(V, u32)>) -> R<()> {
        let flavor = self.cf().flavor;
        let rv = match flavor {
            coro::PLAIN => self.coro_state_value(1, v)?,
            coro::ASYNC => self.coro_state_value(0, v)?,
            _ => self.coro_state_value(0, None)?,
        };
        self.drop_live()?;
        self.coro_set_state(RETURNED);
        let st = self.cf().state_ty;
        self.emit_ret_value(Some((rv, st)), false)
    }

    /// The entry dispatch (`finish`): mode 0 resumes by state, mode 1 drops.
    pub fn coro_dispatch(&mut self) -> R<()> {
        let c = self.cf();
        let (env, stor, mode, state_off, stor_off, start) = (c.env, c.stor, c.mode, c.state_off, c.stor_off, c.start);
        let (flavor, node, n, dispatch) = (c.flavor, c.node, c.resumes.len(), c.dispatch);
        self.b.place(dispatch);
        self.site = node;
        let st = self.ld(Pl { b: Base::Ptr(env), off: state_off, meta: None }, TY_I32);
        let kc = self.cf().scratch[4];
        let zero = self.konst(TY_I64, 0);
        let drop_blk = self.b.new_block();
        self.b.jmp_cmp(OP_JMP_NE, TY_I64, mode, zero, drop_blk);
        self.jmp_state(st, kc, UNRESUMED, start);
        // Resumed after completion or a panic: rustc's panics (a `gen` block keeps returning `None`), without a pad.
        let (done, poisoned) = match flavor {
            coro::PLAIN => ("panic_const_coroutine_resumed", "panic_const_coroutine_resumed_panic"),
            coro::ASYNC => ("panic_const_async_fn_resumed", "panic_const_async_fn_resumed_panic"),
            _ => ("", "panic_const_gen_fn_none_panic"),
        };
        let saved = self.unwind_override.replace(0);
        let pb = self.panic_block(const_path(poisoned), &[]);
        let db = if done.is_empty() { None } else { Some(self.panic_block(const_path(done), &[])) };
        self.unwind_override = saved;
        self.jmp_state(st, kc, POISONED, pb);
        let none_blk = self.b.new_block();
        self.jmp_state(st, kc, RETURNED, db.unwrap_or(none_blk));
        let restores: Vec<_> = (0..n).map(|_| self.b.new_block()).collect();
        for (i, &r) in restores.iter().enumerate() {
            self.jmp_state(st, kc, SUSPEND0 + i as u32, r);
        }
        self.b.trap();
        self.b.block();
        for (i, &r) in restores.iter().enumerate() {
            self.b.place(r);
            self.coro_snapshot(false);
            self.b.imm(OP_ADDI, TY_I64, stor, env, stor_off);
            let resume = self.cf().resumes[i];
            self.b.br(resume);
            self.b.block();
        }
        self.b.place(none_blk);
        if db.is_none() {
            let rv = self.coro_state_value(0, None)?;
            let sty = self.cf().state_ty;
            self.emit_ret_value(Some((rv, sty)), false)?;
        } else {
            self.b.trap();
            self.b.block();
        }
        // Mode 1: the drop paths.
        self.b.place(drop_blk);
        let start_drop = self.b.new_block();
        self.jmp_state(st, kc, UNRESUMED, start_drop);
        let drops: Vec<_> = (0..n).map(|_| self.b.new_block()).collect();
        for (i, &d) in drops.iter().enumerate() {
            self.jmp_state(st, kc, SUSPEND0 + i as u32, d);
        }
        self.b.ret();
        self.b.block();
        self.b.place(start_drop);
        let ents = self.cf().start_ents.clone();
        let one = self.konst(TY_I8, 1);
        for e in &ents {
            self.b.copy(TY_I8, e.flag, one);
        }
        self.coro_drop_path(ents)?;
        for (i, &d) in drops.iter().enumerate() {
            self.b.place(d);
            self.coro_snapshot(false);
            self.b.imm(OP_ADDI, TY_I64, stor, env, stor_off);
            let live = self.cf().suspend_live[i].clone();
            self.coro_drop_path(live)?;
        }
        Ok(())
    }

    /// Jumps to `to` if state `st` is `s` (`kc`: a scratch slot for the constant).
    fn jmp_state(&mut self, st: concorde_codegen::ir::Slot, kc: concorde_codegen::ir::Slot, s: u32, to: Block) {
        self.b.konst(TY_I32, kc, s as u64);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I32, st, kc, to);
    }

    /// Drops `live` (`live_ents` order: the first is dropped first) as a scope exit does (each stays an entry while
    /// the ones before it are dropped, so a panic in one still drops the rest), then returns.
    fn coro_drop_path(&mut self, live: Vec<DropEnt>) -> R<()> {
        let saved = (
            std::mem::replace(&mut self.scopes, vec![live.iter().rev().copied().collect()]),
            std::mem::take(&mut self.temps),
            std::mem::take(&mut self.arg_ents),
        );
        for e in &live {
            self.drop_ent(*e)?;
        }
        (self.scopes, self.temps, self.arg_ents) = saved;
        self.coro_set_state(RETURNED);
        self.b.ret();
        self.b.block();
        Ok(())
    }

    /// `finish`: the saved frame's place and size, and the body area this lowering needs (measured, or checked
    /// against the shard's measurement).
    pub fn coro_patch(&mut self) -> R<()> {
        let end = self.b.frame_size();
        let c = self.coro.as_ref().unwrap();
        if c.too_aligned {
            return Err("a coroutine local aligned to more than 16 bytes".into());
        }
        let (lo0, hi0, lo1) = c.snap;
        let objs = round16(c.stor_size);
        let len_b = end - lo1;
        let body = (objs + (hi0 - lo0) + len_b) as u64;
        if std::env::var_os("CONCORDE_CORO_DEBUG").is_some() {
            eprintln!(
                "coro body: objs {objs} pool {} frame {len_b} (end {end}, lo1 {lo1}) suspends {}",
                hi0 - lo0,
                c.resumes.len()
            );
        }
        let ops = self.b.m.ops.as_mut_slice();
        for &(i, what) in &c.patches {
            ops[i].b += if what == PATCH_AREA { objs } else { len_b };
        }
        let cty = c.cty;
        match self.cx.lc.tcx.coro_body.get(&cty) {
            Some(&n) if n != body => {
                return Err(format!("coroutine body area {body} bytes, measured {n}"));
            }
            Some(_) => {}
            None => {
                self.cx.lc.tcx.coro_body.insert(cty, body);
            }
        }
        self.cx.coro.last = Some(body);
        Ok(())
    }
}

/// The path under `core::panicking` of a `panic_const` lang item fn.
fn const_path(name: &str) -> &'static str {
    match name {
        "panic_const_coroutine_resumed" => "panic_const::panic_const_coroutine_resumed",
        "panic_const_coroutine_resumed_panic" => "panic_const::panic_const_coroutine_resumed_panic",
        "panic_const_async_fn_resumed" => "panic_const::panic_const_async_fn_resumed",
        "panic_const_async_fn_resumed_panic" => "panic_const::panic_const_async_fn_resumed_panic",
        _ => "panic_const::panic_const_gen_fn_none_panic",
    }
}
