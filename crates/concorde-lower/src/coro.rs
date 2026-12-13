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
            if x == 0 || x == u32::MAX || x & CONST_TAG != 0 {
                continue;
            }
            // (A coroutine seen while another one was measured may still be unmeasured: the by-move future of an
            // `async` closure holds its body's coroutine.)
            if self.tcx().coro_of(x).is_some() && !self.lc.tcx.coro_body.contains_key(&x) && !found.contains(&x) {
                found.push(x);
            }
            if self.coro.seen.insert(x, ()).is_some() {
                continue;
            }
            let mut kids = vec![];
            self.tcx().kids(x, &mut kids);
            stack.extend(kids.into_iter().filter(|&c| c & CONST_TAG == 0));
        }
        // Inner coroutines first (found parents first).
        for x in found.into_iter().rev() {
            if self.lc.tcx.coro_body.contains_key(&x) {
                continue;
            }
            if self.coro.active.contains(&x) {
                return Err(format!("the coroutine {} holds itself", self.show(x)));
            }
            let key = self.coro_key(x, kind::CORO);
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
            _ => {
                // `async gen`: `Poll<Option<Y>>`.
                let o = self.f.def("core::option::Option").ok_or("no Option")?;
                let opt = self.tcx().adt(o, &[c.yield_]);
                ("core::task::poll::Poll", vec![opt])
            }
        };
        let d = self.f.def(path).ok_or_else(|| format!("no {path}"))?;
        Ok(self.tcx().adt(d, &args))
    }

    /// `(def, parent args)` of a coroutine type: the key of its body (`kind::CORO`) or shim (`kind::CORO_SHIM`); the
    /// by-move future of an `async` closure has its own (`CORO_MOVE`, `CORO_MOVE_SHIM`).
    pub fn coro_key(&mut self, t: u32, kind: u8) -> Key {
        let e = self.ent(t);
        let cargs = self.list(e[2]);
        let by_move = self.tcx().coro_of(t).is_some_and(|c| c.cl == coro::CL_MOVE);
        let kind = match kind {
            kind::CORO if by_move => kind::CORO_MOVE,
            kind::CORO_SHIM if by_move => kind::CORO_MOVE_SHIM,
            k => k,
        };
        Key { kind, def: e[1], args: cargs[..cargs.len() - 3].to_vec() }
    }

    /// The upvar types of coroutine type `t` (its last argument, a tuple).
    pub fn coro_upvars(&mut self, t: u32) -> Vec<u32> {
        let e = self.ent(t);
        let a = self.list(e[2]);
        match a.last() {
            Some(&u) if self.tkind(u) == tk::TUPLE => {
                let l = self.ent(u)[1];
                self.list(l)
            }
            _ => vec![],
        }
    }

    /// The coroutine type a `CORO*` key lowers: its body's, or (`CORO_MOVE*`) the by-move future of the `async` closure
    /// whose body that is. Also returns the typed body and the coroutine's node.
    fn coro_of_key(&mut self, key: &Key) -> R<(std::sync::Arc<concorde_check::typed::TypedBody>, u32, u32)> {
        let (owner, node) = *self.sess.closures.get(&key.def).ok_or("unknown coroutine")?;
        let tb = self.body_of(owner)?;
        let cl = tb.closures.iter().find(|c| c.node == node).ok_or("coroutine info")?;
        let mut t = cl.ty;
        if matches!(key.kind, kind::CORO_MOVE | kind::CORO_MOVE_SHIM) {
            let p = tb.body.parent[node as usize];
            let c = tb.closures.iter().find(|c| c.node == p).ok_or("by-move future without its closure")?;
            let ct = self.mono(c.ty, &key.args)?;
            t = self.lc.tcx.solver.by_move_of(ct).ok_or("by-move future of a closure that is not async")?;
        } else {
            t = self.mono(t, &key.args)?;
        }
        Ok((tb, node, t))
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
        let (tb, node, cty) = cx.coro_of_key(&key)?;
        let cl = tb.closures.iter().find(|c| c.node == node).cloned().ok_or("coroutine info")?;
        let owner = tb.def;
        let mut fx = Fx::new(cx, m, fid, tb, key.args.clone());
        fx.edition = fx.cx.edition_of(owner);
        let (env, offs, c) = fx.coro_begin(cty, node)?;
        if offs.len() != cl.caps.len() {
            return Err("coroutine captures and upvar types differ".into());
        }
        fx.clo = Some(CloEnv { info: cl.clone(), env_ptr: env, offs: offs.clone() });
        // The body owns its by-value captures: it drops them at its end (after its locals, in capture order), or a
        // drop of the coroutine does. An `async fn`'s (`async` closure's) parameters, its first captures, are locals
        // of its body (`let p = p;`): dropped before the other captures, last first. Unresumed, a coroutine drops its
        // captures in order.
        let b = &fx.tb.body;
        let np = concorde_check::coroutine::params_owner(b, node)
            .map_or(0, |o| concorde_check::coroutine::param_count(b, o).min(cl.caps.len()));
        let order: Vec<usize> = (np..cl.caps.len()).rev().chain(0..np).collect();
        let mut made = fx.own_captures_in(&cl, env, &offs, &order)?;
        // Unresumed: in capture order.
        made.sort_by_key(|x| x.0);
        fx.cf_mut().start_ents = made.into_iter().map(|x| x.1).collect();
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

    /// The by-move future of an `async` closure (`kind::CORO_MOVE`, `coro::CL_MOVE`): it owns the closure and the call's
    /// arguments (its upvars), and when first resumed calls the closure's body on them (by reference; a `FnOnce`
    /// closure by value) and awaits the future that returns. It drops the closure after that future (rustc's by-move
    /// body drops the captures it took after its locals); unresumed, the closure, then the arguments.
    pub fn lower_coro_move(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let (tb, node, cty) = cx.coro_of_key(&key)?;
        let owner = tb.def;
        let mut fx = Fx::new(cx, m, fid, tb, key.args.clone());
        fx.edition = fx.cx.edition_of(owner);
        let ups = fx.cx.coro_upvars(cty);
        let [clo_ty, args_ty] = ups[..] else { return Err("by-move future without (closure, args)".into()) };
        let (env, offs, c) = fx.coro_begin(cty, node)?;
        let (cpl, apl) =
            (Pl { b: Base::Ptr(env), off: offs[0], meta: None }, Pl { b: Base::Ptr(env), off: offs[1], meta: None });
        // Unresumed, the arguments are dropped first (rustc's by-move body: the call's arguments, then the captures).
        let mut ents = vec![];
        for (pl, t) in [(apl, args_ty), (cpl, clo_ty)] {
            if fx.cx.needs_drop(t) {
                let flag = fx.flag_slot();
                let one = fx.konst(TY_I8, 1);
                fx.b.copy(TY_I8, flag, one);
                let e = fx.new_ent(pl, t, flag);
                fx.scopes[0].push(e);
                ents.push(e);
            }
        }
        fx.cf_mut().start_ents = ents.clone();
        // The arguments move into the call; a `FnOnce` closure's body owns its environment.
        let e = fx.cx.ent(clo_ty);
        let cargs = fx.cx.list(e[2]);
        let once = cargs[cargs.len() - 3] == ty::INT0 + 2;
        let zero = fx.konst(TY_I8, 0);
        for ent in &ents {
            if ent.ty == args_ty || once {
                fx.b.copy(TY_I8, ent.flag, zero);
            }
        }
        let fut = {
            let sig = cargs[cargs.len() - 2];
            let l = fx.cx.ent(sig)[1];
            *fx.cx.list(l).last().ok_or("by-move future of a closure without a signature")?
        };
        let f = fx.cx.func_id(fx.b.m, Key { kind: kind::CLOSURE, def: e[1], args: cargs[..cargs.len() - 3].to_vec() });
        let ca = fx.addr(cpl);
        let mut vals = vec![(V::Sc(ca, TY_PTR), fx.cx.tcx().mk(tk::PTR_MUT, clo_ty, 0))];
        for (i, ft) in fx.field_tys(args_ty, 0)?.into_iter().enumerate() {
            let fp = fx.field_pl(apl, args_ty, 0, i)?;
            let ftl = fx.tl(ft)?;
            vals.push((fx.load_v(fp, &ftl), ft));
        }
        let fv = fx.emit_call(crate::call::Target::Direct(f), &vals, fut)?;
        let v = fx.coro_await_value(fv, fut, c.ret)?;
        fx.emit_return(Some((v, c.ret)))?;
        fx.finish()
    }

    /// The parameters, the coroutine state (`CoroFx`) and the entry of a coroutine body lowering of type `cty`
    /// (`node`: where its resumed-after panics point). Returns the coroutine pointer, the upvars' offsets and the
    /// coroutine's parts; code emitted next runs when it starts (state 0).
    fn coro_begin(&mut self, cty: u32, node: u32) -> R<(concorde_codegen::ir::Slot, Vec<u32>, Coro)> {
        let c = self.cx.tcx().coro_of(cty).ok_or("not a coroutine")?;
        let state_ty = self.cx.coro_state_ty(c)?;
        self.ret_ty = state_ty;
        // Parameters: [sret], self, the resume argument, the mode. The frame is saved from above them (and the
        // narrow-slot pool below them, on a retry).
        let p0 = self.b.frame_top();
        let rabi = self.abi_of_ty(state_ty)?;
        let aabi = self.abi_of_ty(c.resume)?;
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
        let slots = self.b.params(&irtys);
        let mut si = 0;
        if rabi == Abi::Ind {
            self.sret = Some(slots[0]);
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
        let stor = self.b.slot(TY_PTR);
        let scratch =
            [self.b.slot(TY_PTR), self.b.slot(TY_PTR), self.b.slot(TY_PTR), self.b.slot(TY_PTR), self.b.slot(TY_I32)];
        let p1 = self.b.frame_top();
        // The captures in order, the state, the body area 16-aligned (`Kind::Coroutine`, a linear layout).
        let ups = self.cx.coro_upvars(cty);
        let (mut off, mut offs) = (0u32, vec![]);
        for &u in &ups {
            let tl = self.tl(u)?;
            off = off.next_multiple_of(tl.align.max(1));
            offs.push(off);
            off += tl.size;
        }
        let state_off = off.next_multiple_of(4);
        let stor_off = (state_off + 4).next_multiple_of(16);
        let (dispatch, start) = (self.b.new_block(), self.b.new_block());
        self.coro = Some(Box::new(CoroFx {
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
        self.begin_body();
        // Every entry: the body area's address, then the dispatch on the state and mode (emitted by `finish`).
        self.b.imm(OP_ADDI, TY_I64, stor, env, stor_off);
        self.b.br(dispatch);
        self.b.place(start);
        Ok((env, offs, c))
    }

    /// `Coroutine::resume`, `Future::poll`, `Iterator::next` of a coroutine (`kind::CORO_SHIM`, `CORO_MOVE_SHIM`): its
    /// body in mode 0.
    pub fn lower_coro_shim(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let (tb, _, cty) = cx.coro_of_key(&key)?;
        let mut fx = Fx::new(cx, m, fid, tb, key.args.clone());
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
        let bk = fx.cx.coro_key(cty, kind::CORO);
        let f = fx.cx.func_id(fx.b.m, bk);
        let vals = [(V::Sc(s, TY_PTR), pty), (a, c.resume), (V::Sc(zero, TY_I64), ty::UINT0 + 3)];
        let v = fx.emit_call(crate::call::Target::Direct(f), &vals, st)?;
        fx.emit_return(Some((v, st)))?;
        fx.finish()
    }

    /// Whether `t` is the by-move future of an `async` closure (`coro::CL_MOVE`).
    pub fn is_by_move(&mut self, t: u32) -> bool {
        self.cx.tcx().coro_of(t).is_some_and(|c| c.cl == coro::CL_MOVE)
    }

    /// The by-move future `w` of the `async` closure at `cpl` (type `ct`) called with `args` (an `FnOnce` /
    /// `AsyncFnOnce` call moves the closure in; an `Fn` / `FnMut` one copies it: such a closure has no captures its
    /// future would borrow), unresumed.
    pub fn by_move_value(&mut self, w: u32, cpl: Pl, ct: u32, args: &[(V, u32)]) -> R<V> {
        let tl = self.tl(w)?;
        let p = self.obj(tl.size, tl.align);
        let ups = self.cx.coro_upvars(w);
        if ups.len() != 2 || ups[0] != ct {
            return Err(format!("by-move future {} of {}", self.cx.show(w), self.cx.show(ct)));
        }
        let ctl = self.tl(ct)?;
        let f0 = self.field_pl(p, w, 0, 0)?;
        self.copy(f0, cpl, ctl.size);
        let f1 = self.field_pl(p, w, 0, 1)?;
        let ats = self.field_tys(ups[1], 0)?;
        if ats.len() != args.len() {
            return Err("by-move future: argument count".into());
        }
        for (i, (&(v, _), &at)) in args.iter().zip(&ats).enumerate() {
            let fp = self.field_pl(f1, ups[1], 0, i)?;
            let atl = self.tl(at)?;
            self.store_v(fp, v, &atl);
        }
        let off = self.field_off(&tl, 0, 2)?;
        let z = self.konst(TY_I32, UNRESUMED as u64);
        self.st(p.at(off), TY_I32, z);
        Ok(self.load_v(p, &tl))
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

    /// An `async gen` body's `Poll::Ready(Some(v))` (`Some(v)`), or `Poll::Ready(None)` (`None`).
    fn coro_ready_opt(&mut self, v: Option<(V, u32)>) -> R<V> {
        let st = self.cf().state_ty;
        let opt = *self.cx.targs(st).first().ok_or("async gen state without Option")?;
        let tl = self.tl(opt)?;
        let p = self.obj(tl.size, tl.align);
        self.set_variant(p, opt, v.is_some() as usize)?;
        if let Some((v, t)) = v {
            let fp = self.field_pl(p, opt, 1, 0)?;
            let ftl = self.tl(t)?;
            self.store_v(fp, v, &ftl);
        }
        let ov = self.load_v(p, &tl);
        self.coro_state_value(0, Some((ov, opt)))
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
        if flavor == coro::ASYNC {
            return Err("yield in an async block".into());
        }
        let val = self.kids(n).into_iter().find(|&c| self.nk(c) != k::LIFETIME);
        let v = match val {
            Some(e) => self.expr(e)?,
            None => V::Zst,
        };
        let rv = match flavor {
            coro::ASYNC_GEN => self.coro_ready_opt(Some((v, yty)))?,
            coro::GEN => self.coro_state_value(1, Some((v, yty)))?,
            _ => self.coro_state_value(0, Some((v, yty)))?,
        };
        self.coro_suspend(rv)?;
        // An `async gen` block's `yield` is `()`: the resume argument is the next poll's context, read by `await`.
        if flavor == coro::ASYNC_GEN {
            return Ok(V::Zst);
        }
        let p = self.coro_arg_copy()?;
        let at = self.cf().arg_ty;
        let tl = self.tl(at)?;
        Ok(self.load_v(p, &tl))
    }

    /// `e.await`: `match IntoFuture::into_future(e) { mut f => loop { match Future::poll(Pin::new_unchecked(&mut f),
    /// cx) { Ready(v) => break v, Pending => {} } cx = yield () } }`, with `cx` the current resume argument.
    pub fn coro_await(&mut self, n: u32) -> R<V> {
        if self.coro.as_ref().is_none_or(|c| c.flavor != coro::ASYNC && c.flavor != coro::ASYNC_GEN) {
            return Err("await outside an async body".into());
        }
        let e = *self.kids(n).first().ok_or("await without an operand")?;
        let (v, et) = self.expr_t(e)?;
        let out = self.nty(n)?;
        self.coro_await_value(v, et, out)
    }

    /// `coro_await` of the value `v` of type `et`, whose output is `out`.
    pub fn coro_await_value(&mut self, v: V, et: u32, out: u32) -> R<V> {
        let def = |s: &Self, p: &str| s.cx.f.def(p).ok_or_else(|| format!("no {p}"));
        let into_future = def(self, "core::future::into_future::IntoFuture::into_future")?;
        let into_ty = def(self, "core::future::into_future::IntoFuture::IntoFuture")?;
        let poll = def(self, "core::future::future::Future::poll")?;
        let (pin_d, ctx_d, poll_d) = (
            def(self, "core::pin::Pin")?,
            def(self, "core::task::wake::Context")?,
            def(self, "core::task::poll::Poll")?,
        );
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
            coro::ASYNC_GEN => self.coro_ready_opt(None)?,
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
        // Resumed after completion or a panic: rustc's panics (a `gen` block keeps returning `None`, an `async gen`
        // one `Ready(None)`), without a pad.
        let (done, poisoned) = match flavor {
            coro::PLAIN => ("panic_const_coroutine_resumed", "panic_const_coroutine_resumed_panic"),
            coro::ASYNC => ("panic_const_async_fn_resumed", "panic_const_async_fn_resumed_panic"),
            coro::ASYNC_GEN => ("", "panic_const_async_gen_fn_resumed_panic"),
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
            let rv =
                if flavor == coro::ASYNC_GEN { self.coro_ready_opt(None)? } else { self.coro_state_value(0, None)? };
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
        "panic_const_async_gen_fn_resumed_panic" => "panic_const::panic_const_async_gen_fn_resumed_panic",
        _ => "panic_const::panic_const_gen_fn_none_panic",
    }
}
