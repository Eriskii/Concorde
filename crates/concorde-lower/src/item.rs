//! Fn instances (entry ABI, parameters), constructor functions, consts and statics.

use crate::R;
use crate::abi::Abi;
use crate::cx::Cx;
use crate::expr::V;
use crate::fx::{Base, Fx, Pl};
use crate::inst::Key;
use concorde_check::ast::k;
use concorde_codegen::ir::{FuncId, ModuleBuf, Slot};
use concorde_codegen::opcodes::*;
use concorde_layout::data::{FieldsShape, TagEncoding, Variants};
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;

impl Cx<'_> {
    pub fn static_ty(&mut self, def: u32) -> R<u32> {
        let t = self.w.ty_of[def as usize];
        self.mono(t, &[])
    }

    /// The data-image offset of static `def`, or `TLV | i` for a thread-local static (`thread_locals`: TLV `i`). Its
    /// room holds its value, evaluated at compile time (`static_value`), or zeros until its initializer runs before
    /// `main`.
    pub fn static_data(&mut self, m: &mut ModuleBuf, def: u32, t: u32) -> R<u32> {
        // An implemented EII declaration is its implementation (one address); an extern static the program defines
        // (`#[no_mangle]`) is that static.
        let (def, t) = match self.exported_static(def) {
            Some(d) => (d, self.static_ty(d)?),
            None => (self.eii_impl(def).unwrap_or(def), t),
        };
        if let Some(&o) = self.statics.get(&def) {
            if o & TLV == 0 {
                self.log_static(def);
            }
            return Ok(o);
        }
        let tl = self.tl(t)?;
        let o = m.add_data(&vec![0u8; tl.size.max(1) as usize], tl.align.max(8) as usize);
        self.log_item(o, tl.size.max(1) as usize, tl.align.max(8) as usize, crate::merge::ik::STATIC, def);
        self.statics.insert(def, o);
        self.static_list.push((def, o, t));
        self.log_static(def);
        if self.static_vals.is_some() {
            self.static_value(m, def, t, o);
        }
        Ok(o)
    }
}

/// The tag of a thread-local static's `Cx::statics` entry (the rest is its TLV index).
pub const TLV: u32 = 1 << 31;

impl<'a> Cx<'a> {
    /// Gives every `#[thread_local]` static of the program a thread-local variable (`ModuleBuf::add_tlv`), before the
    /// shards start, so that every function of every shard addresses the same one. Its initial bytes are the value of
    /// its initializer, evaluated now (`ceval.rs`): each thread starts from them (a static's initializer otherwise runs
    /// before `main`, which would set the main thread's copy only). Returns the statics whose initializer could not be
    /// evaluated (they start zeroed), with the reason.
    pub fn thread_locals(&mut self, m: &mut ModuleBuf) -> Vec<(u32, String)> {
        let defs: Vec<u32> = (0..self.w.defs.len() as u32)
            .filter(|&d| self.w.kind(d) == dk::STATIC && self.item_attr(d, "thread_local"))
            .collect();
        self.thread_locals_of(m, &defs)
    }

    /// Evaluates and registers the pre-scanned `#[thread_local]` statics `defs` (`ModuleBuf::add_tlv`).
    pub(crate) fn thread_locals_of(&mut self, m: &mut ModuleBuf, defs: &[u32]) -> Vec<(u32, String)> {
        let mut failed = vec![];
        for &d in defs {
            if self.statics.contains_key(&d) {
                continue;
            }
            let tl = match self.static_ty(d).and_then(|t| Ok((t, self.tl(t)?))) {
                Ok(x) => x,
                Err(e) => {
                    failed.push((d, e));
                    continue;
                }
            };
            let (t, tl) = tl;
            let init = match self.eval_key(Key::item(d, vec![]), t) {
                Ok(v) => Some(v),
                Err(e) => {
                    failed.push((d, e));
                    None
                }
            };
            let init = init.filter(|v| !v.ptrs.is_empty() || v.bytes.iter().any(|&x| x != 0));
            let i = m.add_tlv(init.as_ref().map(|v| &v.bytes[..]), tl.size, tl.align.min(16));
            self.statics.insert(d, TLV | i);
            // Its pointers (`&42`, a string) are relocations of the template, which dyld rebases.
            if let Some(v) = init.filter(|v| !v.ptrs.is_empty()) {
                let off = m.tlvs[i as usize].off;
                if let Err(e) = self.relocate_into(m, off, &v, true) {
                    failed.push((d, e));
                }
            }
        }
        failed
    }

    /// Evaluates pre-scanned `#[thread_local]` statics in parallel across `ShardWorkers` when multiple TLVs are
    /// present, then registers them in deterministic `defs` order on the main thread.
    pub(crate) fn thread_locals_parallel(
        &mut self,
        m: &mut ModuleBuf,
        dump: &'a concorde_ty::dump::Dump<'a>,
        defs: &[u32],
        workers: usize,
    ) -> Vec<(u32, String)> {
        let todo: Vec<u32> = defs.iter().copied().filter(|d| !self.statics.contains_key(d)).collect();
        if workers <= 1 || todo.len() < 2 {
            return self.thread_locals_of(m, defs);
        }
        enum TlsRes {
            Ok { size: u32, align: u32, init: Option<crate::ceval_share::SVal> },
            InitErr { size: u32, align: u32, err: String },
            TyErr(String),
            Fallback,
        }
        struct SendMod(ModuleBuf);
        // SAFETY: each `ModuleBuf` is owned exclusively by one worker thread at a time (same invariant as `shards::Job`).
        unsafe impl Send for SendMod {}
        struct TlsEnv<'a, 'b> {
            f: &'a concorde_check::facts::Facts,
            w: &'a concorde_ty::solve_cpu::World,
            dump: &'a concorde_ty::dump::Dump<'a>,
            sess: &'b concorde_check::session::Session<'a>,
            prov: concorde_check::session::Provider<'a>,
            tcx: &'b concorde_ty::solve_cpu::Tcx,
            table: std::sync::Arc<concorde_layout::AdtTable>,
            sh: std::sync::Arc<crate::shared::Shared>,
            user_krate: u32,
            libs: std::sync::Arc<[crate::inst::LibKrate]>,
            user_file: &'b str,
            panic_abort: bool,
            user_ovf: bool,
            panic_handler: Option<u32>,
            prefix: crate::canon::Prefix,
            todo: &'b [u32],
            next: std::sync::atomic::AtomicUsize,
            mods: std::sync::Mutex<Vec<SendMod>>,
            stacks: std::sync::Mutex<Vec<Vec<u8>>>,
            results: std::sync::Mutex<Vec<Option<TlsRes>>>,
        }
        // SAFETY: shared fields (`f`, `w`, `dump`, `prov`, frozen `tcx`, `table`, `sh`) are read-only or atomically
        // synchronized across threads while workers run, identical to `shards::Job`.
        unsafe impl Sync for TlsEnv<'_, '_> {}

        self.lc.tcx.solver.tcx.freeze();
        let prefix = crate::canon::Prefix::of(&self.lc.tcx.solver.tcx);
        let init_mods: Vec<SendMod> = self.ceval.modules.drain(..).map(SendMod).collect();
        let init_stacks: Vec<Vec<u8>> = self.ceval.stacks.drain(..).collect();
        let n_todo = todo.len();
        let env = TlsEnv {
            f: self.f,
            w: self.w,
            dump,
            sess: &self.sess,
            prov: self.prov,
            tcx: &self.lc.tcx.solver.tcx,
            table: self.lc.tcx.table().clone(),
            sh: self.sh.clone(),
            user_krate: self.user_krate,
            libs: self.libs.clone(),
            user_file: &self.user_file,
            panic_abort: self.panic_abort,
            user_ovf: self.user_ovf,
            panic_handler: self.panic_handler,
            prefix,
            todo: &todo,
            next: std::sync::atomic::AtomicUsize::new(0),
            mods: std::sync::Mutex::new(init_mods),
            stacks: std::sync::Mutex::new(init_stacks),
            results: std::sync::Mutex::new((0..n_todo).map(|_| None).collect()),
        };

        let work = |env: &TlsEnv<'_, '_>| {
            let hcx = concorde_layout::HeaderCx::with_table(env.dump, env.w, env.tcx.clone(), env.table.clone());
            let mut cx = Cx {
                user_krate: env.user_krate,
                libs: env.libs.clone(),
                user_file: env.user_file.to_string(),
                panic_abort: env.panic_abort,
                user_ovf: env.user_ovf,
                panic_handler: env.panic_handler,
                sh: env.sh.clone(),
                ..Cx::new(env.f, env.w, env.sess.share(), env.prov, hcx)
            };
            if let Some(sm) = env.mods.lock().unwrap_or_else(|e| e.into_inner()).pop() {
                cx.ceval.modules.push(sm.0);
            }
            if let Some(st) = env.stacks.lock().unwrap_or_else(|e| e.into_inner()).pop() {
                cx.ceval.stacks.push(st);
            }
            loop {
                let i = env.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= env.todo.len() {
                    break;
                }
                let d = env.todo[i];
                let res = match cx.static_ty(d).and_then(|t| Ok((t, cx.tl(t)?))) {
                    Err(e) => TlsRes::TyErr(e),
                    Ok((t, tl)) => match cx.eval_key(Key::item(d, vec![]), t) {
                        Err(e) => TlsRes::InitErr { size: tl.size, align: tl.align, err: e },
                        Ok(v) => {
                            let nonzero = !v.ptrs.is_empty() || v.bytes.iter().any(|&x| x != 0);
                            if !nonzero {
                                TlsRes::Ok { size: tl.size, align: tl.align, init: None }
                            } else {
                                match crate::ceval_share::to_shared(env.prefix, &v) {
                                    Some(sv) => TlsRes::Ok { size: tl.size, align: tl.align, init: Some(sv) },
                                    None => TlsRes::Fallback,
                                }
                            }
                        }
                    },
                };
                env.results.lock().unwrap_or_else(|e| e.into_inner())[i] = Some(res);
            }
            env.mods.lock().unwrap_or_else(|e| e.into_inner()).extend(cx.ceval.modules.drain(..).map(SendMod));
            env.stacks.lock().unwrap_or_else(|e| e.into_inner()).extend(cx.ceval.stacks.drain(..));
        };

        let n = n_todo.min(workers);
        let env_ref = &env;
        crate::shards::run_workers(n - 1, &|_| work(env_ref), || work(env_ref));

        self.ceval.modules.extend(env.mods.into_inner().unwrap_or_else(|e| e.into_inner()).into_iter().map(|s| s.0));
        self.ceval.stacks.extend(env.stacks.into_inner().unwrap_or_else(|e| e.into_inner()));
        let results = env.results.into_inner().unwrap_or_else(|e| e.into_inner());
        let mut failed = vec![];
        for (&d, res) in todo.iter().zip(results) {
            match res.unwrap_or(TlsRes::Fallback) {
                TlsRes::Ok { size, align, init } => {
                    let init = init.map(|sv| std::rc::Rc::new(crate::ceval_share::from_shared(&sv)));
                    let i = m.add_tlv(init.as_ref().map(|v| &v.bytes[..]), size, align.min(16));
                    self.statics.insert(d, TLV | i);
                    if let Some(v) = init.filter(|v| !v.ptrs.is_empty()) {
                        let off = m.tlvs[i as usize].off;
                        if let Err(e) = self.relocate_into(m, off, &v, true) {
                            failed.push((d, e));
                        }
                    }
                }
                TlsRes::InitErr { size, align, err } => {
                    failed.push((d, err));
                    let i = m.add_tlv(None, size, align.min(16));
                    self.statics.insert(d, TLV | i);
                }
                TlsRes::TyErr(err) => failed.push((d, err)),
                TlsRes::Fallback => failed.extend(self.thread_locals_of(m, &[d])),
            }
        }
        failed
    }
}

impl Fx<'_, '_, '_> {
    pub fn abi_of_ty(&mut self, t: u32) -> R<Abi> {
        let tl = self.tl(t)?;
        Ok(Abi::of(&tl))
    }

    /// The `VaList` of a C-variadic definition whose named parameters have types `pts`: the address of its variadic
    /// arguments, on the caller's stack after the named parameters' stack words (`Fx::variadic_args`).
    pub fn va_list_param(&mut self, pts: &[u32], ret: u32) -> R<(Pl, u32)> {
        let stk = self.named_stack_bytes(pts, ret)?;
        let d = self.cx.f.def("core::ffi::va_list::VaList").ok_or("no VaList")?;
        let t = self.cx.tcx().adt(d, &[]);
        let tl = self.tl(t)?;
        if tl.size != 8 {
            return Err(format!("a VaList of {} bytes", tl.size));
        }
        let pl = self.obj(tl.size, tl.align);
        let a = self.tmp(TY_PTR);
        self.b.param_addr(a, 16 + stk);
        self.st(pl, TY_PTR, a);
        Ok((pl, t))
    }

    /// Reads the incoming parameters of the given types (after an optional sret pointer), as places.
    pub fn incoming(&mut self, tys: &[u32], ret: u32) -> R<Vec<Pl>> {
        let rabi = self.abi_of_ty(ret)?;
        let mut irtys = vec![];
        if rabi == Abi::Ind {
            irtys.push(TY_PTR);
        }
        let mut abis = vec![];
        for &t in tys {
            let a = self.abi_of_ty(t)?;
            abis.push(a);
            match a {
                Abi::Zst => {}
                Abi::W8 => irtys.push(TY_I64),
                Abi::W16 => irtys.push(TY_I128),
                Abi::Ind => irtys.push(TY_PTR),
            }
        }
        let slots = self.b.params(&irtys);
        let mut si = 0;
        if rabi == Abi::Ind {
            self.sret = Some(slots[0]);
            si = 1;
        }
        let mut out = vec![];
        for (i, a) in abis.iter().enumerate() {
            let pl = match a {
                Abi::Zst => self.obj(0, 1),
                Abi::Ind => Pl { b: Base::Ptr(slots[si]), off: 0, meta: None },
                _ => Pl { b: Base::Fr(slots[si]), off: 0, meta: None },
            };
            if *a != Abi::Zst {
                si += 1;
            }
            let _ = i;
            out.push(pl);
        }
        Ok(out)
    }

    /// A foreign fn used as a value (`indirect_call(get_x, s)` with `get_x` from a C library): a function of the
    /// internal convention that calls it as a call of it would (`call_def`: the import, or the user crate's own export),
    /// since the import has no body here. Not for C-variadic fns, whose callers pass the variadic part on the stack.
    pub fn lower_foreign_shim(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let def = key.def;
        let t = cx.w.ty_of[def as usize];
        if t == 0 || cx.tkind(t) != tk::FN_PTR {
            return Err(format!("foreign item {} used as a value", cx.path(def)));
        }
        let lid = cx.ent(t)[1];
        let l = cx.list(lid).to_vec();
        if l.len() < 2 || l[0] & concorde_ty::consts::fnh::VARIADIC != 0 {
            return Err("fn pointer to a C-variadic foreign fn".into());
        }
        let tb = std::sync::Arc::new(concorde_check::typed::TypedBody::default());
        let mut fx = Fx::new(cx, m, fid, tb, vec![]);
        let (pts, ret) = (l[1..l.len() - 1].to_vec(), l[l.len() - 1]);
        fx.ret_ty = ret;
        let pls = fx.incoming(&pts, ret)?;
        fx.begin_body();
        let mut vals = vec![];
        for (pl, &t) in pls.into_iter().zip(&pts) {
            let tl = fx.tl(t)?;
            vals.push((fx.load_v(pl, &tl), t));
        }
        let v = fx.call_def(def, vec![], vals, ret)?;
        fx.emit_return(Some((v, ret)))?;
        fx.finish()
    }

    pub fn lower_item(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let def = key.def;
        if cx.is_foreign(def) && matches!(cx.w.kind(def), dk::FN) && key.args.is_empty() {
            return Fx::lower_foreign_shim(cx, m, key, fid);
        }
        let tb = cx.body_of(def)?;
        let mut fx = Fx::new(cx, m, fid, tb.clone(), key.args.clone());
        fx.edition = fx.cx.edition_of(def);
        fx.promote = matches!(fx.cx.w.kind(def), dk::CONST | dk::ASSOC_CONST | dk::STATIC);
        // A panic must not unwind out of an `extern "C"` or `#[rustc_nounwind]` fn: its landing pads abort instead of
        // resuming.
        fx.nounwind = fx.unwinds && key.kind == crate::inst::kind::ITEM && fx.cx.cannot_unwind(def);
        let ret = fx.mono(tb.ret)?;
        fx.ret_ty = ret;
        let mut pts = tb.params.iter().map(|&p| fx.mono(p)).collect::<R<Vec<_>>>()?;
        // `#[track_caller]`: the caller's `&'static Location` comes last.
        let tracks = key.kind == crate::inst::kind::ITEM && fx.cx.track_caller(def);
        if tracks {
            pts.push(fx.cx.loc_ref_ty()?);
        }
        let pls = fx.incoming(&pts, ret)?;
        if tracks {
            let p = fx.ld(pls[pls.len() - 1], TY_PTR);
            fx.caller_loc = Some(p);
        }
        fx.begin_body();
        let body = &tb.body;
        let params_node = body.first_of(0, k::PARAMS);
        let mut idx = 0;
        // An `async fn`'s parameter with a pattern is moved into the future whole (`coroutine::async_param_whole`).
        let coro_body = body
            .kids(0)
            .into_iter()
            .rev()
            .find(|&c| fx.nk(c) == k::E_BLOCK)
            .is_some_and(|b| fx.fl(b) & (k::F_ASYNC | k::F_GEN) != 0);
        if let Some(pn) = params_node {
            for c in body.kids(pn) {
                // A C-variadic definition's `args: ...`, past the signature's inputs.
                if idx >= pls.len() {
                    let (pl, t) = fx.va_list_param(&pts, ret)?;
                    let pat = fx.kids(c).first().copied().ok_or("a C-variadic parameter without a pattern")?;
                    fx.bind_param(pat, pl, t)?;
                    continue;
                }
                let (pl, t) = (pls[idx], pts[idx]);
                idx += 1;
                if fx.nk(c) == k::SELF_PARAM {
                    fx.bind_param(c, pl, t)?;
                } else if coro_body && concorde_check::coroutine::async_param_whole(body, c) {
                    fx.bind_whole(c, pl, t);
                } else {
                    let pat = fx.kids(c)[0];
                    fx.bind_param(pat, pl, t)?;
                }
            }
        }
        let block =
            body.kids(0).into_iter().rev().find(|&c| fx.nk(c) == k::E_BLOCK).ok_or("function without a body block")?;
        // (The value is made where the caller wants it, when it is returned through memory.)
        let dst = fx.ret_place()?;
        let (v, vt) = fx.expr_dest(block, dst)?;
        fx.emit_return(Some((v, vt)))?;
        fx.finish()?;
        Ok(())
    }

    pub fn lower_ctor(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let def = key.def;
        let adt = if cx.w.kind(def) == dk::VARIANT { cx.w.parent(def) } else { def };
        let t = cx.tcx().adt(adt, &key.args);
        let tb = std::sync::Arc::new(concorde_check::typed::TypedBody::default());
        let mut fx = Fx::new(cx, m, fid, tb, key.args.clone());
        fx.ret_ty = t;
        let vi = fx.cx.variant_of_def(def);
        let ftys = fx.field_tys(t, vi)?;
        let pls = fx.incoming(&ftys, t)?;
        fx.begin_body();
        let vals: Vec<(V, u32)> = {
            let mut v = vec![];
            for (pl, &ft) in pls.iter().zip(&ftys) {
                let tl = fx.tl(ft)?;
                v.push((fx.load_v(*pl, &tl), ft));
            }
            v
        };
        let r = fx.build_ctor(def, t, &vals)?;
        fx.emit_return(Some((r, t)))?;
        fx.finish()?;
        Ok(())
    }

    /// A function returning the value of an anonymous const: expression `args[0]` of the owner's body, or (with
    /// `SIG_BIT`) the array length at that header node of its signature, or (with `PROMOTED_BIT`) the operand of a
    /// promoted `&` after its adjustments.
    pub fn lower_anon_const(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        use crate::ceval::{PROMOTED_BIT, SIG_BIT};
        let promoted = key.args[0] & SIG_BIT == 0 && key.args[0] & PROMOTED_BIT != 0;
        let (tb, node) = if key.args[0] & SIG_BIT != 0 {
            let tb = cx.sig_const_body(key.def, key.args[0] & !SIG_BIT)?;
            let blk = tb.body.kids(0).into_iter().rev().find(|&c| tb.body.kind[c as usize] == k::E_BLOCK);
            (tb.clone(), blk.ok_or("signature const without a body")?)
        } else {
            (cx.body_of(key.def)?, key.args[0] & !PROMOTED_BIT)
        };
        let mut fx = Fx::new(cx, m, fid, tb, key.args[1..].to_vec());
        fx.promote = true;
        // (A const block is its value before its adjustments, `block_expr`; a const generic argument after them:
        // `b"AAAA"` as a `&'static [u8]`, `anon_arg_ty`.)
        let const_block = fx.nk(node) == k::E_BLOCK && fx.fl(node) & k::F_CONST != 0;
        let ret = if promoted || (key.args[0] & SIG_BIT == 0 && !const_block) { fx.ety(node)? } else { fx.nty(node)? };
        fx.ret_ty = ret;
        fx.incoming(&[], ret)?;
        fx.begin_body();
        let (v, vt) = fx.expr_t(node)?;
        fx.emit_return(Some((v, vt)))?;
        fx.finish()
    }

    /// The vtable entry of a builtin `Fn*` impl (`key.def` = `call` / `call_mut` / `call_once`, `key.args` = the
    /// self type and the argument tuple), in the convention of a dyn call: a pointer to the value, then the arguments
    /// one by one. A fn pointer is loaded and called, a fn item called, a closure's body called with the pointer as
    /// its environment (and the closure dropped after a `call_once`, which consumes it).
    pub fn lower_once_shim(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let (st, tup) = match key.args.as_slice() {
            [st, tup, ..] => (*st, *tup),
            _ => return Err("Fn* shim without its arguments".into()),
        };
        let (sk, se) = (cx.tkind(st), cx.ent(st));
        // A closure's own record has its return type (the signature in its type may keep a variable the body decided).
        let (tb, cret, fargs) = if sk == tk::CLOSURE {
            let (owner, node) = *cx.sess.closures.get(&se[1]).ok_or("unknown closure")?;
            let tb = cx.body_of(owner)?;
            let ret = tb.closures.iter().find(|c| c.node == node).map(|c| c.ret).ok_or("closure info")?;
            let cl = cx.list(se[2]);
            (tb, Some(ret), cl[..cl.len() - 3].to_vec())
        } else {
            (std::sync::Arc::new(concorde_check::typed::TypedBody::default()), None, vec![])
        };
        let mut fx = Fx::new(cx, m, fid, tb, fargs);
        let ins = fx.field_tys(tup, 0)?;
        let sig = match sk {
            tk::FN_PTR => fx.cx.list(se[1]),
            tk::CLOSURE => vec![fx.mono(cret.unwrap())?],
            tk::FN_DEF => {
                let t = fx.cx.w.ty_of[se[1] as usize];
                let a = fx.cx.list(se[2]);
                let t = fx.cx.mono(t, &a)?;
                let l = fx.cx.ent(t)[1];
                fx.cx.list(l)
            }
            _ => return Err(format!("Fn* shim for {}", fx.cx.show(st))),
        };
        let ret = fx.cx.mono(sig[sig.len() - 1], &[])?;
        fx.ret_ty = ret;
        let ptr_t = fx.cx.tcx().mk(tk::PTR_MUT, st, 0);
        let mut pts = vec![ptr_t];
        pts.extend_from_slice(&ins);
        let pls = fx.incoming(&pts, ret)?;
        fx.begin_body();
        let data = fx.ld(pls[0], TY_PTR);
        let mut vals = vec![];
        for (pl, &t) in pls[1..].iter().zip(&ins) {
            let tl = fx.tl(t)?;
            vals.push((fx.load_v(*pl, &tl), t));
        }
        let v = match sk {
            tk::FN_PTR => {
                let p = Pl { b: Base::Ptr(data), off: 0, meta: None };
                let f = fx.ld(p, TY_PTR);
                fx.emit_call(crate::call::Target::Indirect(f), &vals, ret)?
            }
            tk::FN_DEF => {
                let a = fx.cx.list(se[2]);
                fx.call_def(se[1], a, vals, ret)?
            }
            _ => {
                let cl = fx.cx.list(se[2]);
                let ck = Key::new(crate::inst::kind::CLOSURE, se[1], cl[..cl.len() - 3].to_vec());
                let f = fx.cx.func_id(fx.b.m, ck);
                vals.insert(0, (V::Sc(data, TY_PTR), ptr_t));
                let v = fx.emit_call(crate::call::Target::Direct(f), &vals, ret)?;
                if fx.cx.name_str(key.def) == "call_once" {
                    fx.drop_value(Pl { b: Base::Ptr(data), off: 0, meta: None }, st)?;
                }
                v
            }
        };
        fx.emit_return(Some((v, ret)))?;
        fx.finish()
    }

    pub fn const_value(&mut self, def: u32, n: u32, t: u32) -> R<V> {
        let args = match self.tb.callee.get(&n).cloned() {
            Some((_, a)) => a.iter().map(|&x| self.mono(x)).collect::<R<Vec<_>>>()?,
            None => vec![],
        };
        self.const_inst(def, args, t)
    }

    /// A use of a const: the value of a call of its (argument-less) initializer instance.
    pub fn const_inst(&mut self, def: u32, args: Vec<u32>, t: u32) -> R<V> {
        use concorde_ty::solve_cpu::Instance;
        let mut args = args;
        if args.is_empty() && self.cx.w.kind(self.cx.w.parent(def)) == concorde_resolve::consts::dk::TRAIT {
            // `Zero::ZERO` as a pattern: the checker names no `Self`; a const of type `Self` has the use's type.
            let decl = self.cx.w.ty_of[def as usize];
            if decl != 0
                && self.cx.w.gen_total[def as usize] == 1
                && self.cx.tkind(decl) == concorde_ty::consts::tk::PARAM
                && self.cx.ent(decl)[1] == 0
            {
                args = vec![t];
            } else {
                return Err(format!("trait const {} without its Self type", self.cx.path(def)));
            }
        }
        let (d, a) = match self.cx.resolve_instance(def, &args) {
            Instance::Item { def, args } => (def, args),
            other => {
                let a: Vec<String> = args.iter().map(|&x| self.cx.show(x)).collect();
                return Err(format!("const {} <{}> resolves to {other:?}", self.cx.path(def), a.join(", ")));
            }
        };
        let key = Key::item(d, a);
        if let Some(v) = self.const_evaluated(key.clone(), t)? {
            return Ok(v);
        }
        let f = self.cx.func_id(self.b.m, key);
        self.emit_call(crate::call::Target::Direct(f), &[], t)
    }

    /// The value of const instance `key` of type `t` as rustc has it: evaluated at compile time (`ceval.rs`), a
    /// constant or a copy of the data the value is placed in. `None` when the evaluation fails (the const is then
    /// computed where it is used, by a call of its initializer).
    pub fn const_evaluated(&mut self, key: Key, t: u32) -> R<Option<V>> {
        let Ok(cv) = self.cx.eval_key(key, t) else { return Ok(None) };
        self.cval_value(&cv, t)
    }

    /// An inline `const { .. }` block (node `n`, of type `t`) as rustc has it: evaluated at compile time, as an
    /// anonymous const of this body (`const_evaluated`). `None` when the evaluation fails (it is computed in place).
    pub fn const_block_evaluated(&mut self, n: u32, t: u32) -> R<Option<V>> {
        let args = self.args.clone();
        let Ok(cv) = self.cx.eval_anon(self.tb.def, n, &args, t) else { return Ok(None) };
        self.cval_value(&cv, t)
    }

    /// The value `cv` (of type `t`) evaluated at compile time: a constant, or a copy of the data it is placed in.
    pub(crate) fn cval_value(&mut self, cv: &std::rc::Rc<crate::ceval::CVal>, t: u32) -> R<Option<V>> {
        let tl = self.tl(t)?;
        if tl.size == 0 {
            return Ok(Some(V::Zst));
        }
        if cv.bytes.len() != tl.size as usize {
            return Ok(None);
        }
        if let Some(ty) = tl.sc
            && cv.ptrs.is_empty()
        {
            let mut b = [0u8; 16];
            b[..cv.bytes.len().min(16)].copy_from_slice(&cv.bytes[..cv.bytes.len().min(16)]);
            let x = u128::from_le_bytes(b);
            let s = if ty == TY_I128 { self.konst128(x) } else { self.konst(ty, x as u64) };
            return Ok(Some(V::Sc(s, ty)));
        }
        let off = self.cx.install(self.b.m, cv)?;
        let p = self.tmp(TY_PTR);
        self.b.global_addr(p, false, off);
        let src = Pl { b: Base::Ptr(p), off: 0, meta: None };
        if let Some(ty) = tl.sc {
            return Ok(Some(V::Sc(self.ld(src, ty), ty)));
        }
        // A copy: the use may write to it (the data is shared by every use of the value).
        let dst = self.obj(tl.size, tl.align);
        self.copy(dst, src, tl.size);
        Ok(Some(V::Mem(dst)))
    }

    /// Calls lowered in place. `core::mem::zeroed::<T>()` (`#[inline(always)]`: `MaybeUninit::zeroed().assume_init()`)
    /// zeroes the result's place (`sret_dst` when the caller gives one): unoptimized, the call holds two copies of
    /// the value on the stack (`init-large-type`, a `[u8; 1 << 20]` in a thread of 2 MiB; `vec![zeroed::<[u8; N]>()]`
    /// on a smaller stack than the array). Its body's `assert_zero_valid::<T>()` runs first, as there (`init_check`:
    /// rustc's panic for a type zeroes do not make valid, `mem::zeroed::<&i32>()`).
    pub fn special_item(&mut self, def: u32, args: &[u32], vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        if self.in_coro() {
            return Ok(None);
        }
        if vals.is_empty() && args.len() == 1 {
            let zeroed = *self.cx.zeroed_def.get_or_insert_with(|| {
                let d = self.cx.f.def("core::mem::zeroed");
                d.filter(|&d| self.cx.w.kind(d) == dk::FN)
            });
            if Some(def) == zeroed {
                self.init_check("assert_zero_valid", ret)?;
                let tl = self.tl(ret)?;
                if tl.size == 0 {
                    return Ok(Some(V::Zst));
                }
                let p = match self.sret_dst {
                    Some((t, d)) if t == ret => {
                        self.sret_dst = None;
                        d
                    }
                    _ => self.obj(tl.size, tl.align),
                };
                self.zero(p, tl.size);
                return Ok(Some(self.load_v(p, &tl)));
            }
            if !self.cx.ceval.mode && self.cx.in_core_or_alloc(def) && self.cx.opt_policy().inline_max_depth > 0 {
                let name = self.cx.name_str(def);
                if matches!(name, "size_of" | "align_of") {
                    let path = self.cx.path_str(def);
                    if (path == "core::mem::size_of" || path == "core::mem::align_of")
                        && self.tl(ret)?.sc == Some(TY_I64)
                    {
                        if let Ok(etl) = self.tl(args[0]) {
                            // Use 64-bit `etl.l.size` (arrays >= 4 GiB like `[u8; 1 << 33]` overflow `u32` `TL::size`).
                            let v = if name == "size_of" { etl.l.size } else { etl.align.max(1) as u64 };
                            return Ok(Some(V::Sc(self.konst(TY_I64, v), TY_I64)));
                        }
                    }
                }
            }
            return Ok(None);
        }
        // Depth-independent 0-block fast paths for zero-panic transparent `core` primitives (`NonNull`, `slice`,
        // `str`, `ptr::{metadata, read}`, `Borrow`, `IntoIterator`, `ManuallyDrop`, `MaybeUninit`, `From<narrow>`,
        // scalar `Clone`, `Option::unwrap_unchecked`, branchless primitive `Ord::cmp`/`PartialEq`/`PartialOrd`/
        // `min`/`max`, and `SliceIndex::get_unchecked(_mut)`): eliminates `bl` calls and `OP_FRAMEADDR` poisoning
        // inside deeply inlined iterators (`BTreeMap`, `regex`, `slice::Iter`, `hashbrown`, `indexmap`).
        if self.cx.ceval.mode
            || !self.cx.in_core_or_alloc(def)
            || self.cx.opt_policy().inline_max_depth == 0
        {
            return Ok(None);
        }
        let name = self.cx.name_str(def);
        if vals.len() == 1 {
            match name {
                "as_ptr" | "as_mut_ptr" => {
                    let path = self.cx.path_str(def);
                    if name == "as_ptr" && path.starts_with("core::ptr::non_null::") {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.size == 8 && rtl.size == 8 && vtl.sc == Some(TY_PTR) && rtl.sc == Some(TY_PTR) {
                            let s = self.sc(vals[0].0, TY_PTR)?;
                            return Ok(Some(V::Sc(s, TY_PTR)));
                        }
                    } else if path.starts_with("core::slice::")
                        && self.cx.pointee(vals[0].1).is_some_and(|p| self.cx.tkind(p) == tk::SLICE)
                    {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.size == 16 && rtl.size == 8 && rtl.sc == Some(TY_PTR) {
                            let (d, _) = self.ptr_parts(vals[0].0, vals[0].1)?;
                            return Ok(Some(V::Sc(d, TY_PTR)));
                        }
                    } else if name == "as_ptr"
                        && path.starts_with("core::str::")
                        && self.cx.pointee(vals[0].1).is_some_and(|p| self.cx.tkind(p) == tk::STR)
                    {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.size == 16 && rtl.size == 8 && rtl.sc == Some(TY_PTR) {
                            let (d, _) = self.ptr_parts(vals[0].0, vals[0].1)?;
                            return Ok(Some(V::Sc(d, TY_PTR)));
                        }
                    } else if path.starts_with("core::mem::maybe_uninit::") {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.size == 8 && rtl.size == 8 && vtl.sc == Some(TY_PTR) && rtl.sc == Some(TY_PTR) {
                            let s = self.sc(vals[0].0, TY_PTR)?;
                            return Ok(Some(V::Sc(s, TY_PTR)));
                        }
                    }
                }
                "as_ref" | "as_mut" => {
                    let path = self.cx.path_str(def);
                    if path.starts_with("core::ptr::non_null::") {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.l.size == 8
                            && vtl.sc == Some(TY_PTR)
                            && rtl.l.size == 8
                            && rtl.sc == Some(TY_PTR)
                            && self.cx.pointee(vals[0].1).is_some_and(|pt| self.tl(pt).is_ok_and(|ptl| ptl.l.size == 8))
                        {
                            let rptr = self.sc(vals[0].0, TY_PTR)?;
                            let p = self.ld(Pl { b: Base::Ptr(rptr), off: 0, meta: None }, TY_PTR);
                            return Ok(Some(V::Sc(p, TY_PTR)));
                        }
                    } else if path.starts_with("core::option::") {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        let ret_zero_niche_ptr = rtl.l.size == 8
                            && rtl.sc == Some(TY_PTR)
                            && matches!(
                                &rtl.l.variants,
                                Variants::Multiple {
                                    tag_encoding: TagEncoding::Niche {
                                        untagged_variant: 1,
                                        niche_variants: (0, 0),
                                        niche_start: 0,
                                    },
                                    variants,
                                    ..
                                } if variants.len() == 2 && variants[1].field_offsets.first() == Some(&0)
                            );
                        if vtl.l.size == 8 && vtl.sc == Some(TY_PTR) && ret_zero_niche_ptr {
                            if let Some(opt_ty) = self.cx.pointee(vals[0].1) {
                                let opt_tl = self.tl(opt_ty)?;
                                if matches!(&opt_tl.l.variants, Variants::Multiple { .. }) {
                                    let p = self.sc(vals[0].0, TY_PTR)?;
                                    let vi = self.variant_index(Pl { b: Base::Ptr(p), off: 0, meta: None }, opt_ty)?;
                                    let off = self.field_off(&opt_tl, 1, 0)?;
                                    let payload_ptr = if off == 0 {
                                        p
                                    } else {
                                        let d = self.tmp(TY_PTR);
                                        self.b.imm(OP_ADDI, TY_I64, d, p, off);
                                        d
                                    };
                                    let mask = self.tmp(TY_I64);
                                    self.b.op(OP_NEG, TY_I64, 0, mask, vi, 0);
                                    let out = self.tmp(TY_PTR);
                                    self.b.bin(OP_AND, TY_I64, out, payload_ptr, mask);
                                    return Ok(Some(V::Sc(out, TY_PTR)));
                                }
                            }
                        }
                    }
                }
                "cast" => {
                    if self.cx.path_str(def).starts_with("core::ptr::non_null::") {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.size == 8 && rtl.size == 8 && vtl.sc == Some(TY_PTR) && rtl.sc == Some(TY_PTR) {
                            let s = self.sc(vals[0].0, TY_PTR)?;
                            return Ok(Some(V::Sc(s, TY_PTR)));
                        }
                    }
                }
                "from_ref" | "from_mut" => {
                    if self.cx.path_str(def).starts_with("core::ptr::non_null::") {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.size == 8 && rtl.size == 8 && vtl.sc == Some(TY_PTR) && rtl.sc == Some(TY_PTR) {
                            let s = self.sc(vals[0].0, TY_PTR)?;
                            return Ok(Some(V::Sc(s, TY_PTR)));
                        } else if vtl.size == 16 && rtl.size == 16 && self.cx.is_fat(vals[0].1) {
                            if let (d, Some(m)) = self.ptr_parts(vals[0].0, vals[0].1)? {
                                return Ok(Some(self.fat_v(d, m)));
                            }
                        }
                    }
                }
                "len" => {
                    let path = self.cx.path_str(def);
                    let is_slice = path.starts_with("core::slice::")
                        && self.cx.pointee(vals[0].1).is_some_and(|p| self.cx.tkind(p) == tk::SLICE);
                    let is_str = path.starts_with("core::str::")
                        && self.cx.pointee(vals[0].1).is_some_and(|p| self.cx.tkind(p) == tk::STR);
                    if is_slice || is_str {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.l.size == 16 && rtl.l.size == 8 && rtl.sc == Some(TY_I64) {
                            if let (_, Some(m)) = self.ptr_parts(vals[0].0, vals[0].1)? {
                                return Ok(Some(V::Sc(m, TY_I64)));
                            }
                        }
                    } else if path.starts_with("alloc::vec::") {
                        if let Some(len) = self.vec_len_fast(vals[0].0, vals[0].1)? {
                            let rtl = self.tl(ret)?;
                            if rtl.l.size == 8 && rtl.sc == Some(TY_I64) {
                                return Ok(Some(V::Sc(len, TY_I64)));
                            }
                        }
                    }
                }
                "is_empty" => {
                    let path = self.cx.path_str(def);
                    let is_slice = path.starts_with("core::slice::")
                        && self.cx.pointee(vals[0].1).is_some_and(|p| self.cx.tkind(p) == tk::SLICE);
                    let is_str = path.starts_with("core::str::")
                        && self.cx.pointee(vals[0].1).is_some_and(|p| self.cx.tkind(p) == tk::STR);
                    if is_slice || is_str {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.l.size == 16 && rtl.l.size == 1 && rtl.sc == Some(TY_I8) {
                            if let (_, Some(m)) = self.ptr_parts(vals[0].0, vals[0].1)? {
                                let z = self.konst(TY_I64, 0);
                                let c = self.b.cmp_new(OP_ICMP_EQ, TY_I64, m, z);
                                return Ok(Some(V::Sc(c, TY_I8)));
                            }
                        }
                    } else if path.starts_with("alloc::vec::") {
                        let rtl = self.tl(ret)?;
                        if rtl.l.size == 1 && rtl.sc == Some(TY_I8) {
                            if let Some(len) = self.vec_len_fast(vals[0].0, vals[0].1)? {
                                let z = self.konst(TY_I64, 0);
                                let c = self.b.cmp_new(OP_ICMP_EQ, TY_I64, len, z);
                                return Ok(Some(V::Sc(c, TY_I8)));
                            }
                        }
                    }
                }
                "as_bytes" | "from_utf8_unchecked" => {
                    let path = self.cx.path_str(def);
                    let ok = if name == "as_bytes" {
                        path.starts_with("core::str::")
                            && self.cx.pointee(vals[0].1).is_some_and(|p| self.cx.tkind(p) == tk::STR)
                            && self.cx.pointee(ret).is_some_and(|p| self.cx.tkind(p) == tk::SLICE)
                    } else {
                        path == "core::str::converts::from_utf8_unchecked"
                            && self.cx.pointee(vals[0].1).is_some_and(|p| self.cx.tkind(p) == tk::SLICE)
                            && self.cx.pointee(ret).is_some_and(|p| self.cx.tkind(p) == tk::STR)
                    };
                    if ok {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.l.size == 16 && rtl.l.size == 16 {
                            if let (d, Some(m)) = self.ptr_parts(vals[0].0, vals[0].1)? {
                                return Ok(Some(self.fat_v(d, m)));
                            }
                        }
                    }
                }
                "len_utf8" => {
                    if self.cx.path_str(def).starts_with("core::char::")
                        && matches!(self.cx.tkind(vals[0].1), tk::CHAR | tk::UINT)
                    {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.l.size == 4 && vtl.sc == Some(TY_I32) && rtl.l.size == 8 && rtl.sc == Some(TY_I64) {
                            let c = self.sc(vals[0].0, TY_I32)?;
                            let k1 = self.konst(TY_I32, 0x80);
                            let k2 = self.konst(TY_I32, 0x800);
                            let k3 = self.konst(TY_I32, 0x10000);
                            let g1 = self.b.cmp_new(OP_ICMP_ULE, TY_I32, k1, c);
                            let g2 = self.b.cmp_new(OP_ICMP_ULE, TY_I32, k2, c);
                            let g3 = self.b.cmp_new(OP_ICMP_ULE, TY_I32, k3, c);
                            let s12 = self.tmp(TY_I8);
                            self.b.bin(OP_ADD, TY_I8, s12, g1, g2);
                            let s123 = self.tmp(TY_I8);
                            self.b.bin(OP_ADD, TY_I8, s123, s12, g3);
                            let one = self.konst(TY_I8, 1);
                            let total = self.tmp(TY_I8);
                            self.b.bin(OP_ADD, TY_I8, total, s123, one);
                            return Ok(Some(V::Sc(self.zext64(total, TY_I8), TY_I64)));
                        }
                    }
                }
                "metadata" => {
                    if self.cx.path_str(def) == "core::ptr::metadata::metadata"
                        && self.cx.pointee(vals[0].1).is_some_and(|p| matches!(self.cx.tkind(p), tk::SLICE | tk::STR))
                    {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.size == 16 && rtl.size == 8 && rtl.sc == Some(TY_I64) {
                            if let (_, Some(m)) = self.ptr_parts(vals[0].0, vals[0].1)? {
                                return Ok(Some(V::Sc(m, TY_I64)));
                            }
                        }
                    }
                }
                "read" => {
                    if self.cx.path_str(def) == "core::ptr::read" {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.size == 8 && vtl.sc == Some(TY_PTR) {
                            if rtl.size == 0 {
                                return Ok(Some(V::Zst));
                            }
                            if let Some(rty) = rtl.sc {
                                if rty != TY_I128 {
                                    let p = self.sc(vals[0].0, TY_PTR)?;
                                    let v = self.ld(Pl { b: Base::Ptr(p), off: 0, meta: None }, rty);
                                    return Ok(Some(V::Sc(v, rty)));
                                }
                            }
                        }
                    }
                }
                "borrow" | "borrow_mut" => {
                    if vals[0].1 == ret && self.cx.path_str(def).starts_with("core::borrow::") {
                        let vtl = self.tl(vals[0].1)?;
                        if vtl.size == 8 && vtl.sc == Some(TY_PTR) {
                            let s = self.sc(vals[0].0, TY_PTR)?;
                            return Ok(Some(V::Sc(s, TY_PTR)));
                        } else if vtl.size == 16 && self.cx.is_fat(vals[0].1) {
                            if let (d, Some(m)) = self.ptr_parts(vals[0].0, vals[0].1)? {
                                return Ok(Some(self.fat_v(d, m)));
                            }
                        }
                    }
                }
                "into_iter" => {
                    if vals[0].1 == ret && self.cx.path_str(def).starts_with("core::iter::traits::collect::") {
                        let vtl = self.tl(vals[0].1)?;
                        if vtl.size == 0 {
                            return Ok(Some(V::Zst));
                        } else if let Some(ty) = vtl.sc {
                            let s = self.sc(vals[0].0, ty)?;
                            return Ok(Some(V::Sc(s, ty)));
                        } else if vtl.size <= 32 {
                            let p = self.obj(vtl.size, vtl.align);
                            self.store_v(p, vals[0].0, &vtl);
                            return Ok(Some(V::Mem(p)));
                        }
                    }
                }
                "new" | "into_inner" => {
                    let path = self.cx.path_str(def);
                    if path.starts_with("core::mem::manually_drop::")
                        || (name == "new" && path.starts_with("core::mem::maybe_dangling::"))
                    {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.size == rtl.size && vtl.sc == rtl.sc {
                            if vtl.size == 0 {
                                return Ok(Some(V::Zst));
                            } else if let Some(ty) = vtl.sc {
                                let s = self.sc(vals[0].0, ty)?;
                                return Ok(Some(V::Sc(s, ty)));
                            }
                        }
                    }
                }
                "assume_init_ref" | "assume_init_mut" => {
                    if self.cx.path_str(def).starts_with("core::mem::maybe_uninit::") {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.size == 8 && rtl.size == 8 && vtl.sc == Some(TY_PTR) && rtl.sc == Some(TY_PTR) {
                            let s = self.sc(vals[0].0, TY_PTR)?;
                            return Ok(Some(V::Sc(s, TY_PTR)));
                        } else if vtl.size == 16 && rtl.size == 16 && self.cx.is_fat(vals[0].1) {
                            if let (d, Some(m)) = self.ptr_parts(vals[0].0, vals[0].1)? {
                                return Ok(Some(self.fat_v(d, m)));
                            }
                        }
                    }
                }
                "from" => {
                    let path = self.cx.path_str(def);
                    if path.starts_with("core::ptr::non_null::") {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.l.size == 8 && rtl.l.size == 8 && vtl.sc == Some(TY_PTR) && rtl.sc == Some(TY_PTR) {
                            let s = self.sc(vals[0].0, TY_PTR)?;
                            return Ok(Some(V::Sc(s, TY_PTR)));
                        } else if vtl.l.size == 16 && rtl.l.size == 16 && self.cx.is_fat(vals[0].1) {
                            if let (d, Some(m)) = self.ptr_parts(vals[0].0, vals[0].1)? {
                                return Ok(Some(self.fat_v(d, m)));
                            }
                        }
                    } else if (path.starts_with("core::convert::num::") || path.starts_with("core::char::convert::"))
                        && matches!(self.cx.tkind(vals[0].1), tk::INT | tk::UINT | tk::BOOL | tk::CHAR)
                        && matches!(self.cx.tkind(ret), tk::INT | tk::UINT)
                    {
                        if let (Some((from_ty, signed)), Some((to_ty, _))) =
                            (self.cx.tint(vals[0].1), self.cx.tint(ret))
                        {
                            if crate::place::tsize(from_ty) <= crate::place::tsize(to_ty)
                                && from_ty != TY_I128
                                && to_ty != TY_I128
                            {
                                let s = self.sc(vals[0].0, from_ty)?;
                                let d = self.int_conv(s, from_ty, to_ty, signed);
                                return Ok(Some(V::Sc(d, to_ty)));
                            }
                        }
                    }
                }
                "clone" => {
                    if self.cx.path_str(def).starts_with("core::clone::")
                        && self.cx.pointee(vals[0].1) == Some(ret)
                        && matches!(
                            self.cx.tkind(ret),
                            tk::INT | tk::UINT | tk::BOOL | tk::CHAR | tk::FLOAT | tk::PTR_CONST | tk::PTR_MUT
                        )
                    {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.size == 8 && vtl.sc == Some(TY_PTR) {
                            if let Some(rty) = rtl.sc {
                                if rty != TY_I128 {
                                    let p = self.sc(vals[0].0, TY_PTR)?;
                                    let v = self.ld(Pl { b: Base::Ptr(p), off: 0, meta: None }, rty);
                                    return Ok(Some(V::Sc(v, rty)));
                                }
                            }
                        }
                    }
                }
                "is_some" | "is_none" | "is_ok" | "is_err" => {
                    let path = self.cx.path_str(def);
                    let is_opt = matches!(name, "is_some" | "is_none") && path.starts_with("core::option::");
                    let is_res = matches!(name, "is_ok" | "is_err") && path.starts_with("core::result::");
                    if is_opt || is_res {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.l.size == 8 && vtl.sc == Some(TY_PTR) && rtl.l.size == 1 && rtl.sc == Some(TY_I8) {
                            if let Some(adt_ty) = self.cx.pointee(vals[0].1) {
                                let adt_tl = self.tl(adt_ty)?;
                                if !adt_tl.l.uninhabited {
                                    let p = self.sc(vals[0].0, TY_PTR)?;
                                    let vi = self.variant_index(Pl { b: Base::Ptr(p), off: 0, meta: None }, adt_ty)?;
                                    let z = self.konst(TY_I64, 0);
                                    // Option: 0=None, 1=Some; Result: 0=Ok, 1=Err.
                                    let cmp_op = if matches!(name, "is_none" | "is_ok") {
                                        OP_ICMP_EQ
                                    } else {
                                        OP_ICMP_NE
                                    };
                                    let c = self.b.cmp_new(cmp_op, TY_I64, vi, z);
                                    return Ok(Some(V::Sc(c, TY_I8)));
                                }
                            }
                        }
                    }
                }
                "get" => {
                    if self.cx.path_str(def).starts_with("core::cell::") {
                        let vtl = self.tl(vals[0].1)?;
                        if vtl.l.size == 8 && vtl.sc == Some(TY_PTR) {
                            if let Some(cell_ty) = self.cx.pointee(vals[0].1) {
                                if self.cx.tkind(cell_ty) == tk::ADT {
                                    let cdef = self.cx.ent(cell_ty)[1];
                                    let cpath = self.cx.path_str(cdef);
                                    if cpath == "core::cell::UnsafeCell" {
                                        let rtl = self.tl(ret)?;
                                        if rtl.l.size == 8 && rtl.sc == Some(TY_PTR) {
                                            let s = self.sc(vals[0].0, TY_PTR)?;
                                            return Ok(Some(V::Sc(s, TY_PTR)));
                                        }
                                    } else if cpath == "core::cell::Cell" && !self.cx.needs_drop(ret) {
                                        let cell_tl = self.tl(cell_ty)?;
                                        let rtl = self.tl(ret)?;
                                        if cell_tl.l.size == rtl.l.size {
                                            if rtl.l.size == 0 {
                                                return Ok(Some(V::Zst));
                                            }
                                            if let Some(rty) = rtl.sc {
                                                if rty != TY_I128 {
                                                    let p = self.sc(vals[0].0, TY_PTR)?;
                                                    let v = self.ld(Pl { b: Base::Ptr(p), off: 0, meta: None }, rty);
                                                    return Ok(Some(V::Sc(v, rty)));
                                                }
                                            } else if rtl.l.size <= 32 {
                                                let p = self.sc(vals[0].0, TY_PTR)?;
                                                let dst = self.obj(rtl.size, rtl.align);
                                                self.copy(dst, Pl { b: Base::Ptr(p), off: 0, meta: None }, rtl.size);
                                                return Ok(Some(V::Mem(dst)));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                "unwrap_unchecked" => {
                    if self.cx.path_str(def).starts_with("core::option::") {
                        let vtl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if vtl.size == rtl.size && vtl.sc == rtl.sc {
                            if let Some(ty) = vtl.sc {
                                let ok = matches!(
                                    &vtl.l.variants,
                                    Variants::Multiple {
                                        tag_encoding: TagEncoding::Niche { untagged_variant: 1, .. },
                                        variants,
                                        ..
                                    } if variants.len() == 2 && variants[1].field_offsets.first() == Some(&0)
                                );
                                if ok {
                                    let s = self.sc(vals[0].0, ty)?;
                                    return Ok(Some(V::Sc(s, ty)));
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            return Ok(None);
        }
        if vals.len() == 2 {
            match name {
                "cmp" | "partial_cmp" => {
                    if vals[0].1 == vals[1].1 && self.cx.path_str(def).starts_with("core::cmp::") {
                        let rtl = self.tl(ret)?;
                        let ret_ok = rtl.size == 1
                            && rtl.sc == Some(TY_I8)
                            && (name == "cmp"
                                || matches!(
                                    &rtl.l.variants,
                                    Variants::Multiple {
                                        tag_encoding: TagEncoding::Niche { untagged_variant: 1, .. },
                                        variants,
                                        ..
                                    } if variants.len() == 2 && variants[1].field_offsets.first() == Some(&0)
                                ));
                        if ret_ok {
                            if let Some((ety, signed, derefs)) = self.prim_ref_info(vals[0].1)? {
                                let a = self.load_prim_ref(vals[0].0, ety, derefs)?;
                                let b = self.load_prim_ref(vals[1].0, ety, derefs)?;
                                let lt_op = if signed { OP_ICMP_SLT } else { OP_ICMP_ULT };
                                let gt = self.b.cmp_new(lt_op, ety, b, a);
                                let lt = self.b.cmp_new(lt_op, ety, a, b);
                                let ord = self.tmp(TY_I8);
                                self.b.bin(OP_SUB, TY_I8, ord, gt, lt);
                                return Ok(Some(V::Sc(ord, TY_I8)));
                            }
                        }
                    }
                }
                "eq" | "ne" | "lt" | "le" | "gt" | "ge" => {
                    if vals[0].1 == vals[1].1 && self.cx.path_str(def).starts_with("core::cmp::") {
                        let rtl = self.tl(ret)?;
                        if rtl.size == 1 && rtl.sc == Some(TY_I8) {
                            if let Some((ety, signed, derefs)) = self.prim_ref_info(vals[0].1)? {
                                let a = self.load_prim_ref(vals[0].0, ety, derefs)?;
                                let b = self.load_prim_ref(vals[1].0, ety, derefs)?;
                                let (op, swap) = match (name, signed) {
                                    ("eq", _) => (OP_ICMP_EQ, false),
                                    ("ne", _) => (OP_ICMP_NE, false),
                                    ("lt", false) => (OP_ICMP_ULT, false),
                                    ("le", false) => (OP_ICMP_ULE, false),
                                    ("gt", false) => (OP_ICMP_ULT, true),
                                    ("ge", false) => (OP_ICMP_ULE, true),
                                    ("lt", true) => (OP_ICMP_SLT, false),
                                    ("le", true) => (OP_ICMP_SLE, false),
                                    ("gt", true) => (OP_ICMP_SLT, true),
                                    _ => (OP_ICMP_SLE, true),
                                };
                                let (lhs, rhs) = if swap { (b, a) } else { (a, b) };
                                let c = self.b.cmp_new(op, ety, lhs, rhs);
                                return Ok(Some(V::Sc(c, TY_I8)));
                            }
                        }
                    }
                }
                "min" | "max" => {
                    if vals[0].1 == ret
                        && vals[1].1 == ret
                        && self.cx.path_str(def).starts_with("core::cmp::")
                        && matches!(self.cx.tkind(ret), tk::INT | tk::UINT | tk::BOOL | tk::CHAR)
                    {
                        if let Some((ety, signed)) = self.cx.tint(ret) {
                            if ety != TY_I128 {
                                let a = self.sc(vals[0].0, ety)?;
                                let b = self.sc(vals[1].0, ety)?;
                                let lt_op = if signed { OP_ICMP_SLT } else { OP_ICMP_ULT };
                                let take_b = if name == "min" {
                                    self.b.cmp_new(lt_op, ety, b, a)
                                } else {
                                    self.b.cmp_new(lt_op, ety, a, b)
                                };
                                let ext = self.int_conv(take_b, TY_I8, ety, false);
                                let mask = self.tmp(ety);
                                self.b.op(OP_NEG, ety, 0, mask, ext, 0);
                                let diff = self.tmp(ety);
                                self.b.bin(OP_XOR, ety, diff, a, b);
                                let masked = self.tmp(ety);
                                self.b.bin(OP_AND, ety, masked, diff, mask);
                                let out = self.tmp(ety);
                                self.b.bin(OP_XOR, ety, out, a, masked);
                                return Ok(Some(V::Sc(out, ety)));
                            }
                        }
                    }
                }
                "get" | "get_mut" => {
                    let path = self.cx.path_str(def);
                    if path.starts_with("core::slice::index::") {
                        if let Some(v) = self.slice_get_checked_fast(vals[1], vals[0], ret)? {
                            return Ok(Some(v));
                        }
                    } else if path.starts_with("core::slice::") {
                        if let Some(v) = self.slice_get_checked_fast(vals[0], vals[1], ret)? {
                            return Ok(Some(v));
                        }
                    }
                }
                "get_unchecked" | "get_unchecked_mut" => {
                    let path = self.cx.path_str(def);
                    if path.starts_with("core::slice::index::") {
                        if let Some(v) = self.slice_get_unchecked_fast(vals[1], vals[0], ret)? {
                            return Ok(Some(v));
                        }
                    } else if path.starts_with("core::slice::") {
                        if let Some(v) = self.slice_get_unchecked_fast(vals[0], vals[1], ret)? {
                            return Ok(Some(v));
                        }
                    }
                }
                "replace" => {
                    let path = self.cx.path_str(def);
                    let ok = vals[1].1 == ret
                        && !self.cx.needs_drop(ret)
                        && (path == "core::mem::replace"
                            || path == "core::ptr::replace"
                            || (path.starts_with("core::cell::") && self.is_cell_ref(vals[0].1, ret)?));
                    if ok {
                        let v0tl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if v0tl.l.size == 8 && v0tl.sc == Some(TY_PTR) {
                            if rtl.l.size == 0 {
                                return Ok(Some(V::Zst));
                            }
                            if let Some(rty) = rtl.sc {
                                if rty != TY_I128 {
                                    let p = self.sc(vals[0].0, TY_PTR)?;
                                    let new_v = self.sc(vals[1].0, rty)?;
                                    let pl = Pl { b: Base::Ptr(p), off: 0, meta: None };
                                    let old = self.ld(pl, rty);
                                    self.st(pl, rty, new_v);
                                    return Ok(Some(V::Sc(old, rty)));
                                }
                            } else if rtl.l.size <= 32 {
                                let p = self.sc(vals[0].0, TY_PTR)?;
                                let pl = Pl { b: Base::Ptr(p), off: 0, meta: None };
                                let old_obj = self.obj(rtl.size, rtl.align);
                                self.copy(old_obj, pl, rtl.size);
                                self.store_v(pl, vals[1].0, &rtl);
                                return Ok(Some(V::Mem(old_obj)));
                            }
                        }
                    }
                }
                "set" => {
                    if self.cx.path_str(def).starts_with("core::cell::")
                        && !self.cx.needs_drop(vals[1].1)
                        && self.is_cell_ref(vals[0].1, vals[1].1)?
                    {
                        let v0tl = self.tl(vals[0].1)?;
                        let v1tl = self.tl(vals[1].1)?;
                        let rtl = self.tl(ret)?;
                        if rtl.l.size == 0 && v0tl.l.size == 8 && v0tl.sc == Some(TY_PTR) {
                            if v1tl.l.size == 0 {
                                return Ok(Some(V::Zst));
                            }
                            if let Some(vty) = v1tl.sc {
                                if vty != TY_I128 {
                                    let p = self.sc(vals[0].0, TY_PTR)?;
                                    let val = self.sc(vals[1].0, vty)?;
                                    self.st(Pl { b: Base::Ptr(p), off: 0, meta: None }, vty, val);
                                    return Ok(Some(V::Zst));
                                }
                            } else if v1tl.l.size <= 32 {
                                let p = self.sc(vals[0].0, TY_PTR)?;
                                self.store_v(Pl { b: Base::Ptr(p), off: 0, meta: None }, vals[1].0, &v1tl);
                                return Ok(Some(V::Zst));
                            }
                        }
                    }
                }
                "unwrap_or" => {
                    if self.cx.path_str(def).starts_with("core::option::")
                        && vals[1].1 == ret
                        && !self.cx.needs_drop(ret)
                    {
                        let v0tl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if matches!(&v0tl.l.variants, Variants::Multiple { .. })
                            && v0tl.l.size <= 16
                            && !v0tl.l.uninhabited
                        {
                            if let Some(rty) = rtl.sc {
                                if matches!(rty, TY_I8..=TY_I64 | TY_PTR) {
                                    let p = self.v_place(vals[0].0, &v0tl);
                                    let vi = self.variant_index(p, vals[0].1)?;
                                    let some_pl = self.field_pl(p, vals[0].1, 1, 0)?;
                                    let some_v = self.ld(some_pl, rty);
                                    let def_v = self.sc(vals[1].0, rty)?;
                                    let op_ty = if rty == TY_PTR { TY_I64 } else { rty };
                                    let vi_r = self.int_conv(vi, TY_I64, op_ty, false);
                                    let mask = self.tmp(op_ty);
                                    self.b.op(OP_NEG, op_ty, 0, mask, vi_r, 0);
                                    let diff = self.tmp(op_ty);
                                    self.b.bin(OP_XOR, op_ty, diff, some_v, def_v);
                                    let masked = self.tmp(op_ty);
                                    self.b.bin(OP_AND, op_ty, masked, diff, mask);
                                    let out = self.tmp(rty);
                                    self.b.bin(OP_XOR, op_ty, out, def_v, masked);
                                    return Ok(Some(V::Sc(out, rty)));
                                }
                            }
                        }
                    }
                }
                "swap" => {
                    if vals[0].1 == vals[1].1 && self.cx.path_str(def) == "core::mem::swap" {
                        let v0tl = self.tl(vals[0].1)?;
                        let rtl = self.tl(ret)?;
                        if rtl.l.size == 0 && v0tl.l.size == 8 && v0tl.sc == Some(TY_PTR) {
                            if let Some(elem) = self.cx.pointee(vals[0].1) {
                                if !self.cx.needs_drop(elem) {
                                    let etl = self.tl(elem)?;
                                    if etl.l.size == 0 {
                                        return Ok(Some(V::Zst));
                                    }
                                    if let Some(ety) = etl.sc {
                                        if ety != TY_I128 {
                                            let pa = self.sc(vals[0].0, TY_PTR)?;
                                            let pb = self.sc(vals[1].0, TY_PTR)?;
                                            let pla = Pl { b: Base::Ptr(pa), off: 0, meta: None };
                                            let plb = Pl { b: Base::Ptr(pb), off: 0, meta: None };
                                            let va = self.ld(pla, ety);
                                            let vb = self.ld(plb, ety);
                                            self.st(pla, ety, vb);
                                            self.st(plb, ety, va);
                                            return Ok(Some(V::Zst));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                "write" => {
                    if self.cx.path_str(def) == "core::ptr::write" && !self.cx.needs_drop(vals[1].1) {
                        let v0tl = self.tl(vals[0].1)?;
                        let v1tl = self.tl(vals[1].1)?;
                        let rtl = self.tl(ret)?;
                        if rtl.l.size == 0 && v0tl.l.size == 8 && v0tl.sc == Some(TY_PTR) {
                            if v1tl.l.size == 0 {
                                return Ok(Some(V::Zst));
                            }
                            if let Some(vty) = v1tl.sc {
                                if vty != TY_I128 {
                                    let p = self.sc(vals[0].0, TY_PTR)?;
                                    let val = self.sc(vals[1].0, vty)?;
                                    self.st(Pl { b: Base::Ptr(p), off: 0, meta: None }, vty, val);
                                    return Ok(Some(V::Zst));
                                }
                            } else if v1tl.l.size <= 16 {
                                let p = self.sc(vals[0].0, TY_PTR)?;
                                self.store_v(Pl { b: Base::Ptr(p), off: 0, meta: None }, vals[1].0, &v1tl);
                                return Ok(Some(V::Zst));
                            }
                        }
                    }
                }
                "from_raw_parts" | "from_raw_parts_mut" | "slice_from_raw_parts" | "slice_from_raw_parts_mut" => {
                    let path = self.cx.path_str(def);
                    if (path.starts_with("core::slice::raw::") || path.starts_with("core::ptr::"))
                        && self.cx.pointee(ret).is_some_and(|p| self.cx.tkind(p) == tk::SLICE)
                    {
                        let v0tl = self.tl(vals[0].1)?;
                        let v1tl = self.tl(vals[1].1)?;
                        let rtl = self.tl(ret)?;
                        if v0tl.l.size == 8
                            && v0tl.sc == Some(TY_PTR)
                            && v1tl.l.size == 8
                            && v1tl.sc == Some(TY_I64)
                            && rtl.l.size == 16
                        {
                            let p = self.sc(vals[0].0, TY_PTR)?;
                            let l = self.sc(vals[1].0, TY_I64)?;
                            return Ok(Some(self.fat_v(p, l)));
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(None)
    }

    fn is_cell_ref(&mut self, ref_ty: u32, elem_ty: u32) -> R<bool> {
        let Some(cell_ty) = self.cx.pointee(ref_ty) else { return Ok(false) };
        if self.cx.tkind(cell_ty) != tk::ADT {
            return Ok(false);
        }
        let cdef = self.cx.ent(cell_ty)[1];
        if self.cx.path_str(cdef) != "core::cell::Cell" {
            return Ok(false);
        }
        Ok(self.tl(cell_ty)?.l.size == self.tl(elem_ty)?.l.size)
    }

    fn vec_len_fast(&mut self, v: V, ty: u32) -> R<Option<Slot>> {
        let Some(vec_ty) = self.cx.pointee(ty) else { return Ok(None) };
        if self.cx.tkind(vec_ty) != tk::ADT {
            return Ok(None);
        }
        let vec_def = self.cx.ent(vec_ty)[1];
        if self.cx.path_str(vec_def) != "alloc::vec::Vec" {
            return Ok(None);
        }
        let vtl = self.tl(ty)?;
        if vtl.l.size != 8 || vtl.sc != Some(TY_PTR) {
            return Ok(None);
        }
        let ftys = self.field_tys(vec_ty, 0)?;
        if ftys.len() != 2 || self.cx.tkind(ftys[1]) != tk::UINT || self.tl(ftys[1])?.l.size != 8 {
            return Ok(None);
        }
        let vec_tl = self.tl(vec_ty)?;
        let off = self.field_off(&vec_tl, 0, 1)?;
        let p = self.sc(v, TY_PTR)?;
        Ok(Some(self.ld(Pl { b: Base::Ptr(p), off, meta: None }, TY_I64)))
    }

    fn slice_get_checked_fast(&mut self, slice: (V, u32), index: (V, u32), ret: u32) -> R<Option<V>> {
        let Some(sl_ty) = self.cx.pointee(slice.1) else { return Ok(None) };
        if self.cx.tkind(sl_ty) != tk::SLICE {
            return Ok(None);
        }
        let sl_ptr_tl = self.tl(slice.1)?;
        if sl_ptr_tl.l.size != 16 {
            return Ok(None);
        }
        let elem = self.cx.ent(sl_ty)[1];
        let etl = self.tl(elem)?;
        if etl.l.size > u32::MAX as u64 {
            return Ok(None);
        }
        let idx_tl = self.tl(index.1)?;
        let rtl = self.tl(ret)?;
        let is_zero_niche_opt = matches!(
            &rtl.l.variants,
            Variants::Multiple {
                tag_encoding: TagEncoding::Niche { untagged_variant: 1, niche_variants: (0, 0), niche_start: 0 },
                variants,
                ..
            } if variants.len() == 2 && variants[1].field_offsets.first() == Some(&0)
        );
        if !is_zero_niche_opt {
            return Ok(None);
        }
        if self.cx.tkind(index.1) == tk::UINT
            && idx_tl.l.size == 8
            && idx_tl.sc == Some(TY_I64)
            && rtl.l.size == 8
            && rtl.sc == Some(TY_PTR)
        {
            if let (base, Some(len)) = self.ptr_parts(slice.0, slice.1)? {
                let idx = self.sc(index.0, TY_I64)?;
                let in_bounds = self.b.cmp_new(OP_ICMP_ULT, TY_I64, idx, len);
                let elem_ptr = if etl.l.size == 0 { base } else { self.scaled_ptr(base, idx, etl.l.size as u32) };
                let in64 = self.zext64(in_bounds, TY_I8);
                let mask = self.tmp(TY_I64);
                self.b.op(OP_NEG, TY_I64, 0, mask, in64, 0);
                let out = self.tmp(TY_PTR);
                self.b.bin(OP_AND, TY_I64, out, elem_ptr, mask);
                return Ok(Some(V::Sc(out, TY_PTR)));
            }
            return Ok(None);
        }
        if self.cx.tkind(index.1) == tk::ADT
            && rtl.l.size == 16
            && matches!(&rtl.l.fields, FieldsShape::Arbitrary { offsets, .. } if offsets.first() == Some(&0))
        {
            let adt_def = self.cx.ent(index.1)[1];
            let adt_path = self.cx.path_str(adt_def);
            if adt_path == "core::ops::range::Range" && idx_tl.l.size == 16 {
                let lid = self.cx.ent(index.1)[2];
                let idx_ty = {
                    let aargs = self.cx.list(lid);
                    (aargs.len() == 1).then(|| aargs[0])
                };
                let idx_ok =
                    idx_ty.is_some_and(|t| self.cx.tkind(t) == tk::UINT && self.tl(t).is_ok_and(|tl| tl.l.size == 8));
                if idx_ok {
                    if let FieldsShape::Arbitrary { offsets, .. } = &idx_tl.l.fields {
                        if offsets.len() == 2 {
                            let (o0, o1) = (offsets[0] as u32, offsets[1] as u32);
                            if let (base, Some(len)) = self.ptr_parts(slice.0, slice.1)? {
                                let rp = self.v_place(index.0, &idx_tl);
                                let start = self.ld(Pl { b: rp.b, off: rp.off + o0, meta: None }, TY_I64);
                                let end = self.ld(Pl { b: rp.b, off: rp.off + o1, meta: None }, TY_I64);
                                let ok1 = self.b.cmp_new(OP_ICMP_ULE, TY_I64, start, end);
                                let ok2 = self.b.cmp_new(OP_ICMP_ULE, TY_I64, end, len);
                                let in_bounds = self.tmp(TY_I8);
                                self.b.bin(OP_AND, TY_I8, in_bounds, ok1, ok2);
                                let in64 = self.zext64(in_bounds, TY_I8);
                                let mask = self.tmp(TY_I64);
                                self.b.op(OP_NEG, TY_I64, 0, mask, in64, 0);
                                let new_ptr =
                                    if etl.l.size == 0 { base } else { self.scaled_ptr(base, start, etl.l.size as u32) };
                                let out_ptr = self.tmp(TY_PTR);
                                self.b.bin(OP_AND, TY_I64, out_ptr, new_ptr, mask);
                                let new_len = self.tmp(TY_I64);
                                self.b.bin(OP_SUB, TY_I64, new_len, end, start);
                                return Ok(Some(self.fat_v(out_ptr, new_len)));
                            }
                        }
                    }
                }
            } else if adt_path == "core::ops::range::RangeTo" && idx_tl.l.size == 8 && idx_tl.sc == Some(TY_I64) {
                if let (base, Some(len)) = self.ptr_parts(slice.0, slice.1)? {
                    let end = self.sc(index.0, TY_I64)?;
                    let in_bounds = self.b.cmp_new(OP_ICMP_ULE, TY_I64, end, len);
                    let in64 = self.zext64(in_bounds, TY_I8);
                    let mask = self.tmp(TY_I64);
                    self.b.op(OP_NEG, TY_I64, 0, mask, in64, 0);
                    let out_ptr = self.tmp(TY_PTR);
                    self.b.bin(OP_AND, TY_I64, out_ptr, base, mask);
                    return Ok(Some(self.fat_v(out_ptr, end)));
                }
            } else if adt_path == "core::ops::range::RangeFrom" && idx_tl.l.size == 8 && idx_tl.sc == Some(TY_I64) {
                if let (base, Some(len)) = self.ptr_parts(slice.0, slice.1)? {
                    let start = self.sc(index.0, TY_I64)?;
                    let in_bounds = self.b.cmp_new(OP_ICMP_ULE, TY_I64, start, len);
                    let in64 = self.zext64(in_bounds, TY_I8);
                    let mask = self.tmp(TY_I64);
                    self.b.op(OP_NEG, TY_I64, 0, mask, in64, 0);
                    let new_ptr = if etl.l.size == 0 { base } else { self.scaled_ptr(base, start, etl.l.size as u32) };
                    let out_ptr = self.tmp(TY_PTR);
                    self.b.bin(OP_AND, TY_I64, out_ptr, new_ptr, mask);
                    let new_len = self.tmp(TY_I64);
                    self.b.bin(OP_SUB, TY_I64, new_len, len, start);
                    return Ok(Some(self.fat_v(out_ptr, new_len)));
                }
            }
        }
        Ok(None)
    }

    fn slice_get_unchecked_fast(&mut self, slice: (V, u32), index: (V, u32), ret: u32) -> R<Option<V>> {
        let Some(sl_ty) = self.cx.pointee(slice.1) else { return Ok(None) };
        if self.cx.tkind(sl_ty) != tk::SLICE {
            return Ok(None);
        }
        let sl_ptr_tl = self.tl(slice.1)?;
        if sl_ptr_tl.l.size != 16 {
            return Ok(None);
        }
        let elem = self.cx.ent(sl_ty)[1];
        let etl = self.tl(elem)?;
        if etl.l.size > u32::MAX as u64 {
            return Ok(None);
        }
        let idx_tl = self.tl(index.1)?;
        let rtl = self.tl(ret)?;
        if self.cx.tkind(index.1) == tk::UINT
            && idx_tl.l.size == 8
            && idx_tl.sc == Some(TY_I64)
            && rtl.l.size == 8
            && rtl.sc == Some(TY_PTR)
        {
            let (base, _) = self.ptr_parts(slice.0, slice.1)?;
            if etl.l.size == 0 {
                return Ok(Some(V::Sc(base, TY_PTR)));
            }
            let idx = self.sc(index.0, TY_I64)?;
            return Ok(Some(V::Sc(self.scaled_ptr(base, idx, etl.l.size as u32), TY_PTR)));
        }
        if self.cx.tkind(index.1) == tk::ADT && rtl.l.size == 16 && self.cx.pointee(ret) == Some(sl_ty) {
            let adt_def = self.cx.ent(index.1)[1];
            let adt_path = self.cx.path_str(adt_def);
            if adt_path == "core::ops::range::Range" && idx_tl.l.size == 16 {
                let lid = self.cx.ent(index.1)[2];
                let idx_ty = {
                    let aargs = self.cx.list(lid);
                    (aargs.len() == 1).then(|| aargs[0])
                };
                let idx_ok =
                    idx_ty.is_some_and(|t| self.cx.tkind(t) == tk::UINT && self.tl(t).is_ok_and(|tl| tl.l.size == 8));
                if idx_ok {
                    if let FieldsShape::Arbitrary { offsets, .. } = &idx_tl.l.fields {
                        if offsets.len() == 2 {
                            let (o0, o1) = (offsets[0] as u32, offsets[1] as u32);
                            let rp = self.v_place(index.0, &idx_tl);
                            let start = self.ld(Pl { b: rp.b, off: rp.off + o0, meta: None }, TY_I64);
                            let end = self.ld(Pl { b: rp.b, off: rp.off + o1, meta: None }, TY_I64);
                            let (base, _) = self.ptr_parts(slice.0, slice.1)?;
                            let new_len = self.tmp(TY_I64);
                            self.b.bin(OP_SUB, TY_I64, new_len, end, start);
                            let new_ptr =
                                if etl.l.size == 0 { base } else { self.scaled_ptr(base, start, etl.l.size as u32) };
                            return Ok(Some(self.fat_v(new_ptr, new_len)));
                        }
                    }
                }
            } else if adt_path == "core::ops::range::RangeTo" && idx_tl.l.size == 8 && idx_tl.sc == Some(TY_I64) {
                let end = self.sc(index.0, TY_I64)?;
                let (base, _) = self.ptr_parts(slice.0, slice.1)?;
                return Ok(Some(self.fat_v(base, end)));
            } else if adt_path == "core::ops::range::RangeFrom" && idx_tl.l.size == 8 && idx_tl.sc == Some(TY_I64) {
                let start = self.sc(index.0, TY_I64)?;
                if let (base, Some(len)) = self.ptr_parts(slice.0, slice.1)? {
                    let new_len = self.tmp(TY_I64);
                    self.b.bin(OP_SUB, TY_I64, new_len, len, start);
                    let new_ptr = if etl.l.size == 0 { base } else { self.scaled_ptr(base, start, etl.l.size as u32) };
                    return Ok(Some(self.fat_v(new_ptr, new_len)));
                }
            }
        }
        Ok(None)
    }

    fn prim_ref_info(&mut self, ty: u32) -> R<Option<(u8, bool, u8)>> {
        if self.cx.tkind(ty) != tk::REF {
            return Ok(None);
        }
        let vtl = self.tl(ty)?;
        if vtl.size != 8 || vtl.sc != Some(TY_PTR) {
            return Ok(None);
        }
        let Some(mut inner) = self.cx.pointee(ty) else { return Ok(None) };
        let mut derefs = 1u8;
        if self.cx.tkind(inner) == tk::REF {
            let itl = self.tl(inner)?;
            if itl.size != 8 || itl.sc != Some(TY_PTR) {
                return Ok(None);
            }
            let Some(inner2) = self.cx.pointee(inner) else { return Ok(None) };
            inner = inner2;
            derefs = 2;
        }
        if !matches!(self.cx.tkind(inner), tk::INT | tk::UINT | tk::BOOL | tk::CHAR) {
            return Ok(None);
        }
        let Some((ety, signed)) = self.cx.tint(inner) else { return Ok(None) };
        if ety == TY_I128 {
            return Ok(None);
        }
        Ok(Some((ety, signed, derefs)))
    }

    fn load_prim_ref(&mut self, v: V, ety: u8, derefs: u8) -> R<Slot> {
        let mut p = self.sc(v, TY_PTR)?;
        if derefs == 2 {
            p = self.ld(Pl { b: Base::Ptr(p), off: 0, meta: None }, TY_PTR);
        }
        Ok(self.ld(Pl { b: Base::Ptr(p), off: 0, meta: None }, ety))
    }
}

impl Cx<'_> {
    /// `std::rt::lang_start` when the user's `main` is a Rust fn and std is linked (rustc's generated C `main` calls
    /// it); `None` for an `extern "C" fn main` (`#![no_main]`) or a program without std.
    pub fn lang_start_for(&mut self, main: u32) -> Option<u32> {
        let sig = self.w.ty_of[main as usize];
        if sig == 0 || self.tkind(sig) != tk::FN_PTR {
            return None;
        }
        let sl = self.ent(sig)[1];
        let l = self.list(sl);
        if l[0] >> concorde_ty::consts::fnh::ABI_SHIFT != 0 {
            return None;
        }
        self.f.paths.find("std::rt::lang_start").find(|&d| self.w.kind(d) == dk::FN)
    }
}

impl Cx<'_> {
    /// The `#[used]` statics of the program in section `__DATA,__mod_init_func` (constructors), in def order.
    pub fn init_func_statics(&self) -> Vec<u32> {
        (0..self.w.defs.len() as u32)
            .filter(|&d| {
                self.w.kind(d) == dk::STATIC
                    && self.in_user_crates(d)
                    && self.item_attr(d, "used")
                    && self.attr_str(d, "link_section").is_some_and(|s| s.starts_with("__DATA,__mod_init_func"))
            })
            .collect()
    }
}

impl Fx<'_, '_, '_> {
    /// rustc's generated C `main(argc, argv)`: `lang_start::<T>(main, argc as isize, argv, sigpipe::DEFAULT)`, its
    /// result as the exit status.
    pub fn build_start(cx: &mut Cx<'_>, m: &mut ModuleBuf, fid: FuncId, main: u32, start: u32) -> R<()> {
        let sig = cx.w.ty_of[main as usize];
        let sl = cx.ent(sig)[1];
        let l = cx.list(sl);
        let out = cx.mono(l[l.len() - 1], &[])?;
        let tb = std::sync::Arc::new(concorde_check::typed::TypedBody::default());
        let mut fx = Fx::new(cx, m, fid, tb, vec![]);
        let ps = fx.b.params(&[TY_I64, TY_I64]);
        fx.begin_body();
        // `#[used]` statics in `__DATA,__mod_init_func` (constructors, the `ctor` crate's way: dyld calls each function
        // pointer in the section before the program's `main`): called first, in def order.
        let init_statics = fx.cx.init_func_statics();
        if !init_statics.is_empty() {
            // Reuse one `(p, f)` pair across all constructors so hundreds of `#[used]` `__mod_init_func` entries
            // (e.g. `bevy_reflect` / `inventory`) never bloat `build_start`'s stack frame past direct slot reach.
            let p = fx.tmp(TY_PTR);
            let f = fx.tmp(TY_PTR);
            for d in init_statics {
                let t = fx.cx.static_ty(d)?;
                let n = fx.tl(t)?.size / 8;
                let off = fx.cx.static_data(fx.b.m, d, t)?;
                fx.b.global_addr(p, false, off);
                for i in 0..n {
                    fx.b.load(TY_PTR, f, p, 8 * i);
                    fx.b.call_ind(f, &[], None);
                }
            }
        }
        let mf = fx.cx.func_id(fx.b.m, Key::item(main, vec![]));
        let fp = fx.tmp(TY_PTR);
        fx.b.func_addr(fp, mf);
        let argc = fx.tmp(TY_I64);
        fx.b.op(OP_SEXT, TY_I64, TY_I32 as u16, argc, ps[0], 0);
        let sigpipe = fx.konst(TY_I8, 0);
        let tcx = fx.cx.tcx();
        let hdr = tcx.intern_list(&[0, out]);
        let fn_ty = tcx.mk(tk::FN_PTR, hdr, 0);
        let u8p = tcx.mk(tk::PTR_CONST, concorde_ty::consts::ty::UINT0, 0);
        let argv_ty = tcx.mk(tk::PTR_CONST, u8p, 0);
        let isize_ty = concorde_ty::consts::ty::INT0 + 5;
        let vals = vec![
            (V::Sc(fp, TY_PTR), fn_ty),
            (V::Sc(argc, TY_I64), isize_ty),
            (V::Sc(ps[1], TY_PTR), argv_ty),
            (V::Sc(sigpipe, TY_I8), concorde_ty::consts::ty::UINT0),
        ];
        let r = fx.call_def(start, vec![out], vals, isize_ty)?;
        let r = fx.sc(r, TY_I64)?;
        fx.b.ret_val(TY_I64, r);
        fx.b.block();
        fx.finish()
    }

    /// The program entry when there are statics: run their initializers (`inits`: initializer, data offset and type
    /// of each, in discovery order), then the user's `main`.
    pub fn build_entry(
        cx: &mut Cx<'_>,
        m: &mut ModuleBuf,
        fid: FuncId,
        main: FuncId,
        inits: &[(FuncId, u32, u32)],
    ) -> R<()> {
        let tb = std::sync::Arc::new(concorde_check::typed::TypedBody::default());
        let mut fx = Fx::new(cx, m, fid, tb, vec![]);
        let ps = fx.b.params(&[TY_I64, TY_I64]);
        fx.begin_body();
        let p = fx.tmp(TY_PTR);
        for &(f, off, t) in inits {
            let tl = fx.tl(t)?;
            let dst = Pl { b: Base::Ptr(p), off: 0, meta: None };
            if Abi::of(&tl) == Abi::Ind {
                fx.b.global_addr(p, false, off);
                fx.sret_dst = Some((t, dst));
                let _ = fx.emit_call(crate::call::Target::Direct(f), &[], t)?;
                fx.sret_dst = None;
            } else {
                let v = fx.emit_call(crate::call::Target::Direct(f), &[], t)?;
                fx.b.global_addr(p, false, off);
                fx.store_v(dst, v, &tl);
            }
        }
        let r = fx.b.call(main, &[(TY_I64, ps[0]), (TY_I64, ps[1])], Some(TY_I64)).unwrap();
        fx.b.ret_val(TY_I64, r);
        fx.b.block();
        fx.finish()?;
        Ok(())
    }
}
