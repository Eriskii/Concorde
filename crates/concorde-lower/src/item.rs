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
        let align = tl.align.max(16) as usize;
        let o = m.add_data(&vec![0u8; tl.size.max(1) as usize], align);
        self.log_item(o, tl.size.max(1) as usize, align, crate::merge::ik::STATIC, def);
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

    fn register_tlv(
        &mut self,
        m: &mut ModuleBuf,
        d: u32,
        size: u32,
        align: u32,
        init: Option<&crate::ceval::CVal>,
        failed: &mut Vec<(u32, String)>,
    ) {
        let i = m.add_tlv(init.map(|v| &v.bytes[..]), size, align.min(16));
        self.statics.insert(d, TLV | i);
        // Its pointers (`&42`, a string) are relocations of the template, which dyld rebases.
        if let Some(v) = init.filter(|v| !v.ptrs.is_empty()) {
            let off = m.tlvs[i as usize].off;
            if let Err(e) = self.relocate_into(m, off, v, true) {
                failed.push((d, e));
            }
        }
    }

    /// Evaluates and registers the pre-scanned `#[thread_local]` statics `defs` (`ModuleBuf::add_tlv`).
    pub(crate) fn thread_locals_of(&mut self, m: &mut ModuleBuf, defs: &[u32]) -> Vec<(u32, String)> {
        let mut failed = vec![];
        for &d in defs {
            if self.statics.contains_key(&d) {
                continue;
            }
            let (t, tl) = match self.static_ty(d).and_then(|t| Ok((t, self.tl(t)?))) {
                Ok(x) => x,
                Err(e) => {
                    failed.push((d, e));
                    continue;
                }
            };
            let init = match self.eval_key(Key::item(d, vec![]), t) {
                Ok(v) => Some(v),
                Err(e) => {
                    failed.push((d, e));
                    None
                }
            };
            let init = init.filter(|v| !v.ptrs.is_empty() || v.bytes.iter().any(|&x| x != 0));
            self.register_tlv(m, d, tl.size, tl.align, init.as_deref(), &mut failed);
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
            target: concorde_load::TargetSpec,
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
            garbages: std::sync::Mutex<Vec<crate::cx::CxGarbage>>,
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
            target: self.target,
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
            garbages: std::sync::Mutex::new(Vec::new()),
        };

        let work = |env: &TlsEnv<'_, '_>| {
            let hcx = concorde_layout::HeaderCx::with_table(env.dump, env.w, env.tcx.clone(), env.table.clone());
            let mut cx = Cx {
                user_krate: env.user_krate,
                libs: env.libs.clone(),
                target: env.target,
                user_file: env.user_file.to_string(),
                panic_abort: env.panic_abort,
                user_ovf: env.user_ovf,
                panic_handler: env.panic_handler,
                ..Cx::new_with_shared(env.f, env.w, env.sess.share(), env.prov, hcx, env.sh.clone())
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
            let garbage = cx.take_garbage();
            env.garbages.lock().unwrap_or_else(|e| e.into_inner()).push(garbage);
        };

        let n = n_todo.min(workers);
        let env_ref = &env;
        crate::shards::run_workers(n - 1, &|_| work(env_ref), || work(env_ref));

        self.ceval.modules.extend(env.mods.into_inner().unwrap_or_else(|e| e.into_inner()).into_iter().map(|s| s.0));
        self.ceval.stacks.extend(env.stacks.into_inner().unwrap_or_else(|e| e.into_inner()));
        let garbages = env.garbages.into_inner().unwrap_or_else(|e| e.into_inner());
        if !garbages.is_empty() {
            std::thread::spawn(move || {
                concorde_cpu::Qos::Utility.set_current();
                drop(garbages);
            });
        }
        let results = env.results.into_inner().unwrap_or_else(|e| e.into_inner());
        let mut failed = vec![];
        for (&d, res) in todo.iter().zip(results) {
            match res.unwrap_or(TlsRes::Fallback) {
                TlsRes::Ok { size, align, init } => {
                    let init = init.map(|sv| crate::ceval_share::from_shared(&sv));
                    self.register_tlv(m, d, size, align, init.as_ref(), &mut failed);
                }
                TlsRes::InitErr { size, align, err } => {
                    failed.push((d, err));
                    self.register_tlv(m, d, size, align, None, &mut failed);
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
    /// arguments, on the caller's stack after the named parameters' stack words (`Fx::variadic_args`). Supports
    /// Darwin's 8-byte pointer `VaListImpl`, AAPCS64's 32-byte struct `VaListImpl` (`stack` at offset 0, zeroed
    /// `gr_offs`/`vr_offs`), and SysV AMD64's 24-byte `__va_list_tag` (`gp_offset=48`, `fp_offset=176`,
    /// `overflow_arg_area` at offset 8).
    pub fn va_list_param(&mut self, pts: &[u32], ret: u32) -> R<(Pl, u32)> {
        let stk = self.named_stack_bytes(pts, ret)?;
        let d = self.cx.f.def("core::ffi::va_list::VaList").ok_or("no VaList")?;
        let t = self.cx.tcx().adt(d, &[]);
        let tl = self.tl(t)?;
        if tl.size < 8 {
            return Err(format!("a VaList of {} bytes", tl.size));
        }
        let pl = self.obj(tl.size, tl.align);
        if tl.size > 8 {
            self.zero(pl, tl.size);
        }
        let a = self.tmp(TY_PTR);
        self.b.param_addr(a, 16 + stk);
        if self.cx.target.arch == concorde_load::Arch::X86_64 && tl.size >= 16 {
            let gp = self.konst(TY_I32, 48);
            let fp = self.konst(TY_I32, 176);
            self.st(pl, TY_I32, gp);
            self.st(pl.at(4), TY_I32, fp);
            self.st(pl.at(8), TY_PTR, a);
        } else {
            self.st(pl, TY_PTR, a);
        }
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
        let is_x86 = self.cx.target.arch == concorde_load::Arch::X86_64;
        let slots = crate::abi::emit_params_for(&mut self.b, is_x86, &irtys);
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
            let (owner, node) = cx.sess.closure(se[1]).ok_or("unknown closure")?;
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
            let (v0, t0) = vals[0];
            let path = self.cx.path_str(def);
            match name {
                "as_ptr" | "as_mut_ptr" => {
                    if name == "as_ptr" && path.starts_with("core::ptr::non_null::") {
                        return self.fast_transparent_id(v0, t0, ret);
                    }
                    if path.starts_with("core::mem::maybe_uninit::") {
                        return self.fast_ptr_id(v0, t0, ret, false);
                    }
                    if (path.starts_with("core::slice::") && self.is_pointee_kind(t0, tk::SLICE))
                        || (name == "as_ptr" && path.starts_with("core::str::") && self.is_pointee_kind(t0, tk::STR))
                    {
                        if self.tl(t0)?.l.size == 16 && self.is_thin_ptr_ty(ret)? {
                            return Ok(Some(V::Sc(self.ptr_parts(v0, t0)?.0, TY_PTR)));
                        }
                    }
                    if (path.starts_with("alloc::vec::") || path.starts_with("alloc::string::"))
                        && self.is_thin_ptr_ty(t0)?
                        && self.is_thin_ptr_ty(ret)?
                        && let Some((base_off, offs)) = self.vec_or_string_offs(t0)?
                    {
                        let vp = self.sc(v0, TY_PTR)?;
                        return Ok(Some(V::Sc(
                            self.ld(Pl { b: Base::Ptr(vp), off: base_off + offs.ptr_off, meta: None }, TY_PTR),
                            TY_PTR,
                        )));
                    }
                }
                "as_ref" | "as_mut" => {
                    if path.starts_with("core::ptr::non_null::")
                        && self.is_thin_ptr_ty(t0)?
                        && self.is_thin_ptr_ty(ret)?
                        && self.cx.pointee(t0).is_some_and(|pt| self.tl(pt).is_ok_and(|ptl| ptl.l.size == 8))
                    {
                        let p = self.sc(v0, TY_PTR)?;
                        return Ok(Some(V::Sc(self.ld(ptr_pl(p), TY_PTR), TY_PTR)));
                    } else if path.starts_with("core::pin::") {
                        if let Some(v) = self.pin_as_ref_mut_fast(v0, t0, ret)? {
                            return Ok(Some(v));
                        }
                    } else if path.starts_with("core::option::")
                        && let rtl = self.tl(ret)?
                        && self.is_thin_ptr_ty(t0)?
                        && is_thin_ptr(&rtl)
                        && is_niche_some_at_0(&rtl, true)
                        && let Some(opt_ty) = self.cx.pointee(t0)
                        && let opt_tl = self.tl(opt_ty)?
                        && matches!(&opt_tl.l.variants, Variants::Multiple { .. })
                    {
                        let p = self.sc(v0, TY_PTR)?;
                        let vi = self.variant_index(ptr_pl(p), opt_ty)?;
                        let off = self.field_off(&opt_tl, 1, 0)?;
                        let payload_ptr = if off == 0 {
                            p
                        } else {
                            let d = self.tmp(TY_PTR);
                            self.b.imm(OP_ADDI, TY_I64, d, p, off);
                            d
                        };
                        return Ok(Some(V::Sc(self.mask_ptr_by_bit64(payload_ptr, vi), TY_PTR)));
                    }
                }
                "cast"
                    if path.starts_with("core::ptr::non_null::")
                        || path.starts_with("core::ptr::const_ptr::")
                        || path.starts_with("core::ptr::mut_ptr::") =>
                {
                    return self.fast_ptr_id(v0, t0, ret, false);
                }
                "cast_const" | "cast_mut"
                    if path.starts_with("core::ptr::const_ptr::") || path.starts_with("core::ptr::mut_ptr::") =>
                {
                    return self.fast_ptr_id(v0, t0, ret, true);
                }
                "is_null"
                    if (path.starts_with("core::ptr::const_ptr::") || path.starts_with("core::ptr::mut_ptr::"))
                        && self.is_thin_ptr_ty(t0)?
                        && self.tl(ret)?.sc == Some(TY_I8) =>
                {
                    let p = self.sc(v0, TY_PTR)?;
                    let z = self.konst(TY_I64, 0);
                    return Ok(Some(V::Sc(self.b.cmp_new(OP_ICMP_EQ, TY_I64, p, z), TY_I8)));
                }
                "addr"
                    if (path.starts_with("core::ptr::const_ptr::") || path.starts_with("core::ptr::mut_ptr::"))
                        && self.is_thin_ptr_ty(t0)?
                        && self.tl(ret)?.sc == Some(TY_I64) =>
                {
                    return Ok(Some(V::Sc(self.sc(v0, TY_PTR)?, TY_I64)));
                }
                "from_ref" | "from_mut"
                    if path.starts_with("core::ptr::non_null::")
                        || path == "core::ptr::from_ref"
                        || path == "core::ptr::from_mut" =>
                {
                    return self.fast_transparent_id(v0, t0, ret);
                }
                "without_provenance" | "without_provenance_mut"
                    if path == "core::ptr::without_provenance"
                        || path == "core::ptr::without_provenance_mut"
                        || (name == "without_provenance" && path.starts_with("core::ptr::non_null::")) =>
                {
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if vtl.l.size == 8 && vtl.sc == Some(TY_I64) && is_thin_ptr(&rtl) {
                        return Ok(Some(V::Sc(self.sc(v0, TY_I64)?, TY_PTR)));
                    }
                }
                "new_unchecked" if path.starts_with("core::ptr::non_null::") || path.starts_with("core::pin::") => {
                    return self.fast_transparent_id(v0, t0, ret);
                }
                "into_inner_unchecked" | "get_ref" | "get_mut" | "get_unchecked_mut" if path.starts_with("core::pin::") => {
                    return self.fast_transparent_id(v0, t0, ret);
                }
                "deref" | "deref_mut" => {
                    if path.starts_with("core::mem::manually_drop::") {
                        return self.fast_ptr_id(v0, t0, ret, true);
                    }
                    if (path.starts_with("alloc::vec::") || path.starts_with("alloc::string::"))
                        && self.is_thin_ptr_ty(t0)?
                        && self.tl(ret)?.l.size == 16
                        && self.cx.pointee(ret).is_some_and(|p| matches!(self.cx.tkind(p), tk::SLICE | tk::STR))
                        && let Some((base_off, offs)) = self.vec_or_string_offs(t0)?
                    {
                        let vp = self.sc(v0, TY_PTR)?;
                        let ptr = self.ld(Pl { b: Base::Ptr(vp), off: base_off + offs.ptr_off, meta: None }, TY_PTR);
                        let len = self.ld(Pl { b: Base::Ptr(vp), off: base_off + offs.len_off, meta: None }, TY_I64);
                        return Ok(Some(self.fat_v(ptr, len)));
                    }
                }
                "as_slice" | "as_mut_slice" | "as_str"
                    if (path.starts_with("alloc::vec::") || path.starts_with("alloc::string::"))
                        && self.is_thin_ptr_ty(t0)?
                        && self.tl(ret)?.l.size == 16
                        && self.cx.pointee(ret).is_some_and(|p| matches!(self.cx.tkind(p), tk::SLICE | tk::STR))
                        && let Some((base_off, offs)) = self.vec_or_string_offs(t0)? =>
                {
                    let vp = self.sc(v0, TY_PTR)?;
                    let ptr = self.ld(Pl { b: Base::Ptr(vp), off: base_off + offs.ptr_off, meta: None }, TY_PTR);
                    let len = self.ld(Pl { b: Base::Ptr(vp), off: base_off + offs.len_off, meta: None }, TY_I64);
                    return Ok(Some(self.fat_v(ptr, len)));
                }
                "capacity"
                    if (path.starts_with("alloc::vec::") || path.starts_with("alloc::string::"))
                        && self.is_thin_ptr_ty(t0)?
                        && self.tl(ret)?.sc == Some(TY_I64)
                        && let Some((base_off, offs)) = self.vec_or_string_offs(t0)?
                        && offs.elem_sz > 0 =>
                {
                    let vp = self.sc(v0, TY_PTR)?;
                    return Ok(Some(V::Sc(
                        self.ld(Pl { b: Base::Ptr(vp), off: base_off + offs.cap_off, meta: None }, TY_I64),
                        TY_I64,
                    )));
                }
                "borrow" | "borrow_mut" if t0 == ret && path.starts_with("core::borrow::") => {
                    return self.fast_ptr_id(v0, t0, ret, true);
                }
                "assume_init_ref" | "assume_init_mut" if path.starts_with("core::mem::maybe_uninit::") => {
                    return self.fast_ptr_id(v0, t0, ret, true);
                }
                "len" | "is_empty" => {
                    let is_empty = name == "is_empty";
                    let rtl = self.tl(ret)?;
                    let ret_ok = if is_empty { rtl.l.size == 1 && rtl.sc == Some(TY_I8) } else { rtl.l.size == 8 && rtl.sc == Some(TY_I64) };
                    if ret_ok {
                        let len_slot = if (path.starts_with("core::slice::") && self.is_pointee_kind(t0, tk::SLICE))
                            || (path.starts_with("core::str::") && self.is_pointee_kind(t0, tk::STR))
                        {
                            (self.tl(t0)?.l.size == 16).then(|| self.ptr_parts(v0, t0).map(|(_, m)| m)).transpose()?.flatten()
                        } else if path.starts_with("alloc::vec::") || path.starts_with("alloc::string::") {
                            self.vec_len_fast(v0, t0)?
                        } else {
                            None
                        };
                        if let Some(len) = len_slot {
                            return Ok(Some(if is_empty {
                                let z = self.konst(TY_I64, 0);
                                V::Sc(self.b.cmp_new(OP_ICMP_EQ, TY_I64, len, z), TY_I8)
                            } else {
                                V::Sc(len, TY_I64)
                            }));
                        }
                    }
                }
                "as_bytes" | "from_utf8_unchecked" => {
                    if name == "as_bytes"
                        && path.starts_with("alloc::string::")
                        && self.is_thin_ptr_ty(t0)?
                        && self.tl(ret)?.l.size == 16
                        && self.is_pointee_kind(ret, tk::SLICE)
                        && let Some((base_off, offs)) = self.vec_or_string_offs(t0)?
                    {
                        let vp = self.sc(v0, TY_PTR)?;
                        let ptr = self.ld(Pl { b: Base::Ptr(vp), off: base_off + offs.ptr_off, meta: None }, TY_PTR);
                        let len = self.ld(Pl { b: Base::Ptr(vp), off: base_off + offs.len_off, meta: None }, TY_I64);
                        return Ok(Some(self.fat_v(ptr, len)));
                    }
                    let ok = if name == "as_bytes" {
                        path.starts_with("core::str::") && self.is_pointee_kind(t0, tk::STR) && self.is_pointee_kind(ret, tk::SLICE)
                    } else {
                        path == "core::str::converts::from_utf8_unchecked"
                            && self.is_pointee_kind(t0, tk::SLICE)
                            && self.is_pointee_kind(ret, tk::STR)
                    };
                    if ok && self.tl(t0)?.l.size == 16 && self.tl(ret)?.l.size == 16 && let (d, Some(m)) = self.ptr_parts(v0, t0)? {
                        return Ok(Some(self.fat_v(d, m)));
                    }
                }
                "to_le" | "from_le" if t0 == ret && path.starts_with("core::num::") => {
                    // All Concorde targets (`aarch64-*`, `x86_64-*`) are little-endian: 0-op identity.
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if vtl.size == rtl.size && vtl.sc == rtl.sc && let Some(ty) = vtl.sc {
                        return Ok(Some(V::Sc(self.sc(v0, ty)?, ty)));
                    }
                }
                "to_be" | "from_be" | "swap_bytes"
                    if t0 == ret
                        && path.starts_with("core::num::")
                        && matches!(self.cx.tkind(t0), tk::INT | tk::UINT)
                        && let Some((ty, _)) = self.cx.tint(t0) =>
                {
                    let s = self.sc(v0, ty)?;
                    return Ok(Some(V::Sc(self.bswap_scalar(s, ty), ty)));
                }
                "from_le_bytes" | "from_ne_bytes" | "from_be_bytes"
                    if path.starts_with("core::num::")
                        && self.cx.tkind(t0) == tk::ARRAY
                        && matches!(self.cx.tkind(ret), tk::INT | tk::UINT | tk::FLOAT) =>
                {
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if vtl.l.size == rtl.l.size && let Some(rty) = rtl.sc {
                        if name != "from_be_bytes" || matches!(self.cx.tkind(ret), tk::INT | tk::UINT) {
                            let p = self.v_place(v0, &vtl);
                            let mut val = self.ld(p, rty);
                            if name == "from_be_bytes" {
                                val = self.bswap_scalar(val, rty);
                            }
                            return Ok(Some(V::Sc(val, rty)));
                        }
                    }
                }
                "to_le_bytes" | "to_ne_bytes" | "to_be_bytes"
                    if path.starts_with("core::num::")
                        && matches!(self.cx.tkind(t0), tk::INT | tk::UINT | tk::FLOAT)
                        && self.cx.tkind(ret) == tk::ARRAY =>
                {
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if vtl.l.size == rtl.l.size && let Some(vty) = vtl.sc {
                        if name != "to_be_bytes" || matches!(self.cx.tkind(t0), tk::INT | tk::UINT) {
                            let mut val = self.sc(v0, vty)?;
                            if name == "to_be_bytes" {
                                val = self.bswap_scalar(val, vty);
                            }
                            let out = self.obj(rtl.size, rtl.align);
                            self.st(out, vty, val);
                            return Ok(Some(self.load_v(out, &rtl)));
                        }
                    }
                }
                "next" | "next_back" if path.starts_with("core::slice::iter::") => {
                    if let Some(v) = self.slice_iter_next_fast(v0, t0, ret, name == "next_back")? {
                        return Ok(Some(v));
                    }
                }
                "iter" | "iter_mut" if path.starts_with("core::slice::") && self.is_pointee_kind(t0, tk::SLICE) => {
                    if let Some(v) = self.slice_iter_new_fast(v0, t0, ret)? {
                        return Ok(Some(v));
                    }
                }
                "len_utf8" if path.starts_with("core::char::") && matches!(self.cx.tkind(t0), tk::CHAR | tk::UINT) => {
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if vtl.l.size == 4 && vtl.sc == Some(TY_I32) && rtl.l.size == 8 && rtl.sc == Some(TY_I64) {
                        let c = self.sc(v0, TY_I32)?;
                        let [k1, k2, k3] = [0x80, 0x800, 0x10000].map(|k| self.konst(TY_I32, k));
                        let [g1, g2, g3] = [k1, k2, k3].map(|k| self.b.cmp_new(OP_ICMP_ULE, TY_I32, k, c));
                        let s12 = self.b.bin_new(OP_ADD, TY_I8, g1, g2);
                        let s123 = self.b.bin_new(OP_ADD, TY_I8, s12, g3);
                        let one = self.konst(TY_I8, 1);
                        let total = self.b.bin_new(OP_ADD, TY_I8, s123, one);
                        return Ok(Some(V::Sc(self.zext64(total, TY_I8), TY_I64)));
                    }
                }
                "metadata"
                    if path == "core::ptr::metadata::metadata"
                        && self.cx.pointee(t0).is_some_and(|p| matches!(self.cx.tkind(p), tk::SLICE | tk::STR)) =>
                {
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if vtl.l.size == 16 && rtl.l.size == 8 && rtl.sc == Some(TY_I64) && let (_, Some(m)) = self.ptr_parts(v0, t0)? {
                        return Ok(Some(V::Sc(m, TY_I64)));
                    }
                }
                "read" if path == "core::ptr::read" => return self.fast_ptr_load(v0, t0, ret, 0),
                "clone"
                    if path.starts_with("core::clone::")
                        && self.cx.pointee(t0) == Some(ret)
                        && matches!(self.cx.tkind(ret), tk::INT | tk::UINT | tk::BOOL | tk::CHAR | tk::FLOAT | tk::PTR_CONST | tk::PTR_MUT) =>
                {
                    return self.fast_ptr_load(v0, t0, ret, 0);
                }
                "into_iter" if t0 == ret && path.starts_with("core::iter::traits::collect::") => {
                    let vtl = self.tl(t0)?;
                    if vtl.size == 0 {
                        return Ok(Some(V::Zst));
                    } else if let Some(ty) = vtl.sc {
                        return Ok(Some(V::Sc(self.sc(v0, ty)?, ty)));
                    } else if vtl.size <= 32 {
                        let p = self.obj(vtl.size, vtl.align);
                        self.store_v(p, v0, &vtl);
                        return Ok(Some(V::Mem(p)));
                    }
                }
                "new" | "into_inner" | "assume_init"
                    if path.starts_with("core::mem::manually_drop::")
                        || path.starts_with("core::pin::")
                        || (matches!(name, "new" | "assume_init") && path.starts_with("core::mem::maybe_uninit::"))
                        || (name == "new" && path.starts_with("core::mem::maybe_dangling::")) =>
                {
                    return self.fast_transparent_id(v0, t0, ret);
                }
                "new"
                    if path.starts_with("core::ptr::non_null::")
                        && self.is_thin_ptr_ty(t0)?
                        && let rtl = self.tl(ret)?
                        && is_thin_ptr(&rtl)
                        && is_niche_some_at_0(&rtl, true) =>
                {
                    return Ok(Some(V::Sc(self.sc(v0, TY_PTR)?, TY_PTR)));
                }
                "likely" | "unlikely"
                    if path.starts_with("core::hint::") && t0 == ret && self.tl(ret)?.sc == Some(TY_I8) =>
                {
                    return Ok(Some(V::Sc(self.sc(v0, TY_I8)?, TY_I8)));
                }
                "wrapping_neg"
                    if t0 == ret
                        && path.starts_with("core::num::")
                        && matches!(self.cx.tkind(ret), tk::INT | tk::UINT)
                        && let Some((ety, _)) = self.cx.tint(ret)
                        && ety != TY_I128 =>
                {
                    let a = self.sc(v0, ety)?;
                    let d = self.tmp(ety);
                    self.b.op(OP_NEG, ety, 0, d, a, 0);
                    return Ok(Some(V::Sc(d, ety)));
                }
                "from" => {
                    if path.starts_with("core::ptr::non_null::") {
                        return self.fast_ptr_id(v0, t0, ret, true);
                    }
                    if (path.starts_with("core::convert::num::") || path.starts_with("core::char::convert::"))
                        && matches!(self.cx.tkind(t0), tk::INT | tk::UINT | tk::BOOL | tk::CHAR)
                        && matches!(self.cx.tkind(ret), tk::INT | tk::UINT)
                        && let (Some((from_ty, signed)), Some((to_ty, _))) = (self.cx.tint(t0), self.cx.tint(ret))
                        && crate::place::tsize(from_ty) <= crate::place::tsize(to_ty)
                        && from_ty != TY_I128
                        && to_ty != TY_I128
                    {
                        let s = self.sc(v0, from_ty)?;
                        return Ok(Some(V::Sc(self.int_conv(s, from_ty, to_ty, signed), to_ty)));
                    }
                }
                "is_some" | "is_none" | "is_ok" | "is_err" => {
                    let ok = (matches!(name, "is_some" | "is_none") && path.starts_with("core::option::"))
                        || (matches!(name, "is_ok" | "is_err") && path.starts_with("core::result::"));
                    if ok && self.is_thin_ptr_ty(t0)? && self.tl(ret)?.sc == Some(TY_I8)
                        && let Some(adt_ty) = self.cx.pointee(t0)
                        && !self.tl(adt_ty)?.l.uninhabited
                    {
                        let p = self.sc(v0, TY_PTR)?;
                        let vi = self.variant_index(ptr_pl(p), adt_ty)?;
                        let z = self.konst(TY_I64, 0);
                        let op = if matches!(name, "is_none" | "is_ok") { OP_ICMP_EQ } else { OP_ICMP_NE };
                        return Ok(Some(V::Sc(self.b.cmp_new(op, TY_I64, vi, z), TY_I8)));
                    }
                }
                "get" if path.starts_with("core::cell::") && self.is_thin_ptr_ty(t0)?
                    && let Some(cell_ty) = self.cx.pointee(t0)
                    && self.cx.tkind(cell_ty) == tk::ADT =>
                {
                    let cd = self.cx.ent(cell_ty)[1];
                    let cpath = self.cx.path_str(cd);
                    if cpath == "core::cell::UnsafeCell" {
                        return self.fast_ptr_id(v0, t0, ret, false);
                    }
                    if cpath == "core::cell::Cell" && !self.cx.needs_drop(ret) && self.tl(cell_ty)?.l.size == self.tl(ret)?.l.size {
                        return self.fast_ptr_load(v0, t0, ret, 32);
                    }
                }
                "unwrap_unchecked" if path.starts_with("core::option::") => {
                    let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if vtl.size == rtl.size && vtl.sc == rtl.sc && is_niche_some_at_0(&vtl, false) && let Some(ty) = vtl.sc {
                        return Ok(Some(V::Sc(self.sc(v0, ty)?, ty)));
                    }
                }
                _ => {}
            }
            return Ok(None);
        }
        if vals.len() == 2 {
            let ((v0, t0), (v1, t1)) = (vals[0], vals[1]);
            let path = self.cx.path_str(def);
            match name {
                "cmp" | "partial_cmp" if t0 == t1 && path.starts_with("core::cmp::") => {
                    let rtl = self.tl(ret)?;
                    if rtl.size == 1 && rtl.sc == Some(TY_I8) && (name == "cmp" || is_niche_some_at_0(&rtl, false))
                        && let Some((ety, signed, derefs)) = self.prim_ref_info(t0)?
                    {
                        let (a, b) = (self.load_prim_ref(v0, ety, derefs)?, self.load_prim_ref(v1, ety, derefs)?);
                        let lt_op = if signed { OP_ICMP_SLT } else { OP_ICMP_ULT };
                        let (gt, lt) = (self.b.cmp_new(lt_op, ety, b, a), self.b.cmp_new(lt_op, ety, a, b));
                        return Ok(Some(V::Sc(self.b.bin_new(OP_SUB, TY_I8, gt, lt), TY_I8)));
                    }
                }
                "eq" | "ne" | "lt" | "le" | "gt" | "ge" if t0 == t1 && path.starts_with("core::cmp::") => {
                    let rtl = self.tl(ret)?;
                    if rtl.size == 1 && rtl.sc == Some(TY_I8) && let Some((ety, signed, derefs)) = self.prim_ref_info(t0)? {
                        let (a, b) = (self.load_prim_ref(v0, ety, derefs)?, self.load_prim_ref(v1, ety, derefs)?);
                        let (op, swap) = match name {
                            "eq" => (OP_ICMP_EQ, false),
                            "ne" => (OP_ICMP_NE, false),
                            "lt" => (if signed { OP_ICMP_SLT } else { OP_ICMP_ULT }, false),
                            "le" => (if signed { OP_ICMP_SLE } else { OP_ICMP_ULE }, false),
                            "gt" => (if signed { OP_ICMP_SLT } else { OP_ICMP_ULT }, true),
                            _ => (if signed { OP_ICMP_SLE } else { OP_ICMP_ULE }, true),
                        };
                        let (lhs, rhs) = if swap { (b, a) } else { (a, b) };
                        return Ok(Some(V::Sc(self.b.cmp_new(op, ety, lhs, rhs), TY_I8)));
                    }
                }
                "min" | "max"
                    if t0 == ret
                        && t1 == ret
                        && path.starts_with("core::cmp::")
                        && matches!(self.cx.tkind(ret), tk::INT | tk::UINT | tk::BOOL | tk::CHAR)
                        && let Some((ety, signed)) = self.cx.tint(ret)
                        && ety != TY_I128 =>
                {
                    let (a, b) = (self.sc(v0, ety)?, self.sc(v1, ety)?);
                    let lt_op = if signed { OP_ICMP_SLT } else { OP_ICMP_ULT };
                    let (l, r) = if name == "min" { (b, a) } else { (a, b) };
                    let take_b = self.b.cmp_new(lt_op, ety, l, r);
                    let ext = self.int_conv(take_b, TY_I8, ety, false);
                    return Ok(Some(V::Sc(self.select_by_bit(ext, b, a, ety, ety), ety)));
                }
                "get" | "get_mut" | "get_unchecked" | "get_unchecked_mut" => {
                    let checked = matches!(name, "get" | "get_mut");
                    let pair = if path.starts_with("core::slice::index::") {
                        Some((vals[1], vals[0]))
                    } else if path.starts_with("core::slice::") {
                        Some((vals[0], vals[1]))
                    } else {
                        None
                    };
                    if let Some((sl, idx)) = pair && let Some(v) = self.slice_get_fast(sl, idx, ret, checked)? {
                        return Ok(Some(v));
                    }
                }
                "replace"
                    if t1 == ret
                        && !self.cx.needs_drop(ret)
                        && (path == "core::mem::replace"
                            || path == "core::ptr::replace"
                            || (path.starts_with("core::cell::") && self.is_cell_ref(t0, ret)?))
                        && self.is_thin_ptr_ty(t0)? =>
                {
                    let rtl = self.tl(ret)?;
                    if rtl.l.size == 0 {
                        return Ok(Some(V::Zst));
                    }
                    let pl = ptr_pl(self.sc(v0, TY_PTR)?);
                    if let Some(rty) = rtl.sc && rty != TY_I128 {
                        let new_v = self.sc(v1, rty)?;
                        let old = self.ld(pl, rty);
                        self.st(pl, rty, new_v);
                        return Ok(Some(V::Sc(old, rty)));
                    } else if rtl.sc.is_none() && rtl.l.size <= 32 {
                        let old_obj = self.obj(rtl.size, rtl.align);
                        self.copy(old_obj, pl, rtl.size);
                        self.store_v(pl, v1, &rtl);
                        return Ok(Some(V::Mem(old_obj)));
                    }
                }
                "set" if path.starts_with("core::cell::") && !self.cx.needs_drop(t1) && self.is_cell_ref(t0, t1)? => {
                    return self.fast_ptr_store(v0, t0, v1, t1, ret, 32);
                }
                "write" if path == "core::ptr::write" && !self.cx.needs_drop(t1) => {
                    return self.fast_ptr_store(v0, t0, v1, t1, ret, 16);
                }
                "unwrap_or" if path.starts_with("core::option::") && t1 == ret && !self.cx.needs_drop(ret) => {
                    let (v0tl, rtl) = (self.tl(t0)?, self.tl(ret)?);
                    if matches!(&v0tl.l.variants, Variants::Multiple { .. })
                        && v0tl.l.size <= 16
                        && !v0tl.l.uninhabited
                        && let Some(rty) = rtl.sc
                        && matches!(rty, TY_I8..=TY_I64 | TY_PTR)
                    {
                        let p = self.v_place(v0, &v0tl);
                        let vi = self.variant_index(p, t0)?;
                        let some_pl = self.field_pl(p, t0, 1, 0)?;
                        let some_v = self.ld(some_pl, rty);
                        let def_v = self.sc(v1, rty)?;
                        let op_ty = if rty == TY_PTR { TY_I64 } else { rty };
                        let vi_r = self.int_conv(vi, TY_I64, op_ty, false);
                        return Ok(Some(V::Sc(self.select_by_bit(vi_r, some_v, def_v, op_ty, rty), rty)));
                    }
                }
                "swap" if t0 == t1 && path == "core::mem::swap"
                    && self.tl(ret)?.l.size == 0
                    && self.is_thin_ptr_ty(t0)?
                    && let Some(elem) = self.cx.pointee(t0)
                    && !self.cx.needs_drop(elem) =>
                {
                    let etl = self.tl(elem)?;
                    if etl.l.size == 0 {
                        return Ok(Some(V::Zst));
                    }
                    if let Some(ety) = etl.sc && ety != TY_I128 {
                        let (pla, plb) = (ptr_pl(self.sc(v0, TY_PTR)?), ptr_pl(self.sc(v1, TY_PTR)?));
                        let (va, vb) = (self.ld(pla, ety), self.ld(plb, ety));
                        self.st(pla, ety, vb);
                        self.st(plb, ety, va);
                        return Ok(Some(V::Zst));
                    }
                }
                "from_raw_parts" | "from_raw_parts_mut" | "slice_from_raw_parts" | "slice_from_raw_parts_mut"
                    if (path.starts_with("core::slice::raw::") || path.starts_with("core::ptr::"))
                        && self.is_pointee_kind(ret, tk::SLICE) =>
                {
                    let (v1tl, rtl) = (self.tl(t1)?, self.tl(ret)?);
                    if self.is_thin_ptr_ty(t0)? && v1tl.l.size == 8 && v1tl.sc == Some(TY_I64) && rtl.l.size == 16 {
                        let (p, l) = (self.sc(v0, TY_PTR)?, self.sc(v1, TY_I64)?);
                        return Ok(Some(self.fat_v(p, l)));
                    }
                }
                "add" | "sub" | "byte_add" | "byte_sub"
                    if (path.starts_with("core::ptr::const_ptr::")
                        || path.starts_with("core::ptr::mut_ptr::")
                        || path.starts_with("core::ptr::non_null::"))
                        && self.is_thin_ptr_ty(t0)?
                        && self.is_thin_ptr_ty(ret)?
                        && self.tl(t1)?.sc == Some(TY_I64) =>
                {
                    if let Some(v) = self.ptr_arith_fast(name, v0, t0, v1)? {
                        return Ok(Some(v));
                    }
                }
                "wrapping_add" | "wrapping_sub" | "wrapping_mul"
                    if t0 == ret
                        && t1 == ret
                        && path.starts_with("core::num::")
                        && matches!(self.cx.tkind(ret), tk::INT | tk::UINT)
                        && let Some((ety, _)) = self.cx.tint(ret)
                        && ety != TY_I128 =>
                {
                    let (a, b) = (self.sc(v0, ety)?, self.sc(v1, ety)?);
                    let op = match name {
                        "wrapping_add" => OP_ADD,
                        "wrapping_sub" => OP_SUB,
                        _ => OP_MUL,
                    };
                    return Ok(Some(V::Sc(self.b.bin_new(op, ety, a, b), ety)));
                }
                "push" if self.tb.def != def && (path.starts_with("alloc::vec::") || path.starts_with("alloc::string::")) => {
                    if let Some(v) = self.vec_or_string_push_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                }
                "extend_from_slice" | "push_str"
                    if self.tb.def != def && (path.starts_with("alloc::vec::") || path.starts_with("alloc::string::")) =>
                {
                    if let Some(v) = self.vec_or_string_extend_bytes_fast(def, args, vals, ret)? {
                        return Ok(Some(v));
                    }
                }
                _ => {}
            }
        }
        Ok(None)
    }

    fn is_pointee_kind(&mut self, ty: u32, kind: u32) -> bool {
        self.cx.pointee(ty).is_some_and(|p| self.cx.tkind(p) == kind)
    }

    fn is_thin_ptr_ty(&mut self, ty: u32) -> R<bool> {
        let tl = self.tl(ty)?;
        Ok(is_thin_ptr(&tl))
    }

    fn fast_ptr_id(&mut self, v: V, t0: u32, ret: u32, allow_fat: bool) -> R<Option<V>> {
        let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
        if is_thin_ptr(&vtl) && is_thin_ptr(&rtl) {
            return Ok(Some(V::Sc(self.sc(v, TY_PTR)?, TY_PTR)));
        }
        if allow_fat && vtl.l.size == 16 && rtl.l.size == 16 && self.cx.is_fat(t0) {
            if let (d, Some(m)) = self.ptr_parts(v, t0)? {
                return Ok(Some(self.fat_v(d, m)));
            }
        }
        Ok(None)
    }

    fn fast_ptr_load(&mut self, v: V, t0: u32, ret: u32, max_copy: u64) -> R<Option<V>> {
        if !self.is_thin_ptr_ty(t0)? {
            return Ok(None);
        }
        let rtl = self.tl(ret)?;
        if rtl.l.size == 0 {
            return Ok(Some(V::Zst));
        }
        if let Some(rty) = rtl.sc {
            if rty != TY_I128 {
                let p = self.sc(v, TY_PTR)?;
                return Ok(Some(V::Sc(self.ld(ptr_pl(p), rty), rty)));
            }
        } else if max_copy > 0 && rtl.l.size <= max_copy {
            let p = self.sc(v, TY_PTR)?;
            let dst = self.obj(rtl.size, rtl.align);
            self.copy(dst, ptr_pl(p), rtl.size);
            return Ok(Some(V::Mem(dst)));
        }
        Ok(None)
    }

    fn fast_ptr_store(&mut self, vp: V, tp: u32, vv: V, tv: u32, ret: u32, max_copy: u64) -> R<Option<V>> {
        if self.tl(ret)?.l.size != 0 || !self.is_thin_ptr_ty(tp)? {
            return Ok(None);
        }
        let vtl = self.tl(tv)?;
        if vtl.l.size == 0 {
            return Ok(Some(V::Zst));
        }
        if let Some(vty) = vtl.sc {
            if vty != TY_I128 {
                let p = self.sc(vp, TY_PTR)?;
                let val = self.sc(vv, vty)?;
                self.st(ptr_pl(p), vty, val);
                return Ok(Some(V::Zst));
            }
        } else if vtl.l.size <= max_copy {
            let p = self.sc(vp, TY_PTR)?;
            self.store_v(ptr_pl(p), vv, &vtl);
            return Ok(Some(V::Zst));
        }
        Ok(None)
    }

    /// Branchless `if bit64 != 0 { ptr } else { null }` via `ptr & -bit64`.
    fn mask_ptr_by_bit64(&mut self, ptr: Slot, bit64: Slot) -> Slot {
        let mask = self.tmp(TY_I64);
        self.b.op(OP_NEG, TY_I64, 0, mask, bit64, 0);
        let out = self.tmp(TY_PTR);
        self.b.bin(OP_AND, TY_I64, out, ptr, mask);
        out
    }

    /// Branchless `if bit != 0 { when_true } else { when_false }` via `when_false ^ ((when_true ^ when_false) & -bit)`.
    fn select_by_bit(&mut self, bit: Slot, when_true: Slot, when_false: Slot, op_ty: u8, out_ty: u8) -> Slot {
        let mask = self.tmp(op_ty);
        self.b.op(OP_NEG, op_ty, 0, mask, bit, 0);
        let diff = self.tmp(op_ty);
        self.b.bin(OP_XOR, op_ty, diff, when_true, when_false);
        let masked = self.tmp(op_ty);
        self.b.bin(OP_AND, op_ty, masked, diff, mask);
        let out = self.tmp(out_ty);
        self.b.bin(OP_XOR, op_ty, out, when_false, masked);
        out
    }

    fn is_cell_ref(&mut self, ref_ty: u32, elem_ty: u32) -> R<bool> {
        let Some(cell_ty) = self.cx.pointee(ref_ty) else { return Ok(false) };
        if self.cx.tkind(cell_ty) != tk::ADT {
            return Ok(false);
        }
        let cd = self.cx.ent(cell_ty)[1];
        if self.cx.path_str(cd) != "core::cell::Cell" {
            return Ok(false);
        }
        Ok(self.tl(cell_ty)?.l.size == self.tl(elem_ty)?.l.size)
    }

    fn fast_transparent_id(&mut self, v: V, t0: u32, ret: u32) -> R<Option<V>> {
        let (vtl, rtl) = (self.tl(t0)?, self.tl(ret)?);
        if vtl.l.size != rtl.l.size {
            return Ok(None);
        }
        if vtl.size == 0 {
            return Ok(Some(V::Zst));
        }
        match (vtl.sc, rtl.sc) {
            (Some(vty), Some(rty))
                if vty == rty || (matches!(vty, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64)) =>
            {
                return Ok(Some(V::Sc(self.sc(v, vty)?, rty)));
            }
            (Some(vty), None) if vtl.size <= 32 => {
                let s = self.sc(v, vty)?;
                let dst = self.obj(rtl.size, rtl.align.max(vtl.align));
                self.st(dst, vty, s);
                return Ok(Some(V::Mem(dst)));
            }
            (None, Some(rty)) if vtl.size <= 32 => {
                let p = self.v_place(v, &vtl);
                return Ok(Some(V::Sc(self.ld(p, rty), rty)));
            }
            (None, None) if vtl.size <= 32 => {
                let dst = self.obj(rtl.size, rtl.align.max(vtl.align));
                self.store_v(dst, v, &vtl);
                return Ok(Some(V::Mem(dst)));
            }
            _ => {}
        }
        Ok(None)
    }

    /// Branchless scalar byte-swap for `TY_I8..=TY_I128`.
    pub(crate) fn bswap_scalar(&mut self, x: Slot, ty: u8) -> Slot {
        match ty {
            TY_I8 => x,
            TY_I16 => {
                let k8 = self.konst(TY_I16, 8);
                let hi = self.b.bin_new(OP_LSHR, TY_I16, x, k8);
                let lo = self.b.bin_new(OP_SHL, TY_I16, x, k8);
                self.b.bin_new(OP_OR, TY_I16, hi, lo)
            }
            TY_I32 => {
                let m = self.konst(TY_I32, 0x00FF_00FF);
                let k8 = self.konst(TY_I32, 8);
                let k16 = self.konst(TY_I32, 16);
                let a = self.b.bin_new(OP_AND, TY_I32, x, m);
                let a = self.b.bin_new(OP_SHL, TY_I32, a, k8);
                let b = self.b.bin_new(OP_LSHR, TY_I32, x, k8);
                let b = self.b.bin_new(OP_AND, TY_I32, b, m);
                let t = self.b.bin_new(OP_OR, TY_I32, a, b);
                let hi = self.b.bin_new(OP_LSHR, TY_I32, t, k16);
                let lo = self.b.bin_new(OP_SHL, TY_I32, t, k16);
                self.b.bin_new(OP_OR, TY_I32, hi, lo)
            }
            TY_I64 => {
                let m8 = self.konst(TY_I64, 0x00FF_00FF_00FF_00FF);
                let m16 = self.konst(TY_I64, 0x0000_FFFF_0000_FFFF);
                let k8 = self.konst(TY_I64, 8);
                let k16 = self.konst(TY_I64, 16);
                let k32 = self.konst(TY_I64, 32);
                let a = self.b.bin_new(OP_AND, TY_I64, x, m8);
                let a = self.b.bin_new(OP_SHL, TY_I64, a, k8);
                let b = self.b.bin_new(OP_LSHR, TY_I64, x, k8);
                let b = self.b.bin_new(OP_AND, TY_I64, b, m8);
                let t = self.b.bin_new(OP_OR, TY_I64, a, b);
                let a = self.b.bin_new(OP_AND, TY_I64, t, m16);
                let a = self.b.bin_new(OP_SHL, TY_I64, a, k16);
                let b = self.b.bin_new(OP_LSHR, TY_I64, t, k16);
                let b = self.b.bin_new(OP_AND, TY_I64, b, m16);
                let t = self.b.bin_new(OP_OR, TY_I64, a, b);
                let hi = self.b.bin_new(OP_LSHR, TY_I64, t, k32);
                let lo = self.b.bin_new(OP_SHL, TY_I64, t, k32);
                self.b.bin_new(OP_OR, TY_I64, hi, lo)
            }
            TY_I128 => {
                let lo = self.ld(Pl { b: Base::Fr(x), off: 0, meta: None }, TY_I64);
                let hi = self.ld(Pl { b: Base::Fr(x), off: 8, meta: None }, TY_I64);
                let slo = self.bswap_scalar(lo, TY_I64);
                let shi = self.bswap_scalar(hi, TY_I64);
                let d = self.tmp(TY_I128);
                self.st(Pl { b: Base::Fr(d), off: 0, meta: None }, TY_I64, shi);
                self.st(Pl { b: Base::Fr(d), off: 8, meta: None }, TY_I64, slo);
                d
            }
            _ => x,
        }
    }

    /// `Pin::<&T>::as_ref(&self) -> Pin<&T>` / `Pin::<&mut T>::as_mut(&mut self) -> Pin<&mut T>` (thin or fat):
    /// fires ONLY when the inner `Ptr` is directly `&U`/`&mut U` matching `ret`'s inner pointee `U` (never `Box`/`Rc`).
    fn pin_as_ref_mut_fast(&mut self, v0: V, t0: u32, ret: u32) -> R<Option<V>> {
        if !self.is_thin_ptr_ty(t0)? {
            return Ok(None);
        }
        let Some(pin_ty) = self.cx.pointee(t0) else { return Ok(None) };
        if self.cx.tkind(pin_ty) != tk::ADT || self.cx.tkind(ret) != tk::ADT {
            return Ok(None);
        }
        let pe = self.cx.ent(pin_ty);
        let re = self.cx.ent(ret);
        if self.cx.path_str(pe[1]) != "core::pin::Pin" || self.cx.path_str(re[1]) != "core::pin::Pin" {
            return Ok(None);
        }
        let (pargs, rargs) = (self.cx.list(pe[2]), self.cx.list(re[2]));
        let (Some(&ptr_ty), Some(&rptr_ty)) = (pargs.first(), rargs.first()) else { return Ok(None) };
        if !matches!(self.cx.tkind(ptr_ty), tk::REF | tk::REF_MUT)
            || !matches!(self.cx.tkind(rptr_ty), tk::REF | tk::REF_MUT)
            || self.cx.pointee(ptr_ty) != self.cx.pointee(rptr_ty)
        {
            return Ok(None);
        }
        if self.tl(pin_ty)?.l.size != self.tl(ret)?.l.size {
            return Ok(None);
        }
        self.fast_ptr_load(v0, t0, ret, 16)
    }

    /// Direct thin-pointer arithmetic for `ptr::{add, sub, byte_add, byte_sub}` and `NonNull::{add, sub, byte_add, byte_sub}`.
    fn ptr_arith_fast(&mut self, name: &str, v0: V, t0: u32, v1: V) -> R<Option<V>> {
        let p = self.sc(v0, TY_PTR)?;
        let cnt = self.sc(v1, TY_I64)?;
        if matches!(name, "byte_add" | "byte_sub") {
            let d = self.tmp(TY_PTR);
            self.b.bin(if name == "byte_add" { OP_ADD } else { OP_SUB }, TY_I64, d, p, cnt);
            return Ok(Some(V::Sc(d, TY_PTR)));
        }
        let elem_ty = match self.cx.pointee(t0) {
            Some(pt) => pt,
            None if self.cx.tkind(t0) == tk::ADT => {
                let e = self.cx.ent(t0);
                if self.cx.path_str(e[1]) != "core::ptr::non_null::NonNull" {
                    return Ok(None);
                }
                let Some(&et) = self.cx.list(e[2]).first() else { return Ok(None) };
                et
            }
            None => return Ok(None),
        };
        let etl = self.tl(elem_ty)?;
        if etl.l.size > u32::MAX as u64 {
            return Ok(None);
        }
        let esz = etl.l.size as u32;
        if esz == 0 {
            return Ok(Some(V::Sc(p, TY_PTR)));
        }
        if name == "add" {
            return Ok(Some(V::Sc(self.scaled_ptr(p, cnt, esz), TY_PTR)));
        }
        let bytes = if esz == 1 {
            cnt
        } else {
            let k = self.konst(TY_I64, esz as u64);
            self.b.bin_new(OP_MUL, TY_I64, cnt, k)
        };
        let d = self.tmp(TY_PTR);
        self.b.bin(OP_SUB, TY_I64, d, p, bytes);
        Ok(Some(V::Sc(d, TY_PTR)))
    }

    /// Dynamically verifies `core::slice::iter::{Iter, IterMut}`'s `(ptr, end_or_len, _marker)` layout from `AdtTable`,
    /// returning `(ptr_off, end_off, elem_ty, elem_sz)` strictly for non-ZST `T` (`elem_sz > 0`).
    fn slice_iter_layout(&mut self, iter_ty: u32) -> R<Option<(u32, u32, u32, u32)>> {
        if self.cx.tkind(iter_ty) != tk::ADT {
            return Ok(None);
        }
        let id = self.cx.ent(iter_ty)[1];
        let ipath = self.cx.path_str(id);
        if !matches!(ipath, "core::slice::iter::Iter" | "core::slice::iter::IterMut") {
            return Ok(None);
        }
        let iter_tl = self.tl(iter_ty)?;
        if iter_tl.l.size != 16 {
            return Ok(None);
        }
        let ftys = self.field_tys(iter_ty, 0)?;
        if ftys.len() != 3 {
            return Ok(None);
        }
        let (f0, f1, f2) = (self.tl(ftys[0])?, self.tl(ftys[1])?, self.tl(ftys[2])?);
        if !is_thin_ptr(&f0) || !is_thin_ptr(&f1) || f2.l.size != 0 {
            return Ok(None);
        }
        let Some(elem_ty) = self.cx.pointee(ftys[1]) else { return Ok(None) };
        let etl = self.tl(elem_ty)?;
        if etl.l.size == 0 || etl.l.size > u32::MAX as u64 {
            return Ok(None);
        }
        let ptr_off = self.field_off(&iter_tl, 0, 0)?;
        let end_off = self.field_off(&iter_tl, 0, 1)?;
        Ok(Some((ptr_off, end_off, elem_ty, etl.l.size as u32)))
    }

    /// 0-block branchless `<core::slice::Iter<'_, T> as Iterator>::next` / `next_back` (and `IterMut`) for non-ZST `T`.
    fn slice_iter_next_fast(&mut self, v0: V, t0: u32, ret: u32, back: bool) -> R<Option<V>> {
        if !self.is_thin_ptr_ty(t0)? {
            return Ok(None);
        }
        let Some(iter_ty) = self.cx.pointee(t0) else { return Ok(None) };
        let Some((ptr_off, end_off, _elem_ty, elem_sz)) = self.slice_iter_layout(iter_ty)? else { return Ok(None) };
        let rtl = self.tl(ret)?;
        if !is_thin_ptr(&rtl) || !is_niche_some_at_0(&rtl, true) {
            return Ok(None);
        }
        let sp = self.sc(v0, TY_PTR)?;
        let cur = self.ld(Pl { b: Base::Ptr(sp), off: ptr_off, meta: None }, TY_PTR);
        let end = self.ld(Pl { b: Base::Ptr(sp), off: end_off, meta: None }, TY_PTR);
        let has_more = self.b.cmp_new(OP_ICMP_NE, TY_I64, cur, end);
        let has64 = self.zext64(has_more, TY_I8);
        let out_ptr = if back {
            let step = if elem_sz == 1 {
                has64
            } else {
                let k = self.konst(TY_I64, elem_sz as u64);
                self.b.bin_new(OP_MUL, TY_I64, has64, k)
            };
            let prev_p = self.tmp(TY_PTR);
            self.b.bin(OP_SUB, TY_I64, prev_p, end, step);
            self.st(Pl { b: Base::Ptr(sp), off: end_off, meta: None }, TY_PTR, prev_p);
            prev_p
        } else {
            let next_p = self.scaled_ptr(cur, has64, elem_sz);
            self.st(Pl { b: Base::Ptr(sp), off: ptr_off, meta: None }, TY_PTR, next_p);
            cur
        };
        Ok(Some(V::Sc(self.mask_ptr_by_bit64(out_ptr, has64), TY_PTR)))
    }

    /// Direct `<[T]>::iter` / `iter_mut` construction for non-ZST `T` (`Iter { ptr: base, end: base + len * elem_sz }`).
    fn slice_iter_new_fast(&mut self, v0: V, t0: u32, ret: u32) -> R<Option<V>> {
        if self.tl(t0)?.l.size != 16 {
            return Ok(None);
        }
        let Some(sl_ty) = self.cx.pointee(t0) else { return Ok(None) };
        let Some((ptr_off, end_off, elem_ty, elem_sz)) = self.slice_iter_layout(ret)? else { return Ok(None) };
        if self.cx.ent(sl_ty)[1] != elem_ty {
            return Ok(None);
        }
        let (base, Some(len)) = self.ptr_parts(v0, t0)? else { return Ok(None) };
        let end = self.scaled_ptr(base, len, elem_sz);
        let rtl = self.tl(ret)?;
        let out = self.obj(rtl.size, rtl.align);
        self.st(out.at(ptr_off), TY_PTR, base);
        self.st(out.at(end_off), TY_PTR, end);
        Ok(Some(V::Mem(out)))
    }

    /// Dynamically reads `(ptr, cap, len)` byte offsets of `alloc::vec::Vec<T, A>` from `AdtTable` (zero hardcoded offsets).
    fn vec_layout_offsets(&mut self, vec_ty: u32) -> R<Option<VecOffs>> {
        if self.cx.tkind(vec_ty) != tk::ADT {
            return Ok(None);
        }
        let ve = self.cx.ent(vec_ty);
        if self.cx.path_str(ve[1]) != "alloc::vec::Vec" {
            return Ok(None);
        }
        let Some(&elem_ty) = self.cx.list(ve[2]).first() else { return Ok(None) };
        let ftys = self.field_tys(vec_ty, 0)?;
        if ftys.len() != 2 || self.cx.tkind(ftys[1]) != tk::UINT || self.tl(ftys[1])?.l.size != 8 {
            return Ok(None);
        }
        let vec_tl = self.tl(vec_ty)?;
        let buf_off = self.field_off(&vec_tl, 0, 0)?;
        let len_off = self.field_off(&vec_tl, 0, 1)?;
        let buf_ty = ftys[0];
        if self.cx.tkind(buf_ty) != tk::ADT {
            return Ok(None);
        }
        let buf_def = self.cx.ent(buf_ty)[1];
        if self.cx.path_str(buf_def) != "alloc::raw_vec::RawVec" {
            return Ok(None);
        }
        let rftys = self.field_tys(buf_ty, 0)?;
        let Some(&inner_ty) = rftys.first() else { return Ok(None) };
        let buf_tl = self.tl(buf_ty)?;
        let inner_off = self.field_off(&buf_tl, 0, 0)?;
        if self.cx.tkind(inner_ty) != tk::ADT {
            return Ok(None);
        }
        let inner_def = self.cx.ent(inner_ty)[1];
        if self.cx.path_str(inner_def) != "alloc::raw_vec::RawVecInner" {
            return Ok(None);
        }
        let iftys = self.field_tys(inner_ty, 0)?;
        if iftys.len() < 2 {
            return Ok(None);
        }
        let (ptl, ctl) = (self.tl(iftys[0])?, self.tl(iftys[1])?);
        if !is_thin_ptr(&ptl) || ctl.l.size != 8 || ctl.sc != Some(TY_I64) {
            return Ok(None);
        }
        let inner_tl = self.tl(inner_ty)?;
        let raw_ptr_off = self.field_off(&inner_tl, 0, 0)?;
        let raw_cap_off = self.field_off(&inner_tl, 0, 1)?;
        let elem_sz = self.tl(elem_ty)?.l.size;
        Ok(Some(VecOffs {
            ptr_off: buf_off + inner_off + raw_ptr_off,
            cap_off: buf_off + inner_off + raw_cap_off,
            len_off,
            elem_ty,
            elem_sz,
        }))
    }

    /// Resolves `(base_off, VecOffs)` for `&Vec<T, A>`, `&mut Vec<T, A>`, `&String`, or `&mut String`.
    fn vec_or_string_offs(&mut self, ref_ty: u32) -> R<Option<(u32, VecOffs)>> {
        let Some(pt) = self.cx.pointee(ref_ty) else { return Ok(None) };
        if self.cx.tkind(pt) != tk::ADT {
            return Ok(None);
        }
        let pt_def = self.cx.ent(pt)[1];
        match self.cx.path_str(pt_def) {
            "alloc::vec::Vec" => Ok(self.vec_layout_offsets(pt)?.map(|o| (0, o))),
            "alloc::string::String" => {
                let ftys = self.field_tys(pt, 0)?;
                if ftys.len() != 1 {
                    return Ok(None);
                }
                let str_tl = self.tl(pt)?;
                let vec_off = self.field_off(&str_tl, 0, 0)?;
                let Some(offs) = self.vec_layout_offsets(ftys[0])? else { return Ok(None) };
                Ok((offs.elem_sz == 1).then_some((vec_off, offs)))
            }
            _ => Ok(None),
        }
    }

    /// Direct slow-path call to the real resolved item `def<args>` (preserving `#[track_caller]` and `nounwind`).
    fn emit_direct_item_call(&mut self, def: u32, args: &[u32], vals: &[(V, u32)], ret: u32) -> R<V> {
        let mut call_vals = vals.to_vec();
        if self.cx.track_caller(def) {
            let loc = self.caller_arg()?;
            call_vals.push((V::Sc(loc, TY_PTR), self.cx.loc_ref_ty()?));
        }
        let f = self.cx.func_id(self.b.m, Key::item(def, args.to_vec()));
        self.callee_nounwind = self.unwinds && self.cx.cannot_unwind(def);
        self.emit_call(crate::call::Target::Direct(f), &call_vals, ret)
    }

    /// Inline fast path for `Vec::<T>::push` (`!needs_drop`, non-ZST `size <= 16`) and ASCII `String::push`,
    /// falling back to the real `def` on reallocation / non-ASCII so growth, OOM, and panic frames stay exact.
    fn vec_or_string_push_fast(&mut self, def: u32, args: &[u32], vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let ((v0, t0), (v1, t1)) = (vals[0], vals[1]);
        if self.tl(ret)?.l.size != 0 || !self.is_thin_ptr_ty(t0)? {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        let is_string_char = self.cx.tkind(t1) == tk::CHAR
            && offs.elem_sz == 1
            && self.cx.pointee(t0).is_some_and(|p| {
                let d = self.cx.ent(p)[1];
                self.cx.path_str(d) == "alloc::string::String"
            });
        if !is_string_char
            && (t1 != offs.elem_ty
                || offs.elem_sz == 0
                || offs.elem_sz > 16
                || self.cx.needs_drop(offs.elem_ty))
        {
            return Ok(None);
        }
        let vp = self.sc(v0, TY_PTR)?;
        let len = self.ld(Pl { b: Base::Ptr(vp), off: base_off + offs.len_off, meta: None }, TY_I64);
        let cap = self.ld(Pl { b: Base::Ptr(vp), off: base_off + offs.cap_off, meta: None }, TY_I64);
        let (slow, done) = (self.b.new_block(), self.b.new_block());
        if is_string_char {
            let c = self.sc(v1, TY_I32)?;
            let lim = self.konst(TY_I32, 0x80);
            self.b.jmp_cmp(OP_JMP_ULE, TY_I32, lim, c, slow);
            self.b.jmp_cmp(OP_JMP_ULE, TY_I64, cap, len, slow);
            let ptr = self.ld(Pl { b: Base::Ptr(vp), off: base_off + offs.ptr_off, meta: None }, TY_PTR);
            let dst = self.scaled_ptr(ptr, len, 1);
            let c8 = self.int_conv(c, TY_I32, TY_I8, false);
            self.st(ptr_pl(dst), TY_I8, c8);
        } else {
            let etl = self.tl(offs.elem_ty)?;
            self.b.jmp_cmp(OP_JMP_ULE, TY_I64, cap, len, slow);
            let ptr = self.ld(Pl { b: Base::Ptr(vp), off: base_off + offs.ptr_off, meta: None }, TY_PTR);
            let dst = self.scaled_ptr(ptr, len, offs.elem_sz as u32);
            self.store_v(ptr_pl(dst), v1, &etl);
        }
        let new_len = self.tmp(TY_I64);
        self.b.imm(OP_ADDI, TY_I64, new_len, len, 1);
        self.st(Pl { b: Base::Ptr(vp), off: base_off + offs.len_off, meta: None }, TY_I64, new_len);
        self.goto(done);
        self.b.place(slow);
        let _ = self.emit_direct_item_call(def, args, vals, ret)?;
        self.goto(done);
        self.b.place(done);
        Ok(Some(V::Zst))
    }

    /// Inline fast path for `Vec::<u8>::extend_from_slice` and `String::push_str` when `cap - len >= slice.len()`.
    fn vec_or_string_extend_bytes_fast(&mut self, def: u32, args: &[u32], vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let ((v0, t0), (v1, t1)) = (vals[0], vals[1]);
        if self.tl(ret)?.l.size != 0 || !self.is_thin_ptr_ty(t0)? || self.tl(t1)?.l.size != 16 {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(t0)? else { return Ok(None) };
        if offs.elem_sz != 1 || self.cx.tkind(offs.elem_ty) != tk::UINT {
            return Ok(None);
        }
        let Some(p1) = self.cx.pointee(t1) else { return Ok(None) };
        match self.cx.tkind(p1) {
            tk::STR => {}
            tk::SLICE if self.cx.ent(p1)[1] == offs.elem_ty => {}
            _ => return Ok(None),
        }
        let (src, Some(add_len)) = self.ptr_parts(v1, t1)? else { return Ok(None) };
        let vp = self.sc(v0, TY_PTR)?;
        let len = self.ld(Pl { b: Base::Ptr(vp), off: base_off + offs.len_off, meta: None }, TY_I64);
        let cap = self.ld(Pl { b: Base::Ptr(vp), off: base_off + offs.cap_off, meta: None }, TY_I64);
        let avail = self.b.bin_new(OP_SUB, TY_I64, cap, len);
        let (slow, done) = (self.b.new_block(), self.b.new_block());
        self.b.jmp_cmp(OP_JMP_ULT, TY_I64, avail, add_len, slow);
        let zero = self.konst(TY_I64, 0);
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, add_len, zero, done);
        let ptr = self.ld(Pl { b: Base::Ptr(vp), off: base_off + offs.ptr_off, meta: None }, TY_PTR);
        let dst = self.tmp(TY_PTR);
        self.b.bin(OP_ADD, TY_I64, dst, ptr, len);
        let imp = self.import_c("memcpy");
        self.b.call_ext(imp, &[(TY_PTR, dst), (TY_PTR, src), (TY_I64, add_len)], None);
        let new_len = self.b.bin_new(OP_ADD, TY_I64, len, add_len);
        self.st(Pl { b: Base::Ptr(vp), off: base_off + offs.len_off, meta: None }, TY_I64, new_len);
        self.goto(done);
        self.b.place(slow);
        let _ = self.emit_direct_item_call(def, args, vals, ret)?;
        self.goto(done);
        self.b.place(done);
        Ok(Some(V::Zst))
    }

    fn vec_len_fast(&mut self, v: V, ty: u32) -> R<Option<Slot>> {
        if !self.is_thin_ptr_ty(ty)? {
            return Ok(None);
        }
        let Some((base_off, offs)) = self.vec_or_string_offs(ty)? else { return Ok(None) };
        let p = self.sc(v, TY_PTR)?;
        Ok(Some(self.ld(Pl { b: Base::Ptr(p), off: base_off + offs.len_off, meta: None }, TY_I64)))
    }

    fn slice_get_fast(&mut self, slice: (V, u32), index: (V, u32), ret: u32, checked: bool) -> R<Option<V>> {
        let Some(sl_ty) = self.cx.pointee(slice.1) else { return Ok(None) };
        if self.cx.tkind(sl_ty) != tk::SLICE || self.tl(slice.1)?.l.size != 16 {
            return Ok(None);
        }
        let elem_ty = self.cx.ent(sl_ty)[1];
        let etl = self.tl(elem_ty)?;
        if etl.l.size > u32::MAX as u64 {
            return Ok(None);
        }
        let (idx_tl, rtl) = (self.tl(index.1)?, self.tl(ret)?);
        if checked && !is_niche_some_at_0(&rtl, true) {
            return Ok(None);
        }
        let elem_sz = etl.l.size as u32;
        if self.cx.tkind(index.1) == tk::UINT && idx_tl.l.size == 8 && idx_tl.sc == Some(TY_I64) && is_thin_ptr(&rtl) {
            let (base, len_opt) = self.ptr_parts(slice.0, slice.1)?;
            if checked {
                let Some(len) = len_opt else { return Ok(None) };
                let idx = self.sc(index.0, TY_I64)?;
                let in_b = self.b.cmp_new(OP_ICMP_ULT, TY_I64, idx, len);
                let elem_ptr = if elem_sz == 0 { base } else { self.scaled_ptr(base, idx, elem_sz) };
                let in64 = self.zext64(in_b, TY_I8);
                return Ok(Some(V::Sc(self.mask_ptr_by_bit64(elem_ptr, in64), TY_PTR)));
            }
            if elem_sz == 0 {
                return Ok(Some(V::Sc(base, TY_PTR)));
            }
            let idx = self.sc(index.0, TY_I64)?;
            return Ok(Some(V::Sc(self.scaled_ptr(base, idx, elem_sz), TY_PTR)));
        }
        let range_ret_ok = rtl.l.size == 16
            && if checked {
                matches!(&rtl.l.fields, FieldsShape::Arbitrary { offsets, .. } if offsets.first() == Some(&0))
            } else {
                self.cx.pointee(ret) == Some(sl_ty)
            };
        if self.cx.tkind(index.1) != tk::ADT || !range_ret_ok {
            return Ok(None);
        }
        let idx_e = self.cx.ent(index.1);
        let adt_path = self.cx.path_str(idx_e[1]);
        match adt_path {
            "core::ops::range::Range" if idx_tl.l.size == 16 => {
                let aargs = self.cx.list(idx_e[2]);
                let idx_ok = aargs.len() == 1
                    && self.cx.tkind(aargs[0]) == tk::UINT
                    && self.tl(aargs[0]).is_ok_and(|tl| tl.l.size == 8);
                if !idx_ok {
                    return Ok(None);
                }
                let FieldsShape::Arbitrary { offsets, .. } = &idx_tl.l.fields else { return Ok(None) };
                if offsets.len() != 2 {
                    return Ok(None);
                }
                let (o0, o1) = (offsets[0] as u32, offsets[1] as u32);
                let (base, len_opt) = self.ptr_parts(slice.0, slice.1)?;
                if checked && len_opt.is_none() {
                    return Ok(None);
                }
                let rp = self.v_place(index.0, &idx_tl);
                let start = self.ld(Pl { b: rp.b, off: rp.off + o0, meta: None }, TY_I64);
                let end = self.ld(Pl { b: rp.b, off: rp.off + o1, meta: None }, TY_I64);
                let mut ptr = if elem_sz == 0 { base } else { self.scaled_ptr(base, start, elem_sz) };
                if let Some(len) = len_opt.filter(|_| checked) {
                    let ok1 = self.b.cmp_new(OP_ICMP_ULE, TY_I64, start, end);
                    let ok2 = self.b.cmp_new(OP_ICMP_ULE, TY_I64, end, len);
                    let in_b = self.tmp(TY_I8);
                    self.b.bin(OP_AND, TY_I8, in_b, ok1, ok2);
                    let in64 = self.zext64(in_b, TY_I8);
                    ptr = self.mask_ptr_by_bit64(ptr, in64);
                }
                let new_len = self.tmp(TY_I64);
                self.b.bin(OP_SUB, TY_I64, new_len, end, start);
                return Ok(Some(self.fat_v(ptr, new_len)));
            }
            "core::ops::range::RangeTo" if idx_tl.l.size == 8 && idx_tl.sc == Some(TY_I64) => {
                let (base, len_opt) = self.ptr_parts(slice.0, slice.1)?;
                if checked && len_opt.is_none() {
                    return Ok(None);
                }
                let end = self.sc(index.0, TY_I64)?;
                let mut ptr = base;
                if let Some(len) = len_opt.filter(|_| checked) {
                    let in_b = self.b.cmp_new(OP_ICMP_ULE, TY_I64, end, len);
                    let in64 = self.zext64(in_b, TY_I8);
                    ptr = self.mask_ptr_by_bit64(ptr, in64);
                }
                return Ok(Some(self.fat_v(ptr, end)));
            }
            "core::ops::range::RangeFrom" if idx_tl.l.size == 8 && idx_tl.sc == Some(TY_I64) => {
                let (base, Some(len)) = self.ptr_parts(slice.0, slice.1)? else { return Ok(None) };
                let start = self.sc(index.0, TY_I64)?;
                let mut ptr = if elem_sz == 0 { base } else { self.scaled_ptr(base, start, elem_sz) };
                if checked {
                    let in_b = self.b.cmp_new(OP_ICMP_ULE, TY_I64, start, len);
                    let in64 = self.zext64(in_b, TY_I8);
                    ptr = self.mask_ptr_by_bit64(ptr, in64);
                }
                let new_len = self.tmp(TY_I64);
                self.b.bin(OP_SUB, TY_I64, new_len, len, start);
                return Ok(Some(self.fat_v(ptr, new_len)));
            }
            _ => {}
        }
        Ok(None)
    }

    fn prim_ref_info(&mut self, ty: u32) -> R<Option<(u8, bool, u8)>> {
        if self.cx.tkind(ty) != tk::REF || !self.is_thin_ptr_ty(ty)? {
            return Ok(None);
        }
        let Some(mut inner) = self.cx.pointee(ty) else { return Ok(None) };
        let mut derefs = 1u8;
        if self.cx.tkind(inner) == tk::REF {
            if !self.is_thin_ptr_ty(inner)? {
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
        Ok((ety != TY_I128).then_some((ety, signed, derefs)))
    }

    fn load_prim_ref(&mut self, v: V, ety: u8, derefs: u8) -> R<Slot> {
        let mut p = self.sc(v, TY_PTR)?;
        if derefs == 2 {
            p = self.ld(ptr_pl(p), TY_PTR);
        }
        Ok(self.ld(ptr_pl(p), ety))
    }
}

struct VecOffs {
    ptr_off: u32,
    cap_off: u32,
    len_off: u32,
    elem_ty: u32,
    elem_sz: u64,
}

#[inline]
fn ptr_pl(p: Slot) -> Pl {
    Pl { b: Base::Ptr(p), off: 0, meta: None }
}

#[inline]
fn is_thin_ptr(tl: &crate::ty::TL) -> bool {
    tl.l.size == 8 && tl.sc == Some(TY_PTR)
}

#[inline]
fn is_niche_some_at_0(tl: &crate::ty::TL, zero_niche_only: bool) -> bool {
    matches!(
        &tl.l.variants,
        Variants::Multiple {
            tag_encoding: TagEncoding::Niche { untagged_variant: 1, niche_variants, niche_start },
            variants,
            ..
        } if variants.len() == 2
            && variants[1].field_offsets.first() == Some(&0)
            && (!zero_niche_only || (*niche_variants == (0, 0) && *niche_start == 0))
    )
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

/// Whether a `#[link_section = ".."]` names a constructor table section (Mach-O `__DATA,__mod_init_func` or ELF
/// `.init_array` / `.preinit_array` / `.ctors`, including priority-suffixed forms like `.init_array.00100`).
pub(crate) fn is_init_link_section(s: &str) -> bool {
    s.starts_with("__DATA,__mod_init_func")
        || s == ".init_array"
        || s.starts_with(".init_array.")
        || s == ".preinit_array"
        || s.starts_with(".preinit_array.")
        || s == ".ctors"
        || s.starts_with(".ctors.")
}

/// Whether a `#[link_section = ".."]` names a Mach-O or ELF section whose statics must stay rooted against
/// dead-stripping (dyld/ELF constructors, destructors, `.note.*`, Objective-C metadata from `objc2`, or `no_dead_strip`).
pub(crate) fn is_rooted_link_section(s: &str) -> bool {
    is_init_link_section(s)
        || s == ".fini_array"
        || s.starts_with(".fini_array.")
        || s == ".dtors"
        || s.starts_with(".dtors.")
        || s.starts_with(".note.")
        || s.contains("__objc_")
        || s.contains("__OBJC,")
        || s.contains("no_dead_strip")
}

impl Cx<'_> {
    /// The `#[used]` statics of the program in constructor sections (`__DATA,__mod_init_func`, `.init_array*`, etc.),
    /// in def order.
    pub fn init_func_statics(&self) -> Vec<u32> {
        (0..self.w.defs.len() as u32)
            .filter(|&d| {
                self.w.kind(d) == dk::STATIC
                    && self.in_user_crates(d)
                    && !self.is_foreign(d)
                    && !self.item_attr(d, "thread_local")
                    && self.item_attr(d, "used")
                    && self.attr_str(d, "link_section").is_some_and(|s| is_init_link_section(&s))
            })
            .collect()
    }

    /// Pre-scanned user/lib statics that must stay rooted in the base data image (outside `ModuleBuf::data_items`, so
    /// `strip.rs` keeps their relocations and referenced functions live): `#[used]` statics and statics placed in
    /// rooted Mach-O sections (`__DATA,__mod_init_func`, `objc2` `__objc_*`, `no_dead_strip`).
    pub(crate) fn used_rooted_statics_of(&self, cands: &[u32]) -> Vec<u32> {
        cands
            .iter()
            .copied()
            .filter(|&d| {
                self.item_attr(d, "used") || self.attr_str(d, "link_section").is_some_and(|s| is_rooted_link_section(&s))
            })
            .collect()
    }
}

impl Fx<'_, '_, '_> {
    /// Calls every function pointer in `init_statics` (`#[used]` `__DATA,__mod_init_func` constructors), in def order.
    fn emit_init_func_statics(&mut self, init_statics: &[u32]) -> R<()> {
        if init_statics.is_empty() {
            return Ok(());
        }
        // Reuse one `(p, f)` pair across all constructors so hundreds of `#[used]` `__mod_init_func` entries
        // (e.g. `bevy_reflect` / `inventory`) never bloat the entry wrapper's stack frame past direct slot reach.
        let p = self.tmp(TY_PTR);
        let f = self.tmp(TY_PTR);
        for &d in init_statics {
            let t = self.cx.static_ty(d)?;
            let n = self.tl(t)?.size / 8;
            let off = self.cx.static_data(self.b.m, d, t)?;
            self.b.global_addr(p, false, off);
            for i in 0..n {
                self.b.load(TY_PTR, f, p, 8 * i);
                self.b.call_ind(f, &[], None);
            }
        }
        Ok(())
    }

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
        fx.emit_init_func_statics(&init_statics)?;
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

    /// Entry wrapper for `#![no_main]` / `extern "C" fn main` programs that carry `#[used]` `__DATA,__mod_init_func`
    /// constructors: runs the constructors in def order, then forwards `(argc, argv)` to `main`.
    pub fn build_no_main_ctors(
        cx: &mut Cx<'_>,
        m: &mut ModuleBuf,
        fid: FuncId,
        main: FuncId,
        init_statics: &[u32],
    ) -> R<()> {
        let tb = std::sync::Arc::new(concorde_check::typed::TypedBody::default());
        let mut fx = Fx::new(cx, m, fid, tb, vec![]);
        let ps = fx.b.params(&[TY_I64, TY_I64]);
        fx.begin_body();
        fx.emit_init_func_statics(init_statics)?;
        let r = fx.b.call(main, &[(TY_I64, ps[0]), (TY_I64, ps[1])], Some(TY_I64)).unwrap();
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

#[cfg(test)]
mod tests {
    use super::{is_init_link_section, is_rooted_link_section};

    #[test]
    fn rooted_link_sections_cover_macho_and_elf_init_and_metadata() {
        assert!(is_init_link_section("__DATA,__mod_init_func"));
        assert!(is_init_link_section("__DATA,__mod_init_func,mod_init_funcs"));
        assert!(is_init_link_section(".init_array"));
        assert!(is_init_link_section(".init_array.00100"));
        assert!(is_init_link_section(".preinit_array"));
        assert!(is_init_link_section(".ctors"));
        assert!(!is_init_link_section(".fini_array"));
        assert!(!is_init_link_section(".rodata"));

        assert!(is_rooted_link_section("__DATA,__mod_init_func"));
        assert!(is_rooted_link_section("__DATA,__mod_init_func,mod_init_funcs"));
        assert!(is_rooted_link_section("__DATA,__objc_imageinfo,regular,no_dead_strip"));
        assert!(is_rooted_link_section("__DATA,__objc_selrefs,literal_pointers"));
        assert!(is_rooted_link_section("__DATA,__objc_classrefs,regular"));
        assert!(is_rooted_link_section("__TEXT,__objc_methname,cstring_literals"));
        assert!(is_rooted_link_section("__OBJC,__image_info,regular"));
        assert!(is_rooted_link_section("__DATA,__custom,regular,no_dead_strip"));
        assert!(is_rooted_link_section(".init_array"));
        assert!(is_rooted_link_section(".init_array.00200"));
        assert!(is_rooted_link_section(".fini_array"));
        assert!(is_rooted_link_section(".note.concorde"));
        assert!(!is_rooted_link_section("__TEXT,__cstring,cstring_literals"));
        assert!(!is_rooted_link_section("__DATA,__data"));
        assert!(!is_rooted_link_section(".rodata"));
        assert!(!is_rooted_link_section(".data"));
    }
}
