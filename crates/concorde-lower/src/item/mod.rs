//! Fn instances (entry ABI, parameters), constructor functions, consts and statics.

use crate::R;
use crate::abi::{ArgAbi, ParamIr, RetAbi};
use crate::cx::Cx;
use crate::expr::V;
use crate::fx::{Base, Fx, Pl};
use crate::inst::Key;
use concorde_check::ast::k;
use concorde_codegen::ir::{FuncId, ModuleBuf, Slot};
use concorde_codegen::opcodes::*;
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;


pub(crate) mod fast;
mod special;

impl Cx<'_> {
    pub fn static_ty(&mut self, def: u32) -> R<u32> {
        let t = self.w.ty_of[def as usize];
        self.mono(t, &[])
    }

    /// The data-image offset of static `def`, or `TLV | i` for a thread-local static (`thread_locals`: TLV `i`). Its
    /// room holds its value, evaluated at compile time (`static_value`), or zeros until its initializer runs before
    /// `main`.
    pub fn static_data(&mut self, m: &mut ModuleBuf, def: u32, t: u32) -> R<u32> {
        if !self.ceval.mode
            && let Some(off) = self.link_section_bound_offset(def)
        {
            return Ok(off);
        }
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

    /// The data offset of the pointer that the extern static `def` with a `#[linkage]` is (`Fx::linkage_static`). It has
    /// no initializer, so it is not in `static_list`.
    pub fn linkage_static_data(&mut self, m: &mut ModuleBuf, def: u32) -> u32 {
        if let Some(&o) = self.statics.get(&def) {
            return o;
        }
        let o = m.add_data(&[0u8; 8], 16);
        self.log_item(o, 8, 16, crate::merge::ik::STATIC, def);
        self.statics.insert(def, o);
        o
    }
}

/// The tag of a thread-local static's `Cx::statics` entry (the rest is its TLV index).
pub const TLV: u32 = 1 << 31;

impl<'a> Cx<'a> {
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
            krate_table: Option<std::sync::Arc<crate::cx::KrateTable>>,
            target: concorde_load::TargetSpec,
            user_file: &'b str,
            panic_abort: bool,
            user_ovf: bool,
            layout_policy: concorde_layout::LayoutPolicy,
            ptr_tag_certs: Option<std::sync::Arc<concorde_cpu::FxMap<u32, concorde_layout::optimize::ClosedWorldCert>>>,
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
            prov: *self.prov_ref(),
            tcx: &self.lc.tcx.solver.tcx,
            table: self.lc.tcx.table().clone(),
            sh: self.sh.clone(),
            user_krate: self.user_krate,
            libs: self.libs.clone(),
            krate_table: self.krate_table.clone(),
            target: self.target,
            user_file: &self.user_file,
            panic_abort: self.panic_abort,
            user_ovf: self.user_ovf,
            layout_policy: self.lc.policy(),
            ptr_tag_certs: self.lc.tcx.ptr_tag_certs.clone(),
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
            let mut hcx = concorde_layout::HeaderCx::with_table(env.dump, env.w, env.tcx.clone(), env.table.clone());
            hcx.ptr_tag_certs = env.ptr_tag_certs.clone();
            let mut cx = Cx {
                user_krate: env.user_krate,
                libs: env.libs.clone(),
                krate_table: env.krate_table.clone(),
                target: env.target,
                user_file: env.user_file.to_string(),
                panic_abort: env.panic_abort,
                user_ovf: env.user_ovf,
                panic_handler: env.panic_handler,
                ..Cx::new_with_shared(env.f, env.w, env.sess.share(), env.prov, hcx, env.sh.clone())
            };
            cx.lc.set_policy(env.layout_policy);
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
        // Keep only `START_LEVELS` (4) scratch modules/stacks on the main `Cx`: parallel TLS evaluation can return
        // `n_shards * 3..4` Metal scratch modules (~200 MiB) that would otherwise stay alive across all of sharded lowering!
        self.ceval.modules.truncate(4);
        self.ceval.stacks.truncate(4);
        let garbages = env.garbages.into_inner().unwrap_or_else(|e| e.into_inner());
        if !garbages.is_empty() {
            if crate::shards::need_sync_drop(self.opt_policy().mid_opt.any(), self.w.defs.len(), 0) {
                drop(garbages);
            } else {
                std::thread::spawn(move || {
                    concorde_cpu::Qos::Utility.set_current();
                    drop(garbages);
                });
            }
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
    #[inline]
    pub fn ret_abi_of(&self, tl: &crate::ty::TL) -> RetAbi {
        RetAbi::of_arch(tl, self.cx.fast_reg_ret(), self.cx.target.arch == concorde_load::Arch::X86_64)
    }

    pub fn ret_abi_of_ty(&mut self, t: u32) -> R<RetAbi> {
        let tl = self.tl(t)?;
        Ok(self.ret_abi_of(&tl))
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
        let mask = if self.cx.fast_reg_arg() { u16::MAX } else { 0 };
        self.incoming_with_mask(tys, ret, mask, 8)
    }

    /// Like [`Fx::incoming`], enabling `ArgAbi::{W24, W32}` selectively for parameter index `i < 16` when bit `i`
    /// is set in `fast_mask` (and `!needs_drop(t)` in selective mode), capped at `fast_max_gprs` GPRs.
    pub fn incoming_with_mask(&mut self, tys: &[u32], ret: u32, fast_mask: u16, fast_max_gprs: u32) -> R<Vec<Pl>> {
        let rabi = self.ret_abi_of_ty(ret)?;
        let is_x86 = self.cx.target.arch == concorde_load::Arch::X86_64;
        let n = tys.len();
        let mut ir_arr = [ParamIr::Ty(0); 16];
        let mut ir_len = 0usize;
        let mut ir_vec = Vec::new();
        let mut push_ir = |p: ParamIr| {
            if ir_vec.is_empty() && ir_len < ir_arr.len() {
                ir_arr[ir_len] = p;
                ir_len += 1;
            } else {
                if ir_vec.is_empty() {
                    ir_vec.reserve(n + 1);
                    ir_vec.extend_from_slice(&ir_arr[..ir_len]);
                }
                ir_vec.push(p);
            }
        };
        let mut next_gpr = 0u32;
        if rabi == RetAbi::Ind {
            push_ir(ParamIr::Ty(TY_PTR));
            next_gpr = 1;
        }
        let mut abi_arr = [ArgAbi::Zst; 16];
        let mut abi_vec = Vec::new();
        if n > abi_arr.len() {
            abi_vec.reserve(n);
        }
        for (i, &t) in tys.iter().enumerate() {
            let sz = self.tl(t)?.size;
            let fast_arg = if fast_mask == u16::MAX {
                true
            } else {
                i < 16 && ((fast_mask >> i) & 1) != 0 && !self.cx.needs_drop(t)
            };
            let a = ArgAbi::next_for_size_capped(sz, fast_arg, is_x86, fast_max_gprs, &mut next_gpr);
            if n <= abi_arr.len() {
                abi_arr[i] = a;
            } else {
                abi_vec.push(a);
            }
            match a {
                ArgAbi::Zst => {}
                ArgAbi::W8 => push_ir(ParamIr::Ty(TY_I64)),
                ArgAbi::W16 => push_ir(ParamIr::Ty(TY_I128)),
                ArgAbi::W24 => push_ir(ParamIr::Words(3)),
                ArgAbi::W32 => push_ir(ParamIr::Words(4)),
                ArgAbi::W40 => push_ir(ParamIr::Words(5)),
                ArgAbi::W48 => push_ir(ParamIr::Words(6)),
                ArgAbi::Ind => push_ir(ParamIr::Ty(TY_PTR)),
            }
        }
        let irtys: &[ParamIr] = if ir_vec.is_empty() { &ir_arr[..ir_len] } else { &ir_vec };
        let abis: &[ArgAbi] = if n <= abi_arr.len() { &abi_arr[..n] } else { &abi_vec };
        let from = self.b.m.n_ops;
        let (slots, top) = crate::abi::emit_params_planned(&mut self.b, is_x86, irtys);
        self.fr_top = self.fr_top.max(top);
        let mut si = 0;
        if rabi == RetAbi::Ind {
            self.note_ptr(from, slots[0]);
            self.sret = Some(slots[0]);
            si = 1;
        }
        let mut out = Vec::with_capacity(n);
        for (pi, (&a, &t)) in abis.iter().zip(tys).enumerate() {
            if self.nonnull
                && let Some(sa) = a.scalar_abi()
            {
                let tl = self.tl(t)?;
                self.note_param(from, slots[si], sa, &tl);
                let erased = if pi < 64 {
                    ((self.poly_erased_params >> pi) & 1) != 0
                } else {
                    self.poly_erased_params != 0
                };
                if !erased {
                    let (noalias, readonly, word_freeze) = self.cx.ptr_param_attrs_full(t, sa, &tl);
                    self.note_param_alias(from, slots[si], noalias, readonly, word_freeze);
                }
            }
            let pl = match a {
                ArgAbi::Zst => {
                    let align = self.tl(t)?.align;
                    self.obj(0, align)
                }
                ArgAbi::Ind => Pl { b: Base::Ptr(slots[si]), off: 0, meta: None },
                _ => Pl { b: Base::Fr(slots[si]), off: 0, meta: None },
            };
            if a != ArgAbi::Zst {
                si += 1;
            }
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
        fx.c_abi = fx.cx.is_c_abi_def(def);
        if fx.nonnull && fx.c_abi && pts.is_empty() {
            // 0-param C shims (e.g. `objc2::ffi::objc_msgSend`) may be transmuted to multi-arg C signatures
            // and called indirectly; keep them out-of-line as a `br x16` trampoline so caller args stay intact.
            fx.b.m.set_fn_hint(fid.0, concorde_codegen::ir::FN_HINT_INLINE_NEVER);
        }
        let pls = if fx.c_abi { fx.incoming_c(&pts, ret)? } else { fx.incoming(&pts, ret)? };
        fx.begin_body();
        let mut vals = vec![];
        for (pl, &t) in pls.into_iter().zip(&pts) {
            let tl = fx.tl(t)?;
            vals.push((fx.load_v(pl, &tl), t));
        }
        fx.sret_dst = fx.ret_place()?.map(|d| (ret, d));
        let v = fx.call_def(def, vec![], vals, ret)?;
        fx.sret_dst = None;
        fx.emit_return(Some((v, ret)))?;
        fx.finish()
    }

    pub fn lower_item(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let def = key.def;
        if cx.is_foreign(def) && matches!(cx.w.kind(def), dk::FN) && key.args.is_empty() {
            return Fx::lower_foreign_shim(cx, m, key, fid);
        }
        let tb = cx.body_of(def)?;
        let mut fx = Fx::new(cx, m, fid, tb.clone(), key.args);
        fx.edition = fx.cx.edition_of(def);
        fx.promote = matches!(fx.cx.w.kind(def), dk::CONST | dk::ASSOC_CONST | dk::STATIC | dk::FIELD);
        // A panic must not unwind out of an `extern "C"` or `#[rustc_nounwind]` fn: its landing pads abort instead of
        // resuming.
        fx.nounwind = fx.unwinds && key.kind == crate::inst::kind::ITEM && fx.cx.cannot_unwind(def);
        fx.c_abi = key.kind == crate::inst::kind::ITEM && fx.cx.is_c_abi_def(def);
        let ret = fx.mono(tb.ret)?;
        fx.ret_ty = ret;
        let mut pts = tb.params.iter().map(|&p| fx.mono(p)).collect::<R<Vec<_>>>()?;
        if fx.nonnull && key.kind == crate::inst::kind::ITEM {
            let poly_mask = fx.cx.poly_param_mask(def) & crate::inline::POLY_PARAM_BITS;
            if poly_mask != 0 {
                let mut erased_params = 0u64;
                for (i, &raw_p) in tb.params.iter().enumerate() {
                    if fx.cx.ty_mentions_erased_param(raw_p, poly_mask) {
                        if i < 64 {
                            erased_params |= 1u64 << i;
                        } else {
                            erased_params = u64::MAX;
                        }
                    }
                }
                fx.poly_erased_params = erased_params;
            }
        }
        // `#[track_caller]`: the caller's `&'static Location` comes last.
        let tracks = key.kind == crate::inst::kind::ITEM && fx.cx.track_caller(def);
        if tracks {
            pts.push(fx.cx.loc_ref_ty()?);
        }
        let pls = if fx.c_abi {
            fx.incoming_c(&pts, ret)?
        } else if key.kind == crate::inst::kind::ITEM {
            let (mask, cap) = fx.cx.direct_item_fast_arg(def);
            fx.incoming_with_mask(&pts, ret, mask, cap)?
        } else {
            fx.incoming(&pts, ret)?
        };
        if tracks {
            let p = fx.ld(pls[pls.len() - 1], TY_PTR);
            fx.caller_loc = Some(p);
        }
        fx.begin_body();
        if let Some(v) = fx.x86_asm_function(def, &pls, &pts, ret)? {
            fx.emit_return(Some((v, ret)))?;
            return fx.finish();
        }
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
                } else if let Some(&pat) = fx.kids(c).first() {
                    fx.bind_param(pat, pl, t)?;
                } else if fx.cx.needs_drop(t) {
                    fx.push_scope_ent(0, pl, t);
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
        let dst = fx.ret_place()?;
        let r = fx.build_ctor_into(def, t, &vals, dst)?;
        fx.emit_return(Some((r, t)))?;
        fx.finish()?;
        Ok(())
    }

    /// A function returning the value of an anonymous const: expression `args[0]` of the owner's body, or (with
    /// `SIG_BIT`) the array length at that header node of its signature, or (with `PROMOTED_BIT`) the operand of a
    /// promoted `&` after its adjustments.
    pub fn lower_anon_const(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        use crate::ceval::{PROMOTED_BIT, PROMOTED_RAW_BIT, SIG_BIT};
        let promoted = key.args[0] & SIG_BIT == 0 && key.args[0] & PROMOTED_BIT != 0;
        let promoted_raw = key.args[0] & SIG_BIT == 0 && key.args[0] & PROMOTED_RAW_BIT != 0;
        let (tb, node) = if key.args[0] & SIG_BIT != 0 {
            let tb = cx.sig_const_body(key.def, key.args[0] & !SIG_BIT)?;
            let blk = tb.body.kids(0).into_iter().rev().find(|&c| tb.body.kind[c as usize] == k::E_BLOCK);
            (tb.clone(), blk.ok_or("signature const without a body")?)
        } else {
            (cx.body_of(key.def)?, key.args[0] & !(PROMOTED_BIT | PROMOTED_RAW_BIT))
        };
        let mut fx = Fx::new(cx, m, fid, tb, key.args[1..].to_vec());
        fx.promote = true;
        // (A const block is its value before its adjustments, `block_expr`; a const generic argument after them:
        // `b"AAAA"` as a `&'static [u8]`, `anon_arg_ty`.)
        let const_block = fx.nk(node) == k::E_BLOCK && fx.fl(node) & k::F_CONST != 0;
        let ret = if promoted_raw {
            fx.nty(node)?
        } else if promoted || (key.args[0] & SIG_BIT == 0 && !const_block) {
            fx.ety(node)?
        } else {
            fx.nty(node)?
        };
        fx.ret_ty = ret;
        fx.incoming(&[], ret)?;
        fx.begin_body();
        let (v, vt) = if promoted_raw { (fx.expr_raw(node)?, ret) } else { fx.expr_t(node)? };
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
        // Normal `extern "rust-call"` trait impl (`&mut F`, `&F`, `Box<F>`, `Arc<F>`, custom `impl Fn*`):
        // vtable slot receives unpacked `(self_ptr, arg0, arg1, ...)`; pack them into the tuple and call `Key::item`.
        if let concorde_ty::solve_cpu::Instance::Item { def, args } = cx.resolve_instance(key.def, &key.args)
            && (def as usize) < cx.w.defs.len()
        {
            return Self::lower_rust_call_vtable_shim(cx, m, key.def, &key.args, st, def, args, fid);
        }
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
                if fx.cx.is_c_abi_fn_ptr(st) {
                    let cu = fx.cx.fn_ptr_can_unwind(st);
                    fx.extern_call_target(crate::call::CTarget::Indirect(f), None, &vals, ret, cu)?
                } else {
                    fx.emit_call(crate::call::Target::Indirect(f), &vals, ret)?
                }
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
        let args = self.mono_callee(n)?.map_or_else(Vec::new, |(_, a)| a);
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
        let (in_ro, off) = self.cx.install_rodata_or_data(self.b.m, cv, 1, true)?;
        let p = self.tmp(TY_PTR);
        self.b.global_addr(p, in_ro, off);
        let src = Pl { b: Base::Ptr(p), off: 0, meta: None };
        if let Some(ty) = tl.sc {
            return Ok(Some(V::Sc(self.ld(src, ty), ty)));
        }
        // A copy: the use may write to it (the data is shared by every use of the value).
        let dst = self.obj(tl.size, tl.align);
        self.copy(dst, src, tl.size);
        Ok(Some(V::Mem(dst)))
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

/// When the functions in the constructor section `s` run, as a linker for ELF sorts them: those with a number first
/// (`.init_array.00100`; `.ctors` counts down), then the rest.
fn init_priority(s: &str) -> u32 {
    let number = |p: &str| s.strip_prefix(p).and_then(|n| n.parse::<u32>().ok());
    let ctors = number(".ctors.").map(|n| 65535u32.saturating_sub(n));
    if s.starts_with(".preinit_array") { 0 } else { number(".init_array.").or(ctors).unwrap_or(65536) }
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

/// Canonical key for a custom `#[link_section = ".."]` attribute, returning `None` for standard compiler sections.
///
/// Mach-O attributes (`"<SEG>,<SECT>[,<flags>...]"`) normalize to `"<SEG>,<SECT>"`; ELF single-name sections
/// normalize to `"<SECT>"`.
pub(crate) fn parse_link_section_key(attr: &str) -> Option<String> {
    let s = attr.trim();
    if s.is_empty() {
        return None;
    }
    if let Some((seg, rest)) = s.split_once(',') {
        let seg = seg.trim();
        let sect = rest.split(',').next().unwrap_or("").trim();
        if seg.is_empty() || sect.is_empty() {
            return None;
        }
        if matches!(
            (seg, sect),
            ("__TEXT", "__text" | "__const" | "__cstring")
                | ("__DATA", "__data" | "__const" | "__bss" | "__common" | "__thread_data" | "__thread_bss")
        ) {
            return None;
        }
        return Some(format!("{seg},{sect}"));
    }
    if matches!(s, ".text" | ".rodata" | ".data" | ".bss" | ".tdata" | ".tbss")
        || s.starts_with(".text.")
        || s.starts_with(".rodata.")
        || s.starts_with(".data.")
        || s.starts_with(".bss.")
        || s.starts_with(".tdata.")
        || s.starts_with(".tbss.")
    {
        return None;
    }
    Some(s.to_string())
}

/// Parses a synthetic linker section-boundary symbol into `(canonical_section_key, is_end)`:
/// - Mach-O: `[\x01]section$start$<SEG>$<SECT>` / `[\x01]section$end$<SEG>$<SECT>`
/// - ELF (`is_elf == true`): `[\x01]__start_<C_IDENT>` / `[\x01]__stop_<C_IDENT>`
pub(crate) fn parse_section_bound_sym(raw_sym: &str, is_elf: bool) -> Option<(String, bool)> {
    let s = raw_sym.strip_prefix('\x01').unwrap_or(raw_sym);
    if let Some(rest) = s.strip_prefix("section$start$") {
        let (seg, sect) = rest.split_once('$')?;
        return (!seg.is_empty() && !sect.is_empty()).then(|| (format!("{seg},{sect}"), false));
    }
    if let Some(rest) = s.strip_prefix("section$end$") {
        let (seg, sect) = rest.split_once('$')?;
        return (!seg.is_empty() && !sect.is_empty()).then(|| (format!("{seg},{sect}"), true));
    }
    if is_elf {
        let is_c_ident = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
        if let Some(sect) = s.strip_prefix("__start_") {
            return is_c_ident(sect).then(|| (sect.to_string(), false));
        }
        if let Some(sect) = s.strip_prefix("__stop_") {
            return is_c_ident(sect).then(|| (sect.to_string(), true));
        }
    }
    None
}

impl Cx<'_> {
    /// Roots `#[used]` and custom `#[link_section]` statics into base `m.data` (outside `ModuleBuf::data_items`, so
    /// `strip.rs` never drops or moves them). Custom-section statics are packed contiguously by natural alignment per
    /// section key so synthetic `section$start$`/`section$end$` and `__start_`/`__stop_` pointers span exact elements.
    pub(crate) fn layout_rooted_and_link_section_statics(
        &mut self,
        m: &mut ModuleBuf,
        used_cands: &[u32],
        args_ctor: Option<u32>,
    ) {
        let mut grouped: std::collections::BTreeMap<String, Vec<u32>> = std::collections::BTreeMap::new();
        let mut plain: Vec<u32> = Vec::new();
        for &d in used_cands {
            if let Some(sec) = self.attr_str(d, "link_section") {
                if let Some(key) = parse_link_section_key(&sec) {
                    grouped.entry(key).or_default().push(d);
                    continue;
                }
                if self.item_attr(d, "used") || is_rooted_link_section(&sec) {
                    plain.push(d);
                }
            } else if self.item_attr(d, "used") {
                plain.push(d);
            }
        }
        if let Some(d) = args_ctor {
            plain.push(d);
        }

        // 16B-aligned anchor for empty custom sections (`start == end`, non-null and aligned for `slice::from_raw_parts`).
        self.empty_section_off = m.add_data(&[0u8; 16], 16);

        let mut sections: concorde_cpu::FxMap<String, (u32, u32)> = concorde_cpu::FxMap::default();
        let mut to_eval: Vec<(u32, u32, u32, u32)> = Vec::new();
        for (key, defs) in grouped {
            let mut entries = Vec::with_capacity(defs.len());
            for d in defs {
                if self.statics.contains_key(&d) {
                    continue;
                }
                if let Ok(t) = self.static_ty(d)
                    && let Ok(tl) = self.tl(t)
                {
                    entries.push((d, t, tl));
                }
            }
            if entries.is_empty() {
                continue;
            }
            let sec_align = entries.iter().map(|(_, _, tl)| tl.align).max().unwrap_or(1).max(16) as usize;
            let start = (m.data.len() + sec_align - 1) & !(sec_align - 1);
            m.data.resize(start, 0);
            for (d, t, tl) in entries {
                let a = tl.align.max(1) as usize;
                let off = (m.data.len() + a - 1) & !(a - 1);
                let sz = tl.size as usize;
                m.data.resize(off + sz, 0);
                let off_u32 = off as u32;
                self.statics.insert(d, off_u32);
                self.static_list.push((d, off_u32, t));
                self.log_static(d);
                to_eval.push((d, off_u32, t, tl.size));
            }
            let end = m.data.len() as u32;
            // Trailing guard byte ensures `end < m.data.len()` for in-bounds relocations targeting `section$end$`.
            m.data.push(0);
            sections.insert(key, (start as u32, end));
        }
        self.link_sections = std::sync::Arc::new(sections);

        // Phase 2: const-evaluate grouped statics in place AFTER all section ranges are finalized, so any `CTarget::Own`
        // or `CTarget::Mem` allocations append AFTER `end` instead of creating holes inside the section array.
        for (d, off, t, size) in to_eval {
            self.static_value_in_place(m, d, t, off, size);
        }

        for d in plain {
            if let Ok(t) = self.static_ty(d) {
                let _ = self.static_data(m, d, t);
            }
        }
    }

    /// The `#[used]` statics of the program in constructor sections (`__DATA,__mod_init_func`, `.init_array*`, etc.),
    /// by priority (`init_priority`), then in def order.
    pub fn init_func_statics(&self) -> Vec<u32> {
        let mut v: Vec<u32> = (0..self.w.defs.len() as u32)
            .filter(|&d| {
                self.w.kind(d) == dk::STATIC
                    && self.in_user_crates(d)
                    && !self.is_foreign(d)
                    && !self.item_attr(d, "thread_local")
                    && self.item_attr(d, "used")
                    && self.attr_str(d, "link_section").is_some_and(|s| is_init_link_section(&s))
            })
            .collect();
        v.sort_by_cached_key(|&d| init_priority(&self.attr_str(d, "link_section").unwrap_or_default()));
        v
    }

    /// std's own constructor in a library for glibc: it takes the arguments of the program that loads the library, for
    /// `std::env::args`. (In a program `lang_start` has them.)
    pub(crate) fn args_constructor(&self) -> Option<u32> {
        self.f.def("std::sys::args::unix::imp::ARGV_INIT_ARRAY")
    }
}

impl Fx<'_, '_, '_> {
    /// Calls every function pointer in `init_statics` (`#[used]` `__DATA,__mod_init_func` constructors) with `args`.
    fn emit_init_func_statics(&mut self, init_statics: &[u32], args: &[(u8, Slot)]) -> R<()> {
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
                self.b.call_ind(f, args, None);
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
        fx.emit_init_func_statics(&init_statics, &[])?;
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
        fx.emit_init_func_statics(init_statics, &[])?;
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
        fx.emit_static_inits(inits)?;
        let r = fx.b.call(main, &[(TY_I64, ps[0]), (TY_I64, ps[1])], Some(TY_I64)).unwrap();
        fx.b.ret_val(TY_I64, r);
        fx.b.block();
        fx.finish()?;
        Ok(())
    }

    /// Runs the initializers of statics (`inits` of `build_entry`).
    fn emit_static_inits(&mut self, inits: &[(FuncId, u32, u32)]) -> R<()> {
        let p = self.tmp(TY_PTR);
        for &(f, off, t) in inits {
            let tl = self.tl(t)?;
            let dst = Pl { b: Base::Ptr(p), off: 0, meta: None };
            if self.ret_abi_of(&tl) == RetAbi::Ind {
                self.b.global_addr(p, false, off);
                self.sret_dst = Some((t, dst));
                let _ = self.emit_call(crate::call::Target::Direct(f), &[], t)?;
                self.sret_dst = None;
            } else {
                let v = self.emit_call(crate::call::Target::Direct(f), &[], t)?;
                self.b.global_addr(p, false, off);
                self.store_v(dst, v, &tl);
            }
        }
        Ok(())
    }

    /// What a library does when it is loaded (`ModuleBuf::init_array`): the initializers of its statics (`inits`), then
    /// its constructors, which get what the loader gives (argc, argv, envp and, on macOS, apple and the program's vars).
    pub fn build_library_init(
        cx: &mut Cx<'_>,
        m: &mut ModuleBuf,
        fid: FuncId,
        inits: &[(FuncId, u32, u32)],
        ctors: &[u32],
    ) -> R<()> {
        let tb = std::sync::Arc::new(concorde_check::typed::TypedBody::default());
        let mut fx = Fx::new(cx, m, fid, tb, vec![]);
        let args = fx.b.params(&[TY_I64; 5]).into_iter().map(|p| (TY_I64, p)).collect::<Vec<_>>();
        fx.begin_body();
        fx.emit_static_inits(inits)?;
        fx.emit_init_func_statics(ctors, &args)?;
        fx.b.ret();
        fx.b.block();
        fx.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        init_priority, is_init_link_section, is_rooted_link_section, parse_link_section_key, parse_section_bound_sym,
    };

    #[test]
    fn constructors_with_a_number_run_first() {
        let mut s = ["__DATA,__mod_init_func", ".init_array", ".init_array.200", ".ctors.65435", ".init_array.00099"];
        s.sort_by_key(|s| init_priority(s));
        assert_eq!(s, [".init_array.00099", ".ctors.65435", ".init_array.200", "__DATA,__mod_init_func", ".init_array"]);
    }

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

    #[test]
    fn custom_link_section_keys_and_bound_symbols() {
        assert_eq!(
            parse_link_section_key("__DATA,_CTOR0_ISIZE_FN,regular,no_dead_strip").as_deref(),
            Some("__DATA,_CTOR0_ISIZE_FN")
        );
        assert_eq!(parse_link_section_key("__DATA,__MY_TEST").as_deref(), Some("__DATA,__MY_TEST"));
        assert_eq!(parse_link_section_key("_data_link_section_foo").as_deref(), Some("_data_link_section_foo"));
        assert_eq!(parse_link_section_key("__DATA,__data"), None);
        assert_eq!(parse_link_section_key("__TEXT,__cstring,cstring_literals"), None);
        assert_eq!(parse_link_section_key(".rodata"), None);
        assert_eq!(parse_link_section_key(".data.rel.ro"), None);

        assert_eq!(
            parse_section_bound_sym("\x01section$start$__DATA$_CTOR0_ISIZE_FN", false),
            Some(("__DATA,_CTOR0_ISIZE_FN".into(), false))
        );
        assert_eq!(
            parse_section_bound_sym("section$end$__DATA$__MY_TEST", false),
            Some(("__DATA,__MY_TEST".into(), true))
        );
        assert_eq!(
            parse_section_bound_sym("__start__data_link_section_foo", true),
            Some(("_data_link_section_foo".into(), false))
        );
        assert_eq!(
            parse_section_bound_sym("\x01__stop__data_link_section_foo", true),
            Some(("_data_link_section_foo".into(), true))
        );
        assert_eq!(parse_section_bound_sym("__start__data_link_section_foo", false), None);
        assert_eq!(parse_section_bound_sym("puts", true), None);
    }
}
