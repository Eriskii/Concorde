//! Closures: construction (captures as fields) and closure body instances.

use crate::R;
use crate::abi::Abi;
use crate::cx::Cx;
use crate::expr::V;
use crate::fx::{Base, CloEnv, DropEnt, Fx, Pl};
use crate::inst::{Key, kind};
use concorde_check::ast::k;
use concorde_check::capture_place::{PK, VALUE};
use concorde_codegen::ir::{FuncId, ModuleBuf, Slot};
use concorde_codegen::opcodes::*;
use concorde_layout::tycx::Kind;
use concorde_ty::consts::tk;

impl Fx<'_, '_, '_> {
    /// The place named by a captured variable and projections, as seen from the function being lowered.
    fn chain_place(&mut self, var: u32, projs: &[PK]) -> R<(Pl, u32)> {
        let mut start = None;
        if self.clo.is_some() {
            for kk in (0..=projs.len()).rev() {
                if let Some(c) = self.capture_place(var, &projs[..kk])? {
                    start = Some((c, kk));
                    break;
                }
            }
        }
        let ((mut pl, mut ty), from) = match start {
            Some(x) => x,
            None => (self.local_place(var)?, 0),
        };
        for p in &projs[from..] {
            match *p {
                PK::Deref if self.cx.box_inner(ty).is_some() => (pl, ty) = self.box_deref(pl, ty)?,
                PK::Deref => {
                    let pt = self.cx.pointee(ty).ok_or("capture deref of a non-pointer")?;
                    pl = if self.cx.is_unsized(pt) {
                        let (d, m) = self.load_fat(pl);
                        Pl { b: Base::Ptr(d), off: 0, meta: Some(m) }
                    } else {
                        let d = self.ld(pl, TY_PTR);
                        Pl { b: Base::Ptr(d), off: 0, meta: None }
                    };
                    ty = pt;
                }
                PK::Field(i, v) => {
                    let tys = self.field_tys(ty, v as usize)?;
                    pl = self.field_pl(pl, ty, v as usize, i as usize)?;
                    ty = tys[i as usize];
                }
                _ => return Err("capture projection".into()),
            }
        }
        Ok((pl, ty))
    }

    pub fn closure_expr(&mut self, n: u32) -> R<V> {
        let t = self.nty(n)?;
        let tl = self.tl(t)?;
        let cl = self.tb.closures.iter().find(|c| c.node == n).cloned().ok_or("closure without capture info")?;
        let p = self.obj(tl.size, tl.align);
        // A `use ||` closure (ergonomic_clones) clones its `UseCloned` captures in (rustc's `ByUse`).
        let by_use = self.fl(n) & k::F_CL_USE != 0;
        for (i, cap) in cl.caps.iter().enumerate() {
            let fp = self.field_pl(p, t, 0, i)?;
            let (src, sty) = self.chain_place(cap.var, &cap.projs)?;
            if cap.kind == VALUE && by_use && self.use_clones(sty) {
                let a = self.addr(src);
                let v = self.clone_at(V::Sc(a, TY_PTR), sty)?;
                let stl = self.tl(sty)?;
                self.store_v(fp, v, &stl);
            } else if cap.kind == VALUE {
                let stl = self.tl(sty)?;
                self.copy(fp, src, stl.size);
                if self.cx.needs_drop(sty) {
                    self.note_cap_move(cap.var, &cap.projs);
                }
            } else {
                // A borrow of an unsized place is a fat pointer.
                let a = self.addr(src);
                match src.meta {
                    Some(m) => self.store_fat(fp, a, m),
                    None => self.st(fp, TY_PTR, a),
                }
            }
        }
        // A coroutine starts unresumed (its tag is the layout's field after the captures, `calc_coro`).
        if self.cx.tcx().coro_of(t).is_some() {
            let off = self.field_off(&tl, 0, cl.caps.len())?;
            let tag = self.coro_tag_ty(t)?;
            let z = self.konst(tag, 0);
            self.st(p.at(off), tag, z);
        }
        Ok(self.load_v(p, &tl))
    }

    /// The path (`moves.rs`) of the place a closure captures, `var` and `projs`: fields of structs and tuples and box
    /// contents (2021's disjoint captures); `None` through anything else (such a capture by value is a copy).
    pub fn cap_path(&mut self, var: u32, projs: &[PK]) -> Option<Vec<u32>> {
        let mut ty = self.nty(self.binding_root(var)).ok()?;
        let mut path = vec![];
        for p in projs {
            match *p {
                PK::Field(i, v) if !self.is_enum(ty) => {
                    ty = *self.field_tys(ty, v as usize).ok()?.get(i as usize)?;
                    path.push(i);
                }
                PK::Deref => {
                    ty = self.cx.box_inner(ty)?;
                    path.push(crate::moves::BOX_STEP);
                }
                _ => return None,
            }
        }
        Some(path)
    }

    /// A closure captured the place `var`.`projs` by value: the local (or a part of it) is moved.
    fn note_cap_move(&mut self, var: u32, projs: &[PK]) {
        let v = self.binding_root(var);
        if self.note_cap_ent_move(v, projs) {
            return;
        }
        let Some(&whole) = self.lflag.get(&v) else { return };
        let (flag, set) = match self.cap_path(var, projs) {
            Some(p) if !p.is_empty() => match self.part_flag(v, &p) {
                Some(f) => (f, 1),
                None => (whole, 0),
            },
            _ => (whole, 0),
        };
        let c = self.konst(TY_I8, set);
        self.b.copy(TY_I8, flag, c);
    }

    /// In a `FnOnce` closure body, a move out of the place `v`.`projs`, which is (a part of) one of its by-value
    /// captures (`cap_ents`): the capture, or that part of it, is not dropped at the end. Returns whether it was.
    pub fn note_cap_ent_move(&mut self, v: u32, projs: &[PK]) -> bool {
        let Some(path) = self.cap_path(v, projs) else { return false };
        let hit = self.cap_ents.iter().find(|(cv, cp, _)| *cv == v && path.starts_with(cp)).cloned();
        let Some((_, cp, flag)) = hit else { return false };
        let (f, set) =
            if path.len() == cp.len() { (flag, 0) } else { (self.temp_part_flag(flag, &path[cp.len()..]), 1) };
        let c = self.konst(TY_I8, set);
        self.b.copy(TY_I8, f, c);
        true
    }

    /// The address of the fn-pointer version of a non-capturing closure of type `t` (a `REIFY` shim).
    pub fn closure_fn_ptr(&mut self, t: u32) -> R<concorde_codegen::ir::Slot> {
        if self.cx.tkind(t) != tk::CLOSURE {
            return Err(format!("closure to fn pointer from {}", self.cx.show(t)));
        }
        let e = self.cx.ent(t);
        let cargs = self.cx.list(e[2]);
        let key = Key { kind: kind::REIFY, def: e[1], args: cargs[..cargs.len() - 3].to_vec() };
        let f = self.cx.func_id(self.b.m, key);
        let d = self.tmp(TY_PTR);
        self.b.func_addr(d, f);
        Ok(d)
    }

    /// A non-capturing closure as a fn pointer: takes the closure's parameters (no environment) and calls its body
    /// with a pointer to an empty environment.
    pub fn lower_reify_shim(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let (owner, node) = *cx.sess.closures.get(&key.def).ok_or("unknown closure")?;
        let tb = cx.body_of(owner)?;
        let cl = tb.closures.iter().find(|c| c.node == node).cloned().ok_or("closure info")?;
        if !cl.caps.is_empty() {
            return Err("fn pointer to a capturing closure".into());
        }
        let mut fx = Fx::new(cx, m, fid, tb, key.args.clone());
        let ret = fx.mono(cl.ret)?;
        fx.ret_ty = ret;
        let pts = cl.params.iter().map(|&p| fx.mono(p)).collect::<R<Vec<_>>>()?;
        let pls = fx.incoming(&pts, ret)?;
        fx.begin_body();
        let cty = fx.mono(cl.ty)?;
        let env = fx.obj(0, 1);
        let env = fx.addr(env);
        let mut vals = vec![(V::Sc(env, TY_PTR), fx.cx.tcx().mk(tk::PTR_MUT, cty, 0))];
        for (pl, &t) in pls.into_iter().zip(&pts) {
            let tl = fx.tl(t)?;
            vals.push((fx.load_v(pl, &tl), t));
        }
        let f = fx.cx.func_id(fx.b.m, Key { kind: kind::CLOSURE, def: key.def, args: key.args });
        let v = fx.emit_call(crate::call::Target::Direct(f), &vals, ret)?;
        fx.emit_return(Some((v, ret)))?;
        fx.finish()
    }

    /// `kind::TRACK`: the `#[track_caller]` fn `key` called with the parameters and the location of its definition
    /// (where the item starts, after its attributes: rustc's `def_span`).
    pub fn lower_track_shim(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let def = key.def;
        let tb = cx.body_of(def)?;
        let mut fx = Fx::new(cx, m, fid, tb.clone(), key.args.clone());
        let ret = fx.mono(tb.ret)?;
        fx.ret_ty = ret;
        let pts = tb.params.iter().map(|&p| fx.mono(p)).collect::<R<Vec<_>>>()?;
        let pls = fx.incoming(&pts, ret)?;
        fx.begin_body();
        let mut vals = vec![];
        for (pl, &t) in pls.into_iter().zip(&pts) {
            let tl = fx.tl(t)?;
            vals.push((fx.load_v(pl, &tl), t));
        }
        let byte = fx.def_site_byte();
        let (file, line, col) = fx.cx.line_col(byte).unwrap_or_else(|| ("<unknown>".to_string(), 0, 0));
        let off = fx.cx.location_data(fx.b.m, &file, line, col)?;
        let p = fx.tmp(TY_PTR);
        fx.b.global_addr(p, false, off);
        vals.push((V::Sc(p, TY_PTR), fx.cx.loc_ref_ty()?));
        let f = fx.cx.func_id(fx.b.m, Key::item(def, key.args));
        let v = fx.emit_call(crate::call::Target::Direct(f), &vals, ret)?;
        fx.emit_return(Some((v, ret)))?;
        fx.finish()
    }

    /// `kind::VSHIM`: rustc's `VTableShim` of the method `key`, which takes `self` by value: a virtual call passes a
    /// pointer to the object's data (and the caller's location last when the trait declaration tracks, as the method
    /// then does); the shim moves the value out of it and calls the method.
    pub fn lower_vtable_shim(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let def = key.def;
        let tb = cx.body_of(def)?;
        let mut fx = Fx::new(cx, m, fid, tb.clone(), key.args.clone());
        let ret = fx.mono(tb.ret)?;
        fx.ret_ty = ret;
        let mut pts = tb.params.iter().map(|&p| fx.mono(p)).collect::<R<Vec<_>>>()?;
        let self_ty = *pts.first().ok_or("a vtable shim of a method without parameters")?;
        pts[0] = fx.cx.tcx().mk(tk::PTR_MUT, self_ty, 0);
        if fx.cx.track_caller(def) {
            pts.push(fx.cx.loc_ref_ty()?);
        }
        let pls = fx.incoming(&pts, ret)?;
        fx.begin_body();
        let data = fx.ld(pls[0], TY_PTR);
        let stl = fx.tl(self_ty)?;
        let mut vals = vec![(fx.load_v(Pl { b: Base::Ptr(data), off: 0, meta: None }, &stl), self_ty)];
        for (pl, &t) in pls[1..].iter().zip(&pts[1..]) {
            let tl = fx.tl(t)?;
            vals.push((fx.load_v(*pl, &tl), t));
        }
        let f = fx.cx.func_id(fx.b.m, Key::item(def, key.args));
        let v = fx.emit_call(crate::call::Target::Direct(f), &vals, ret)?;
        fx.emit_return(Some((v, ret)))?;
        fx.finish()
    }

    /// `kind::VIRT`: the trait method `key` of a `dyn Tr` as a fn pointer (rustc's `ReifyShim` of the `Virtual`
    /// instance): takes the method's parameters (`Self` the object) and makes the virtual call, through the receiver's
    /// vtable slot.
    pub fn lower_virtual_shim(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let sig = cx.w.ty_of[key.def as usize];
        if sig == 0 || cx.tkind(sig) != tk::FN_PTR {
            return Err("a virtual shim of a method without a signature".into());
        }
        let sig = cx.mono(sig, &key.args)?;
        let l = cx.ent(sig)[1];
        let l = cx.list(l);
        let tb = std::sync::Arc::new(concorde_check::typed::TypedBody::default());
        let mut fx = Fx::new(cx, m, fid, tb, key.args.clone());
        let ret = l[l.len() - 1];
        fx.ret_ty = ret;
        let pts = l[1..l.len() - 1].to_vec();
        let pls = fx.incoming(&pts, ret)?;
        fx.begin_body();
        let mut vals = vec![];
        for (pl, &t) in pls.into_iter().zip(&pts) {
            let tl = fx.tl(t)?;
            vals.push((fx.load_v(pl, &tl), t));
        }
        let v = fx.call_def(key.def, key.args, vals, ret)?;
        fx.emit_return(Some((v, ret)))?;
        fx.finish()
    }

    /// The byte where the body's item starts after its attributes and doc comments (rustc's `def_span`: the
    /// visibility, qualifiers or `fn`).
    fn def_site_byte(&self) -> u32 {
        let start = self.tb.body.span[0][0];
        let base = &self.cx.prov.ex.src.base;
        let mut i = start as usize;
        let at = |i: usize, s: &[u8]| base.get(i..i + s.len()) == Some(s);
        while i < base.len() {
            if base[i].is_ascii_whitespace() {
                i += 1;
            } else if at(i, b"//") {
                while i < base.len() && base[i] != b'\n' {
                    i += 1;
                }
            } else if at(i, b"/*") {
                i += 2;
                while i < base.len() && !at(i, b"*/") {
                    i += 1;
                }
                i += 2;
            } else if at(i, b"#[") || at(i, b"#![") {
                // To the matching `]`, past string literals.
                let mut depth = 0;
                while i < base.len() {
                    match base[i] {
                        b'[' => depth += 1,
                        b']' => {
                            depth -= 1;
                            if depth == 0 {
                                i += 1;
                                break;
                            }
                        }
                        b'"' => {
                            i += 1;
                            while i < base.len() && base[i] != b'"' {
                                i += if base[i] == b'\\' { 2 } else { 1 };
                            }
                        }
                        _ => {}
                    }
                    i += 1;
                }
            } else {
                return i as u32;
            }
        }
        start
    }

    pub fn lower_closure(cx: &mut Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let (owner, node) = *cx.sess.closures.get(&key.def).ok_or("unknown closure")?;
        let tb = cx.body_of(owner)?;
        let cl = tb.closures.iter().find(|c| c.node == node).cloned().ok_or("closure info")?;
        let mut fx = Fx::new(cx, m, fid, tb.clone(), key.args.clone());
        fx.edition = fx.cx.edition_of(owner);
        let ret = fx.mono(cl.ret)?;
        fx.ret_ty = ret;
        let cty = fx.mono(cl.ty)?;
        let ctl = fx.tl(cty)?;
        let rabi = fx.abi_of_ty(ret)?;
        let mut ptys = vec![];
        if rabi == Abi::Ind {
            ptys.push(TY_PTR);
        }
        ptys.push(TY_PTR);
        let mut pts = vec![];
        for &p in &cl.params {
            let t = fx.mono(p)?;
            let tl = fx.tl(t)?;
            ptys.push(match Abi::of(&tl) {
                Abi::Zst => 0xFF,
                Abi::W8 => TY_I64,
                Abi::W16 => TY_I128,
                Abi::Ind => TY_PTR,
            });
            pts.push(t);
        }
        let real: Vec<u8> = ptys.iter().copied().filter(|&t| t != 0xFF).collect();
        let slots = fx.b.params(&real);
        let mut si = 0;
        if rabi == Abi::Ind {
            fx.sret = Some(slots[si]);
            si += 1;
        }
        let env_ptr = slots[si];
        si += 1;
        let mut offs = vec![];
        for i in 0..cl.caps.len() {
            offs.push(fx.field_off(&ctl, 0, i)?);
        }
        fx.clo = Some(CloEnv { info: cl.clone(), env_ptr, offs: offs.clone() });
        fx.begin_body();
        // A `FnOnce` closure owns its by-value captures.
        if cl.kind == 2 {
            fx.own_captures(&cl, env_ptr, &offs, false)?;
        }
        let kids = fx.kids(node);
        let params: Vec<u32> = kids.iter().copied().filter(|&c| fx.nk(c) == k::PARAM).collect();
        // (`F_GEN`: the closure of an `iter!`, a coroutine-closure as an `async` one.)
        let async_cl = fx.fl(node) & (k::F_ASYNC | k::F_GEN) != 0;
        for (pn, &t) in params.iter().zip(&pts) {
            let tl = fx.tl(t)?;
            let pl = match Abi::of(&tl) {
                Abi::Zst => fx.obj(0, 1),
                Abi::Ind => Pl { b: Base::Ptr(slots[si]), off: 0, meta: None },
                _ => Pl { b: Base::Fr(slots[si]), off: 0, meta: None },
            };
            if Abi::of(&tl) != Abi::Zst {
                si += 1;
            }
            // An `async` closure's parameter with a pattern is moved into the future whole.
            if async_cl && concorde_check::coroutine::async_param_whole(&fx.tb.body, *pn) {
                fx.bind_whole(*pn, pl, t);
                continue;
            }
            let pat = fx.kids(*pn)[0];
            fx.bind_param(pat, pl, t)?;
        }
        let body = *kids.last().unwrap();
        let dst = fx.ret_place()?;
        let (v, vt) = fx.expr_dest(body, dst)?;
        fx.emit_return(Some((v, vt)))?;
        fx.finish()?;
        Ok(())
    }

    /// The by-value captures that need drop become drop entries of the body's outermost scope, their flags set (a
    /// `FnOnce` closure's body, a coroutine's): the body drops them at its end unless it moves them out. Returns the
    /// entries.
    /// `rev`: the entries are made last capture first, so they are dropped in capture order (a coroutine's upvars).
    pub fn own_captures(
        &mut self,
        cl: &concorde_check::typed::ClosT,
        env_ptr: Slot,
        offs: &[u32],
        rev: bool,
    ) -> R<Vec<DropEnt>> {
        let order: Vec<usize> = if rev { (0..cl.caps.len()).rev().collect() } else { (0..cl.caps.len()).collect() };
        Ok(self.own_captures_in(cl, env_ptr, offs, &order)?.into_iter().map(|x| x.1).collect())
    }

    /// `own_captures`, the entries made in the order of the capture indices `order`, each with its capture's index.
    pub fn own_captures_in(
        &mut self,
        cl: &concorde_check::typed::ClosT,
        env_ptr: Slot,
        offs: &[u32],
        order: &[usize],
    ) -> R<Vec<(usize, DropEnt)>> {
        let mut ents = vec![];
        for &i in order {
            let cap = &cl.caps[i];
            if cap.kind != VALUE {
                continue;
            }
            let pt = self.mono(cap.place_ty)?;
            // The parameters of an `async fn` (or `async` closure) move from their upvars into locals of the body, as
            // in rustc (`let x = x;`: both have room in the layout, the local only while it is live); the upvars'
            // entries are the unresumed coroutine's, the locals' the body's.
            if self.coro.as_ref().is_some_and(|c| i < c.param_caps) && cap.projs.is_empty() {
                let up = self.cap_field(env_ptr, offs, i);
                let tl = self.tl(pt)?;
                let local = self.obj(tl.size, tl.align);
                self.coro_scoped(local, tl.l.largest_niche);
                self.copy(local, up, tl.size);
                if self.cx.needs_drop(pt) {
                    let flag = self.flag_slot();
                    ents.push((i, self.new_ent(up, pt, flag)));
                }
                if self.nk(cap.var) == k::PARAM {
                    let pat = self.kids(cap.var)[0];
                    self.bind_param(pat, local, pt)?;
                } else {
                    self.coro.as_mut().unwrap().cap_local.insert(i, local);
                    if self.cx.needs_drop(pt) {
                        let flag = self.flag_slot();
                        let one = self.konst(TY_I8, 1);
                        self.b.copy(TY_I8, flag, one);
                        let e = self.new_ent(local, pt, flag);
                        self.scopes[0].push(e);
                        self.lflag.insert(cap.var, flag);
                        self.declare_parts(cap.var, flag);
                    }
                }
                continue;
            }
            // An `async fn`'s parameter moved in whole: `let <pat> = __arg;` (the hidden local is the capture).
            if self.nk(cap.var) == k::PARAM && cap.projs.is_empty() {
                let up = self.cap_field(env_ptr, offs, i);
                let pat = self.kids(cap.var)[0];
                let n0 = self.scopes[0].len();
                self.bind_param(pat, up, pt)?;
                if let Some(&e) = self.scopes[0].get(n0) {
                    ents.push((i, e));
                }
                continue;
            }
            if !self.cx.needs_drop(pt) {
                continue;
            }
            let flag = self.flag_slot();
            let one = self.konst(TY_I8, 1);
            self.b.copy(TY_I8, flag, one);
            let pl = self.cap_field(env_ptr, offs, i);
            let e = self.new_ent(pl, pt, flag);
            self.scopes[0].push(e);
            ents.push((i, e));
            if cap.projs.is_empty() {
                self.lflag.insert(cap.var, flag);
                self.declare_parts(cap.var, flag);
            } else if let Some(p) = self.cap_path(cap.var, &cap.projs) {
                // Moves out of it (`let x = s.a;` with `s.a` captured) clear its flag (`note_move_at`).
                let v = self.binding_root(cap.var);
                self.cap_ents.push((v, p, flag));
            }
        }
        Ok(ents)
    }

    /// The place of capture `i` of the closure whose environment `env_ptr` points at (field offsets `offs`); in a
    /// coroutine body, its upvar object (`Base::Obj`: the layout places it).
    pub fn cap_field(&self, env_ptr: Slot, offs: &[u32], i: usize) -> Pl {
        if self.in_coro() {
            Pl { b: Base::Obj(i as u32), off: 0, meta: None }
        } else {
            Pl { b: Base::Ptr(env_ptr), off: offs[i], meta: None }
        }
    }

    /// Node `n` (a binding, or a parameter an `async fn` moves into its future whole) names the incoming place, owned
    /// by the body's outermost scope.
    pub fn bind_whole(&mut self, n: u32, pl: Pl, t: u32) {
        self.locals.insert(n, (pl, t));
        if self.cx.needs_drop(t) {
            let flag = self.flag_slot();
            let one = self.konst(TY_I8, 1);
            self.b.copy(TY_I8, flag, one);
            self.lflag.insert(n, flag);
            self.declare_parts(n, flag);
            let e = self.new_ent(pl, t, flag);
            self.scopes[0].push(e);
        }
    }

    /// Binds a parameter pattern to the incoming place (a plain identifier takes the place over).
    pub fn bind_param(&mut self, pat: u32, pl: Pl, t: u32) -> R<()> {
        let simple = self.nk(pat) == k::SELF_PARAM
            || (self.nk(pat) == k::PAT_IDENT
                && self.tb.body.res[pat as usize] == 0
                && self.fl(pat) & k::F_HAS_SUB == 0);
        if simple && (self.nk(pat) == k::SELF_PARAM || self.binding_mode(pat, t)? == 0) {
            self.bind_whole(pat, pl, t);
            return Ok(());
        }
        // A pattern parameter is a hidden local holding the argument (`let pat = arg;`): its bindings move parts out
        // of it, and what they leave is dropped after them (rustc declares it before the bindings).
        let origin = if self.cx.needs_drop(t) {
            let flag = self.flag_slot();
            let one = self.konst(TY_I8, 1);
            self.b.copy(TY_I8, flag, one);
            let e = self.new_ent(pl, t, flag);
            self.scopes[0].push(e);
            Some(crate::pat::Origin::Temp(flag, t, Some(vec![])))
        } else {
            None
        };
        let fail = self.b.new_block();
        self.test_pat(pat, pl, t, fail)?;
        self.bind_pat(pat, pl, t, origin)?;
        let cont = self.b.new_block();
        self.goto(cont);
        self.b.place(fail);
        self.b.trap();
        self.b.block();
        self.b.place(cont);
        Ok(())
    }
}

#[allow(dead_code)]
fn _unused(_: Kind<u32>) -> u32 {
    tk::BOOL
}
