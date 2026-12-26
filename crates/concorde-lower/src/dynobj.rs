//! Trait objects (vtables, unsizing) and overloaded operators, derefs and indexing through trait methods.

use crate::R;
use crate::cx::Cx;
use crate::expr::V;
use crate::fx::{Base, Fx, Pl};
use crate::inst::{Key, kind};
use concorde_check::ast::k;
use concorde_codegen::ir::{ModuleBuf, RelocTarget, Slot};
use concorde_codegen::opcodes::*;
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::Instance;
use concorde_ty::solve_cpu::tcx::dyn_parts;

const OP_METHODS: [&str; 10] = ["add", "sub", "mul", "div", "rem", "shl", "shr", "bitand", "bitxor", "bitor"];
const CMP_METHODS: [&str; 6] = ["eq", "ne", "lt", "le", "gt", "ge"];

impl Cx<'_> {
    pub fn trait_fn(&self, tr: u32, name: &str) -> R<u32> {
        self.w
            .trait_fns
            .get(&tr)
            .and_then(|v| v.iter().copied().find(|&m| self.name_str(m) == name))
            .ok_or_else(|| format!("trait method {name} not found in {}", self.path(tr)))
    }

    /// The function key for the instance a resolved `Item` names (closure stand-in defs are closure bodies).
    pub fn item_key(&self, def: u32, args: Vec<u32>) -> Key {
        if def as usize >= self.w.defs.len() { Key::new(kind::CLOSURE, def, args) } else { Key::item(def, args) }
    }

    /// The vtable of `t` as `dynty` (drop glue, size, align, methods in rustc's slot order), in the data image.
    pub fn vtable(&mut self, m: &mut ModuleBuf, t: u32, dynty: u32) -> R<u32> {
        if let Some(&o) = self.vtables.get(&(t, dynty)) {
            self.log_vtable(o);
            return Ok(o);
        }
        let dl = self.ent(dynty)[1];
        let l = self.list(dl);
        let parts = dyn_parts(&l);
        let principal = parts.principal;
        let mut pargs = vec![dynty];
        pargs.extend_from_slice(&l[parts.args.clone()]);
        // The principal and its supertraits as trait refs, `Self` first (`trait A: PartialEq<Foo> + PartialEq<Bar>`
        // has a segment for each); `dyn Send` (auto traits only) has no principal: drop, size and align.
        let mut traits = if principal == u32::MAX || principal == 0 { vec![] } else { vec![(principal, pargs)] };
        let mut i = 0;
        while i < traits.len() {
            let (tr, args) = traits[i].clone();
            for s in self.lc.tcx.solver.super_refs_norm(tr, &args) {
                if !traits.contains(&s) {
                    traits.push(s);
                }
            }
            i += 1;
        }
        let mut entries: Vec<(u32, u32, Option<Key>, u64, u64)> = vec![];
        let vfe_on = self.opt_policy().vfe;
        let track_devirt = !self.ceval.mode && vfe_on;
        for (tr, dargs) in traits {
            let mut cargs = dargs.clone();
            cargs[0] = t;
            for &meth in self.w.trait_fns.get(&tr).cloned().unwrap_or_default().iter() {
                let Instance::Virtual { slot, .. } = self.resolve_instance(meth, &dargs) else {
                    continue;
                };
                let key = if !self.vtable_method_preds_hold(meth, &cargs) {
                    None
                } else {
                    match self.resolve_instance(meth, &cargs) {
                        // An `extern "rust-call"` trait method (`Fn::call`, `FnMut::call_mut`, `FnOnce::call_once`, ...)
                        // implemented by a real Rust `fn` item (`&mut F`, `&F`, `Box<F>`, `Arc<F>`, custom `impl Fn*`):
                        // the vtable slot receives unpacked `(self_ptr, arg0, arg1, ...)` (matching `dyn Fn*` callers
                        // and builtin `Fn*` shims), while the impl item takes `(self_or_ref, (arg0, arg1, ...))`.
                        // (Closure bodies have `def >= self.w.defs.len()` and already take `(env_ptr, arg0, arg1, ...)`.)
                        Instance::Item { def, .. }
                            if (def as usize) < self.w.defs.len() && self.abi_name(meth) == Some("rust-call") =>
                        {
                            Some(Key::new(kind::ONCE, meth, cargs.clone()))
                        }
                        // A method that tracks where its trait declaration does not: the call through the vtable passes
                        // no location, so the slot is the shim that passes the definition's.
                        Instance::Item { def, args } if self.track_caller(def) && !self.track_caller(meth) => {
                            Some(Key::new(kind::TRACK, def, args))
                        }
                        // A method that takes `self` by value (`unsized_fn_params`): the call passes a pointer to the
                        // object, the shim moves the value out of it.
                        // (A closure's body takes its environment by pointer already.)
                        Instance::Item { def, args }
                            if (def as usize) < self.w.defs.len() && self.self_by_value(meth, &cargs) =>
                        {
                            Some(Key::new(kind::VSHIM, def, args))
                        }
                        // A method whose direct calls use selective non-escaping `ArgAbi::{W24, W32}` needs the
                        // indirect-ABI bridge shim in vtables.
                        Instance::Item { def, args }
                            if (def as usize) < self.w.defs.len() && self.fast_arg_mask(def) != 0 =>
                        {
                            Some(Key::new(kind::ABI_SHIM, def, args))
                        }
                        Instance::Item { def, args } => Some(self.item_key(def, args)),
                        // A builtin `Fn*` impl (a fn pointer or fn item; a `call_once` of a closure): a shim.
                        Instance::Shim { method, args, builtin: "fn_ptr" | "closure_once" } => {
                            Some(Key::new(kind::ONCE, method, args))
                        }
                        // A coroutine's `poll` / `next` / `resume`: its shim takes the value by pointer already.
                        Instance::Shim { args, builtin: "coroutine", .. } => Some(self.coro_key(args[0], kind::CORO_SHIM)),
                        _ => None,
                    }
                };
                let (h_c, h_d) = if vfe_on && slot >= 3 && key.is_some() {
                    (self.dyn_method_sig_hash(meth, &cargs), self.dyn_method_sig_hash(meth, &dargs))
                } else {
                    (0, 0)
                };
                entries.push((slot, meth, key, h_c, h_d));
            }
        }
        // The supertraits' vptrs (rustc's `TraitVPtr`, for upcasting): their vtables are made first (each is a data
        // item of its own, before this one: `merge_data` places an item after those it points at).
        let mut vptrs = vec![];
        for ((tr, args), _, vptr) in self.lc.tcx.solver.vtable_segments(dynty) {
            if let Some(slot) = vptr {
                let args = args.iter().map(|&a| self.norm(a)).collect::<R<Vec<u32>>>()?;
                let sup = self.dyn_of(tr, &args);
                vptrs.push((slot, self.vtable(m, t, sup)?));
            }
        }
        let nslots = entries.iter().map(|e| e.0 + 1).chain(vptrs.iter().map(|v| v.0 + 1)).max().unwrap_or(3).max(3);
        let nslots = nslots as usize;
        let tl = self.tl(t)?;
        let mut bytes = vec![0u8; nslots * 8];
        bytes[8..16].copy_from_slice(&(tl.size as u64).to_le_bytes());
        bytes[16..24].copy_from_slice(&(tl.align as u64).to_le_bytes());
        let off = m.add_data(&bytes, 8);
        self.log_item(off, bytes.len(), 8, crate::merge::ik::CONTENT | crate::merge::ik::IMMUT, 0);
        self.vtable_making();
        if self.needs_drop(t) {
            let f = self.func_id(m, Key::new(kind::DROP, t, vec![]));
            m.add_reloc(off, RelocTarget::Func(f), 0);
        }
        for (slot, meth, key, h_c, h_d) in entries {
            if let Some(key) = key {
                let f = self.func_id(m, key);
                let at = off + slot * 8;
                m.add_reloc(at, RelocTarget::Func(f), 0);
                if slot >= 3 {
                    if self.ceval.mode {
                        if vfe_on {
                            if h_c != 0 && h_c == h_d {
                                self.sh.mark_vtable_ceval_sig(meth, h_d);
                            } else if h_c != 0 && h_d != 0 {
                                self.sh.mark_vtable_ceval_sig(meth, h_c);
                                self.sh.mark_vtable_ceval_sig(meth, h_d);
                            } else {
                                self.sh.mark_vtable_ceval(meth);
                            }
                        } else {
                            self.sh.mark_vtable_ceval(meth);
                        }
                    } else {
                        m.vtable_method_relocs.push((at, meth));
                        if track_devirt {
                            if h_c != 0 && h_c == h_d {
                                m.vtable_method_sigs.push((at, meth, h_d));
                            } else if h_c != 0 && h_d != 0 {
                                // Concrete vs dynamic normalization disagreed (e.g. revealed opaque): poison ONLY the
                                // two affected partitions via `at == u32::MAX` without poisoning unrelated signatures!
                                m.vtable_method_sigs.push((u32::MAX, meth, h_c));
                                m.vtable_method_sigs.push((u32::MAX, meth, h_d));
                            } else {
                                // Unhashable signature: conservatively poison all partitions of `meth`.
                                m.vtable_method_sigs.push((at, meth, 0));
                            }
                        }
                    }
                }
            }
        }
        for (slot, o) in vptrs {
            m.add_reloc(off + slot * 8, RelocTarget::Data(o), 0);
        }
        self.vtables.insert((t, dynty), off);
        self.vtable_made(off);
        Ok(off)
    }
}

impl Cx<'_> {
    /// Structural, shard-independent, region-erased 64-bit hash of virtual trait method `meth`'s non-`Self`
    /// monomorphized instantiation (`args[1..]` + declared non-receiver parameter types + return type).
    /// Invariant under supertrait upcasting (`dyn Sub` -> `dyn Super`) and region subtyping; returns `0` if any
    /// component fails normalization or contains an unresolved alias/param/infer (poisoning `meth` for devirt).
    pub fn dyn_method_sig_hash(&mut self, meth: u32, args: &[u32]) -> u64 {
        let sig = self.w.ty_of.get(meth as usize).copied().unwrap_or(0);
        if sig == 0 || self.tkind(sig) != tk::FN_PTR {
            return 0;
        }
        let Ok(msig) = self.mono(sig, args) else {
            return 0;
        };
        if self.tkind(msig) != tk::FN_PTR {
            return 0;
        }
        let li = self.ent(msig)[1];
        let l = self.list(li);
        if l.len() < 3 {
            return 0;
        }
        let mut h = mix64(0x517c_c1b7_2722_0a95, meth as u64);
        let targs = args.get(1..).unwrap_or(&[]);
        h = mix64(h, targs.len() as u64);
        for &a in targs {
            if a != concorde_ty::consts::UNSET && (a & concorde_ty::consts::CONST_TAG) != 0 {
                if !hash_erased_const(self.tcx(), a & !concorde_ty::consts::CONST_TAG, 0, &mut h) {
                    return 0;
                }
            } else {
                let Ok(na) = self.norm(a) else {
                    return 0;
                };
                if !hash_erased_ty(self.tcx(), na, 0, &mut h) {
                    return 0;
                }
            }
        }
        let rest = &l[2..];
        h = mix64(h, rest.len() as u64);
        for &t in rest {
            let Ok(nt) = self.norm(t) else {
                return 0;
            };
            if !hash_erased_ty(self.tcx(), nt, 0, &mut h) {
                return 0;
            }
        }
        if h == 0 { 1 } else { h }
    }

    /// Whether every non-generic trait `where`-clause on vtable method `meth` holds for concrete receiver args `cargs`.
    /// Leaves unsatisfiable vtable entries (such as `Iterator::__iterator_get_unchecked where Self: TrustedRandomAccessNoCoerce`
    /// on `Skip<Scan<Box<dyn Iterator<Item = u32>>, ...>>`) vacant, matching rustc's `VtblEntry::Vacant`.
    fn vtable_method_preds_hold(&mut self, meth: u32, cargs: &[u32]) -> bool {
        use concorde_ty::consts::{UNSET, pk, tf};
        use concorde_ty::solve_cpu::goal::Status;
        let preds = self.w.preds_of(meth);
        if preds.is_empty() {
            return true;
        }
        for &pr in preds {
            if pr.tags & pk::TAG_PRED == 0 || pr.neg || pr.kind != pk::TRAIT || pr.a == 0 || pr.a == UNSET {
                continue;
            }
            let raw = self.list(pr.a);
            let sub: Vec<u32> = raw.iter().map(|&a| self.tcx().subst(a, cargs)).collect();
            if sub.iter().any(|&a| self.tcx().arg_flags(a) & (tf::HAS_PARAM | tf::HAS_INFER | tf::HAS_ERROR) != 0) {
                continue;
            }
            if self.lc.tcx.solver.eval(pr.b, &sub, 0).ans.status == Status::No {
                return false;
            }
        }
        true
    }

    /// `dyn Tr<..>` for the trait ref `(tr, args)` (`args` with `Self` first), without auto traits or bindings.
    pub fn dyn_of(&mut self, tr: u32, args: &[u32]) -> u32 {
        let mut l = vec![tr, 0, args.len().saturating_sub(1) as u32];
        l.extend_from_slice(args.get(1..).unwrap_or(&[]));
        l.push(0);
        let tcx = self.tcx();
        let lid = tcx.intern_list(&l);
        tcx.mk(tk::DYN, lid, 0)
    }

    /// The slots of the vtable of `dynty`: drop, size and align, then its methods and vptrs.
    pub fn vtable_slots(&mut self, dynty: u32) -> u32 {
        let segs = self.lc.tcx.solver.vtable_segments(dynty);
        let mut n = 3;
        for ((tr, _), first, vptr) in segs {
            let m = self.w.trait_fns.get(&tr).map_or(0, |v| v.len() as u32);
            n = n.max(if m > 0 { first + 1 } else { first }).max(vptr.map_or(0, |v| v + 1));
        }
        n
    }

    /// Whether `t` implements the traits of the object type `dynty` (its principal with its arguments, and its auto
    /// traits), so that it unsizes to it.
    pub fn implements_dyn(&mut self, t: u32, dynty: u32) -> bool {
        use concorde_ty::solve_cpu::goal::Status;
        let lid = self.ent(dynty)[1];
        let l = self.list(lid);
        let parts = dyn_parts(&l);
        let mut goals = vec![];
        if parts.principal != 0 && parts.principal != u32::MAX {
            let mut args = vec![t];
            args.extend_from_slice(&l[parts.args.clone()]);
            goals.push((parts.principal, args));
        }
        for &a in &l[parts.autos.clone()] {
            goals.push((a, vec![t]));
        }
        goals.into_iter().all(|(tr, args)| self.lc.tcx.solver.eval(tr, &args, 0).ans.status == Status::Ok)
    }

    /// `implements_dyn` as rustc's `TypingMode::Reflection` decides it (`try_as_dyn`): an impl applies only when it
    /// holds for any lifetimes, so the principal's impl must not constrain one. Types here have no lifetimes, so the
    /// impl's header is read: a `'static`, a higher-ranked binder (`for<'a> fn(&'a T)`) or a reference in a fn
    /// pointer type (elided, so higher-ranked) makes it lifetime-dependent (`fn(&'static T)` would match an impl for
    /// `for<'a> fn(&'a T)`, which rustc says it does not).
    pub fn implements_dyn_reflect(&mut self, t: u32, dynty: u32) -> bool {
        use concorde_ty::solve_cpu::goal::CandKind;
        if !self.implements_dyn(t, dynty) {
            return false;
        }
        let lid = self.ent(dynty)[1];
        let l = self.list(lid);
        let parts = dyn_parts(&l);
        if parts.principal == 0 || parts.principal == u32::MAX {
            return true;
        }
        let mut args = vec![t];
        args.extend_from_slice(&l[parts.args.clone()]);
        let ans = self.lc.tcx.solver.eval(parts.principal, &args, 0).ans;
        if ans.cand != CandKind::Impl {
            return true;
        }
        let Some(rec) = self.w.impls.get(ans.rec as usize) else { return true };
        let Some(prov) = self.prov.as_ref() else { return true };
        let p = &prov.refs.corpus.parsed;
        let n = rec.node as usize;
        if n >= p.ast.n_nodes {
            return true;
        }
        let (t0, t1) = (p.ast.tok_lo.as_slice()[n] as usize, p.ast.tok_hi.as_slice()[n] as usize);
        let toks: Vec<String> = (t0..t1).map(|i| p.tok_text(i)).take_while(|x| x != "{" && x != "where").collect();
        let mut in_fn_ptr = false;
        for (i, x) in toks.iter().enumerate() {
            match x.as_str() {
                "'static" => return false,
                "for" if toks.get(i + 1).is_some_and(|y| y == "<") => return false,
                "fn" => in_fn_ptr = true,
                "&" if in_fn_ptr => return false,
                _ => {}
            }
        }
        true
    }

    /// Whether a pointer to `from` as a pointer to `to` is trait upcasting (`dyn Sub` to `dyn Super`): a new vtable,
    /// not the same metadata.
    pub fn is_upcast(&mut self, from: u32, to: u32) -> bool {
        if self.tkind(from) != tk::DYN || self.tkind(to) != tk::DYN {
            return false;
        }
        let (fe, te) = (self.ent(from)[1], self.ent(to)[1]);
        let (fl, tl) = (self.list(fe), self.list(te));
        let (fp, tp) = (dyn_parts(&fl), dyn_parts(&tl));
        let none = |p: u32| p == 0 || p == u32::MAX;
        !none(tp.principal) && (fp.principal != tp.principal || fl[fp.args] != tl[tp.args])
    }
}

impl Fx<'_, '_, '_> {
    /// The vtable of `from` as `to` for trait upcasting, from `old`, the vtable of `from`: the same pointer when the
    /// target's vtable is a prefix of it, else its supertrait vptr (rustc's `TraitVPtr`).
    fn upcast_meta(&mut self, from: u32, to: u32, old: Slot) -> R<Slot> {
        if !self.cx.is_upcast(from, to) {
            return Ok(old);
        }
        let te = self.cx.ent(to)[1];
        let tl = self.cx.list(te);
        let tp = dyn_parts(&tl);
        let mut target = vec![from];
        for &a in &tl[tp.args] {
            target.push(self.cx.norm(a)?);
        }
        // rustc's `vtable_trait_upcasting_coercion_new_vptr_slot`: the segment of the target trait ref (arguments
        // normalized) has a vptr, or is a prefix of this vtable.
        for ((tr, args), _, vptr) in self.cx.lc.tcx.solver.vtable_segments(from) {
            if tr != tp.principal || args.len() != target.len() {
                continue;
            }
            let args = args.iter().map(|&a| self.cx.norm(a)).collect::<R<Vec<u32>>>()?;
            if args != target {
                continue;
            }
            return Ok(match vptr {
                None => old,
                Some(slot) => {
                    let p = self.tmp(TY_PTR);
                    self.b.load(TY_PTR, p, old, slot * 8);
                    p
                }
            });
        }
        // A target without methods (`dyn MetaSized`, `dyn Send`-like markers): any vtable serves (drop, size, align).
        if self.cx.lc.tcx.solver.vtable_segments(to).iter().all(|s| s.2.is_none()) && self.cx.vtable_slots(to) == 3 {
            return Ok(old);
        }
        Err(format!("upcast {} to {}: not a supertrait", self.cx.show(from), self.cx.show(to)))
    }

    /// Metadata for unsizing a pointer to `from` into a pointer to `to`; `old` is the source pointer's metadata when
    /// `from` is unsized too (trait upcasting).
    pub fn unsize_meta(&mut self, from: u32, to: u32, old: Option<Slot>) -> R<Slot> {
        match self.cx.tkind(to) {
            tk::DYN if self.cx.tkind(from) == tk::DYN => match old {
                Some(old) => self.upcast_meta(from, to, old),
                None => Err(format!("upcast {} to {} without a vtable", self.cx.show(from), self.cx.show(to))),
            },
            tk::SLICE if self.cx.tkind(from) == tk::ARRAY => {
                let (_, n) = self.array_parts(from)?;
                Ok(self.konst(TY_I64, n))
            }
            tk::DYN => {
                let off = self.cx.vtable(self.b.m, from, to)?;
                let p = self.tmp(TY_PTR);
                self.b.global_addr(p, false, off);
                Ok(p)
            }
            // A struct whose last field unsizes (`S<A16>` to `S<dyn Tr>`, `RcInner<[T; N]>` to `RcInner<[T]>`): the
            // metadata of the tails (rustc's `struct_lockstep_tails`).
            tk::ADT | tk::TUPLE if self.cx.tkind(from) == self.cx.tkind(to) => {
                let (ff, tf) = (self.field_tys(from, 0)?, self.field_tys(to, 0)?);
                match (ff.last(), tf.last()) {
                    (Some(&a), Some(&b)) if a != b => self.unsize_meta(a, b, old),
                    _ => Err(format!("unsize {} to {}", self.cx.show(from), self.cx.show(to))),
                }
            }
            _ => Err(format!("unsize {} to {}", self.cx.show(from), self.cx.show(to))),
        }
    }

    /// A value of `from` unsized to `to`: a pointer gets its metadata (`&[T; N]` to `&[T]`, `&T` to `&dyn Tr`), and a
    /// `CoerceUnsized` struct (`Box<T>`, `Rc<T>`, `NonNull<T>`, ..) is rebuilt with its one pointer field unsized.
    pub fn unsize_value(&mut self, v: V, from: u32, to: u32) -> R<V> {
        if let (Some(fp), Some(tp)) = (self.cx.pointee(from), self.cx.pointee(to)) {
            let (d, old) = self.ptr_parts(v, from)?;
            let meta = self.unsize_meta(fp, tp, old)?;
            return Ok(self.fat_v(d, meta));
        }
        let (fk, tk_) = (self.cx.tkind(from), self.cx.tkind(to));
        if fk != tk::ADT || tk_ != tk::ADT || self.cx.ent(from)[1] != self.cx.ent(to)[1] {
            return Err(format!("unsize {} to {}", self.cx.show(from), self.cx.show(to)));
        }
        let def = self.cx.ent(from)[1];
        // `NonNull` is a transparent raw pointer (its field is a pattern type).
        if self.cx.path(def) == "core::ptr::non_null::NonNull" {
            let (fp, tp) = (self.cx.targs(from)[0], self.cx.targs(to)[0]);
            let (d, old) = match v {
                V::Mem(p) if self.cx.is_unsized(fp) => {
                    let (d, m) = self.load_fat(p);
                    (d, Some(m))
                }
                _ => (self.sc(v, TY_PTR)?, None),
            };
            let meta = self.unsize_meta(fp, tp, old)?;
            return Ok(self.fat_v(d, meta));
        }
        let (ftl, ttl) = (self.tl(from)?, self.tl(to)?);
        let src = self.v_place(v, &ftl);
        let dst = self.obj(ttl.size, ttl.align);
        let (ff, tf) = (self.field_tys(from, 0)?, self.field_tys(to, 0)?);
        for i in 0..ff.len().min(tf.len()) {
            let sp = self.field_pl(src, from, 0, i)?;
            let dp = self.field_pl(dst, to, 0, i)?;
            let (a, b) = (self.tl(ff[i])?, self.tl(tf[i])?);
            if ff[i] == tf[i] || (a.size == 0 && b.size == 0) {
                self.copy(dp, sp, a.size);
            } else {
                let fv = self.load_v(sp, &a);
                let nv = self.unsize_value(fv, ff[i], tf[i])?;
                self.store_v(dp, nv, &b);
            }
        }
        Ok(self.load_v(dst, &ttl))
    }

    pub fn ref_ty(&mut self, t: u32, m: bool) -> u32 {
        self.cx.tcx().mk(if m { tk::REF_MUT } else { tk::REF }, t, 0)
    }

    pub fn ptr_v(&mut self, pl: Pl) -> V {
        let a = self.addr(pl);
        match pl.meta {
            Some(m) => self.fat_v(a, m),
            None => V::Sc(a, TY_PTR),
        }
    }

    pub fn overloaded_deref_ty(&mut self, t: u32) -> R<u32> {
        let dt = self.cx.sess.lang.deref_target;
        let alias = self.cx.tcx().alias(dt, &[t]);
        self.cx.norm(alias)
    }

    fn call_ref_place(&mut self, tr: u32, name: &str, targs: Vec<u32>, args: Vec<(V, u32)>, rt: u32) -> R<Pl> {
        let f = self.cx.trait_fn(tr, name)?;
        let r = self.call_def(f, targs, args, rt)?;
        let (d, m) = self.ptr_parts(r, rt)?;
        Ok(Pl { b: Base::Ptr(d), off: 0, meta: m })
    }

    /// `*Deref::deref(&place)`: the target type and the place it names.
    pub fn overloaded_deref(&mut self, pl: Pl, t: u32, want_mut: bool) -> R<(u32, Pl)> {
        let lang = self.cx.sess.lang.clone();
        let target = self.overloaded_deref_ty(t)?;
        let (tr, name) = if want_mut { (lang.deref_mut, "deref_mut") } else { (lang.deref, "deref") };
        let (rt, selfref) = (self.ref_ty(target, want_mut), self.ref_ty(t, want_mut));
        let arg = self.ptr_v(pl);
        Ok((target, self.call_ref_place(tr, name, vec![t], vec![(arg, selfref)], rt)?))
    }

    pub fn index_call(&mut self, bp: Pl, bt: u32, iv: V, it: u32, et: u32, want_mut: bool) -> R<Pl> {
        let lang = self.cx.sess.lang.clone();
        let (tr, name) = if want_mut { (lang.index_mut, "index_mut") } else { (lang.index, "index") };
        let (rt, selfref) = (self.ref_ty(et, want_mut), self.ref_ty(bt, want_mut));
        let base = self.ptr_v(bp);
        self.call_ref_place(tr, name, vec![bt, it], vec![(base, selfref), (iv, it)], rt)
    }

    pub fn overloaded_binary(&mut self, n: u32, op: u32, l: u32, r: u32, lt: u32, rt: u32) -> R<V> {
        let lang = self.cx.sess.lang.clone();
        let ret = self.nty(n)?;
        if (k::B_EQ..=k::B_GE).contains(&op) {
            let name = CMP_METHODS[(op - k::B_EQ) as usize];
            let tr = lang.ops[op as usize];
            let f = self.cx.trait_fn(tr, name)?;
            let (lr, rr) = (self.ref_ty(lt, false), self.ref_ty(rt, false));
            let (lp, _) = self.place_adj(l)?;
            let (rp, _) = self.place_adj(r)?;
            let (a, b) = (self.ptr_v(lp), self.ptr_v(rp));
            return self.call_def(f, vec![lt, rt], vec![(a, lr), (b, rr)], ret);
        }
        let f = self.cx.trait_fn(lang.ops[op as usize], OP_METHODS[op as usize])?;
        let (lv, _) = self.expr_t(l)?;
        let (rv, _) = self.expr_t(r)?;
        self.call_def(f, vec![lt, rt], vec![(lv, lt), (rv, rt)], ret)
    }

    pub fn overloaded_assign_op(&mut self, op: u32, l: u32, r: u32, lt: u32, rt: u32) -> R<V> {
        let lang = self.cx.sess.lang.clone();
        let name = format!("{}_assign", OP_METHODS[op as usize]);
        let idx = op as usize;
        let f = self.cx.trait_fn(lang.ops_assign[idx], &name)?;
        let mref = self.ref_ty(lt, true);
        // The left place is borrowed first, then the right operand runs (rustc's method call `lhs.add_assign(rhs)`).
        let (lp, _) = self.place_adj(l)?;
        let a = self.ptr_v(lp);
        let (rv, _) = self.expr_t(r)?;
        self.call_def(f, vec![lt, rt], vec![(a, mref), (rv, rt)], concorde_ty::consts::ty::UNIT)
    }
}

impl Cx<'_> {
    /// Whether trait method `meth`, with the trait's arguments `cargs` (`Self` first, a concrete type), takes `self` by
    /// value: its first input is `Self` itself.
    pub(crate) fn self_by_value(&mut self, meth: u32, cargs: &[u32]) -> bool {
        let sig = self.w.ty_of[meth as usize];
        if sig == 0 || self.tkind(sig) != tk::FN_PTR {
            return false;
        }
        let Ok(s) = self.mono(sig, cargs) else { return false };
        let li = self.ent(s)[1];
        let l = self.list(li);
        l.len() >= 3 && cargs.first() == Some(&l[1])
    }
}

#[inline]
fn mix64(h: u64, v: u64) -> u64 {
    let x = (h ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    x ^ (x >> 32)
}

fn hash_erased_const(tcx: &concorde_ty::solve_cpu::Tcx, c: u32, depth: u32, h: &mut u64) -> bool {
    use concorde_ty::consts::ck;
    if depth > 16 || c == 0 {
        return false;
    }
    let l = tcx.list(c);
    if l.len() < 4 || l[0] != ck::VALUE {
        return false;
    }
    *h = mix64(*h, 0xC057);
    if !hash_erased_ty(tcx, l[1], depth + 1, h) {
        return false;
    }
    *h = mix64(*h, (l[2] as u64) | ((l[3] as u64) << 32));
    true
}

fn hash_erased_arg(tcx: &concorde_ty::solve_cpu::Tcx, e: u32, depth: u32, h: &mut u64) -> bool {
    if e != concorde_ty::consts::UNSET && (e & concorde_ty::consts::CONST_TAG) != 0 {
        hash_erased_const(tcx, e & !concorde_ty::consts::CONST_TAG, depth, h)
    } else {
        hash_erased_ty(tcx, e, depth, h)
    }
}

fn hash_erased_ty(tcx: &concorde_ty::solve_cpu::Tcx, t: u32, depth: u32, h: &mut u64) -> bool {
    if depth > 16 || (t as usize) >= tcx.n_ents() {
        return false;
    }
    let [k, a, b, _] = tcx.ent(t);
    *h = mix64(*h, k as u64);
    match k {
        tk::BOOL..=tk::FLOAT | tk::FOREIGN => {
            *h = mix64(*h, ((a as u64) << 32) | (b as u64));
            true
        }
        tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => {
            // Erase regions (`b` on `REF`/`REF_MUT`).
            hash_erased_ty(tcx, a, depth + 1, h)
        }
        tk::ARRAY => {
            if !hash_erased_ty(tcx, a, depth + 1, h) {
                return false;
            }
            if b == 0 {
                *h = mix64(*h, 0);
                true
            } else {
                hash_erased_const(tcx, b, depth + 1, h)
            }
        }
        tk::TUPLE => {
            let elems = tcx.list(a);
            *h = mix64(*h, elems.len() as u64);
            for &e in elems {
                if !hash_erased_ty(tcx, e, depth + 1, h) {
                    return false;
                }
            }
            true
        }
        tk::ADT | tk::CLOSURE | tk::FN_DEF | tk::ALIAS_OPAQUE => {
            *h = mix64(*h, a as u64);
            let elems = tcx.list(b);
            *h = mix64(*h, elems.len() as u64);
            for &e in elems {
                if !hash_erased_arg(tcx, e, depth + 1, h) {
                    return false;
                }
            }
            true
        }
        tk::FN_PTR => {
            // Erase binder (`b`) and `unsafe` bit; hash ABI + variadic + param/ret types.
            let elems = tcx.list(a);
            if elems.len() < 2 {
                return false;
            }
            let abi_hdr = elems[0] & !concorde_ty::consts::fnh::UNSAFE;
            *h = mix64(*h, abi_hdr as u64);
            *h = mix64(*h, elems.len() as u64);
            for &e in &elems[1..] {
                if !hash_erased_ty(tcx, e, depth + 1, h) {
                    return false;
                }
            }
            true
        }
        tk::DYN => {
            // Erase binder/lifetime (`b`), hash principal + auto traits + args + assoc bindings.
            let elems = tcx.list(a);
            if elems.len() < 4 {
                return false;
            }
            let parts = dyn_parts(elems);
            if parts.binds.end > elems.len() {
                return false;
            }
            *h = mix64(*h, parts.principal as u64);
            for &w in &elems[..parts.args.start] {
                *h = mix64(*h, w as u64);
            }
            for &e in &elems[parts.args.clone()] {
                if !hash_erased_arg(tcx, e, depth + 1, h) {
                    return false;
                }
            }
            for pair in elems[parts.binds].chunks(2) {
                *h = mix64(*h, pair[0] as u64);
                if !hash_erased_arg(tcx, pair[1], depth + 1, h) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}
