//! Trait objects (vtables, unsizing) and overloaded operators, derefs and indexing through trait methods.

use crate::R;
use crate::cx::Cx;
use crate::expr::V;
use crate::fx::{Base, Fx, Pl};
use crate::inst::{Key, kind};
use concorde_check::ast::k;
use concorde_codegen::ir::{ModuleBuf, RelocTarget, Slot};
use concorde_codegen::opcodes::*;
use concorde_ty::consts::{pk, tk};
use concorde_ty::solve_cpu::Instance;
use concorde_ty::solve_cpu::tcx::dyn_parts;

const OP_METHODS: [&str; 10] = ["add", "sub", "mul", "div", "rem", "shl", "shr", "bitand", "bitxor", "bitor"];
const CMP_METHODS: [&str; 6] = ["eq", "ne", "lt", "le", "gt", "ge"];

impl Cx<'_> {
    pub fn trait_fn(&self, tr: u32, name: &str) -> R<u32> {
        self.w
            .trait_fns
            .get(&tr)
            .and_then(|v| v.iter().copied().find(|&m| self.name_of(m) == name))
            .ok_or_else(|| format!("trait method {name} not found in {}", self.path(tr)))
    }

    /// The function key for the instance a resolved `Item` names (closure stand-in defs are closure bodies).
    pub fn item_key(&self, def: u32, args: Vec<u32>) -> Key {
        if def as usize >= self.w.defs.len() { Key { kind: kind::CLOSURE, def, args } } else { Key::item(def, args) }
    }

    fn supers(&self, t: u32) -> Vec<u32> {
        self.w
            .preds_of(t)
            .iter()
            .filter(|p| p.kind == pk::TRAIT && !p.neg && p.tags & pk::TAG_SUPER != 0)
            .map(|p| p.b)
            .filter(|&s| !matches!(self.w.lk(s), 1..=3))
            .collect()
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
        let targs: Vec<u32> = l[parts.args.clone()].to_vec();
        // `dyn Send` (auto traits only) has no principal: drop, size and align.
        let mut traits = if principal == u32::MAX || principal == 0 { vec![] } else { vec![principal] };
        let mut i = 0;
        while i < traits.len() {
            for s in self.supers(traits[i]) {
                if !traits.contains(&s) {
                    traits.push(s);
                }
            }
            i += 1;
        }
        let mut entries: Vec<(u32, Option<Key>)> = vec![];
        for (ti, &tr) in traits.iter().enumerate() {
            let extra: &[u32] = if ti == 0 { &targs } else { &[] };
            let mut dargs = vec![dynty];
            dargs.extend_from_slice(extra);
            let mut cargs = vec![t];
            cargs.extend_from_slice(extra);
            for &meth in self.w.trait_fns.get(&tr).cloned().unwrap_or_default().iter() {
                let Instance::Virtual { slot, .. } = self.lc.tcx.solver.resolve_instance(meth, &dargs, 0) else {
                    continue;
                };
                let key = match self.lc.tcx.solver.resolve_instance(meth, &cargs, 0) {
                    Instance::Item { def, .. } if self.track_caller(def) => {
                        return Err(format!(
                            "vtable slot for the #[track_caller] fn {} (needs a shim)",
                            self.path(def)
                        ));
                    }
                    Instance::Item { def, args } => Some(self.item_key(def, args)),
                    // A builtin `Fn*` impl (a fn pointer or fn item; a `call_once` of a closure): a shim.
                    Instance::Shim { method, args, builtin: "fn_ptr" | "closure_once" } => {
                        Some(Key { kind: kind::ONCE, def: method, args })
                    }
                    // A coroutine's `poll` / `next` / `resume`: its shim takes the value by pointer already.
                    Instance::Shim { args, builtin: "coroutine", .. } => Some(self.coro_key(args[0], kind::CORO_SHIM)),
                    _ => None,
                };
                entries.push((slot, key));
            }
        }
        let nslots = entries.iter().map(|e| e.0 + 1).max().unwrap_or(3).max(3) as usize;
        let tl = self.tl(t)?;
        let mut bytes = vec![0u8; nslots * 8];
        bytes[8..16].copy_from_slice(&(tl.size as u64).to_le_bytes());
        bytes[16..24].copy_from_slice(&(tl.align as u64).to_le_bytes());
        let off = m.add_data(&bytes, 8);
        self.log_item(off, bytes.len(), 8, crate::merge::ik::CONTENT, 0);
        self.vtable_making();
        if self.needs_drop(t) {
            let f = self.func_id(m, Key { kind: kind::DROP, def: t, args: vec![] });
            m.add_reloc(off, RelocTarget::Func(f), 0);
        }
        for (slot, key) in entries {
            if let Some(key) = key {
                let f = self.func_id(m, key);
                m.add_reloc(off + slot * 8, RelocTarget::Func(f), 0);
            }
        }
        self.vtables.insert((t, dynty), off);
        self.vtable_made(off);
        Ok(off)
    }
}

impl Fx<'_, '_, '_> {
    /// Metadata for unsizing a pointer to `from` into a pointer to `to`.
    pub fn unsize_meta(&mut self, from: u32, to: u32) -> R<Slot> {
        match self.cx.tkind(to) {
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
                    (Some(&a), Some(&b)) if a != b => self.unsize_meta(a, b),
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
            let (d, _) = self.ptr_parts(v, from)?;
            let meta = self.unsize_meta(fp, tp)?;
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
            let d = self.sc(v, TY_PTR)?;
            let meta = self.unsize_meta(fp, tp)?;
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

    /// `*Deref::deref(&place)`: the target type and the place it names.
    pub fn overloaded_deref(&mut self, pl: Pl, t: u32, want_mut: bool) -> R<(u32, Pl)> {
        let lang = self.cx.sess.lang.clone();
        let target = self.overloaded_deref_ty(t)?;
        let (tr, name) = if want_mut { (lang.deref_mut, "deref_mut") } else { (lang.deref, "deref") };
        let f = self.cx.trait_fn(tr, name)?;
        let (rt, selfref) = (self.ref_ty(target, want_mut), self.ref_ty(t, want_mut));
        let arg = self.ptr_v(pl);
        let r = self.call_def(f, vec![t], vec![(arg, selfref)], rt)?;
        let (d, m) = self.ptr_parts(r, rt)?;
        Ok((target, Pl { b: Base::Ptr(d), off: 0, meta: m }))
    }

    pub fn index_call(&mut self, bp: Pl, bt: u32, iv: V, it: u32, et: u32, want_mut: bool) -> R<Pl> {
        let lang = self.cx.sess.lang.clone();
        let (tr, name) = if want_mut { (lang.index_mut, "index_mut") } else { (lang.index, "index") };
        let f = self.cx.trait_fn(tr, name)?;
        let (rt, selfref) = (self.ref_ty(et, want_mut), self.ref_ty(bt, want_mut));
        let base = self.ptr_v(bp);
        let r = self.call_def(f, vec![bt, it], vec![(base, selfref), (iv, it)], rt)?;
        let (d, m) = self.ptr_parts(r, rt)?;
        Ok(Pl { b: Base::Ptr(d), off: 0, meta: m })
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
        let (rv, _) = self.expr_t(r)?;
        let (lp, _) = self.place_adj(l)?;
        let a = self.ptr_v(lp);
        self.call_def(f, vec![lt, rt], vec![(a, mref), (rv, rt)], concorde_ty::consts::ty::UNIT)
    }
}
