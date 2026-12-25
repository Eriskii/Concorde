//! Drops: flags, scope exits, temporaries, and drop glue instances.

use crate::R;
use crate::fx::{DropEnt, Fx, Pl};
use crate::inst::{Key, kind};
use concorde_check::ast::k;
use concorde_check::typed::TypedBody;
use concorde_codegen::ir::{FuncId, ModuleBuf};
use concorde_codegen::opcodes::*;
use concorde_layout::data::Variants;
use concorde_layout::tycx::Kind;
use concorde_resolve::consts::res;
use concorde_ty::solve_cpu::Instance;

/// Marks a range of `temp_moved` that lies in a temporary box's contents (`note_temp_box_part_move`).
const BOX_PART: u32 = 1 << 31;
impl Fx<'_, '_, '_> {
    /// A fresh local for binding node `node` of type `ty`; types that need drop get a flag and a scope entry.
    pub fn declare_local(&mut self, node: u32, ty: u32) -> R<Pl> {
        let tl = self.tl(ty)?;
        let pl = self.obj(tl.size, tl.align);
        if self.coro.is_some() {
            self.coro_scoped(pl, tl.l.largest_niche);
        }
        self.declare_local_at(node, ty, pl)
    }

    /// Registers binding node `node` of type `ty` at existing storage `pl` (used by `declare_local` and tail NRVO).
    pub fn declare_local_at(&mut self, node: u32, ty: u32, pl: Pl) -> R<Pl> {
        self.locals.insert(node, (pl, ty));
        if self.cx.needs_drop(ty) {
            let flag = self.flag_slot();
            self.lflag.insert(node, flag);
            self.declare_parts(node, flag);
            let e = self.new_ent(pl, ty, flag);
            self.scopes.last_mut().unwrap().push(e);
        }
        Ok(pl)
    }

    /// The local is (re)initialized whole: its flag is set and no part of it is moved out.
    pub fn set_local_flag(&mut self, node: u32) {
        if let Some(&f) = self.lflag.get(&node) {
            self.set_flag(f, 1);
            self.clear_parts(f, &[]);
        }
    }

    pub fn root_local(&self, n: u32) -> Option<u32> {
        let mut c = n;
        loop {
            match self.nk(c) {
                k::E_PAREN | k::E_FIELD | k::E_TUPLE_FIELD => c = self.kids(c)[0],
                // A shorthand field init (`S { name }`) names the local itself.
                k::E_PATH | k::E_FIELD_INIT if self.nk(c) == k::E_PATH || self.kids(c).is_empty() => {
                    let r = self.tb.body.res[c as usize];
                    return (res::class(r) == res::LOCAL).then(|| self.binding_root(res::payload(r)));
                }
                _ => return None,
            }
        }
    }

    /// A value was moved out of the place named by expression `n`: its local is not dropped any more (siblings of a
    /// partially moved field leak, a documented approximation).
    pub fn note_move(&mut self, n: u32) {
        if let Some(v) = self.root_local(n)
            && let Some(&f) = self.lflag.get(&v)
        {
            let z = self.konst(TY_I8, 0);
            self.b.copy(TY_I8, f, z);
            // All of a local of a coroutine body: its storage is not needed once it is read.
            let mut c = n;
            while self.nk(c) == k::E_PAREN {
                c = self.kids(c)[0];
            }
            if self.coro.is_some()
                && self.nk(c) == k::E_PATH
                && let Some(&(pl, _)) = self.locals.get(&v)
            {
                self.coro_moved(pl);
            }
        }
    }

    /// A value was moved out of the place `p` that expression `n` names: out of a local (`note_move`), or out of a
    /// temporary, whose drop then leaves that part out (`self.remove(bucket).0`).
    pub fn note_move_at(&mut self, n: u32, p: Pl, size: u32) {
        if !self.cap_ents.is_empty()
            && let Some((v, projs)) = self.chain_of_named(n)
            && self.note_cap_ent_move(self.binding_root(v), &projs)
        {
            return;
        }
        if self.note_part_move(n) {
            return;
        }
        if self.root_local(n).is_some() {
            self.note_move(n);
        } else {
            self.note_temp_move(p, size);
        }
    }

    pub fn note_temp_move(&mut self, p: Pl, size: u32) {
        // Scan `scopes` (innermost first) then `temps` (newest first) — matching `.temps.chain(.scopes.flatten()).rev()`
        // without allocating a temporary `Vec<DropEnt>`.
        let mut hit = None;
        'search: {
            for scope in self.scopes.iter().rev() {
                for &e in scope.iter().rev() {
                    if e.pl.b == p.b && e.pl.off <= p.off && e.pl.meta.is_none()
                        && let Ok(tl) = self.cx.tl(e.ty)
                        && p.off + size <= e.pl.off + tl.size
                    {
                        hit = Some((e, tl.size));
                        break 'search;
                    }
                }
            }
            for &e in self.temps.iter().rev() {
                if e.pl.b == p.b && e.pl.off <= p.off && e.pl.meta.is_none()
                    && let Ok(tl) = self.cx.tl(e.ty)
                    && p.off + size <= e.pl.off + tl.size
                {
                    hit = Some((e, tl.size));
                    break 'search;
                }
            }
        }
        if let Some((e, esize)) = hit {
            let (flag, rel) = (e.flag, p.off - e.pl.off);
            if rel == 0 && size == esize {
                // All of it: the temporary is moved.
                let z = self.konst(TY_I8, 0);
                self.b.copy(TY_I8, flag, z);
            } else {
                self.temp_moved.entry(flag).or_default().push((rel, size));
            }
        } else if let Some(&(_, bpl, sz)) =
            self.box_temps.iter().rev().find(|&&(b, _, sz)| b == p.b && p.off + size <= sz)
        {
            if p.off == 0 && size == sz {
                // All of a temporary box's contents: the box is freed without dropping them.
                self.note_temp_box_move(bpl);
            } else {
                // A part (`(*gbox((d, 5))).0`): the box drops the rest of its contents, then is freed.
                self.note_temp_box_part_move(bpl, p.off, size);
            }
        }
    }

    /// Drops the fields of the value at `pl` (of type `t`, at offset `rel` of the dropped value) that no range of
    /// `moved` covers; a field a range lies inside is split in turn.
    fn drop_unmoved(&mut self, pl: Pl, t: u32, rel: u32, moved: &[(u32, u32)]) -> R<()> {
        if rel == 0 && moved.contains(&(u32::MAX, 0)) && self.cx.box_inner(t).is_some() {
            // Parts of the contents moved (`note_temp_box_part_move`): the rest of them is dropped first.
            let inner: Vec<(u32, u32)> = moved
                .iter()
                .filter(|&&(o, _)| o & BOX_PART != 0 && o != u32::MAX)
                .map(|&(o, n)| (o & !BOX_PART, n))
                .collect();
            if !inner.is_empty() {
                let (ip, it) = self.box_deref(pl, t)?;
                self.drop_unmoved(ip, it, 0, &inner)?;
            }
            return self.drop_impl(pl, t);
        }
        let tl = self.tl(t)?;
        if moved.iter().any(|&(o, n)| o <= rel && rel + tl.size <= o + n) {
            return Ok(());
        }
        if !moved.iter().any(|&(o, n)| rel <= o && o + n <= rel + tl.size) {
            return self.drop_value(pl, t);
        }
        // A part of this value was moved: it is a struct or tuple without a `Drop` impl (rustc forbids the move
        // otherwise); drop its other fields.
        let fs = match self.cx.kind_of(t) {
            Kind::Adt(a) if a.variants.len() == 1 && !self.cx.has_drop_impl(t) => a.variants[0].clone(),
            Kind::Tuple(v) | Kind::Closure(v) => v,
            _ => return Ok(()),
        };
        for (fi, ft) in fs.into_iter().enumerate() {
            if self.cx.needs_drop(ft) {
                let off = self.field_off(&tl, 0, fi)?;
                self.drop_unmoved(pl.at(off), ft, rel + off, moved)?;
            }
        }
        Ok(())
    }

    pub fn set_flag_for(&mut self, lhs: u32) {
        if let Some(flag) = self.cap_ent_flag(lhs) {
            self.set_flag(flag, 1);
            return;
        }
        if self.nk(lhs) == k::E_PATH
            && let Some(v) = self.root_local(lhs)
        {
            self.set_local_flag(v);
        }
    }

    /// The drop flag of the by-value capture of a `FnOnce` closure's body (`cap_ents`) that the assignment target
    /// `lhs` names whole: `v.0 = v.0;` moved it out, so the old value is no drop, and the new one is the capture's again.
    pub fn cap_ent_flag(&mut self, lhs: u32) -> Option<concorde_codegen::ir::Slot> {
        if self.cap_ents.is_empty() {
            return None;
        }
        let (v, projs) = self.chain_of_named(lhs)?;
        let v = self.binding_root(v);
        let path = self.cap_path(v, &projs)?;
        self.cap_ents.iter().find(|(cv, cp, _)| *cv == v && *cp == path).map(|e| e.2)
    }

    /// Drops the old value of an assignment target (only if initialized, for a local with a flag; for a part of a
    /// local, only the parts not moved out, which are initialized again).
    pub fn drop_assigned(&mut self, lhs: u32, pl: Pl, ty: u32) -> R<()> {
        if let Some(flag) = self.cap_ent_flag(lhs) {
            return self.drop_ent(DropEnt { pl, ty, flag, seq: 0, depth: 0 });
        }
        if self.nk(lhs) == k::E_PATH
            && let Some(v) = self.root_local(lhs)
            && let Some(&flag) = self.lflag.get(&v)
        {
            return self.drop_ent(DropEnt { pl, ty, flag, seq: 0, depth: 0 });
        }
        if !self.part_flags.is_empty()
            && let Some((v, mut path)) = self.move_path(lhs)
            && !path.is_empty()
            && let Some(&whole) = self.lflag.get(&v)
            && self.part_flags.get(&whole).is_some_and(|parts| parts.iter().any(|(p, _)| p.starts_with(&path)))
        {
            let parts = self.part_flags.get(&whole).unwrap().clone();
            self.drop_parts(pl, ty, &mut path, &parts)?;
            self.clear_parts(whole, &path);
            return Ok(());
        }
        self.drop_value(pl, ty)
    }

    pub fn reg_temp(&mut self, pl: Pl, ty: u32) {
        let flag = self.flag_slot();
        self.set_flag(flag, 1);
        let e = self.new_ent(pl, ty, flag);
        self.reg_temp_flag = flag;
        if self.extending {
            self.extend_ent(e);
        } else {
            self.temps.push(e);
        }
    }

    /// Puts `e` where the `let` initializer being lowered extends what it makes: the end of the `let`'s scope
    /// (`extend_to`), before its bindings (`ext_at`).
    pub fn extend_ent(&mut self, e: DropEnt) {
        let si = self.extend_to.min(self.scopes.len() - 1);
        self.coro_extend_obj(e.pl, si);
        match self.ext_at {
            Some((s, ref mut at)) if s == si => {
                self.scopes[si].insert(*at, e);
                *at += 1;
            }
            _ => self.scopes[si].push(e),
        }
    }

    pub fn flush_temps(&mut self, mark: usize) -> R<()> {
        while self.temps.len() > mark {
            let e = self.temps.pop().unwrap();
            self.drop_ent(e)?;
            self.coro_flush_temp_end(&e);
        }
        Ok(())
    }

    /// `if flag { flag = 0; drop_in_place(place) }`
    pub fn drop_ent(&mut self, e: DropEnt) -> R<()> {
        let skip = self.b.new_block();
        self.b.jmp_z(e.flag, skip);
        let z = self.konst(TY_I8, 0);
        self.b.copy(TY_I8, e.flag, z);
        self.dropping.push(e.seq);
        let r = if !self.part_flags.is_empty()
            && let Some(parts) = self.part_flags.get(&e.flag).cloned()
        {
            let open = std::mem::replace(&mut self.open_drop, self.open_temps.contains(&e.flag));
            let r = self.drop_parts(e.pl, e.ty, &mut vec![], &parts).map(|_| self.clear_parts(e.flag, &[]));
            self.open_drop = open;
            r
        } else if !self.fields_only.is_empty() && self.fields_only.contains(&e.flag) {
            self.drop_field_values(e.pl, e.ty)
        } else if !self.temp_moved.is_empty()
            && let Some(moved) = self.temp_moved.get(&e.flag).cloned()
        {
            self.drop_unmoved(e.pl, e.ty, 0, &moved)
        } else if self.async_drops() && self.cx.needs_async_drop(e.ty) {
            self.async_drop_value(e.pl, e.ty)
        } else {
            self.drop_value(e.pl, e.ty)
        };
        self.dropping.pop();
        r?;
        self.enter(skip);
        Ok(())
    }

    fn find_temp_flag(&self, p: Pl) -> Option<concorde_codegen::ir::Slot> {
        self.temps
            .iter()
            .chain(self.scopes.iter().flatten())
            .rev()
            .find(|e| e.pl.b == p.b && e.pl.off == p.off)
            .map(|e| e.flag)
    }

    /// A part of a temporary box's contents was moved out: drop the rest of its contents, then free it.
    pub fn note_temp_box_part_move(&mut self, p: Pl, off: u32, size: u32) {
        if let Some(flag) = self.find_temp_flag(p) {
            let moved = self.temp_moved.entry(flag).or_default();
            if !moved.contains(&(u32::MAX, 0)) {
                moved.push((u32::MAX, 0));
            }
            moved.push((BOX_PART | off, size));
        }
    }

    /// A temporary box whose contents were moved out: its drop only frees it.
    pub fn note_temp_box_move(&mut self, p: Pl) {
        if let Some(flag) = self.find_temp_flag(p) {
            self.temp_moved.entry(flag).or_default().push((u32::MAX, 0));
        }
    }

    fn call_drop_fn(&mut self, f: FuncId, pl: Pl) {
        let a = self.addr(pl);
        match pl.meta {
            Some(m) => self.with_pad(|b| b.call(f, &[(TY_PTR, a), (TY_I64, m)], None)),
            None => self.with_pad(|b| b.call(f, &[(TY_PTR, a)], None)),
        };
    }

    /// Runs the drop glue of the value at `pl`.
    pub fn drop_value(&mut self, pl: Pl, ty: u32) -> R<()> {
        if self.cx.needs_drop(ty) {
            if !self.in_coro()
                && !self.cx.ceval.mode
                && self.cx.opt_policy().inline_max_depth > 0
                && pl.meta.is_none()
                && self.vec_drain_drop_inline(pl, ty)?
            {
                return Ok(());
            }
            let (pl, ty) = if pl.meta.is_none() && (self.cx.is_pm_host || self.cx.opt_policy().icf) {
                let (inner, off) = self.cx.peel_single_drop_wrapper(ty, false);
                (pl.at(off), inner)
            } else {
                (pl, ty)
            };
            let f = self.cx.func_id(self.b.m, Key::new(kind::DROP, ty, vec![]));
            self.call_drop_fn(f, pl);
        }
        Ok(())
    }

    pub fn lower_drop_glue(cx: &mut crate::cx::Cx<'_>, m: &mut ModuleBuf, key: Key, fid: FuncId) -> R<()> {
        let t = key.def;
        let unsized_ = cx.is_unsized(t);
        let tb = std::sync::Arc::new(TypedBody::default());
        let mut fx = Fx::new(cx, m, fid, tb, vec![]);
        fx.ret_ty = concorde_ty::consts::ty::UNIT;
        let (p, meta) = if unsized_ {
            let s = fx.b.params(&[TY_PTR, TY_I64]);
            (s[0], Some(s[1]))
        } else {
            (fx.b.params(&[TY_PTR])[0], None)
        };
        fx.begin_body();
        let pl = Pl { b: crate::fx::Base::Ptr(p), off: 0, meta };
        fx.drop_fields(pl, t)?;
        fx.b.ret();
        fx.b.block();
        fx.finish()?;
        Ok(())
    }

    /// `Drop::drop` (if implemented) and then the fields.
    fn drop_fields(&mut self, pl: Pl, t: u32) -> R<()> {
        // A coroutine drops what its state holds: its body in drop mode (`coro.rs`).
        if self.cx.tcx().coro_of(t).is_some() {
            return self.coro_drop(pl, t);
        }
        // A box's contents first: std's `Drop for Box` only frees the allocation ("the T in the Box is dropped by the
        // compiler before the destructor is run").
        if let Some(inner) = self.cx.box_inner(t)
            && self.cx.needs_drop(inner)
        {
            let (ip, it) = self.box_deref(pl, t)?;
            self.drop_value(ip, it)?;
        }
        if self.unwinds
            && let Some(fields) = self.fields_to_drop(pl, t)?
            && (fields.len() > 1 || (!fields.is_empty() && self.cx.has_drop_impl(t)))
        {
            self.push_scope();
            let si = self.scopes.len() - 1;
            for &(fp, ft) in fields.iter().rev() {
                self.push_scope_ent(si, fp, ft);
            }
            self.drop_impl(pl, t)?;
            let ents = self.scopes.last().unwrap().clone();
            self.drop_in_order(ents.iter().rev().copied())?;
            self.pop_drop_scope();
            return Ok(());
        }
        // An enum's fields are dropped after its `Drop::drop` even when that unwinds.
        if self.unwinds
            && self.cx.has_drop_impl(t)
            && matches!(self.cx.kind_of(t), Kind::Adt(a) if a.variants.len() > 1)
        {
            self.push_scope();
            let si = self.scopes.len() - 1;
            let (flag, e) = self.push_scope_ent(si, pl, t);
            self.fields_only.push(flag);
            self.drop_impl(pl, t)?;
            self.drop_ent(e)?;
            self.pop_drop_scope();
            return Ok(());
        }
        self.drop_impl(pl, t)?;
        self.drop_field_values(pl, t)
    }

    /// The fields of a struct (one variant), tuple or closure value at `pl` that need drop, in declaration order.
    fn fields_to_drop(&mut self, pl: Pl, t: u32) -> R<Option<Vec<(Pl, u32)>>> {
        let (fs, pack) = match self.cx.kind_of(t) {
            Kind::Adt(a) if a.variants.len() == 1 => {
                if matches!(self.tl(t)?.l.variants, Variants::Multiple { .. }) {
                    return Ok(None);
                }
                (a.variants[0].clone(), a.repr.pack)
            }
            Kind::Tuple(v) | Kind::Closure(v) => (v, None),
            _ => return Ok(None),
        };
        let mut out = vec![];
        for (fi, ft) in fs.into_iter().enumerate() {
            if self.cx.needs_drop(ft) {
                let fp = self.field_pl(pl, t, 0, fi)?;
                let fp = if self.cx.is_unsized(ft) { Pl { meta: pl.meta, ..fp } } else { fp };
                let fp = self.aligned_field(fp, ft, pack)?;
                out.push((fp, ft));
            }
        }
        Ok(Some(out))
    }

    /// A field of a packed type may be misaligned: it is dropped from an aligned copy (rustc's glue moves it out
    /// first).
    pub fn aligned_field(&mut self, fp: Pl, ft: u32, pack: Option<u64>) -> R<Pl> {
        let Some(p) = pack else { return Ok(fp) };
        let ftl = self.tl(ft)?;
        if ftl.align as u64 <= p || !ftl.l.is_sized() {
            return Ok(fp);
        }
        let tmp = self.obj(ftl.size, ftl.align);
        self.copy(tmp, fp, ftl.size);
        Ok(tmp)
    }

    /// Calls `<t as Drop>::drop` on the value at `pl`, if `t` implements `Drop`.
    pub fn drop_impl(&mut self, pl: Pl, t: u32) -> R<()> {
        if self.cx.has_drop_impl(t) {
            let drop_tr = self.cx.w.lang_def[concorde_ty::solve_cpu::consts::lk::DROP as usize - 1];
            let m = self.cx.w.trait_fns.get(&drop_tr).and_then(|v| v.first().copied()).ok_or("Drop::drop")?;
            let Instance::Item { def, args } = self.cx.resolve_instance(m, &[t]) else {
                return Err("Drop impl not resolved".into());
            };
            let key = if self.cx.track_caller(def) {
                Key::new(kind::TRACK, def, args)
            } else if self.cx.fast_arg_mask(def) != 0 {
                Key::new(kind::ABI_SHIM, def, args)
            } else {
                Key::item(def, args)
            };
            let f = self.cx.func_id(self.b.m, key);
            self.call_drop_fn(f, pl);
        }
        Ok(())
    }

    pub fn drop_field_values(&mut self, pl: Pl, t: u32) -> R<()> {
        self.drop_field_values_mode(pl, t, false)
    }

    pub(crate) fn drop_field_values_mode(&mut self, pl: Pl, t: u32, async_mode: bool) -> R<()> {
        let drop_one = |this: &mut Self, fp: Pl, ft: u32| -> R<()> {
            if async_mode { this.drop_async_or_sync(fp, ft) } else { this.drop_value(fp, ft) }
        };
        match self.cx.kind_of(t) {
            Kind::Adt(a) => {
                let tl = self.tl(t)?;
                let idx = matches!(tl.l.variants, Variants::Multiple { .. })
                    .then(|| self.variant_index(pl, t))
                    .transpose()?;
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
                            let fp = if !async_mode && self.cx.is_unsized(ft) { Pl { meta: pl.meta, ..fp } } else { fp };
                            let fp = self.aligned_field(fp, ft, a.repr.pack)?;
                            drop_one(self, fp, ft)?;
                        }
                    }
                    self.goto(end);
                    self.b.place(next);
                }
                self.enter(end);
            }
            Kind::Tuple(v) | Kind::Closure(v) => {
                for (fi, &ft) in v.iter().enumerate() {
                    if self.cx.needs_drop(ft) {
                        let fp = self.field_pl(pl, t, 0, fi)?;
                        drop_one(self, fp, ft)?;
                    }
                }
            }
            Kind::Array(e, n) if !async_mode || n.is_some() => {
                let etl = self.tl(e)?;
                self.drop_elems(pl, e, etl.size, None, n.unwrap_or(0), async_mode)?;
            }
            Kind::Slice(e) if !async_mode => {
                let etl = self.tl(e)?;
                self.drop_elems(pl, e, etl.size, pl.meta, 0, false)?;
            }
            Kind::Dyn if !async_mode => {
                let vt = pl.meta.ok_or("dyn drop without a vtable")?;
                let f = self.vtable_fn(vt, 0);
                let z = self.konst(TY_I64, 0);
                let skip = self.b.new_block();
                self.b.jmp_cmp(OP_JMP_EQ, TY_I64, f, z, skip);
                let a = self.addr(pl);
                self.with_pad(|b| b.call_ind(f, &[(TY_PTR, a)], None));
                self.enter(skip);
            }
            _ => {}
        }
        Ok(())
    }

    fn drop_elems(
        &mut self,
        pl: Pl,
        e: u32,
        size: u32,
        len: Option<concorde_codegen::ir::Slot>,
        n: u64,
        async_mode: bool,
    ) -> R<()> {
        let len = len.unwrap_or_else(|| self.konst(TY_I64, n));
        let base = self.addr(pl);
        let i = self.b.slot(TY_I64);
        let z = self.konst(TY_I64, 0);
        self.b.copy(TY_I64, i, z);
        let one = self.konst(TY_I64, 1);
        // When the program unwinds, a panic in an element's drop still drops the elements after it: the rest (a slice
        // behind a flag) is a drop entry while the loop runs.
        let rest = if !async_mode && self.unwinds {
            let (rp, rn) = (self.b.slot(TY_PTR), self.b.slot(TY_I64));
            let flag = self.flag_slot();
            let on = self.konst(TY_I8, 1);
            self.b.copy(TY_I8, flag, on);
            let st = self.cx.tcx().mk(concorde_ty::consts::tk::SLICE, e, 0);
            self.push_scope();
            let ent = self.new_ent(Pl { b: crate::fx::Base::Ptr(rp), off: 0, meta: Some(rn) }, st, flag);
            self.scopes.last_mut().unwrap().push(ent);
            Some((rp, rn))
        } else {
            None
        };
        let (head, body, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
        self.enter(head);
        self.b.jmp_cmp(OP_JMP_ULT, TY_I64, i, len, body);
        self.goto(done);
        self.b.place(body);
        let p = self.scaled_ptr(base, i, size);
        if let Some((rp, rn)) = rest {
            self.b.imm(OP_ADDI, TY_I64, rp, p, size);
            self.b.bin(OP_SUB, TY_I64, rn, len, i);
            self.b.bin(OP_SUB, TY_I64, rn, rn, one);
        }
        let elem = Pl::ptr(p);
        if async_mode {
            self.drop_async_or_sync(elem, e)?;
        } else {
            self.drop_value(elem, e)?;
        }
        self.b.bin(OP_ADD, TY_I64, i, i, one);
        self.goto(head);
        self.b.place(done);
        if rest.is_some() {
            self.pop_drop_scope();
        }
        Ok(())
    }
}
