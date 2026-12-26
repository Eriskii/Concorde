//! Unsizing coercions of user structs (rustc's builtin `Unsize` for structs): `S<.., T, ..>: Unsize<S<.., U, ..>>`
//! when only the last field involves `T` and that field's type unsizes (`T: Unsize<U>`, a slice from an array, or a
//! nested struct with such a tail): `&S<A16>` to `&S<dyn Tr>`, `Box<S<[u8; 3]>>` to `Box<S<[u8]>>`, `Rc<[T; N]>`'s
//! `RcInner` behind them.

use crate::ast::NONE;
use crate::cx::{Chk, pk};
use concorde_resolve::consts::dk;
use concorde_ty::consts::{CONST_TAG, UNSET, tk};
use concorde_ty::solve_cpu::Status;
use concorde_ty::solve_cpu::tcx::dyn_parts;

/// How deep nested struct tails are followed (`S<S<S<dyn Tr>>>`); deeper ones are not unsizings here.
const DEPTH: u32 = 8;

impl Chk<'_> {
    /// The type of the last field of the struct type `t` (normalized and shallow-resolved), if `t` is a struct with fields.
    fn last_field_ty(&mut self, t: u32) -> Option<u32> {
        let e = self.ent(t);
        if e[0] != tk::ADT || self.w.kind(e[1]) != dk::STRUCT {
            return None;
        }
        let &f = self.f.fields.get(&e[1])?.last()?;
        let args = self.list(e[2]);
        let ft = self.s.tcx.subst(self.w.ty_of[f as usize], &args);
        let ft = if self.inf.cur_body != UNSET
            && ft & CONST_TAG == 0
            && self.s.tcx.arg_flags(ft) & concorde_ty::consts::tf::HAS_PROJ != 0
        {
            self.norm_now(self.inf.cur_body as usize, ft)
        } else {
            ft
        };
        Some(self.shallow(ft))
    }

    /// Whether generic parameter `param_idx` of struct `adt` appears in its last field and in none of its earlier
    /// fields (e.g. `S` in `QueueInner<T, S: Storage> { ..., buf: UnsafeCell<S::Buffer<Cell<T>>> }` in `heapless`).
    fn is_tail_only_param(&self, adt: u32, param_idx: u32) -> bool {
        let Some(fields) = self.f.fields.get(&adt) else { return false };
        let Some((&last, earlier)) = fields.split_last() else { return false };
        let mentions = |t: u32| {
            t != 0
                && t != UNSET
                && t & CONST_TAG == 0
                && self.s.tcx.any_node(t, concorde_ty::consts::tf::HAS_PARAM, &|tcx, y| {
                    tcx.kind(y) == tk::PARAM && tcx.ent(y)[1] == param_idx
                })
        };
        mentions(self.w.ty_of[last as usize]) && earlier.iter().all(|&f| !mentions(self.w.ty_of[f as usize]))
    }

    /// The type at the end of `t`'s chain of last struct fields (rustc's `struct_tail`), shallow-resolved.
    pub fn struct_tail(&mut self, t: u32) -> u32 {
        let mut t = self.shallow(t);
        for _ in 0..DEPTH {
            match self.last_field_ty(t) {
                Some(n) => t = n,
                None => break,
            }
        }
        t
    }

    /// Trait upcasting (`dyn Sub` to `dyn Super`): verifies `Super` is an elaborated supertrait of `Sub`, auto traits
    /// hold, generic args fit, and associated type bindings agree. Read-only predicate; use [`Self::upcast_unify`] at
    /// coercion/cast sites to unify inferred supertrait args and associated bindings.
    pub fn is_upcast(&mut self, from: u32, to: u32) -> bool {
        let bi = self.inf.cur_body;
        self.check_upcast(bi, from, to, false)
    }

    /// Like [`Self::is_upcast`], unifying supertrait generic arguments and associated-type bindings on success.
    pub fn upcast_unify(&mut self, bi: usize, from: u32, to: u32) -> bool {
        self.check_upcast(bi as u32, from, to, true)
    }

    fn check_upcast(&mut self, bi: u32, from: u32, to: u32, unify: bool) -> bool {
        let (a, b) = (self.shallow(from), self.shallow(to));
        if self.kind(a) != tk::DYN || self.kind(b) != tk::DYN {
            return false;
        }
        let (la, lb) = (self.list(self.ent(a)[1]), self.list(self.ent(b)[1]));
        let none = |p: u32| p == 0 || p == u32::MAX;
        if none(la[0]) || none(lb[0]) || la[0] == lb[0] {
            return false;
        }
        let (pa, pb) = (dyn_parts(&la), dyn_parts(&lb));
        let (aa, ab) = (&la[pa.autos.clone()], &lb[pb.autos.clone()]);
        if !ab.iter().all(|t| aa.contains(t)) {
            if bi == UNSET {
                return false;
            }
            let prev = self.use_eval;
            self.use_eval = true;
            let ok = ab.iter().all(|&t| aa.contains(&t) || self.solve_trait(bi as usize, t, &[a], false) == Status::Ok);
            self.use_eval = prev;
            if !ok {
                return false;
            }
        }
        // Elaborate `from`'s principal trait to confirm `pb.principal` is a supertrait and obtain its substituted args.
        let mut pargs = Vec::with_capacity(1 + pa.args.len());
        pargs.push(a);
        pargs.extend_from_slice(&la[pa.args.clone()]);
        let supers = self.s.elaborate(pa.principal, &pargs);
        let target_args = &lb[pb.args.clone()];
        let mut matched: Option<Vec<u32>> = None;
        for (tr, mut sargs) in supers.iter().cloned() {
            if tr != pb.principal || sargs.len() != 1 + target_args.len() {
                continue;
            }
            if bi != UNSET {
                for x in sargs.iter_mut().skip(1) {
                    if *x & CONST_TAG == 0 && self.s.tcx.arg_flags(*x) & concorde_ty::consts::tf::HAS_PROJ != 0 {
                        *x = self.norm_now(bi as usize, *x);
                    }
                }
            }
            if sargs[1..].iter().zip(target_args).all(|(&x, &y)| self.fits(x, y, 0)) {
                matched = Some(sargs);
                break;
            }
        }
        let Some(sargs) = matched else {
            return false;
        };
        let src_binds = &la[pa.binds.clone()];
        let tgt_binds = &lb[pb.binds.clone()];
        let mut proj_pairs: Vec<(u32, u32)> = Vec::new();
        let mut pending_projs: Vec<(u32, Vec<u32>, u32)> = Vec::new();
        for pair in tgt_binds.chunks_exact(2) {
            let (item, t_term) = (pair[0], pair[1]);
            if let Some(src_pair) = src_binds.chunks_exact(2).find(|c| c[0] == item) {
                let s_term = src_pair[1];
                if !self.fits(s_term, t_term, 0) {
                    return false;
                }
                if unify {
                    proj_pairs.push((s_term, t_term));
                }
            } else if bi != UNSET {
                let owner = self.w.parent(item);
                let alias_args = if owner == pb.principal {
                    Some(sargs.clone())
                } else if self.w.gen_total[owner as usize] == 1 {
                    Some(vec![a])
                } else {
                    supers.iter().find(|(t, _)| *t == owner).map(|(_, a)| a.clone())
                };
                if let Some(aargs) = alias_args {
                    match self.solve_proj(bi as usize, item, &aargs) {
                        Ok(s_term) => {
                            let is_rigid = self.kind(s_term) == tk::ALIAS_PROJ && self.ent(s_term)[1] == item;
                            if !is_rigid {
                                if !self.fits(s_term, t_term, 0) {
                                    return false;
                                }
                                if unify {
                                    proj_pairs.push((s_term, t_term));
                                }
                            } else if unify {
                                pending_projs.push((item, aargs, t_term));
                            }
                        }
                        Err(_) if unify => pending_projs.push((item, aargs, t_term)),
                        Err(_) => {}
                    }
                }
            }
        }
        if unify {
            for (&x, &y) in sargs[1..].iter().zip(target_args) {
                self.unify(x, y);
            }
            for (s_term, t_term) in proj_pairs {
                self.unify(s_term, t_term);
            }
            if bi != UNSET {
                for (item, aargs, t_term) in pending_projs {
                    let alias = self.s.tcx.alias(item, &aargs);
                    self.push_proj(bi as usize, alias, t_term);
                }
            }
        }
        true
    }

    /// `dyn Tr + Send` to `dyn Tr` (rustc's unsizing that drops auto traits; the vtable is the same): both object types
    /// with the same principal, the target's auto traits among the source's. The arguments and the bindings' terms
    /// of the two are unified.
    pub fn drops_autos(&mut self, from: u32, to: u32) -> bool {
        let (a, b) = (self.shallow(from), self.shallow(to));
        if self.kind(a) != tk::DYN || self.kind(b) != tk::DYN || a == b {
            return false;
        }
        let (la, lb) = (self.list(self.ent(a)[1]), self.list(self.ent(b)[1]));
        let (pa, pb) = (dyn_parts(&la), dyn_parts(&lb));
        let (aa, ab) = (&la[pa.autos.clone()], &lb[pb.autos.clone()]);
        // (Dropping the principal too, `dyn Any + Send` to `dyn Send`, keeps the pointer: rustc allows it.)
        let no_principal = |p: u32| p == 0 || p == u32::MAX;
        if (pa.principal != pb.principal && !no_principal(pb.principal)) || (aa == ab && pa.principal == pb.principal) {
            return false;
        }
        if !no_principal(pa.principal) && no_principal(pb.principal) {
            // The principal dropped: each of the target's auto traits is one of the source's or a supertrait of its
            // principal (`dyn Bar` to `dyn Send + Sync` with `trait Bar: Send + Sync`, rustc's elaborated set). The
            // principal's arguments and bindings go with it.
            let (ab, aa) = (ab.to_vec(), aa.to_vec());
            let bi = self.inf.cur_body;
            return ab.iter().all(|&t| {
                aa.contains(&t) || (bi != UNSET && self.solve_trait(bi as usize, t, &[a], false) == Status::Ok)
            });
        }
        if !ab.iter().all(|t| aa.contains(t)) || pa.args.len() != pb.args.len() || pa.binds.len() != pb.binds.len() {
            return false;
        }
        let (ba, bb) = (&la[pa.binds.clone()], &lb[pb.binds.clone()]);
        if ba.iter().step_by(2).ne(bb.iter().step_by(2)) {
            return false;
        }
        for (&x, &y) in la[pa.args].iter().zip(&lb[pb.args]) {
            self.unify(x, y);
        }
        for (&x, &y) in ba.iter().skip(1).step_by(2).zip(bb.iter().skip(1).step_by(2)) {
            self.unify(x, y);
        }
        true
    }

    /// Is `t` dynamically sized through its tail (a slice, `str`, `dyn`)?
    pub fn unsized_tail(&mut self, t: u32) -> bool {
        let tail = self.struct_tail(t);
        matches!(self.kind(tail), tk::SLICE | tk::STR | tk::DYN)
    }

    /// The same struct on both sides, the target unsized, and the source's tail still an inference variable: the
    /// coercion may be a struct unsizing (`&S { a, b: x }` as `&S<dyn Tr>` before `x` is typed), so it waits.
    pub fn struct_unsize_waits(&mut self, from: u32, to: u32) -> bool {
        let (ef, et) = (self.ent(from), self.ent(to));
        if ef[0] != tk::ADT || ef[1] != et[1] || !self.unsized_tail(to) {
            return false;
        }
        // (A literal's class variable is a sized number whatever it becomes: no need to wait.)
        let tail = self.struct_tail(from);
        self.is_unresolved_var(tail) && !self.is_lit_var(tail)
    }

    /// `from: Unsize<to>` for two structs of the same def: their last fields' types unsize (recursively), so the
    /// pointer gets the metadata of the tails.
    pub fn is_struct_unsize(&mut self, from: u32, to: u32) -> bool {
        let (mut a, mut b) = (self.shallow(from), self.shallow(to));
        for _ in 0..DEPTH {
            let (ea, eb) = (self.ent(a), self.ent(b));
            if ea[0] != tk::ADT || ea[1] != eb[1] {
                return false;
            }
            let (Some(fa), Some(fb)) = (self.last_field_ty(a), self.last_field_ty(b)) else { return false };
            match (self.kind(fa), self.kind(fb)) {
                (tk::ARRAY, tk::SLICE) => return true,
                (ka, tk::DYN) => return ka != tk::DYN && (ka != tk::INFER || self.is_lit_var(fa)),
                (tk::ADT, tk::ADT) => (a, b) = (fa, fb),
                _ => return false,
            }
        }
        false
    }

    /// Records the parts of a struct unsizing that must agree: the arguments the tail does not unsize unify, an
    /// array tail's element type unifies with the slice's, and a closure unsized to `dyn Fn*` takes its signature.
    pub fn struct_unsize_unify(&mut self, bi: usize, from: u32, to: u32) {
        let (mut a, mut b) = (self.shallow(from), self.shallow(to));
        for _ in 0..DEPTH {
            let (ea, eb) = (self.ent(a), self.ent(b));
            let (la, lb) = (self.list(ea[2]), self.list(eb[2]));
            let (Some(fa), Some(fb)) = (self.last_field_ty(a), self.last_field_ty(b)) else { return };
            // Arguments equal on both sides, or not part of the tail, unify; the ones the tail unsizes stay apart.
            for (idx, (&x, &y)) in la.iter().zip(lb.iter()).enumerate() {
                let (sx, sy) = (self.shallow(x), self.shallow(y));
                let tail_arg = (sx == fa && sy == fb)
                    || (self.unsized_tail(sy) && !self.unsized_tail(sx))
                    || self.is_tail_only_param(ea[1], idx as u32);
                if !tail_arg {
                    self.unify(x, y);
                }
            }
            match (self.kind(fa), self.kind(fb)) {
                (tk::ARRAY, tk::SLICE) => {
                    let (x, y) = (self.ent(fa)[1], self.ent(fb)[1]);
                    self.unify(x, y);
                    return;
                }
                (tk::ADT, tk::ADT) => (a, b) = (fa, fb),
                _ => {
                    self.unsize_hint(bi, fa, fb);
                    return;
                }
            }
        }
    }

    /// Registers the projection bindings `<from as owner>::item == term` of `dyn` object `to`.
    fn push_dyn_binds(&mut self, bi: usize, from: u32, to: u32) {
        if self.kind(to) != tk::DYN {
            return;
        }
        let l = self.list(self.ent(to)[1]);
        let parts = dyn_parts(&l);
        if parts.principal == NONE || parts.principal == 0 {
            return;
        }
        // A binding of the object that still holds a variable (`Box<dyn Iterator<Item = _>>`) is decided by the
        // source's projection (rustc's `Unsize` selection registers `<Src as Trait>::Item == _`), and so is a source
        // that still holds one (`Box::new(vec![1, 2].into_iter())` as `Box<dyn DoubleEndedIterator<Item = isize>>`
        // makes the literals `isize`). The item may belong to a supertrait without parameters of its own
        // (`dyn DoubleEndedIterator<Item = _>`, `dyn ConditionalSendFuture<Output = Result<T, E>>`).
        let from_open = self.has_vars(from);
        for i in parts.binds.clone().step_by(2) {
            let (item, term) = (l[i], l[i + 1]);
            if !from_open && !self.has_vars(term) {
                continue;
            }
            let owner = self.w.parent(item);
            let alias_args = if owner == parts.principal {
                std::iter::once(from).chain(l[parts.args.clone()].iter().copied()).collect::<Vec<_>>()
            } else if self.w.gen_total[owner as usize] == 1 {
                vec![from]
            } else {
                // A supertrait with parameters of its own (`dyn FnMut(&str) -> Option<_>`: `Output` is
                // `FnOnce<(&str,)>`'s): its arguments from the principal's supertraits. derive_more's `alt(&mut
                // [&mut map(..), ..])` unsizes opaque `impl FnMut(&str) -> Option<O>` parsers.
                let pargs: Vec<u32> = std::iter::once(from).chain(l[parts.args.clone()].iter().copied()).collect();
                match self.s.elaborate(parts.principal, &pargs).into_iter().find(|(t, _)| *t == owner) {
                    Some((_, a)) => a,
                    None => continue,
                }
            };
            let alias = self.s.tcx.alias(item, &alias_args);
            self.push_proj(bi, alias, term);
        }
    }

    /// A source unsized to a `dyn` decides what the object needs of it. A closure unsized to `dyn Fn*(A) -> R`: the
    /// object type is the closure's expected signature (rustc deduces it from the expected type), so selecting
    /// `closure: Unsize<dyn ..>` binds the parameter and return types. Any other source that still has inference
    /// variables (`[{integer}; 2]` as `dyn Foo`) gets the object's principal trait as an obligation, as rustc's
    /// `Unsize` selection registers it, so the impl decides the variables (`impl Foo for [u8; 2]`).
    pub fn unsize_hint(&mut self, bi: usize, from: u32, to: u32) {
        if self.kind(to) == tk::DYN {
            let l = self.list(self.ent(to)[1]);
            let parts = dyn_parts(&l);
            if !parts.autos.is_empty() {
                let li = self.s.tcx.intern_list(&[from]);
                for &auto_tr in &l[parts.autos] {
                    self.push(pk::OBLIG, bi, NONE, auto_tr, li, 0);
                }
            }
        }
        if self.kind(from) == tk::CLOSURE {
            let tr = if self.lang.unsize != 0 { self.lang.unsize } else { self.f.lookup("core::marker::Unsize") };
            let st = if tr != u32::MAX {
                self.use_eval = true;
                let st = self.solve_trait(bi, tr, &[from, to], true);
                self.use_eval = false;
                st
            } else {
                Status::Err
            };
            // A coroutine (`async move { ... }`) or closure unsized to a subtrait object like
            // `dyn ConditionalSendFuture<Output = Result<T, E>>` may not prove `Send`/subtrait bounds before capture
            // analysis settles, so `solve_trait(Unsize)` drops its bindings; still register the object's projection
            // bounds (`<coro as Future>::Output == Result<T, E>`) so the body's return type is inferred.
            if st != Status::Ok || self.s.tcx.coro_of(from).is_some() {
                self.push_dyn_binds(bi, from, to);
            }
            return;
        }
        if self.kind(to) != tk::DYN {
            return;
        }
        let l = self.list(self.ent(to)[1]);
        let parts = dyn_parts(&l);
        if parts.principal == NONE || parts.principal == 0 {
            return;
        }
        self.push_dyn_binds(bi, from, to);
        let open_args = l[parts.args.clone()]
            .iter()
            .any(|&a| if a & CONST_TAG == 0 { self.has_vars(a) } else { self.const_is_var(a) });
        let mut args = vec![from];
        args.extend_from_slice(&l[parts.args]);
        if !self.has_vars(from) && !open_args {
            if self.solve_trait(bi, parts.principal, &args, false) == Status::No {
                let li = self.s.tcx.intern_list(&args);
                self.type_err_here(bi, crate::errors::ek::OBLIG, parts.principal, li);
            }
            return;
        }
        let li = self.s.tcx.intern_list(&args);
        self.push(pk::OBLIG, bi, NONE, parts.principal, li, 0);
    }

    /// Does `t` (resolved) still contain an inference variable? Uses `tf::HAS_INFER` for an O(1) zero-alloc fast path
    /// and walks at most 256 type nodes otherwise.
    pub(crate) fn has_vars(&mut self, t: u32) -> bool {
        use concorde_ty::consts::tf;
        if t == 0 || t == UNSET || t & CONST_TAG != 0 || self.s.tcx.flags(t) & tf::HAS_INFER == 0 {
            return false;
        }
        let r = self.resolve(t);
        if r == 0 || r == UNSET || r & CONST_TAG != 0 || self.s.tcx.flags(r) & tf::HAS_INFER == 0 {
            return false;
        }
        if self.kind(r) == tk::INFER {
            return true;
        }
        let mut todo = vec![r];
        let mut kids = vec![];
        for _ in 0..256 {
            let Some(x) = todo.pop() else { return false };
            if x == 0 || x == UNSET || x & CONST_TAG != 0 || self.s.tcx.flags(x) & tf::HAS_INFER == 0 {
                continue;
            }
            if self.kind(x) == tk::INFER {
                return true;
            }
            kids.clear();
            self.s.tcx.kids(x, &mut kids);
            todo.extend_from_slice(&kids);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use crate::ast::{Body, NONE, k};
    use crate::cx::{Chk, Lang, cm, pk};
    use crate::test_util::{base_tcx, def, empty_facts, empty_world, fn_sig};
    use concorde_resolve::consts::dk;
    use concorde_ty::consts::{coro, tk, ty};
    use concorde_ty::solve_cpu::Solver;
    use concorde_ty::solve_cpu::consts::lk;

    /// Regression for `bevy_asset::loader::{impl#0}::load`:
    /// `Pin<Box<async move { Ok(x.into()) }>> -> Pin<Box<dyn SubFuture<Output = Result<Foo, Bar>>>>`
    /// must unify the coroutine's `Future::Output` with `Result<Foo, Bar>` (deciding `?ok = Foo`) even when
    /// `SubFuture` (e.g. `ConditionalSendFuture: Future + ConditionalSend`) isn't yet proven via `Unsize`.
    #[test]
    fn pin_box_async_subtrait_dyn_unifies_future_output() {
        let mut tcx = base_tcx();
        // Defs: 0=mod, 1=Pin<P>, 2=Box<T>, 3=Result<T, E>, 4=Foo, 5=Bar,
        //       6=Future, 7=Future::Output, 8=SubFuture, 9=fn load, 10=coro_def
        let foo_ty = tcx.adt(4, &[]);
        let bar_ty = tcx.adt(5, &[]);
        let res_foo_bar = tcx.adt(3, &[foo_ty, bar_ty]);
        // `dyn SubFuture<Output = Result<Foo, Bar>>`
        let dyn_list = tcx.intern_list(&[8, 0, 0, 1, 7, res_foo_bar]);
        let dyn_sub = tcx.mk(tk::DYN, dyn_list, 0);
        let box_dyn = tcx.adt(2, &[dyn_sub]);
        let pin_box_dyn = tcx.adt(1, &[box_dyn]);
        let fn_ty = fn_sig(&mut tcx, &[], pin_box_dyn);
        tcx.freeze();

        let mut w = empty_world(11);
        w.lang_def.0[lk::FUTURE as usize - 1] = 6;
        w.lang_def.0[lk::FUTURE_OUTPUT as usize - 1] = 7;
        w.defs[0] = def(dk::MOD, NONE, 0);
        for (d, kind, parent, gen_t) in [
            (1, dk::STRUCT, 0, 1),
            (2, dk::STRUCT, 0, 1),
            (3, dk::ENUM, 0, 2),
            (4, dk::STRUCT, 0, 0),
            (5, dk::STRUCT, 0, 0),
            (6, dk::TRAIT, 0, 1),
            (7, dk::ASSOC_TY, 6, 0),
            (8, dk::TRAIT, 0, 1),
            (9, dk::FN, 0, 0),
            (10, dk::STRUCT, 0, 0),
        ] {
            w.defs[d] = def(kind, parent, 0);
            w.gen_total[d] = gen_t;
        }
        w.lang[6] = lk::FUTURE as u8;
        w.lang[7] = lk::FUTURE_OUTPUT as u8;
        w.ty_of[9] = fn_ty;

        let f = empty_facts(&w);
        let mut b = Body { def: 9, ..Default::default() };
        let fn_n = b.push(k::FN, 0, 0, NONE, [0, 0]);
        let blk = b.push(k::E_BLOCK, 0, 0, fn_n, [0, 0]);
        b.size[blk as usize] = 1;
        b.size[fn_n as usize] = 2;

        let mut lang = Lang::new(&f);
        lang.pin = 1;
        lang.boxed = 2;
        lang.result = 3;

        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.inf.set_body(0);

        // Build `Coro` with `ret = ?ret`, where `?ret` is unified with `Result<?ok, Bar>`.
        let ok_var = chk.fresh();
        let ret_var = chk.fresh();
        let res_ok_bar = chk.adt(3, &[ok_var, bar_ty]);
        chk.unify(ret_var, res_ok_bar);

        let marker = chk.tuple(&[ty::UINT0 + coro::ASYNC, ty::UNIT]);
        let sig_list = chk.s.tcx.intern_list(&[0, ty::UNIT, ret_var]);
        let sig = chk.mk(tk::FN_PTR, sig_list, 0);
        let cl_list = chk.s.tcx.intern_list(&[marker, sig, ty::UNIT]);
        let coro_ty = chk.mk(tk::CLOSURE, 10, cl_list);
        assert!(chk.s.tcx.coro_of(coro_ty).is_some(), "must be recognized as an async coroutine");

        let box_coro = chk.adt(2, &[coro_ty]);
        let pin_box_coro = chk.adt(1, &[box_coro]);
        // Coerce `Pin<Box<Coro>>` -> `Pin<Box<dyn SubFuture<Output = Result<Foo, Bar>>>>`.
        chk.push(pk::COERCE, 0, blk, pin_box_coro, pin_box_dyn, cm::PLAIN);
        chk.run();

        assert_eq!(chk.resolve(ok_var), foo_ty, "`?ok` in `Result<?ok, Bar>` must resolve to `Foo`");
        assert_eq!(chk.resolve(ret_var), res_foo_bar, "coroutine `Future::Output` must resolve to `Result<Foo, Bar>`");
    }
}
