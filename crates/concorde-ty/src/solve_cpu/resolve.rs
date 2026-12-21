//! Instance resolution for codegen: (trait method, concrete generic arguments) -> the function to call.

use super::consts::lk;
use super::goal::*;
use super::solver::Solver;
use super::unify::{UState, unify_args};
use crate::consts::{UNSET, tk, ty};
use concorde_resolve::consts::dk;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Instance {
    /// A concrete function: the impl's method with the impl's arguments, a trait default, or the item itself.
    Item { def: u32, args: Vec<u32> },
    /// A call through a vtable: the slot (0..2 are drop, size, align) of the trait method.
    Virtual { method: u32, slot: u32 },
    /// A compiler-made body for a builtin impl (fn pointer / fn item calls, clone of builtin types, closures).
    Shim { method: u32, args: Vec<u32>, builtin: &'static str },
    /// Selection did not give a single answer.
    Unresolved(Status, Why),
}

impl Solver<'_> {
    /// Methods of `trait_def` that occupy a vtable slot (no own type parameters, no `where Self: Sized`).
    fn vtable_methods(&self, trait_def: u32) -> Vec<u32> {
        let sized = self.w.lang_def[lk::SIZED as usize - 1];
        self.w
            .trait_fns
            .get(&trait_def)
            .map(|v| {
                v.iter()
                    .copied()
                    .filter(|&m| {
                        self.w.gen_own[m as usize] == 0
                            && !self.w.preds_of(m).iter().any(|p| {
                                p.kind == crate::consts::pk::TRAIT
                                    && p.b == sized
                                    && self.tcx.list(p.a)[0] == ty::SELF_PARAM
                            })
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The supertrait refs of the trait ref `(t, args)` (`args` with `Self` first), their arguments substituted:
    /// `trait A: PartialEq<Foo> + PartialEq<Bar>` has two, `trait Sub<X>: Super<X>` passes its `X` on.
    pub fn super_refs(&mut self, t: u32, args: &[u32]) -> Vec<(u32, Vec<u32>)> {
        let preds: Vec<(u32, u32)> = self
            .w
            .preds_of(t)
            .iter()
            .filter(|p| p.kind == crate::consts::pk::TRAIT && !p.neg && p.tags & crate::consts::pk::TAG_SUPER != 0)
            .filter(|p| !matches!(self.w.lk(p.b), lk::SIZED | lk::META_SIZED | lk::POINTEE_SIZED))
            .map(|p| (p.b, p.a))
            .collect();
        preds
            .into_iter()
            .map(|(b, a)| {
                let l = self.tcx.list(a).to_vec();
                (b, self.tcx.subst_all(&l, args))
            })
            .collect()
    }

    /// Whether `t` or one of its supertraits has methods in a vtable.
    fn has_vtable_entries(&mut self, t: u32) -> bool {
        let mut seen = vec![t];
        let mut i = 0;
        while i < seen.len() {
            let d = seen[i];
            i += 1;
            if !self.vtable_methods(d).is_empty() {
                return true;
            }
            for p in self.w.preds_of(d) {
                if p.kind == crate::consts::pk::TRAIT
                    && !p.neg
                    && p.tags & crate::consts::pk::TAG_SUPER != 0
                    && !seen.contains(&p.b)
                {
                    seen.push(p.b);
                }
            }
        }
        false
    }

    /// The supertrait refs of `(t, args)` (`super_refs`) with their arguments normalized, as rustc elaborates them:
    /// `Middle<<() as Id>::Out>`'s `Supertrait<<() as Id>::Out>` is `Supertrait<()>`.
    pub fn super_refs_norm(&mut self, t: u32, args: &[u32]) -> Vec<(u32, Vec<u32>)> {
        let mut v = self.super_refs(t, args);
        for (_, a) in &mut v {
            for x in a.iter_mut() {
                if *x & crate::consts::CONST_TAG != 0 || self.tcx.arg_flags(*x) & crate::consts::tf::HAS_PROJ == 0 {
                    continue;
                }
                let sol = self.normalize(*x, 0);
                if matches!(sol.ans.status, Status::Ok | Status::Rigid) && sol.ans.term != u32::MAX && sol.ans.term != 0
                {
                    *x = self.term(&sol);
                }
            }
        }
        v
    }

    /// The segments of the vtable of `dyn_ty` in rustc's order (`prepare_vtable_segments`): each trait ref (`Self` =
    /// `dyn_ty`) once, supertraits depth first, each followed by its own methods; a supertrait with methods (its own or
    /// its supertraits') reached after one with methods was emitted also gets a slot for its vptr (rustc's `TraitVPtr`).
    /// Per segment: the trait ref, its first method slot (slots 0..3 are drop glue, size and alignment) and its vptr
    /// slot, if any.
    pub fn vtable_segments(&mut self, dyn_ty: u32) -> Vec<((u32, Vec<u32>), u32, Option<u32>)> {
        let l = self.tcx.list(self.tcx.ent(dyn_ty)[1]).to_vec();
        let parts = super::tcx::dyn_parts(&l);
        let principal = parts.principal;
        let mut out = vec![];
        if principal == u32::MAX || principal == 0 {
            return out;
        }
        let mut pargs = vec![dyn_ty];
        pargs.extend_from_slice(&l[parts.args]);
        struct Frame {
            t: (u32, Vec<u32>),
            emit: bool,
            sup: Vec<(u32, Vec<u32>)>,
            next: usize,
        }
        let root = (principal, pargs);
        let mut visited = vec![root.clone()];
        let mut flag = false;
        let mut slot = 3;
        let sup = self.super_refs_norm(root.0, &root.1);
        let mut stack = vec![Frame { t: root, emit: false, sup, next: 0 }];
        loop {
            // Dive to an unvisited trait without unvisited supertraits.
            loop {
                let top = stack.len() - 1;
                let mut pushed = None;
                while stack[top].next < stack[top].sup.len() {
                    let s = stack[top].sup[stack[top].next].clone();
                    stack[top].next += 1;
                    if !visited.contains(&s) {
                        visited.push(s.clone());
                        pushed = Some(s);
                        break;
                    }
                }
                match pushed {
                    Some(s) => {
                        let sup = self.super_refs_norm(s.0, &s.1);
                        stack.push(Frame { t: s, emit: flag, sup, next: 0 });
                    }
                    None => break,
                }
            }
            // Emit it, and its ancestors until one has an unvisited sibling left.
            loop {
                let Some(fr) = stack.pop() else { return out };
                let first = slot;
                slot += self.vtable_methods(fr.t.0).len() as u32;
                // A trait without entries of its own or of its supertraits (a marker like `Send`) has no vptr, and only
                // a trait with entries makes the later ones need theirs (rustc's `prepare_vtable_segments`).
                let has = self.has_vtable_entries(fr.t.0);
                let vptr = (fr.emit && has).then_some(slot);
                if vptr.is_some() {
                    slot += 1;
                }
                flag |= has;
                out.push((fr.t, first, vptr));
                let Some(parent) = stack.last_mut() else { return out };
                while parent.next < parent.sup.len() && visited.contains(&parent.sup[parent.next]) {
                    parent.next += 1;
                }
                if parent.next < parent.sup.len() {
                    break;
                }
            }
        }
    }

    /// Vtable slot of `method` of the trait ref `(parent, targs)` (`targs` with `Self` first) in the vtable of `dyn
    /// principal` (`vtable_segments`). A method whose trait ref matches no segment exactly takes the first segment of
    /// its trait.
    fn vtable_slot(&mut self, dyn_ty: u32, method: u32, targs: &[u32]) -> Option<u32> {
        let mut first = None;
        for (t, at, _) in self.vtable_segments(dyn_ty) {
            if let Some(i) = self.vtable_methods(t.0).iter().position(|&m| m == method) {
                if t.1 == targs {
                    return Some(at + i as u32);
                }
                first.get_or_insert(at + i as u32);
            }
        }
        first
    }

    /// `leaf_impl` for an ancestor impl whose header leaves parameters that only its where-clauses' projections
    /// determine (rustc's `translate_args` through `fulfill_implication`): `impl<T, U> Trait for T where T:
    /// WithAssoc<Item = U>` above `impl Trait for u8 {}` gives `U = <u8 as WithAssoc>::Item`, normalized with `env`.
    fn leaf_impl_projected(&mut self, rec: u32, sel_args: u32, item: u32, env: u32) -> Option<(u32, Vec<u32>)> {
        use crate::consts::pk;
        let sel = self.w.impls[rec as usize];
        let (tref, sargs) = (self.tcx.list(sel.tref).to_vec(), self.tcx.list(sel_args).to_vec());
        let inst = self.tcx.subst_all(&tref, &sargs);
        let header = |s: &mut Self, r: u32| {
            let imp = s.w.impls[r as usize];
            let mut st = UState::new(s.w.gen_total[imp.def as usize] as usize);
            unify_args(&s.tcx, s.tcx.list(imp.tref), &inst, &mut st, false).then_some(st.pbind)
        };
        // Up the specialization chain; where the index made none (an impl with no `default` items specialized by an
        // empty one), the one other impl of the trait whose header matches and that defines the item.
        let mut r = rec;
        let mut searched = false;
        for _ in 0..16 {
            if self.w.assoc_like(self.w.impls[r as usize].def, item).is_some() {
                break;
            }
            r = match self.w.spec_parent[r as usize] {
                p if p != crate::consts::NONE => p,
                _ => {
                    searched = true;
                    let (exact, blanket) = self.w.impls_for(sel.trait_def, sel.simp);
                    let cands: Vec<u32> = exact
                        .chain(blanket)
                        .map(|j| self.w.tent[j][2])
                        .filter(|&x| {
                            x != r
                                && self.cur_krate.is_none_or(|k| self.w.impl_visible(k, x))
                                && self.w.assoc_like(self.w.impls[x as usize].def, item).is_some()
                        })
                        .collect();
                    let fit: Vec<u32> = cands.into_iter().filter(|&x| header(self, x).is_some()).collect();
                    match fit[..] {
                        [x] => x,
                        _ => return None,
                    }
                }
            };
        }
        if r == rec {
            return None;
        }
        let imp = self.w.impls[r as usize];
        let mut pbind = header(self, r)?;
        // Only handle headers leaving unbound params (headers binding all params belong to `leaf_impl`).
        if !searched && !pbind.contains(&UNSET) {
            return None;
        }
        let preds: Vec<(u32, u32)> = self
            .w
            .preds_of(imp.def)
            .iter()
            .filter(|p| p.kind == pk::PROJ && p.tags & pk::TAG_PRED != 0 && !p.neg)
            .map(|p| (p.a, p.b))
            .collect();
        for _ in 0..4 {
            if !pbind.contains(&UNSET) {
                break;
            }
            let mut progress = false;
            for &(alias, term) in &preds {
                // A term that names unbound parameters (`U`, `&'a T`), on an alias whose parameters are bound.
                if term & crate::consts::CONST_TAG != 0
                    || self.params_bound(term, &pbind)
                    || !self.params_bound(alias, &pbind)
                {
                    continue;
                }
                let a = self.tcx.subst(alias, &pbind);
                let sol = self.normalize(a, env);
                if matches!(sol.ans.status, Status::Ok) && sol.ans.term != UNSET && sol.ans.term != 0 {
                    let t = self.term(&sol);
                    if self.tcx.flags(t) & crate::consts::tf::HAS_INFER != 0 {
                        continue;
                    }
                    let mut st = UState::new(pbind.len());
                    st.pbind = pbind.clone();
                    if unify_args(&self.tcx, &[term], &[t], &mut st, false) {
                        progress |= st.pbind != pbind;
                        pbind = st.pbind;
                    }
                }
            }
            if !progress {
                break;
            }
        }
        if pbind.contains(&UNSET) {
            return None;
        }
        // An impl found by the search (not a recorded parent) must apply: its trait where-clauses must fully evaluate
        // (`eval`, not `select`, so a lone blanket impl whose own nested obligations fail — e.g. `MultiValue: IntoLua`
        // via `impl<T: UserData> IntoLua for T` — does not hijack a concrete impl's inherited trait default method).
        if searched {
            let clauses: Vec<(u32, u32)> = self
                .w
                .preds_of(imp.def)
                .iter()
                .filter(|p| p.kind == pk::TRAIT && p.tags & pk::TAG_PRED != 0 && !p.neg && p.a != 0)
                .map(|p| (p.b, p.a))
                .collect();
            for (tr, a) in clauses {
                let l = self.tcx.list(a).to_vec();
                let args = self.tcx.subst_all(&l, &pbind);
                if self.eval(tr, &args, env).ans.status != Status::Ok {
                    return None;
                }
            }
        }
        Some((r, pbind))
    }

    /// Whether every type parameter in `t` has a binding in `pbind` (a walk of at most 256 nodes).
    fn params_bound(&self, t: u32, pbind: &[u32]) -> bool {
        let mut n = 0u32;
        !self.tcx.visit_nodes(&[t], crate::consts::tf::HAS_PARAM, |tcx, x| {
            n += 1;
            n > 256 || (tcx.kind(x) == tk::PARAM && pbind.get(tcx.ent(x)[1] as usize).is_none_or(|&b| b == UNSET))
        })
    }

    /// Resolves `item<args>` (full argument list, parent first) the way codegen does, with `env` as param env.
    pub fn resolve_instance(&mut self, item: u32, args: &[u32], env: u32) -> Instance {
        let parent = self.w.parent(item);
        if parent == UNSET || self.w.kind(parent) != dk::TRAIT {
            return Instance::Item { def: item, args: args.to_vec() };
        }
        let ntr = self.w.gen_total[parent as usize] as usize;
        let sol = self.select(parent, &args[..ntr.min(args.len())], env);
        let sel = sol.ans;
        if sel.status != Status::Ok {
            return Instance::Unresolved(sel.status, sel.why);
        }
        match sel.cand {
            CandKind::Impl => match self
                .leaf_impl(sel.rec, sel.args, item)
                .or_else(|| self.leaf_impl_projected(sel.rec, sel.args, item, env))
            {
                Some((r, mut a)) => match self.w.assoc_like(self.w.impls[r as usize].def, item) {
                    Some(leaf) => {
                        a.extend_from_slice(&args[ntr..]);
                        Instance::Item { def: leaf, args: a }
                    }
                    None => Instance::Unresolved(Status::Err, Why::MissingItem),
                },
                None if self.w.flags(item) & super::consts::dyf::HAS_VALUE != 0 => {
                    Instance::Item { def: item, args: args.to_vec() }
                }
                None => Instance::Unresolved(Status::Err, Why::MissingItem),
            },
            CandKind::Object => match self.vtable_slot(args[0], item, &args[..ntr.min(args.len())]) {
                Some(slot) => Instance::Virtual { method: item, slot },
                None => Instance::Unresolved(Status::Err, Why::Builtin),
            },
            CandKind::Builtin => {
                let me = self.tcx.kind(args[0]);
                let l = self.w.lk(parent);
                // `Coroutine::resume`, `Future::poll`, `Iterator::next`, `AsyncIterator::poll_next` of a coroutine: its
                // body (the lowerer's `coroutine` shim).
                if self.tcx.coro_of(args[0]).is_some()
                    && matches!(l, lk::COROUTINE | lk::FUTURE | lk::ITERATOR | lk::ASYNC_ITERATOR)
                {
                    // The trait's provided methods (`size_hint`, `collect`, ..) are its defaults.
                    if self.w.flags(item) & super::consts::dyf::HAS_VALUE != 0 {
                        return Instance::Item { def: item, args: args.to_vec() };
                    }
                    return Instance::Shim { method: item, args: args.to_vec(), builtin: "coroutine" };
                }
                // `Field::OFFSET` of a field representing type: the trait's default (`field_offset::<Self>()`).
                if l == lk::FIELD && self.w.flags(item) & super::consts::dyf::HAS_VALUE != 0 {
                    return Instance::Item { def: item, args: args.to_vec() };
                }
                // `AsyncFn*` of a closure, fn item or fn pointer: the call itself (its output is the future).
                let fn_like = matches!(
                    l,
                    lk::FN | lk::FN_MUT | lk::FN_ONCE | lk::ASYNC_FN | lk::ASYNC_FN_MUT | lk::ASYNC_FN_ONCE
                );
                if fn_like && me == tk::CLOSURE {
                    let e = self.tcx.ent(args[0]);
                    let cl = self.tcx.list(e[2]).to_vec();
                    let kind = cl[cl.len() - 3].wrapping_sub(ty::INT0);
                    // By value: the closure is dropped after the call. An `async` closure's `Fn*` and
                    // `AsyncFnOnce` calls return its by-move future, which holds the closure (moved, or copied: an
                    // `Fn` / `FnMut` one has no captures the future would borrow).
                    let once = matches!(l, lk::FN_ONCE | lk::ASYNC_FN_ONCE);
                    let by_move = self.fn_sig(args[0]).and_then(|s| self.by_move_future(args[0], &s)).is_some();
                    if (once && kind < 2) || (by_move && l != lk::ASYNC_FN && l != lk::ASYNC_FN_MUT) {
                        return Instance::Shim { method: item, args: args.to_vec(), builtin: "closure_once" };
                    }
                    return Instance::Item { def: e[1], args: cl[..cl.len() - 3].to_vec() };
                }
                let builtin = match (l, me) {
                    _ if fn_like && matches!(me, tk::FN_PTR | tk::FN_DEF) => "fn_ptr",
                    (lk::CLONE, _) => "clone",
                    (lk::FN_PTR_TRAIT, tk::FN_PTR) => "fn_ptr_addr",
                    _ => "other",
                };
                Instance::Shim { method: item, args: args.to_vec(), builtin }
            }
            _ => Instance::Unresolved(Status::Ok, Why::None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::consts::dyf;
    use super::super::test_util::{WorldB, imp, tcx};
    use super::super::world::NS_VALUE;
    use super::*;
    use crate::consts::{NONE, pk};
    use concorde_resolve::consts::dk;

    #[test]
    fn leaf_impl_projected_evals_nested_blanket_where_clauses() {
        // Models mlua's `IntoLuaMulti` / `IntoLua` / `UserData` hierarchy:
        //   trait UserData {}
        //   trait IntoLua {}
        //   impl<T: UserData> IntoLua for T {}
        //   trait IntoLuaMulti { fn push(self) { /* default */ } }
        //   impl<T: IntoLua> IntoLuaMulti for T { fn push(self) { /* blanket override */ } }
        //   impl IntoLuaMulti for MultiValue { /* inherits default `push` */ }
        //   impl UserData for MyUd {}
        // Resolving `IntoLuaMulti::push::<MultiValue>` must NOT hijack to the blanket impl (whose where-clause
        // `MultiValue: IntoLua` passes `select` via `lone` on `impl<T: UserData> IntoLua for T` but fails `eval`),
        // and must instead resolve to the trait default; `MyUd` must resolve to the blanket override.
        let mut tcx = tcx();
        let p0 = tcx.mk(tk::PARAM, 0, 1);
        let multi_val = tcx.adt(10, &[]);
        let my_ud = tcx.adt(11, &[]);
        let l_p0 = tcx.intern_list(&[p0]);
        let l_mv = tcx.intern_list(&[multi_val]);
        let l_ud = tcx.intern_list(&[my_ud]);
        // Defs:
        //  0: MOD
        //  1: TRAIT UserData
        //  2: TRAIT IntoLua
        //  3: TRAIT IntoLuaMulti
        //  4: ASSOC_FN IntoLuaMulti::push (has default body)
        //  5: IMPL<T: UserData> IntoLua for T
        //  6: IMPL<T: IntoLua> IntoLuaMulti for T
        //  7: ASSOC_FN <T as IntoLuaMulti>::push (blanket override)
        //  8: IMPL IntoLuaMulti for MultiValue (no `push` override)
        //  9: IMPL UserData for MyUd
        // 10: STRUCT MultiValue
        // 11: STRUCT MyUd
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),
                (dk::TRAIT, 0, 2),
                (dk::TRAIT, 0, 3),
                (dk::ASSOC_FN, 3, 4),
                (dk::IMPL, 0, 0),
                (dk::IMPL, 0, 0),
                (dk::ASSOC_FN, 6, 4),
                (dk::IMPL, 0, 0),
                (dk::IMPL, 0, 0),
                (dk::STRUCT, 0, 5),
                (dk::STRUCT, 0, 6),
            ],
            &[0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        );
        wb.w.dflags[4] = dyf::HAS_VALUE;
        wb.w.dflags[7] = dyf::HAS_VALUE;
        wb.w.assoc.insert((3, NS_VALUE | 4), 4);
        wb.w.assoc.insert((6, NS_VALUE | 4), 7);
        wb.imp(imp(&tcx, 5, 2, p0, l_p0, 0));
        wb.imp(imp(&tcx, 6, 3, p0, l_p0, 0));
        wb.imp(imp(&tcx, 8, 3, multi_val, l_mv, 0));
        wb.imp(imp(&tcx, 9, 1, my_ud, l_ud, 0));
        wb.pred(5, pk::TRAIT, pk::TAG_PRED, l_p0, 1);
        wb.pred(6, pk::TRAIT, pk::TAG_PRED, l_p0, 2);
        let w = wb.build();
        let mut s = Solver::new(&w, tcx);

        assert_eq!(
            s.resolve_instance(4, &[multi_val], 0),
            Instance::Item { def: 4, args: vec![multi_val] }
        );
        assert_eq!(
            s.resolve_instance(4, &[my_ud], 0),
            Instance::Item { def: 7, args: vec![my_ud] }
        );
    }
}
