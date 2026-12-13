//! Instance resolution for codegen: (trait method, concrete generic arguments) -> the function to call.

use super::consts::lk;
use super::goal::*;
use super::solver::Solver;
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
            CandKind::Impl => match self.leaf_impl(sel.rec, sel.args, item) {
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
                    (lk::FN | lk::FN_MUT | lk::FN_ONCE, tk::CLOSURE) => "closure",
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
