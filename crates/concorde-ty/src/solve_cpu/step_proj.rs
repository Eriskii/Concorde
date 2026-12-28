//! `PROJ` (normalize one projection) and `NORM` (normalize every alias inside a type).

use super::builtin::BiProj;
use super::consts::dyf;
use super::fold::Replace;
use super::goal::*;
use super::solver::{Solver, Step, Work};
use super::tcx::{FxMap, dyn_parts};
use super::unify::{UState, clause_matches, unify_args, with_ustate};
use crate::consts::{CONST_TAG, UNSET, tf, tk};

pub(crate) struct ProjWork {
    pub last: [Option<Key>; 2],
    pub sel: Option<(u32, Answer)>,
}

#[derive(Default)]
pub(crate) struct NormWork {
    pub order: Vec<u32>,
    pub started: bool,
    pub map: FxMap<u32, u32>,
    pub idx: usize,
    pub last: Option<Key>,
    pub failed: bool,
    /// An alias that no answer decides yet (ambiguous, or an impl parameter only the goal's variables determine).
    pub undecided: Option<Answer>,
}

impl Solver<'_> {
    /// The impl (record) in the specialization chain of `rec` that defines `item`, and the impl's arguments.
    pub(crate) fn leaf_impl(&mut self, rec: u32, sel_args: u32, item: u32) -> Option<(u32, Vec<u32>)> {
        let mut r = rec;
        for _ in 0..16 {
            let imp = self.w.impls[r as usize];
            if self.w.assoc_like(imp.def, item).is_some() {
                if r == rec {
                    return Some((r, self.tcx.list(sel_args).to_vec()));
                }
                // The ancestor's header against the selected impl's trait ref (instantiated).
                let sel = self.w.impls[rec as usize];
                let sel_list = self.tcx.list(sel.tref).to_vec();
                let args = self.tcx.list(sel_args).to_vec();
                let inst = self.tcx.subst_all(&sel_list, &args);
                let mut st = UState::new(self.w.gen_total[imp.def as usize] as usize);
                if !unify_args(&self.tcx, self.tcx.list(imp.tref), &inst, &mut st, false) || st.pbind.contains(&UNSET) {
                    return None;
                }
                return Some((r, st.pbind));
            }
            r = self.spec_next(r);
            if r == crate::consts::NONE {
                return None;
            }
        }
        None
    }

    /// Next impl up `r`'s specialization chain (`spec_parent`, or predicate-subsumption order among equal-header peers).
    fn spec_next(&mut self, r: u32) -> u32 {
        let p = self.w.spec_parent[r as usize];
        let im = self.w.impls[r as usize];
        if p != crate::consts::NONE && self.w.impls[p as usize].tref != im.tref {
            return p;
        }
        let (exact, blanket) = self.w.impls_for(im.trait_def, im.simp);
        let cands: Vec<u32> = exact
            .chain(blanket)
            .map(|j| self.w.tent[j][2])
            .filter(|&x| {
                x != r
                    && self.cur_krate.is_none_or(|k| self.w.impl_visible(k, x))
                    && self.w.impls[x as usize].tref == im.tref
                    && self.w.impls[x as usize].flags & 1 == 0
            })
            .collect();
        let anc: Vec<u32> =
            cands.into_iter().filter(|&x| self.preds_follow(r, x) && !self.preds_follow(x, r)).collect();
        let best = anc.iter().copied().find(|&x| anc.iter().all(|&y| y == x || self.preds_follow(x, y)));
        best.unwrap_or(p)
    }

    /// Whether the where-clauses of impl record `b` follow from those of `a` (same header, so the same parameters):
    /// each trait clause of `b` is one of `a`'s elaborated with supertraits, each projection clause one of `a`'s.
    fn preds_follow(&mut self, a: u32, b: u32) -> bool {
        use crate::consts::pk;
        let (da, db) = (self.w.impls[a as usize].def, self.w.impls[b as usize].def);
        let mut have: Vec<(u32, Vec<u32>)> = vec![];
        let mut projs: Vec<(u32, u32)> = vec![];
        for &pr in self.preds(da) {
            if pr.tags & pk::TAG_PRED == 0 || pr.neg {
                continue;
            }
            match pr.kind {
                pk::TRAIT if pr.a != 0 && pr.a != UNSET => {
                    let args = self.tcx.list(pr.a).to_vec();
                    have.extend(self.elaborate(pr.b, &args));
                }
                pk::PROJ => projs.push((pr.a, pr.b)),
                _ => {}
            }
        }
        self.preds(db).iter().copied().filter(|pr| pr.tags & pk::TAG_PRED != 0 && !pr.neg).all(|pr| match pr
            .kind
        {
            pk::TRAIT if pr.a != 0 && pr.a != UNSET => {
                let args = self.tcx.list(pr.a);
                have.iter().any(|(t, a2)| *t == pr.b && a2.as_slice() == args)
            }
            pk::PROJ => projs.contains(&(pr.a, pr.b)),
            _ => true,
        })
    }

    pub(crate) fn step_proj(&mut self, g: u32) -> Step {
        let key = self.nodes[g as usize].key;
        let (item, env) = (key.def(), key.0[2]);
        let mut args_stack = [0u32; 8];
        let args_heap: Vec<u32>;
        let args: &[u32] = {
            let l = self.tcx.list(key.0[1]);
            if l.len() <= 8 {
                args_stack[..l.len()].copy_from_slice(l);
                &args_stack[..l.len()]
            } else {
                args_heap = l.to_vec();
                &args_heap
            }
        };
        let trait_def = self.w.parent(item);
        let ntr = self.w.gen_total[trait_def as usize] as usize;
        if ntr == 0 || args.len() < ntr {
            return Step::Done(Answer::err(Why::Unsupported));
        }
        let (mut reuse, waited_trait) = match std::mem::replace(&mut self.nodes[g as usize].work, Work::None) {
            Work::Proj(p) => (Some(p), false),
            Work::ProjWaitTrait => (None, true),
            _ => (None, false),
        };
        let (mut last, mut sel_opt) = match reuse.as_deref() {
            Some(p) => (p.last, p.sel),
            None => ([None, None], None),
        };
        let save_wait = |node: &mut super::solver::Node,
                         reuse: Option<Box<ProjWork>>,
                         last: [Option<Key>; 2],
                         sel: Option<(u32, Answer)>| {
            let mut pw = reuse.unwrap_or_else(|| Box::new(ProjWork { last, sel }));
            pw.last = last;
            pw.sel = sel;
            node.work = Work::Proj(pw);
            Step::Wait
        };
        let (_, mut sel) = match sel_opt {
            Some(s) => s,
            None => {
                if self.tcx.kind(args[0]) == tk::INFER {
                    return Step::Done(Answer::of(Status::Ambig));
                }
                let l = if args.len() == ntr { key.0[1] } else { self.tcx.intern_args_list(&args[..ntr]) };
                let tkey = Key([op::TRAIT << 24 | trait_def & 0xFF_FFFF, l, env, 0]);
                if waited_trait {
                    last[0] = Some(tkey);
                }
                match self.child(g, tkey, &mut last[0]) {
                    None => {
                        self.nodes[g as usize].work = Work::ProjWaitTrait;
                        return Step::Wait;
                    }
                    Some(s) => {
                        sel_opt = Some(s);
                        s
                    }
                }
            }
        };
        let rigid_ans = |tcx: &mut super::tcx::Tcx| Answer {
            status: Status::Rigid,
            term: tcx.alias(item, args),
            ..Default::default()
        };
        let mut env_term: Option<u32> = None;
        if sel.status == Status::Ok && sel.cand == CandKind::Env {
            // An environment projection equality applies only when it matches the goal directly (`st.deferred`
            // empty) or matches the winning `Clause::Trait` args (whose deferred equalities were already
            // verified by `CANDEVAL`). Unrelated concrete projections can defer against any rigid head
            // including type params (`<() as Has>::X: Convert<Item = U>` does NOT imply `<T as Convert>::Item
            // = U` for `T: Convert`; docs/TYPES.md rule 664).
            let cls = super::solver::env_clauses(self.table.envs, &self.envs, env);
            let win_args = match cls.get(sel.rec as usize) {
                Some(&Clause::Trait { args: wa, .. }) => Some(self.tcx.list(wa)),
                _ => None,
            };
            env_term = with_ustate(0, |st| {
                let mut found = None;
                for &c in cls {
                    if let Clause::Proj { item: it, args: a, term } = c
                        && it == item
                    {
                        let al = self.tcx.list(a);
                        if al == args {
                            found = Some(term);
                            break;
                        }
                        st.reset(0);
                        if clause_matches(&self.tcx, al, args, st)
                            && (st.deferred.is_empty()
                                || win_args.is_some_and(|wa| {
                                    al.len() >= ntr && al[..ntr] == wa[..] && al[ntr..] == args[ntr..]
                                }))
                        {
                            found = Some(term);
                            break;
                        }
                    }
                }
                found
            });
            // If `env` has a trait bound on a concrete/structural type (`Srgb: RgbStandard<Space = Srgb>`,
            // `[T; N]: ArrayExt`) that does NOT constrain this associated item (`TransferFn`, `Item`), do not let
            // the unconstrained `Env` clause shadow a concrete `Impl` (`palette` `rgb.rs:381`,
            // `cast/as_components_traits.rs:222`). Re-select with `skip_env = 1` (still evaluating impl where-clauses
            // in `env`); fall back to rigid if no unique `Impl` applies. Never run `skip_env = 1` when the trait
            // args contain an open inference variable (`UInt<Ul, Bl>: PrivateXor<?0>` in `typenum`), or a narrower
            // concrete impl (`impl PrivateXor<UTerm> for UInt<U, B>`) would hijack `?0` away from the `Env` clause!
            if env_term.is_none()
                && env != 0
                && args[0] != 0
                && args[0] != UNSET
                && args[0] & CONST_TAG == 0
                && !matches!(
                    self.tcx.kind(args[0]),
                    tk::PARAM | tk::ALIAS_PROJ | tk::ALIAS_OPAQUE | tk::ALIAS_FREE | tk::INFER | tk::ERROR
                )
                && !args[..ntr].iter().any(|&a| self.tcx.arg_flags(a) & crate::consts::tf::HAS_INFER != 0)
                // Do not invert an existing `Env` projection equality whose RHS already names this alias
                // (`where C::Scalar: Reduce<I, Bytes = <NonZeroScalar<C> as Reduce<I>>::Bytes>` alongside
                // `impl Reduce<I> for NonZeroScalar<C> { type Bytes = <C::Scalar as Reduce<I>>::Bytes; }` in
                // `elliptic-curve`): keep this alias rigid so both sides normalize to the same canonical term!
                && !cls.iter().any(|&c| {
                    matches!(c, Clause::Proj { term, .. }
                        if term != 0
                            && term & CONST_TAG == 0
                            && self.tcx.flags(term) & tf::HAS_PROJ != 0
                            && self.term_mentions_alias(term, item, args))
                })
            {
                let l = if args.len() == ntr { key.0[1] } else { self.tcx.intern_args_list(&args[..ntr]) };
                // Must use `op::EVAL` (not `op::TRAIT`) so a lone impl's where-clauses are actually proved in `env`
                // (otherwise `impl<I: Iterator> IntoIterator for I` on `&'a F` in `derive_more`/`strsim`, or
                // `impl<T, I: SliceIndex<[T]>> Index<I> for [T]` in `hybrid-array`, or blanket `IntoCam16Unclamped`
                // in `palette` would falsely select by header alone and corrupt rigid `Env` projections!), and
                // require a non-blanket impl (`self_ty != tk::PARAM`).
                let tkey_impl = Key([op::EVAL << 24 | trait_def & 0xFF_FFFF, l, env, 1]);
                match self.child(g, tkey_impl, &mut last[0]) {
                    None => return save_wait(&mut self.nodes[g as usize], reuse, last, sel_opt),
                    Some(s2)
                        if s2.1.status == Status::Ok
                            && s2.1.cand == CandKind::Impl
                            && self.tcx.kind(self.w.impls[s2.1.rec as usize].self_ty) != tk::PARAM =>
                    {
                        sel = s2.1;
                        sel_opt = Some(s2);
                    }
                    Some(_) => return Step::Done(rigid_ans(&mut self.tcx)),
                }
            }
        }
        let term = match sel.status {
            Status::Ok => match sel.cand {
                CandKind::Impl => {
                    let own = &args[ntr..];
                    // Fast path (99.9% of projections): selected impl defines `item` directly — single `assoc_like`
                    // lookup and zero heap allocation when `sel_args.len() + own.len() <= 8`.
                    if let Some(leaf) = self.w.assoc_like(self.w.impls[sel.rec as usize].def, item) {
                        let t = self.w.ty_of[leaf as usize];
                        if t == 0 {
                            None
                        } else {
                            let sl = self.tcx.list(sel.args);
                            let total = sl.len() + own.len();
                            if total <= 8 {
                                let mut a_stack = [0u32; 8];
                                a_stack[..sl.len()].copy_from_slice(sl);
                                a_stack[sl.len()..total].copy_from_slice(own);
                                Some(self.tcx.subst(t, &a_stack[..total]))
                            } else {
                                let mut a = Vec::with_capacity(total);
                                a.extend_from_slice(sl);
                                a.extend_from_slice(own);
                                Some(self.tcx.subst(t, &a))
                            }
                        }
                    } else {
                        match self.leaf_impl(sel.rec, sel.args, item) {
                            Some((r, mut a)) => {
                                let leaf = self.w.assoc_like(self.w.impls[r as usize].def, item).unwrap();
                                a.extend_from_slice(own);
                                let t = self.w.ty_of[leaf as usize];
                                if t == 0 { None } else { Some(self.tcx.subst(t, &a)) }
                            }
                            None => {
                                let t = self.w.ty_of[item as usize];
                                if self.w.flags(item) & dyf::HAS_VALUE == 0 || t == 0 {
                                    None
                                } else {
                                    Some(self.tcx.subst(t, args))
                                }
                            }
                        }
                    }
                }
                CandKind::Env => match env_term {
                    Some(t) => Some(t),
                    None => return Step::Done(rigid_ans(&mut self.tcx)),
                },
                CandKind::Builtin => match self.builtin_proj(item, args) {
                    BiProj::Term(t) => Some(t),
                    // `<T as Pointee>::Metadata` of a type the environment knows to be `Sized` is `()`.
                    BiProj::Rigid
                        if self.w.lk(item) == super::consts::lk::METADATA_TYPE && self.env_has_sized(env, args[0]) =>
                    {
                        Some(crate::consts::ty::UNIT)
                    }
                    BiProj::Rigid => match self.alias_bound_proj(item, args) {
                        Some(t) => Some(t),
                        None => return Step::Done(rigid_ans(&mut self.tcx)),
                    },
                    // An alias-bound selection (`assemble`, `alias_bound_args`) — including lang traits (`Iterator`,
                    // `Future`, `Deref`, `AsyncIterator`) whose `builtin_proj` only handles coroutines/closures and
                    // returns `Unsupported` on `ALIAS_PROJ` (`hybrid-array` `ArraySize::ArrayType<T>: IntoIterator<Item = T>`).
                    BiProj::Unsupported
                        if sel.rec == 0 && (self.w.lk(trait_def) == 0 || self.tcx.kind(args[0]) == tk::ALIAS_PROJ) =>
                    {
                        match self.alias_bound_proj(item, args) {
                            Some(t) => Some(t),
                            None => return Step::Done(rigid_ans(&mut self.tcx)),
                        }
                    }
                    BiProj::Unsupported => return Step::Done(Answer::err(Why::Builtin)),
                },
                CandKind::Object => {
                    let dl = self.tcx.ent(args[0])[1];
                    let direct = {
                        let l = self.tcx.list(dl);
                        let p = dyn_parts(l);
                        l[p.binds].chunks(2).find(|c| c[0] == item).map(|c| c[1])
                    };
                    match direct {
                        Some(t) => Some(t),
                        None => {
                            let (principal, pargs_stack, pargs_len, pargs_heap) = {
                                let l = self.tcx.list(dl);
                                let p = dyn_parts(l);
                                let pa = &l[p.args];
                                if pa.len() <= 8 {
                                    let mut buf = [0u32; 8];
                                    buf[..pa.len()].copy_from_slice(pa);
                                    (p.principal, buf, pa.len(), Vec::new())
                                } else {
                                    (p.principal, [0u32; 8], 0, pa.to_vec())
                                }
                            };
                            let pargs: &[u32] =
                                if pargs_heap.is_empty() { &pargs_stack[..pargs_len] } else { &pargs_heap };
                            match self.object_super_binding(args[0], principal, pargs, item) {
                                Some(t) => Some(t),
                                None => return Step::Done(rigid_ans(&mut self.tcx)),
                            }
                        }
                    }
                }
                _ => return Step::Done(rigid_ans(&mut self.tcx)),
            },
            Status::No => return Step::Done(Answer::of(Status::No)),
            // Unique impl selected with partial args (other impl params still `UNSET` while waiting on goal infer
            // vars, e.g. `tower::util::MapFuture`'s `impl<R, S, F, T, E, Fut> Service<R>` binding `Fut = ?0` before
            // `T`/`E` resolve): project any assoc type whose RHS only references bound parameters so outer unsize /
            // projection equalities (`?0 = BoxFuture<...>`) can break the inference cycle.
            Status::Ambig if sel.cand == CandKind::Impl && sel.args != 0 && sel.args != UNSET => {
                match self.w.assoc_like(self.w.impls[sel.rec as usize].def, item) {
                    Some(leaf) => {
                        let t = self.w.ty_of[leaf as usize];
                        if t == 0 {
                            return Step::Done(Answer::of(Status::Ambig));
                        }
                        let sl = self.tcx.list(sel.args);
                        let own = &args[ntr..];
                        let total = sl.len() + own.len();
                        let sub = if total <= 8 {
                            let mut a_stack = [0u32; 8];
                            a_stack[..sl.len()].copy_from_slice(sl);
                            a_stack[sl.len()..total].copy_from_slice(own);
                            self.tcx.subst_checked(t, &a_stack[..total])
                        } else {
                            let mut a = Vec::with_capacity(total);
                            a.extend_from_slice(sl);
                            a.extend_from_slice(own);
                            self.tcx.subst_checked(t, &a)
                        };
                        match sub {
                            Some(sub) => Some(sub),
                            None => return Step::Done(Answer::of(Status::Ambig)),
                        }
                    }
                    None => return Step::Done(Answer::of(Status::Ambig)),
                }
            }
            Status::Ambig => return Step::Done(Answer::of(Status::Ambig)),
            // An impl whose parameters only the goal's variables determine (the caller may wait for them).
            Status::Err if sel.why == Why::Unbound => return Step::Done(Answer::err(Why::Unbound)),
            _ => return Step::Done(Answer::err(Why::Child)),
        };
        let Some(term) = term else { return Step::Done(Answer::err(Why::Unsupported)) };
        let term = self.apply_revealed_opaques(term);
        let ok = |term| Answer { status: Status::Ok, term, binds: sel.binds, ..Default::default() };
        if term & CONST_TAG == 0 && self.tcx.flags(term) & tf::HAS_PROJ != 0 {
            let (canon, vars) = self.tcx.canonicalize_one(term);
            let cenv = self.child_env(env, &[canon]);
            match self.child(g, Key([op::NORM << 24, canon, cenv, 0]), &mut last[1]) {
                None => return save_wait(&mut self.nodes[g as usize], reuse.take(), last, sel_opt),
                Some((_, a)) if a.status == Status::Ok => {
                    let t = self.tcx.uncanon(a.term, &vars);
                    return Step::Done(ok(t));
                }
                Some((_, a)) if a.status == Status::Ambig => return Step::Done(Answer::of(Status::Ambig)),
                Some((_, a)) if a.status == Status::Err && a.why == Why::Unbound => {
                    return Step::Done(Answer::err(Why::Unbound));
                }
                // Multi-hop cycle (`A -> B -> ... -> A`) introduced by `Env -> Impl` (`skip_env = 1`) fallback:
                // `CandKind::Env` already proved this projection valid, so keep it rigid rather than failing.
                Some(_) if last[0].is_some_and(|k| k.0[3] != 0) && self.nodes[g as usize].cyc => {
                    return Step::Done(rigid_ans(&mut self.tcx));
                }
                Some(_) => return Step::Done(Answer::err(Why::Child)),
            }
        }
        Step::Done(ok(term))
    }

    /// Whether `t` contains the exact alias projection `(item, args)`.
    fn term_mentions_alias(&self, t: u32, item: u32, args: &[u32]) -> bool {
        fn walk(tcx: &super::tcx::Tcx, t: u32, item: u32, args: &[u32], depth: u8) -> bool {
            if depth > 16 || t == 0 || t == UNSET || t & CONST_TAG != 0 || tcx.flags(t) & tf::HAS_PROJ == 0 {
                return false;
            }
            let e = tcx.ent(t);
            if e[0] == tk::ALIAS_PROJ && e[1] == item && e[2] != 0 && e[2] != UNSET && tcx.list(e[2]) == args {
                return true;
            }
            let mut kids = Vec::new();
            tcx.kids(t, &mut kids);
            kids.into_iter().any(|k| walk(tcx, k, item, args, depth + 1))
        }
        walk(&self.tcx, t, item, args, 0)
    }

    /// Binding of `item` declared by the object's principal trait or one of its elaborated supertraits.
    fn object_super_binding(&mut self, obj: u32, principal: u32, pargs: &[u32], item: u32) -> Option<u32> {
        if principal == 0 || principal == u32::MAX {
            return None;
        }
        let mut first = vec![obj];
        first.extend_from_slice(pargs);
        for (t, targs) in self.elaborate(principal, &first) {
            for c in self.super_projs(t, &targs) {
                if let Clause::Proj { item: it, args, term } = c
                    && it == item
                    && self.tcx.list(args).first() == Some(&obj)
                {
                    return Some(term);
                }
            }
        }
        None
    }

    /// Aliases of `t`, innermost first, each once.
    fn aliases_post_order(&self, t: u32) -> Vec<u32> {
        if t == UNSET || t == 0 || t & CONST_TAG != 0 || self.tcx.flags(t) & tf::HAS_PROJ == 0 {
            return Vec::new();
        }
        // Fast path: bare leaf projection with no nested projections in its arguments (avoids `FxMap` + `stack`).
        let e = self.tcx.ent(t);
        if e[0] == tk::ALIAS_PROJ
            && (e[2] == 0
                || e[2] == UNSET
                || self.tcx.list(e[2]).iter().all(|&x| self.tcx.arg_flags(x) & tf::HAS_PROJ == 0))
        {
            return vec![t];
        }
        let mut out = Vec::new();
        let mut seen: FxMap<u32, ()> = FxMap::default();
        let mut stack: Vec<(u32, bool)> = vec![(t, false)];
        let mut kids = Vec::new();
        while let Some((x, done)) = stack.pop() {
            if x == UNSET || x == 0 || x & CONST_TAG != 0 || self.tcx.flags(x) & tf::HAS_PROJ == 0 {
                continue;
            }
            if done {
                if self.tcx.kind(x) == tk::ALIAS_PROJ {
                    out.push(x);
                }
                continue;
            }
            if seen.insert(x, ()).is_some() {
                continue;
            }
            stack.push((x, true));
            kids.clear();
            self.tcx.kids(x, &mut kids);
            for &k in kids.iter().rev() {
                stack.push((k, false));
            }
        }
        out
    }

    pub(crate) fn step_norm(&mut self, g: u32) -> Step {
        let key = self.nodes[g as usize].key;
        let (ty, env) = (key.0[1], key.0[2]);
        // Zero-alloc fast paths on initial entry AND leaf wake-up (avoids `Box<NormWork>`, `vec![ty]`, `FxMap`,
        // `aliases_post_order`, and post-pass `tcx.fold`).
        let is_leaf_wake = matches!(self.nodes[g as usize].work, Work::NormLeaf);
        if is_leaf_wake || matches!(self.nodes[g as usize].work, Work::None) {
            if !is_leaf_wake && (ty == UNSET || ty == 0 || ty & CONST_TAG != 0 || self.tcx.flags(ty) & tf::HAS_PROJ == 0)
            {
                let term = self.apply_revealed_opaques(ty);
                return Step::Done(Answer { status: Status::Ok, term, ..Default::default() });
            }
            let e = self.tcx.ent(ty);
            if is_leaf_wake
                || (e[0] == tk::ALIAS_PROJ
                    && e[2] != 0
                    && e[2] != UNSET
                    && {
                        let l = self.tcx.list(e[2]);
                        !l.is_empty() && l.iter().all(|&x| self.tcx.arg_flags(x) & tf::HAS_PROJ == 0)
                    })
            {
                let mut elems_stack = [0u32; 8];
                let mut elems_heap: Vec<u32>;
                let elems: &mut [u32] = {
                    let l = self.tcx.list(e[2]);
                    if l.len() <= 8 {
                        elems_stack[..l.len()].copy_from_slice(l);
                        &mut elems_stack[..l.len()]
                    } else {
                        elems_heap = l.to_vec();
                        &mut elems_heap
                    }
                };
                if !is_leaf_wake {
                    if self.tcx.kind(elems[0]) == tk::INFER {
                        let term = self.apply_revealed_opaques(ty);
                        return Step::Done(Answer { status: Status::Ok, term, ..Default::default() });
                    }
                    if self.infer_rooted(elems[0]) {
                        return Step::Done(Answer::of(Status::Ambig));
                    }
                }
                let vars = self.tcx.canonicalize_in_place_small(elems);
                let l = self.tcx.intern_args_list(elems);
                let cenv = self.child_env(env, elems);
                let pkey = Key([op::PROJ << 24 | e[1] & 0xFF_FFFF, l, cenv, 0]);
                let mut last = if is_leaf_wake { Some(pkey) } else { None };
                return match self.child(g, pkey, &mut last) {
                    None => {
                        self.nodes[g as usize].work = Work::NormLeaf;
                        Step::Wait
                    }
                    Some((_, ans)) => {
                        self.nodes[g as usize].work = Work::None;
                        match ans.status {
                            Status::Ok | Status::Rigid => {
                                let r = self.tcx.uncanon(ans.term, &vars);
                                let term = self.apply_revealed_opaques(r);
                                Step::Done(Answer { status: Status::Ok, term, ..Default::default() })
                            }
                            Status::Ambig => Step::Done(Answer::of(Status::Ambig)),
                            Status::Err if ans.why == Why::Unbound => Step::Done(Answer::err(Why::Unbound)),
                            _ => Step::Done(Answer::err(Why::Child)),
                        }
                    }
                };
            }
        }
        let mut nw = match std::mem::replace(&mut self.nodes[g as usize].work, Work::None) {
            Work::Norm(n) => n,
            _ => Box::default(),
        };
        if !nw.started {
            nw.started = true;
            nw.order = self.aliases_post_order(ty);
        }
        while nw.idx < nw.order.len() {
            let a = nw.order[nw.idx];
            let a2 = if nw.map.is_empty() {
                a
            } else {
                self.tcx.fold(a, &mut Replace { map: &nw.map, mask: tf::HAS_PROJ })
            };
            let e = self.tcx.ent(a2);
            let mut elems_stack = [0u32; 8];
            let mut elems_heap: Vec<u32>;
            let elems: &mut [u32] = {
                let l = self.tcx.list(e[2]);
                if l.len() <= 8 {
                    elems_stack[..l.len()].copy_from_slice(l);
                    &mut elems_stack[..l.len()]
                } else {
                    elems_heap = l.to_vec();
                    &mut elems_heap
                }
            };
            if e[0] != tk::ALIAS_PROJ || self.tcx.kind(elems[0]) == tk::INFER {
                nw.map.insert(a, a2);
                nw.idx += 1;
                continue;
            }
            // Projection rooted at an infer var is undecided, not failed.
            if self.infer_rooted(elems[0]) {
                nw.undecided.get_or_insert(Answer::of(Status::Ambig));
                nw.map.insert(a, a2);
                nw.idx += 1;
                continue;
            }
            let vars = self.tcx.canonicalize_in_place_small(elems);
            let l = self.tcx.intern_args_list(elems);
            let cenv = self.child_env(env, elems);
            match self.child(g, Key([op::PROJ << 24 | e[1] & 0xFF_FFFF, l, cenv, 0]), &mut nw.last) {
                None => {
                    self.nodes[g as usize].work = Work::Norm(nw);
                    return Step::Wait;
                }
                Some((_, ans)) => {
                    let r = match ans.status {
                        Status::Ok | Status::Rigid => self.tcx.uncanon(ans.term, &vars),
                        // Undecided, not failed: the caller may wait for the variables (`<Map<I, ?F> as
                        // Iterator>::Item` before the closure is known; rule 463).
                        Status::Ambig => {
                            nw.undecided.get_or_insert(Answer::of(Status::Ambig));
                            a2
                        }
                        Status::Err if ans.why == Why::Unbound => {
                            nw.undecided.get_or_insert(Answer::err(Why::Unbound));
                            a2
                        }
                        _ => {
                            nw.failed = true;
                            a2
                        }
                    };
                    nw.map.insert(a, r);
                    nw.idx += 1;
                    nw.last = None;
                }
            }
        }
        if nw.failed {
            return Step::Done(Answer::err(Why::Child));
        }
        if let Some(a) = nw.undecided {
            return Step::Done(a);
        }
        let term = if nw.map.is_empty() {
            ty
        } else {
            self.tcx.fold(ty, &mut Replace { map: &nw.map, mask: tf::HAS_PROJ })
        };
        let term = self.apply_revealed_opaques(term);
        Step::Done(Answer { status: Status::Ok, term, ..Default::default() })
    }
    /// Replaces any revealed `ALIAS_OPAQUE` inside `term` using `self.opaque_hidden` (transitively for nested opaques).
    pub(crate) fn apply_revealed_opaques(&mut self, term: u32) -> u32 {
        if self.opaque_hidden.is_empty() || term == 0 || term == UNSET || term & CONST_TAG != 0 {
            return term;
        }
        let mut cur = term;
        for _ in 0..8 {
            if cur == 0 || cur == UNSET || cur & CONST_TAG != 0 || self.tcx.flags(cur) & tf::HAS_OPAQUE == 0 {
                break;
            }
            let next = self.tcx.fold(cur, &mut Replace { map: &self.opaque_hidden, mask: tf::HAS_OPAQUE });
            if next == cur {
                break;
            }
            cur = next;
        }
        cur
    }
    /// Whether `t` is a projection whose self type is, through projections, an inference variable.
    pub(crate) fn infer_rooted(&self, t: u32) -> bool {
        let mut x = t;
        for _ in 0..8 {
            if x == UNSET || x == 0 || x & CONST_TAG != 0 || self.tcx.kind(x) != tk::ALIAS_PROJ {
                return false;
            }
            x = self.tcx.list(self.tcx.ent(x)[2]).first().copied().unwrap_or(0);
            if x != 0 && x & CONST_TAG == 0 && self.tcx.kind(x) == tk::INFER {
                return true;
            }
        }
        false
    }

    /// Does the environment contain `ty: Sized`?
    pub(crate) fn env_has_sized(&self, env: u32, ty: u32) -> bool {
        let sized = self.w.lang_def[super::consts::lk::SIZED as usize - 1];
        super::solver::env_clauses(self.table.envs, &self.envs, env).iter().any(|c| {
            matches!(*c, Clause::Trait { trait_def, args }
                if trait_def == sized && self.tcx.list(args).first() == Some(&ty))
        })
    }
}
