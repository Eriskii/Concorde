//! `PROJ` (normalize one projection) and `NORM` (normalize every alias inside a type).

use super::builtin::BiProj;
use super::consts::dyf;
use super::fold::Replace;
use super::goal::*;
use super::solver::{Solver, Step, Work};
use super::tcx::{FxMap, dyn_parts};
use super::unify::{UState, clause_matches, unify_args};
use crate::consts::{CONST_TAG, UNSET, tf, tk};

pub(crate) struct ProjWork {
    pub last: [Option<Key>; 2],
    pub sel: Option<(u32, Answer)>,
}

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

    /// The next impl up the specialization chain of impl record `r`: `spec_parent`, except among impls whose headers
    /// equal `r`'s, which the index kernel orders by their `default` items only (`ix_spec`). There it is the most
    /// specific impl whose where-clauses follow from `r`'s, as rustc orders them by their predicates: `Zip`'s
    /// `TrustedRandomAccess` impl specializes the `TrustedRandomAccessNoCoerce` one (which has `get_unchecked`), which
    /// specializes the general one (whose `get_unchecked` is `unreachable!("Always specialized")`).
    fn spec_next(&mut self, r: u32) -> u32 {
        let p = self.w.spec_parent[r as usize];
        let im = self.w.impls[r as usize];
        // An impl with `default` items has no parent among its equal-header peers in the kernel's order (`Zip`'s
        // `TrustedRandomAccessNoCoerce` impl), so equal headers are looked at whatever `p` is.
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
        let args = self.tcx.list(key.0[1]).to_vec();
        let trait_def = self.w.parent(item);
        let ntr = self.w.gen_total[trait_def as usize] as usize;
        if ntr == 0 || args.len() < ntr {
            return Step::Done(Answer::err(Why::Unsupported));
        }
        let alias = self.tcx.alias(item, &args);
        let mut pw = match std::mem::replace(&mut self.nodes[g as usize].work, Work::None) {
            Work::Proj(p) => p,
            _ => Box::new(ProjWork { last: [None, None], sel: None }),
        };
        let (_, sel) = match pw.sel {
            Some(s) => s,
            None => {
                if self.tcx.kind(args[0]) == tk::INFER {
                    return Step::Done(Answer::of(Status::Ambig));
                }
                let l = self.tcx.intern_list(&args[..ntr]);
                match self.child(g, Key([op::TRAIT << 24 | trait_def & 0xFF_FFFF, l, env, 0]), &mut pw.last[0]) {
                    None => {
                        self.nodes[g as usize].work = Work::Proj(pw);
                        return Step::Wait;
                    }
                    Some(s) => {
                        pw.sel = Some(s);
                        s
                    }
                }
            }
        };
        let rigid = Answer { status: Status::Rigid, term: alias, ..Default::default() };
        let term = match sel.status {
            Status::Ok => match sel.cand {
                CandKind::Impl => {
                    let own = args[ntr..].to_vec();
                    match self.leaf_impl(sel.rec, sel.args, item) {
                        Some((r, mut a)) => {
                            let leaf = self.w.assoc_like(self.w.impls[r as usize].def, item).unwrap();
                            a.extend_from_slice(&own);
                            let t = self.w.ty_of[leaf as usize];
                            if t == 0 { None } else { Some(self.tcx.subst(t, &a)) }
                        }
                        None => {
                            let t = self.w.ty_of[item as usize];
                            if self.w.flags(item) & dyf::HAS_VALUE == 0 || t == 0 {
                                None
                            } else {
                                Some(self.tcx.subst(t, &args))
                            }
                        }
                    }
                }
                CandKind::Env => {
                    // A clause that fits exactly wins over one that fits only by taking an unnormalized projection
                    // for the goal's (`clause_matches` assumes such pairs equal): the item bounds of `&'a I1:
                    // IntoIterator` and `&'b I2: IntoIterator` both fit `<<&I1 as IntoIterator>::IntoIter as
                    // Iterator>::Item`, and the second's `Elem2` came out for the first's `Elem1` (strsim's
                    // `generic_jaro`, docs/TYPES.md rule 664). Else the first that fits, as before.
                    let mut found = None;
                    for c in super::solver::env_clauses(self.table.envs, &self.envs, env).to_vec() {
                        if let Clause::Proj { item: it, args: a, term } = c
                            && it == item
                        {
                            let mut st = UState::new(0);
                            if clause_matches(&self.tcx, self.tcx.list(a), &args, &mut st) {
                                if st.deferred.is_empty() {
                                    found = Some(term);
                                    break;
                                }
                                found = found.or(Some(term));
                            }
                        }
                    }
                    match found {
                        Some(t) => Some(t),
                        None => return Step::Done(rigid),
                    }
                }
                CandKind::Builtin => match self.builtin_proj(item, &args) {
                    BiProj::Term(t) => Some(t),
                    // `<T as Pointee>::Metadata` of a type the environment knows to be `Sized` is `()`.
                    BiProj::Rigid
                        if self.w.lk(item) == super::consts::lk::METADATA_TYPE && self.env_has_sized(env, args[0]) =>
                    {
                        Some(crate::consts::ty::UNIT)
                    }
                    BiProj::Rigid => return Step::Done(rigid),
                    // An alias-bound selection (`assemble`, `alias_bound_args`) of a trait that is not built in: the
                    // projection on the alias is rigid.
                    BiProj::Unsupported if sel.rec == 0 && self.w.lk(trait_def) == 0 => {
                        match self.alias_bound_proj(item, &args) {
                            Some(t) => Some(t),
                            None => return Step::Done(rigid),
                        }
                    }
                    BiProj::Unsupported => return Step::Done(Answer::err(Why::Builtin)),
                },
                CandKind::Object => {
                    let l = self.tcx.list(self.tcx.ent(args[0])[1]).to_vec();
                    let p = dyn_parts(&l);
                    match l[p.binds].chunks(2).find(|c| c[0] == item) {
                        Some(c) => Some(c[1]),
                        None => match self.object_super_binding(args[0], p.principal, &l[p.args], item) {
                            Some(t) => Some(t),
                            None => return Step::Done(rigid),
                        },
                    }
                }
                _ => return Step::Done(rigid),
            },
            Status::No => return Step::Done(Answer::of(Status::No)),
            Status::Ambig => return Step::Done(Answer::of(Status::Ambig)),
            // An impl whose parameters only the goal's variables determine (the caller may wait for them).
            Status::Err if sel.why == Why::Unbound => return Step::Done(Answer::err(Why::Unbound)),
            _ => return Step::Done(Answer::err(Why::Child)),
        };
        let Some(term) = term else { return Step::Done(Answer::err(Why::Unsupported)) };
        let term = self.apply_revealed_opaques(term);
        let ok = |term| Answer { status: Status::Ok, term, binds: sel.binds, ..Default::default() };
        if term & CONST_TAG == 0 && self.tcx.flags(term) & tf::HAS_PROJ != 0 {
            let (canon, vars) = self.tcx.canonicalize(&[term]);
            let cenv = self.child_env(env, &canon);
            match self.child(g, Key([op::NORM << 24, canon[0], cenv, 0]), &mut pw.last[1]) {
                None => {
                    self.nodes[g as usize].work = Work::Proj(pw);
                    return Step::Wait;
                }
                Some((_, a)) if a.status == Status::Ok => {
                    let t = self.tcx.uncanon(a.term, &vars);
                    return Step::Done(ok(t));
                }
                Some((_, a)) if a.status == Status::Ambig => return Step::Done(Answer::of(Status::Ambig)),
                Some((_, a)) if a.status == Status::Err && a.why == Why::Unbound => {
                    return Step::Done(Answer::err(Why::Unbound));
                }
                Some(_) => return Step::Done(Answer::err(Why::Child)),
            }
        }
        Step::Done(ok(term))
    }

    /// The binding of `item` that the principal trait of the object `obj` (with its arguments `pargs`) or one of its
    /// supertraits declares (`trait IterTrait<'a, T>: Iterator<Item = &'a T>` makes `<dyn IterTrait<T> as
    /// Iterator>::Item` `&T`, syn's `punctuated::Iter`): rustc elaborates them into the object type's projection bounds.
    fn object_super_binding(&mut self, obj: u32, principal: u32, pargs: &[u32], item: u32) -> Option<u32> {
        if principal == 0 || principal == u32::MAX {
            return None;
        }
        let mut first = vec![obj];
        first.extend_from_slice(pargs);
        let mut todo = vec![(principal, first)];
        let mut seen = 0;
        while let Some((t, targs)) = todo.pop() {
            seen += 1;
            if seen > 32 {
                break;
            }
            for c in self.super_projs(t, &targs) {
                if let Clause::Proj { item: it, args, term } = c
                    && it == item
                    && self.tcx.list(args).first() == Some(&obj)
                {
                    return Some(term);
                }
            }
            for &pr in self.preds(t) {
                if pr.kind != crate::consts::pk::TRAIT
                    || pr.neg
                    || pr.tags & crate::consts::pk::TAG_SUPER == 0
                    || pr.a == 0
                {
                    continue;
                }
                let al = self.tcx.list(pr.a).to_vec();
                todo.push((pr.b, self.tcx.subst_all(&al, &targs)));
            }
        }
        None
    }

    /// Aliases of `t`, innermost first, each once.
    fn aliases_post_order(&self, t: u32) -> Vec<u32> {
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
        let mut nw = match std::mem::replace(&mut self.nodes[g as usize].work, Work::None) {
            Work::Norm(n) => n,
            _ => Box::new(NormWork {
                order: Vec::new(),
                started: false,
                map: FxMap::default(),
                idx: 0,
                last: None,
                failed: false,
                undecided: None,
            }),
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
                self.tcx.fold(a, &mut Replace { map: &nw.map.clone(), mask: tf::HAS_PROJ })
            };
            let e = self.tcx.ent(a2);
            let elems = self.tcx.list(e[2]).to_vec();
            if e[0] != tk::ALIAS_PROJ || self.tcx.kind(elems[0]) == tk::INFER {
                nw.map.insert(a, a2);
                nw.idx += 1;
                continue;
            }
            // A self type that is an alias left as it is because its own self type is a variable
            // (`<<?P as Deref>::Target as Future>::Output`, the value of `<Pin<?P> as Future>::Output`): undecided until
            // the variable is known, not failed (the futures `select!` poller's `poll_unpin(&mut f, cx)` before `f`).
            if self.infer_rooted(elems[0]) {
                nw.undecided.get_or_insert(Answer::of(Status::Ambig));
                nw.map.insert(a, a2);
                nw.idx += 1;
                continue;
            }
            let (canon, vars) = self.tcx.canonicalize(&elems);
            let l = self.tcx.intern_list(&canon);
            let cenv = self.child_env(env, &canon);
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
            self.tcx.fold(ty, &mut Replace { map: &nw.map.clone(), mask: tf::HAS_PROJ })
        };
        let term = self.apply_revealed_opaques(term);
        Step::Done(Answer { status: Status::Ok, term, ..Default::default() })
    }
}

impl Solver<'_> {
    /// Replaces any revealed `ALIAS_OPAQUE` inside `term` using `self.opaque_hidden`, and when lowering
    /// (`cur_krate.is_none()`), records any remaining concrete unrevealed `ALIAS_OPAQUE` sub-types so the caller can
    /// reveal them on demand and retry deterministically across parallel shards.
    pub(crate) fn apply_revealed_opaques(&mut self, mut term: u32) -> u32 {
        if term == 0 || term == UNSET || term & CONST_TAG != 0 || self.tcx.flags(term) & tf::HAS_OPAQUE == 0 {
            return term;
        }
        if !self.opaque_hidden.is_empty() {
            let map = self.opaque_hidden.clone();
            term = self.tcx.fold(term, &mut Replace { map: &map, mask: tf::HAS_OPAQUE });
        }
        if self.cur_krate.is_none()
            && term != 0
            && term != UNSET
            && term & CONST_TAG == 0
            && self.tcx.flags(term) & tf::HAS_OPAQUE != 0
        {
            let mut stack = vec![term];
            let mut kids = Vec::new();
            while let Some(x) = stack.pop() {
                if x == 0 || x == UNSET || x & CONST_TAG != 0 || self.tcx.flags(x) & tf::HAS_OPAQUE == 0 {
                    continue;
                }
                if self.tcx.kind(x) == tk::ALIAS_OPAQUE {
                    if self.tcx.flags(x) & (tf::HAS_INFER | tf::HAS_PARAM) == 0
                        && !self.opaque_hidden.contains_key(&x)
                        && !self.unrevealed_opaques.contains(&x)
                    {
                        self.unrevealed_opaques.push(x);
                    }
                    continue;
                }
                kids.clear();
                self.tcx.kids(x, &mut kids);
                for &k in &kids {
                    stack.push(k);
                }
            }
        }
        term
    }
    /// Whether `t` is a projection whose self type is, through projections, an inference variable.
    fn infer_rooted(&self, t: u32) -> bool {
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
