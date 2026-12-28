//! Candidate assembly for a trait goal: impls (index lookup plus header unification), where-clauses, builtin impls and
//! object candidates, then rustc's static winnowing.

use super::consts::dyf;
use super::goal::*;
use super::solver::Solver;
use super::tcx::{Tcx, dyn_parts};
use super::unify::{UState, clause_matches, header_cycle, unify_args, with_ustate};
use crate::consts::{UNSET, pk, tf, tk};
use crate::index::iflag;

/// Inline-small candidate list for [`Assembled`]: avoids heap `Vec<Cand>` allocation on ~99% of trait goals (`len <= 4`).
pub(crate) enum CandList {
    Inline([Cand; 4], u8),
    Heap(Vec<Cand>),
}

impl CandList {
    #[inline]
    pub(crate) fn new() -> Self {
        Self::Inline([Cand { kind: CandKind::None, id: 0 }; 4], 0)
    }

    #[inline]
    pub(crate) fn push(&mut self, c: Cand) {
        match self {
            Self::Inline(buf, n) if (*n as usize) < 4 => {
                buf[*n as usize] = c;
                *n += 1;
            }
            Self::Inline(buf, n) => {
                let mut v = Vec::with_capacity(8);
                v.extend_from_slice(&buf[..*n as usize]);
                v.push(c);
                *self = Self::Heap(v);
            }
            Self::Heap(v) => v.push(c),
        }
    }

    #[inline]
    pub(crate) fn retain(&mut self, mut f: impl FnMut(&Cand) -> bool) {
        match self {
            Self::Inline(buf, n) => {
                let len = *n as usize;
                let mut w = 0usize;
                for r in 0..len {
                    if f(&buf[r]) {
                        buf[w] = buf[r];
                        w += 1;
                    }
                }
                *n = w as u8;
            }
            Self::Heap(v) => v.retain(f),
        }
    }

    #[inline]
    pub(crate) fn dedup(&mut self) {
        match self {
            Self::Inline(buf, n) => {
                let len = *n as usize;
                if len < 2 {
                    return;
                }
                let mut w = 1usize;
                for r in 1..len {
                    if buf[r] != buf[w - 1] {
                        buf[w] = buf[r];
                        w += 1;
                    }
                }
                *n = w as u8;
            }
            Self::Heap(v) => v.dedup(),
        }
    }

    #[inline]
    pub(crate) fn into_vec(self) -> Vec<Cand> {
        match self {
            Self::Inline(buf, n) => buf[..n as usize].to_vec(),
            Self::Heap(v) => v,
        }
    }
}

impl std::ops::Deref for CandList {
    type Target = [Cand];

    #[inline]
    fn deref(&self) -> &[Cand] {
        match self {
            Self::Inline(buf, n) => &buf[..*n as usize],
            Self::Heap(v) => v,
        }
    }
}

pub(crate) struct Assembled {
    pub cands: CandList,
    /// A negative impl matched: the goal does not hold.
    pub neg: bool,
    /// A reservation impl matched: ambiguous.
    pub reserved: bool,
}

/// Simplified self type, as in the index (`shaders/index.metal`).
pub fn simp_of(tcx: &super::tcx::Tcx, ty: u32) -> u32 {
    if ty == 0 || ty == UNSET || ty & crate::consts::CONST_TAG != 0 || ty as usize >= tcx.n_ents() {
        return u32::MAX;
    }
    let e = tcx.ent(ty);
    match e[0] {
        tk::BOOL => 1 << 24,
        tk::CHAR => 2 << 24,
        tk::STR => 3 << 24,
        tk::NEVER => 4 << 24,
        tk::INT => (5 << 24) | e[1],
        tk::UINT => (6 << 24) | e[1],
        tk::FLOAT => (7 << 24) | e[1],
        tk::TUPLE => (8 << 24) | tcx.list(e[1]).len() as u32,
        tk::ARRAY => 9 << 24,
        tk::SLICE => 10 << 24,
        tk::PTR_CONST => 11 << 24,
        tk::PTR_MUT => (11 << 24) | 1,
        tk::REF => 12 << 24,
        tk::REF_MUT => (12 << 24) | 1,
        tk::FN_PTR => (13 << 24) | (tcx.list(e[1]).len() as u32 - 2),
        tk::ADT => (14 << 24) | (e[1] & 0xFF_FFFF),
        tk::FOREIGN => (15 << 24) | (e[1] & 0xFF_FFFF),
        tk::DYN => (16 << 24) | (tcx.list(e[1])[0] & 0xFF_FFFF),
        tk::FN_DEF => (17 << 24) | (e[1] & 0xFF_FFFF),
        tk::CLOSURE => (18 << 24) | (e[1] & 0xFF_FFFF),
        _ => u32::MAX,
    }
}

impl Solver<'_> {
    /// `(trait def, args)` of the principal of a `dyn` type, its elaborated supertraits, and its explicit auto-trait
    /// bounds (`dyn Trait + Send + Sync`, `dyn Send`).
    pub(crate) fn object_traits(&mut self, dyn_ty: u32) -> Vec<(u32, Vec<u32>)> {
        let l = self.tcx.list(self.tcx.ent(dyn_ty)[1]).to_vec();
        let p = dyn_parts(&l);
        let mut out = if p.principal == u32::MAX {
            vec![]
        } else {
            let mut args = vec![dyn_ty];
            args.extend_from_slice(&l[p.args]);
            self.elaborate(p.principal, &args)
        };
        for &auto_tr in &l[p.autos] {
            if !out.iter().any(|(t, _)| *t == auto_tr) {
                out.push((auto_tr, vec![dyn_ty]));
            }
        }
        out
    }

    /// The trait ref `args[0]: tr<..>` and all its supertraits (a worklist, no recursion).
    pub fn elaborate(&mut self, tr: u32, args: &[u32]) -> Vec<(u32, Vec<u32>)> {
        let mut out: Vec<(u32, Vec<u32>)> = vec![(tr, args.to_vec())];
        // (Hierarchies are short: a trait ref already listed is found by a scan, no set is built.)
        let (mut a_heap, mut elems_heap) = (Vec::new(), Vec::new());
        let mut i = 0;
        while i < out.len() && out.len() < 256 {
            let t = out[i].0;
            let mut a_stack = [0u32; 8];
            let a_len = out[i].1.len();
            let a: &[u32] = if a_len <= 8 {
                a_stack[..a_len].copy_from_slice(&out[i].1);
                &a_stack[..a_len]
            } else {
                a_heap.clear();
                a_heap.extend_from_slice(&out[i].1);
                &a_heap
            };
            i += 1;
            for &pr in self.preds(t) {
                if pr.kind != pk::TRAIT || pr.neg || pr.tags & pk::TAG_SUPER == 0 {
                    continue;
                }
                let mut el_stack = [0u32; 8];
                let elems: &[u32] = {
                    let l = self.tcx.list(pr.a);
                    if l.len() <= 8 {
                        el_stack[..l.len()].copy_from_slice(l);
                        &el_stack[..l.len()]
                    } else {
                        elems_heap.clear();
                        elems_heap.extend_from_slice(l);
                        &elems_heap
                    }
                };
                let sub = self.tcx.subst_all(elems, a);
                if !out.iter().any(|(t2, a2)| *t2 == pr.b && *a2 == sub) {
                    out.push((pr.b, sub));
                }
            }
        }
        out
    }

    #[inline]
    pub(crate) fn match_impl_into(&self, rec: u32, goal: &[u32], st: &mut UState) -> bool {
        let im = self.w.impls[rec as usize];
        let tref = self.tcx.list(im.tref);
        if tref.len() != goal.len() {
            return false;
        }
        st.reset(self.w.gen_total[im.def as usize] as usize);
        unify_args(&self.tcx, tref, goal, st, false) && !header_cycle(&self.tcx, st)
    }

    /// The arguments of the declared bound of the associated type `goal[0]` projects that matches `goal[0]: tr<..>`.
    pub(crate) fn alias_bound_args(&mut self, tr: u32, goal: &[u32]) -> Option<Vec<u32>> {
        self.find_alias_bound(tr, goal[0], |tcx, a2| with_ustate(0, |st| clause_matches(tcx, a2, goal, st)))
    }

    /// Whether the clause `args[0]: tr<args[1..]>` (`args` a list id) is one of the declared bounds of the associated
    /// type `args[0]` projects, elaborated, exactly as `env.rs` adds them (not a where-clause).
    fn is_alias_bound(&mut self, tr: u32, args: u32) -> bool {
        let mut want_stack = [0u32; 8];
        let want_heap: Vec<u32>;
        let want: &[u32] = {
            let l = self.tcx.list(args);
            if l.len() <= 8 {
                want_stack[..l.len()].copy_from_slice(l);
                &want_stack[..l.len()]
            } else {
                want_heap = l.to_vec();
                &want_heap
            }
        };
        self.find_alias_bound(tr, want.first().copied().unwrap_or(0), |_, a2| a2 == want).is_some()
    }

    #[inline]
    fn alias_proj_head(&self, g0: u32) -> Option<(u32, u32)> {
        if g0 == 0 || g0 == UNSET || g0 & crate::consts::CONST_TAG != 0 {
            return None;
        }
        let e = self.tcx.ent(g0);
        (e[0] == tk::ALIAS_PROJ).then_some((e[1], e[2]))
    }

    /// First declared bound of the associated type `g0` projects (elaborated) for `tr` accepted by `hit` (cap 64).
    fn find_alias_bound(&mut self, tr: u32, g0: u32, hit: impl Fn(&Tcx, &[u32]) -> bool) -> Option<Vec<u32>> {
        let (item, pargs_id) = self.alias_proj_head(g0)?;
        if !self
            .preds(item)
            .iter()
            .take(64)
            .any(|pr| pr.tags & pk::TAG_BOUND != 0 && !pr.neg && pr.a != 0 && pr.kind == pk::TRAIT)
        {
            return None;
        }
        let mut pa_stack = [0u32; 8];
        let pa_heap: Vec<u32>;
        let pargs: &[u32] = {
            let l = self.tcx.list(pargs_id);
            if l.len() <= 8 {
                pa_stack[..l.len()].copy_from_slice(l);
                &pa_stack[..l.len()]
            } else {
                pa_heap = l.to_vec();
                &pa_heap
            }
        };
        for &pr in self.preds(item).iter().take(64) {
            if pr.tags & pk::TAG_BOUND == 0 || pr.neg || pr.a == 0 || pr.kind != pk::TRAIT {
                continue;
            }
            let mut el_stack = [0u32; 8];
            let el_heap: Vec<u32>;
            let elems: &[u32] = {
                let l = self.tcx.list(pr.a);
                if l.len() <= 8 {
                    el_stack[..l.len()].copy_from_slice(l);
                    &el_stack[..l.len()]
                } else {
                    el_heap = l.to_vec();
                    &el_heap
                }
            };
            let mut sub_stack = [0u32; 8];
            let sub_heap: Vec<u32>;
            let sub: &[u32] = if elems.len() <= 8 {
                for (k, &x) in elems.iter().enumerate() {
                    sub_stack[k] = self.tcx.subst(x, pargs);
                }
                &sub_stack[..elems.len()]
            } else {
                sub_heap = self.tcx.subst_all(elems, pargs);
                &sub_heap
            };
            for (t, a2) in self.elaborate(pr.b, sub) {
                if t == tr && hit(&self.tcx, &a2) {
                    return Some(a2);
                }
            }
        }
        None
    }

    /// Term of `<args[0] as Tr>::item` from the bounds of the associated type `args[0]` projects, or `None` (rigid).
    pub(crate) fn alias_bound_proj(&mut self, item: u32, args: &[u32]) -> Option<u32> {
        let (aitem, pargs_id) = self.alias_proj_head(args[0])?;
        if !self.preds(aitem).iter().take(64).any(|pr| pr.tags & pk::TAG_BOUND != 0 && !pr.neg && pr.a != 0) {
            return None;
        }
        let mut pa_stack = [0u32; 8];
        let pa_heap: Vec<u32>;
        let pargs: &[u32] = {
            let l = self.tcx.list(pargs_id);
            if l.len() <= 8 {
                pa_stack[..l.len()].copy_from_slice(l);
                &pa_stack[..l.len()]
            } else {
                pa_heap = l.to_vec();
                &pa_heap
            }
        };
        let mut clauses = vec![];
        for &pr in self.preds(aitem).iter().take(64) {
            if pr.tags & pk::TAG_BOUND == 0 || pr.neg || pr.a == 0 {
                continue;
            }
            match pr.kind {
                pk::TRAIT => {
                    let mut el_stack = [0u32; 8];
                    let el_heap: Vec<u32>;
                    let elems: &[u32] = {
                        let l = self.tcx.list(pr.a);
                        if l.len() <= 8 {
                            el_stack[..l.len()].copy_from_slice(l);
                            &el_stack[..l.len()]
                        } else {
                            el_heap = l.to_vec();
                            &el_heap
                        }
                    };
                    let mut sub_stack = [0u32; 8];
                    let sub_heap: Vec<u32>;
                    let sub: &[u32] = if elems.len() <= 8 {
                        for (k, &x) in elems.iter().enumerate() {
                            sub_stack[k] = self.tcx.subst(x, pargs);
                        }
                        &sub_stack[..elems.len()]
                    } else {
                        sub_heap = self.tcx.subst_all(elems, pargs);
                        &sub_heap
                    };
                    for (t, a2) in self.elaborate(pr.b, sub) {
                        clauses.extend(self.super_projs(t, &a2));
                    }
                }
                pk::PROJ => clauses.extend(self.proj_clause(pr, &pargs)),
                _ => {}
            }
        }
        with_ustate(0, |st| {
            clauses.into_iter().find_map(|c| match c {
                Clause::Proj { item: it, args: a, term } if it == item => {
                    st.reset(0);
                    clause_matches(&self.tcx, self.tcx.list(a), args, st).then_some(term)
                }
                _ => None,
            })
        })
    }

    pub(crate) fn assemble(&mut self, tr: u32, goal: &[u32], env: u32, skip_env: bool) -> Assembled {
        let mut a = Assembled { cands: CandList::new(), neg: false, reserved: false };
        // where-clauses: skip TLS `with_ustate` completely when env is empty (~50% of goals) or only exact matches hit.
        let env_cls = if skip_env { &[] } else { super::solver::env_clauses(self.table.envs, &self.envs, env) };
        if !env_cls.is_empty() {
            const ABSTRACT_PROJ: u32 =
                tf::HAS_PARAM | tf::HAS_INFER | tf::HAS_OPAQUE | tf::HAS_FREE_ALIAS | tf::HAS_ERROR;
            let g0 = self.tcx.kind(goal[0]);
            let mut slow_idx: [u32; 8] = [0; 8];
            let mut slow_n = 0usize;
            let mut slow_heap: Vec<u32> = Vec::new();
            for (i, c) in env_cls.iter().enumerate() {
                // Clauses of other traits are skipped before their types are read (envs reach hundreds of clauses).
                if let Clause::Trait { trait_def, args } = *c
                    && trait_def == tr
                {
                    let al = self.tcx.list(args);
                    if al.len() != goal.len() {
                        continue;
                    }
                    if al == goal {
                        a.cands.push(Cand { kind: CandKind::Env, id: i as u32 });
                        continue;
                    }
                    let c0 = al[0];
                    let ck0 = self.tcx.kind(c0);
                    // Zero-reset fast reject for mismatched concrete self-type heads in rigid where-clause matching.
                    if c0 != goal[0]
                        && c0 != 0
                        && c0 != UNSET
                        && goal[0] != 0
                        && goal[0] != UNSET
                        && (c0 | goal[0]) & crate::consts::CONST_TAG == 0
                        && !matches!(g0, tk::INFER | tk::ALIAS_PROJ | tk::ERROR)
                        && !matches!(ck0, tk::INFER | tk::ALIAS_PROJ | tk::ERROR)
                        && (ck0 != g0
                            || ck0 == tk::PARAM
                            || (ck0 == tk::ADT && self.tcx.ent(c0)[1] != self.tcx.ent(goal[0])[1]))
                    {
                        continue;
                    }
                    if ck0 == tk::ALIAS_PROJ
                        && !matches!(g0, tk::ALIAS_PROJ | tk::INFER | tk::ERROR)
                        && self.tcx.flags(c0) & ABSTRACT_PROJ != 0
                    {
                        continue;
                    }
                    if g0 == tk::ALIAS_PROJ
                        && !matches!(
                            ck0,
                            tk::ALIAS_PROJ | tk::ALIAS_OPAQUE | tk::INFER | tk::ERROR | tk::PARAM
                        )
                        && self.tcx.flags(goal[0]) & crate::consts::tf::HAS_INFER == 0
                        && self.rooted_at_param_ref(goal[0])
                    {
                        continue;
                    }
                    if slow_heap.is_empty() && slow_n < 8 {
                        slow_idx[slow_n] = i as u32;
                        slow_n += 1;
                    } else {
                        if slow_heap.is_empty() {
                            slow_heap.extend_from_slice(&slow_idx[..slow_n]);
                        }
                        slow_heap.push(i as u32);
                    }
                }
            }
            if slow_n > 0 || !slow_heap.is_empty() {
                let slow: &[u32] = if slow_heap.is_empty() { &slow_idx[..slow_n] } else { &slow_heap };
                with_ustate(0, |st| {
                    for &id in slow {
                        if let Clause::Trait { args, .. } = env_cls[id as usize] {
                            st.reset(0);
                            if clause_matches(&self.tcx, self.tcx.list(args), goal, st) {
                                a.cands.push(Cand { kind: CandKind::Env, id });
                            }
                        }
                    }
                });
            }
        }
        // Item bounds on associated types (`type State: Send + Sync` elaborated as `<&T as WorldQuery>::State: Send`)
        // are alias-bound candidates in rustc and never apply to a concrete non-projection goal (`ActorRefMarker: Send`),
        // where speculatively normalizing them can cycle back through `ActorRefMarker: Component -> ActorRefMarker: Send`.
        if !matches!(self.tcx.kind(goal[0]), tk::ALIAS_PROJ | tk::INFER | tk::ERROR) && !a.cands.is_empty() {
            let has_proj_env = {
                let cl = super::solver::env_clauses(self.table.envs, &self.envs, env);
                a.cands.iter().any(|c| {
                    matches!(
                        cl[c.id as usize],
                        Clause::Trait { args, .. } if self.tcx.kind(self.tcx.list(args)[0]) == tk::ALIAS_PROJ
                    )
                })
            };
            if has_proj_env {
                let proj_args: Vec<u32> = {
                    let cl = super::solver::env_clauses(self.table.envs, &self.envs, env);
                    a.cands
                        .iter()
                        .map(|c| match cl[c.id as usize] {
                            Clause::Trait { args, .. } if self.tcx.kind(self.tcx.list(args)[0]) == tk::ALIAS_PROJ => args,
                            _ => 0,
                        })
                        .collect()
                };
                let drop: Vec<bool> = proj_args.iter().map(|&l| l != 0 && self.is_alias_bound(tr, l)).collect();
                let mut k = 0;
                a.cands.retain(|_| {
                    let keep = !drop[k];
                    k += 1;
                    keep
                });
            }
        }
        // Multiple matching env clauses: prefer exact matches (no deferred proj) and where-clauses over item bounds.
        if a.cands.len() >= 2 {
            let args: Vec<u32> = {
                let cl = super::solver::env_clauses(self.table.envs, &self.envs, env);
                a.cands
                    .iter()
                    .map(|c| match cl[c.id as usize] {
                        Clause::Trait { args, .. } => args,
                        _ => 0,
                    })
                    .collect()
            };
            let exact: Vec<bool> = with_ustate(0, |st| {
                args.iter()
                    .map(|&l| {
                        if l == 0 {
                            return false;
                        }
                        let al = self.tcx.list(l);
                        if al == goal {
                            return true;
                        }
                        st.reset(0);
                        clause_matches(&self.tcx, al, goal, st) && st.deferred.is_empty()
                    })
                    .collect()
            });
            let keep_exact = exact.contains(&true) && exact.contains(&false);
            let from_bound: Vec<bool> = args
                .iter()
                .zip(&exact)
                .map(|(&l, &e)| l != 0 && (e || !keep_exact) && self.is_alias_bound(tr, l))
                .collect();
            let keep_where = (0..args.len()).any(|k| (exact[k] || !keep_exact) && from_bound[k])
                && (0..args.len()).any(|k| (exact[k] || !keep_exact) && !from_bound[k]);
            if keep_exact || keep_where {
                let mut k = 0;
                a.cands.retain(|_| {
                    k += 1;
                    (exact[k - 1] || !keep_exact) && !(keep_where && from_bound[k - 1])
                });
            }
        }
        // Alias bounds: a goal on a projection `<X as Tr>::A` holds by the bounds `A` is declared with (`type
        // Discriminant: Hash + ..` makes `<T as DiscriminantKind>::Discriminant: Hash`), as rustc's alias-bound
        // candidates; taken when no where-clause applies, as a candidate without nested obligations.
        if !a.cands.iter().any(|c| c.kind == CandKind::Env) && self.alias_bound_args(tr, goal).is_some() {
            a.cands.push(Cand { kind: CandKind::Builtin, id: 0 });
        }
        // builtin (lang traits and trait aliases)
        let lkind = self.w.lk(tr);
        if self.w.kind(tr) == concorde_resolve::consts::dk::TRAIT_ALIAS {
            let nested = self.trait_alias_has_obls(tr);
            a.cands.push(Cand { kind: CandKind::Builtin, id: nested as u32 });
        } else if lkind != 0
            && let Some(nested) = self.builtin_cand_has_nested(lkind, goal)
        {
            a.cands.push(Cand { kind: CandKind::Builtin, id: nested as u32 });
        }
        // object: zero-alloc fast paths for direct auto-trait hit, direct principal hit, and supertrait-less miss.
        if self.tcx.kind(goal[0]) == tk::DYN {
            let dl = self.tcx.ent(goal[0])[1];
            let fast = {
                let l = self.tcx.list(dl);
                let p = dyn_parts(l);
                if goal.len() == 1 && l[p.autos].contains(&tr) {
                    Some(true)
                } else if p.principal == u32::MAX {
                    Some(false)
                } else {
                    let pa = &l[p.args];
                    let direct_hit = p.principal == tr
                        && 1 + pa.len() == goal.len()
                        && (pa == &goal[1..] || {
                            let mut buf = [0u32; 8];
                            let heap: Vec<u32>;
                            let cand_args: &[u32] = if 1 + pa.len() <= 8 {
                                buf[0] = goal[0];
                                buf[1..1 + pa.len()].copy_from_slice(pa);
                                &buf[..1 + pa.len()]
                            } else {
                                let mut v = Vec::with_capacity(1 + pa.len());
                                v.push(goal[0]);
                                v.extend_from_slice(pa);
                                heap = v;
                                &heap
                            };
                            with_ustate(0, |st| unify_args(&self.tcx, cand_args, goal, st, true))
                        });
                    if direct_hit {
                        Some(true)
                    } else if !self
                        .preds(p.principal)
                        .iter()
                        .any(|pr| pr.kind == pk::TRAIT && !pr.neg && pr.tags & pk::TAG_SUPER != 0)
                    {
                        Some(false)
                    } else {
                        None
                    }
                }
            };
            let matched = match fast {
                Some(b) => b,
                None => {
                    let traits = self.object_traits(goal[0]);
                    with_ustate(0, |st| {
                        traits.iter().any(|(t, args)| {
                            if *t != tr {
                                return false;
                            }
                            st.reset(0);
                            unify_args(&self.tcx, args, goal, st, true)
                        })
                    })
                }
            };
            if matched {
                a.cands.push(Cand { kind: CandKind::Object, id: 0 });
            }
        }
        // impls: exact simplified type, then blanket (skip TLS `with_ustate` when no impls exist for this trait/simp).
        let simp = simp_of(&self.tcx, goal[0]);
        let (exact, blanket) = self.w.impls_for(tr, simp);
        let ge = self.tcx.ent(goal[0]);
        let is_class_var = ge[0] == tk::INFER && matches!(ge[2], 1 | 2);
        if !exact.is_empty() || !blanket.is_empty() || is_class_var {
            with_ustate(0, |st| {
                let try_impl = |j: usize, a: &mut Assembled, st: &mut UState| {
                    let rec = self.w.tent[j][2];
                    if let Some(k) = self.cur_krate
                        && !self.w.impl_visible(k, rec)
                    {
                        return;
                    }
                    let im = self.w.impls[rec as usize];
                    if im.flags & iflag::ERROR != 0 {
                        return;
                    }
                    if self.match_impl_into(rec, goal, st) {
                        if im.reservation {
                            if st.deferred.is_empty() {
                                a.reserved = true;
                            }
                        } else if im.flags & iflag::NEG != 0 {
                            // Negative impl rejects only on exact match (no deferred proj or constrained goal infer var).
                            if st.deferred.is_empty() && st.ivar.iter().all(|&v| v == UNSET) {
                                a.neg = true;
                            }
                        } else {
                            if self.impl_violates_fn_ptr_bound(im.def, &st.pbind) {
                                return;
                            }
                            a.cands.push(Cand { kind: CandKind::Impl, id: rec });
                        }
                    }
                };
                for j in exact.chain(blanket) {
                    try_impl(j, &mut a, st);
                }
                // An integer / float variable (`{integer}`) can still be any integer / float type: the impls of each.
                if is_class_var {
                    const INT_SIMPS: [u32; 12] = [
                        5 << 24,
                        6 << 24,
                        (5 << 24) | 1,
                        (6 << 24) | 1,
                        (5 << 24) | 2,
                        (6 << 24) | 2,
                        (5 << 24) | 3,
                        (6 << 24) | 3,
                        (5 << 24) | 4,
                        (6 << 24) | 4,
                        (5 << 24) | 5,
                        (6 << 24) | 5,
                    ];
                    const FLOAT_SIMPS: [u32; 4] = [7 << 24, (7 << 24) | 1, (7 << 24) | 2, (7 << 24) | 3];
                    let simps: &[u32] = if ge[2] == 1 { &INT_SIMPS } else { &FLOAT_SIMPS };
                    for &sp in simps {
                        for j in self.w.impls_for(tr, sp).0 {
                            try_impl(j, &mut a, st);
                        }
                    }
                }
            });
        }
        // Drop global (parameter/alias-free) where-bounds without assoc bindings when an impl matches (docs/TYPES.md rule 666).
        if a.cands.iter().any(|c| c.kind == CandKind::Impl) && a.cands.iter().any(|c| c.kind == CandKind::Env) {
            let cl = super::solver::env_clauses(self.table.envs, &self.envs, env);
            let bound = |args: u32| {
                cl.iter()
                    .any(|c| matches!(*c, Clause::Proj { item, args: a, .. } if a == args && self.w.parent(item) == tr))
            };
            const NON_GLOBAL: u32 =
                tf::HAS_PARAM | tf::HAS_INFER | tf::HAS_PROJ | tf::HAS_OPAQUE | tf::HAS_FREE_ALIAS | tf::HAS_ERROR;
            a.cands.retain(|c| {
                !(c.kind == CandKind::Env
                    && matches!(cl.get(c.id as usize), Some(&Clause::Trait { args, .. }) if !bound(args)
                        && self.tcx.list(args).iter().all(|&x| {
                            x != 0 && x & crate::consts::CONST_TAG == 0 && self.tcx.flags(x) & NON_GLOBAL == 0
                        })))
            });
        }
        // Default structural auto-trait impl: applies only when no explicit impl (positive or negative), reservation
        // impl, non-deferred env clause, alias bound, or `dyn` object candidate matched. An unverified concrete
        // projection `Env` clause (`env_cand_needs_eval`) must not suppress structural auto-trait fallback.
        if self.is_auto(tr)
            && !a.neg
            && !a.reserved
            && !a.cands.iter().any(|c| c.kind != CandKind::Env || !self.env_cand_needs_eval(c.id, goal, env))
            && let Some(has_nested) = self.auto_cand_has_nested(tr, goal[0])
        {
            a.cands.push(Cand { kind: CandKind::Auto, id: has_nested as u32 });
        }
        self.winnow_static(&mut a.cands, goal, env);
        a
    }

    /// Whether an `Env` candidate's header unification deferred a concrete (non-param-rooted) projection equality that
    /// `CANDEVAL` must normalize and verify (e.g. `<Vec<Kind> as Archive>::Archived == ArchivedVec<ArchivedKind>`).
    pub(crate) fn env_cand_needs_eval(&self, id: u32, goal: &[u32], env: u32) -> bool {
        let Some(&Clause::Trait { args, .. }) = super::solver::env_clauses(self.table.envs, &self.envs, env).get(id as usize)
        else {
            return false;
        };
        let al = self.tcx.list(args);
        // Fast path: `unify_args` only pushes to `st.deferred` on `tk::ALIAS_PROJ` (which propagates `tf::HAS_PROJ`),
        // and identical slices `al == goal` short-circuit with zero deferred pairs in rigid `Mode::Tgt`.
        if al == goal
            || (!al.iter().any(|&x| self.tcx.arg_flags(x) & tf::HAS_PROJ != 0)
                && !goal.iter().any(|&x| self.tcx.arg_flags(x) & tf::HAS_PROJ != 0))
        {
            return false;
        }
        with_ustate(0, |st| {
            if !clause_matches(&self.tcx, al, goal, st) || st.deferred.is_empty() {
                return false;
            }
            const ABSTRACT_PROJ: u32 =
                tf::HAS_PARAM | tf::HAS_INFER | tf::HAS_OPAQUE | tf::HAS_FREE_ALIAS | tf::HAS_ERROR;
            let is_proj = |x: u32| x != 0 && x != UNSET && x & crate::consts::CONST_TAG == 0 && self.tcx.kind(x) == tk::ALIAS_PROJ;
            let concrete_proj = |x: u32| is_proj(x) && self.tcx.flags(x) & ABSTRACT_PROJ == 0;
            // A param-rooted projection (`<F as Float>::Unsigned`) deferred against a rigid concrete type (`i64`,
            // `Other`) also requires `CANDEVAL` so an unsatisfied `Env` clause is rejected (`No`) instead of
            // matching concrete goals unconditionally.
            let rigid_non_proj = |x: u32| {
                x != 0
                    && x != UNSET
                    && x & crate::consts::CONST_TAG == 0
                    && self.tcx.kind(x) != tk::ALIAS_PROJ
                    && self.tcx.flags(x) & (ABSTRACT_PROJ | tf::HAS_PROJ) == 0
            };
            st.deferred.iter().any(|&(p, t, _)| {
                concrete_proj(p)
                    || concrete_proj(t)
                    || (is_proj(p) && rigid_non_proj(t))
                    || (is_proj(t) && rigid_non_proj(p))
            })
        })
    }

    /// Static candidate winnowing: exact env > trivial builtin > object > impl > non-trivial builtin.
    /// An `Env` candidate with an unverified deferred projection, or competing while `goal[0]` (`Self`) is an
    /// inference variable (where `Env` would prematurely hijack `?0 (int): PartialOrd<?1>` away from matching
    /// `Impl`s as in `lexical-parse-float`'s `compute_float<F: Float>`), does not statically drop other candidates.
    fn winnow_static(&self, c: &mut CandList, goal: &[u32], env: u32) {
        if c.len() < 2 {
            return;
        }
        let has = |k: CandKind| c.iter().any(|x| x.kind == k);
        let self_is_infer = goal
            .first()
            .is_some_and(|&me| me != 0 && me & crate::consts::CONST_TAG == 0 && self.tcx.kind(me) == tk::INFER);
        let exact_env =
            !self_is_infer && c.iter().any(|x| x.kind == CandKind::Env && !self.env_cand_needs_eval(x.id, goal, env));
        let obj = has(CandKind::Object);
        let triv = c.iter().any(|x| x.kind == CandKind::Builtin && x.id == 0);
        let imp = has(CandKind::Impl);
        c.retain(|x| match x.kind {
            CandKind::Env => true,
            _ if exact_env => false,
            CandKind::Impl => !(obj || triv),
            CandKind::Builtin => !(x.id != 0 && (imp || triv)),
            CandKind::Object => !triv,
            _ => true,
        });
        c.dedup();
    }

    /// Whether any `PARAM(p): FnPtr` where-clause of `impl_def` binds `p` to a concrete non-`FN_PTR` type.
    /// `FnPtr` is a sealed compiler-only trait (`#[rustc_deny_explicit_impl]`), so blanket `core::ptr` impls
    /// (`impl<F: FnPtr> Debug/PartialEq/Hash/... for F`) can never apply to concrete ADTs, primitives, or `FN_DEF`s.
    fn impl_violates_fn_ptr_bound(&self, impl_def: u32, pbind: &[u32]) -> bool {
        if pbind.is_empty() || !self.w.has_fn_ptr_bound(impl_def) {
            return false;
        }
        let fn_ptr_tr = self.w.lang_def[super::consts::lk::FN_PTR_TRAIT as usize - 1];
        for &pr in self.preds(impl_def) {
            if pr.kind != pk::TRAIT || pr.neg || pr.tags & pk::TAG_PRED == 0 || pr.b != fn_ptr_tr || pr.a == 0 {
                continue;
            }
            let Some(&arg0) = self.tcx.list(pr.a).first() else { continue };
            if arg0 == 0 || arg0 & crate::consts::CONST_TAG != 0 || self.tcx.kind(arg0) != tk::PARAM {
                continue;
            }
            let idx = self.tcx.ent(arg0)[1] as usize;
            let Some(&bound) = pbind.get(idx) else { continue };
            if bound == 0 || bound == UNSET || bound & crate::consts::CONST_TAG != 0 {
                continue;
            }
            if !matches!(
                self.tcx.kind(bound),
                tk::FN_PTR | tk::PARAM | tk::ALIAS_PROJ | tk::ALIAS_OPAQUE | tk::INFER | tk::ERROR
            ) {
                return true;
            }
        }
        false
    }

    pub(crate) fn is_auto(&self, tr: u32) -> bool {
        self.w.flags(tr) & dyf::AUTO != 0
    }

    /// Whether any nested type of `t` is an error or an unsupported construct.
    pub(crate) fn is_poisoned(&self, t: u32) -> bool {
        self.tcx.flags(t) & (tf::HAS_ERROR | tf::HAS_UNSUPPORTED) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::{WorldB, imp, tcx};
    use super::*;
    use crate::consts::{NONE, ty};
    use concorde_resolve::consts::dk;

    #[test]
    fn downstream_impl_is_filtered_by_crate_visibility() {
        let mut tcx = tcx();
        let u32_ty = ty::UINT0 + 2;
        let value_ty = tcx.adt(2, &[]);
        let (tref_u32, tref_val) = (tcx.intern_list(&[u32_ty, u32_ty]), tcx.intern_list(&[u32_ty, value_ty]));
        let mut wb = WorldB::new(
            &[(dk::MOD, NONE, 0), (dk::TRAIT, 0, 0), (dk::STRUCT, 0, 0), (dk::IMPL, 0, 0), (dk::IMPL, 0, 0)],
            &[0, 2, 0, 0, 0],
        );
        wb.imp(imp(&tcx, 3, 1, u32_ty, tref_u32, 0));
        wb.imp(imp(&tcx, 4, 1, u32_ty, tref_val, 0));
        wb.w.impl_krate = vec![0, 2];
        wb.w.crate_deps = vec![vec![0b001], vec![0b011], vec![0b101]];
        let w = wb.build();
        let mut s = Solver::new(&w, tcx);
        let rv = s.tcx.infer(9, 0);
        assert_eq!(s.eval(1, &[u32_ty, rv], 0).ans.status, Status::Ambig);
        for (kr, want_ok) in [(1, true), (2, false), (1, true)] {
            s.set_krate(Some(kr));
            let sol = s.eval(1, &[u32_ty, rv], 0);
            assert_eq!(sol.ans.status, if want_ok { Status::Ok } else { Status::Ambig });
            if want_ok {
                assert_eq!(s.bindings(&sol), vec![(9, u32_ty)]);
            }
        }
    }

    #[test]
    fn negative_impl_does_not_reject_rigid_proj_or_open_infer_var() {
        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let p0 = tcx.mk(tk::PARAM, 0, 1);
        let ref_mut_p0 = tcx.mk(tk::REF_MUT, p0, 0);
        let slice_p0 = tcx.mk(tk::SLICE, p0, 0);
        let box_slice_p0 = tcx.adt(4, &[slice_p0]);
        let ref_mut_box_slice_p0 = tcx.mk(tk::REF_MUT, box_slice_p0, 0);
        let slice_u8 = tcx.mk(tk::SLICE, u8_ty, 0);
        let box_slice_u8 = tcx.adt(4, &[slice_u8]);
        let ref_mut_box_slice_u8 = tcx.mk(tk::REF_MUT, box_slice_u8, 0);
        let i_into_iter = tcx.alias(3, &[p0]);
        let ref_mut_i_into_iter = tcx.mk(tk::REF_MUT, i_into_iter, 0);
        let (tref_iter_refmut, tref_neg_iter_box, tref_into_blanket, pred_p0, pred_into_iter_proj) = (
            tcx.intern_list(&[ref_mut_p0]),
            tcx.intern_list(&[ref_mut_box_slice_p0]),
            tcx.intern_list(&[p0]),
            tcx.intern_list(&[p0]),
            tcx.intern_list(&[i_into_iter]),
        );
        let mut imp_blanket = imp(&tcx, 7, 2, p0, tref_into_blanket, 0);
        imp_blanket.simp = u32::MAX;
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),
                (dk::TRAIT, 0, 2),
                (dk::ASSOC_TY, 2, 42),
                (dk::STRUCT, 0, 4),
                (dk::IMPL, 0, 0),
                (dk::IMPL, 0, 0),
                (dk::IMPL, 0, 0),
                (dk::ASSOC_TY, 7, 42),
                (dk::FN, 0, 9),
            ],
            &[0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        );
        wb.w.ty_of[5..9].copy_from_slice(&[ref_mut_p0, ref_mut_box_slice_p0, p0, p0]);
        wb.w.assoc.insert((7, super::super::world::NS_TYPE | 42), 8);
        for (owner, tags, a, b) in [
            (3, pk::TAG_BOUND, pred_into_iter_proj, 1),
            (5, pk::TAG_PRED, pred_p0, 1),
            (7, pk::TAG_PRED, pred_p0, 1),
            (9, pk::TAG_PRED, pred_p0, 2),
        ] {
            wb.pred(owner, pk::TRAIT, tags, a, b);
        }
        wb.imp(imp(&tcx, 5, 1, ref_mut_p0, tref_iter_refmut, 0));
        wb.imp(imp(&tcx, 6, 1, ref_mut_box_slice_p0, tref_neg_iter_box, iflag::NEG));
        wb.imp(imp_blanket);
        let w = wb.build();
        let mut s = Solver::new(&w, tcx);
        let env = s.env_of_def(9);
        assert_eq!(s.eval(1, &[ref_mut_i_into_iter], env).ans.status, Status::Ok);
        let proj = s.project(3, &[ref_mut_i_into_iter], env);
        assert_eq!(proj.ans.status, Status::Ok);
        assert_eq!(s.term(&proj), ref_mut_i_into_iter);
        assert_eq!(s.eval(1, &[ref_mut_box_slice_u8], env).ans.status, Status::No);
        let open_y = s.tcx.infer(5, 0);
        let ref_mut_open = s.tcx.mk(tk::REF_MUT, open_y, 0);
        assert_eq!(s.eval(1, &[ref_mut_open], env).ans.status, Status::Ambig);
    }

    #[test]
    fn blanket_fn_ptr_impl_rejected_for_non_fn_ptr_adt() {
        let mut tcx = tcx();
        let u32_ty = ty::UINT0 + 2;
        let p0 = tcx.mk(tk::PARAM, 0, 1);
        let no_debug = tcx.adt(3, &[]);
        let fn_ptr = {
            let sig = tcx.intern_list(&[0, u32_ty, ty::UNIT]);
            tcx.mk(tk::FN_PTR, sig, 0)
        };
        let tref_p0 = tcx.intern_list(&[p0]);
        let mut imp_dbg = imp(&tcx, 4, 2, p0, tref_p0, 0);
        imp_dbg.simp = u32::MAX;
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 0),  // 1: FnPtr
                (dk::TRAIT, 0, 0),  // 2: Debug
                (dk::STRUCT, 0, 0), // 3: NoDebug
                (dk::IMPL, 0, 0),   // 4: impl<F: FnPtr> Debug for F
            ],
            &[0, 1, 1, 0, 1],
        );
        wb.lang(1, super::super::consts::lk::FN_PTR_TRAIT);
        wb.pred(4, pk::TRAIT, pk::TAG_PRED, tref_p0, 1);
        wb.imp(imp_dbg);
        let w = wb.build();
        let mut s = Solver::new(&w, tcx);
        assert_eq!(s.select(2, &[no_debug], 0).ans.status, Status::No);
        assert_eq!(s.eval(2, &[no_debug], 0).ans.status, Status::No);
        assert_eq!(s.select(2, &[fn_ptr], 0).ans.status, Status::Ok);
        assert_eq!(s.eval(2, &[fn_ptr], 0).ans.status, Status::Ok);
        let env = s.add_env(vec![Clause::Trait { trait_def: 1, args: tref_p0 }]);
        assert_eq!(s.eval(2, &[p0], env).ans.status, Status::Ok);
    }

    #[test]
    fn concrete_projection_env_clause_normalizes_and_rejects_mismatch() {
        let mut tcx = tcx();
        let u32_ty = ty::UINT0 + 2;
        let p0 = tcx.mk(tk::PARAM, 0, 1);
        let d_param = tcx.mk(tk::PARAM, 1, 2);
        let kind_ty = tcx.adt(4, &[]);
        let arch_kind = tcx.adt(5, &[]);
        let vec_p0 = tcx.adt(6, &[p0]);
        let vec_kind = tcx.adt(6, &[kind_ty]);
        let arch_vec_kind = tcx.adt(7, &[arch_kind]);
        let p0_arch = tcx.alias(2, &[p0]);
        let arch_vec_p0_arch = tcx.adt(7, &[p0_arch]);
        let vec_kind_arch = tcx.alias(2, &[vec_kind]);
        let u32_arch = tcx.alias(2, &[u32_ty]);
        let wrong_ty = tcx.adt(8, &[]);

        let tref_arch_kind = tcx.intern_list(&[kind_ty]);
        let tref_arch_vec = tcx.intern_list(&[vec_p0]);
        let tref_arch_u32 = tcx.intern_list(&[u32_ty]);
        let env_good_args = tcx.intern_list(&[vec_kind_arch, vec_kind, d_param]);
        let env_bad_args = tcx.intern_list(&[u32_arch, vec_kind, d_param]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),     // 1: Archive
                (dk::ASSOC_TY, 1, 10), // 2: Archive::Archived
                (dk::TRAIT, 0, 2),     // 3: Deserialize<T, D>
                (dk::STRUCT, 0, 3),    // 4: Kind
                (dk::STRUCT, 0, 4),    // 5: ArchivedKind
                (dk::STRUCT, 0, 5),    // 6: Vec<T>
                (dk::STRUCT, 0, 6),    // 7: ArchivedVec<T>
                (dk::STRUCT, 0, 7),    // 8: WrongArchived
                (dk::IMPL, 0, 0),      // 9: impl Archive for Kind
                (dk::ASSOC_TY, 9, 10), // 10: type Archived = ArchivedKind
                (dk::IMPL, 0, 0),      // 11: impl<T> Archive for Vec<T>
                (dk::ASSOC_TY, 11, 10),// 12: type Archived = ArchivedVec<T::Archived>
                (dk::IMPL, 0, 0),      // 13: impl Archive for u32
                (dk::ASSOC_TY, 13, 10),// 14: type Archived = WrongArchived
            ],
            &[0, 1, 1, 3, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0],
        );
        wb.w.ty_of[10] = arch_kind;
        wb.w.ty_of[12] = arch_vec_p0_arch;
        wb.w.ty_of[14] = wrong_ty;
        wb.w.assoc.insert((9, super::super::world::NS_TYPE | 10), 10);
        wb.w.assoc.insert((11, super::super::world::NS_TYPE | 10), 12);
        wb.w.assoc.insert((13, super::super::world::NS_TYPE | 10), 14);
        wb.imp(imp(&tcx, 9, 1, kind_ty, tref_arch_kind, 0));
        wb.imp(imp(&tcx, 11, 1, vec_p0, tref_arch_vec, 0));
        wb.imp(imp(&tcx, 13, 1, u32_ty, tref_arch_u32, 0));
        let w = wb.build();
        let mut s = Solver::new(&w, tcx);

        // Positive (`c80_rkyv`): `<Vec<Kind> as Archive>::Archived: Deserialize<Vec<Kind>, D>` satisfies
        // `ArchivedVec<ArchivedKind>: Deserialize<Vec<Kind>, D>` via normalization in `CANDEVAL`.
        let env_good = s.add_env(vec![Clause::Trait { trait_def: 3, args: env_good_args }]);
        assert_eq!(s.select(3, &[arch_vec_kind, vec_kind, d_param], env_good).ans.status, Status::Ok);
        assert_eq!(s.eval(3, &[arch_vec_kind, vec_kind, d_param], env_good).ans.status, Status::Ok);

        // Negative (soundness): `<u32 as Archive>::Archived` normalizes to `WrongArchived != ArchivedVec<ArchivedKind>`.
        let env_bad = s.add_env(vec![Clause::Trait { trait_def: 3, args: env_bad_args }]);
        assert_eq!(s.select(3, &[arch_vec_kind, vec_kind, d_param], env_bad).ans.status, Status::No);
        assert_eq!(s.eval(3, &[arch_vec_kind, vec_kind, d_param], env_bad).ans.status, Status::No);

        // Parameterized non-param-rooted projection (`<Vec<T> as Archive>::Archived`, `HAS_PARAM != 0`) must NOT
        // shadow `impl<T> Archive for Vec<T>` when normalizing `<Vec<T> as Archive>::Archived`.
        let vec_p0_arch = s.tcx.alias(2, &[vec_p0]);
        let env_param_proj_args = s.tcx.intern_list(&[vec_p0_arch]);
        let env_t_arch = s.tcx.intern_list(&[p0]);
        let env_param_proj = s.add_env(vec![
            Clause::Trait { trait_def: 1, args: env_param_proj_args },
            Clause::Trait { trait_def: 1, args: env_t_arch },
        ]);
        let norm = s.project(2, &[vec_p0], env_param_proj);
        assert_eq!(norm.ans.status, Status::Ok);
        assert_eq!(s.term(&norm), arch_vec_p0_arch);

        // Opaque-rooted projection (`<{opaque} as Archive>::Archived`, `HAS_OPAQUE != 0`) must NOT match a concrete
        // ADT goal like `Kind: Archive` (regression for `cc::tool::from_find_msvc_tools` / `c45_blake3`).
        let opaque = s.tcx.mk_list_ty(tk::ALIAS_OPAQUE, 4, &[]);
        let opaque_arch = s.tcx.alias(2, &[opaque]);
        let env_opaque_args = s.tcx.intern_list(&[opaque_arch]);
        let env_opaque = s.add_env(vec![Clause::Trait { trait_def: 1, args: env_opaque_args }]);
        let norm_kind = s.project(2, &[kind_ty], env_opaque);
        assert_eq!(norm_kind.ans.status, Status::Ok);
        assert_eq!(s.term(&norm_kind), arch_kind);
    }

    #[test]
    fn item_bound_proj_env_clause_does_not_block_or_cycle_auto_trait() {
        // Reproduces `fnvrust/src/client/player.rs:1071` (`bevy_ecs` `#[derive(QueryData)]` `release_state`):
        // `where &'static Marker: ReleaseStateQueryData` elaborates `<&Marker as WorldQuery>::State: Send` via item
        // bound `type State: Send`. Evaluating `&Marker: ReleaseStateQueryData` -> `Marker: Component` -> `Marker: Send`
        // must neither cycle on the item-bound projection nor let a deferred projection env clause suppress `Auto`.
        let mut tcx = tcx();
        let u32_ty = ty::UINT0 + 2;
        let self_param = ty::SELF_PARAM;
        let t_param = tcx.mk(tk::PARAM, 0, 1);
        let ref_t = tcx.mk(tk::REF, t_param, 0);
        let marker = tcx.adt(6, &[]);
        let ref_marker = tcx.mk(tk::REF, marker, 0);
        let other = tcx.adt(7, &[]);
        let actor_target = tcx.adt(8, &[]);

        let state_self = tcx.alias(4, &[self_param]);
        let state_ref_marker = tcx.alias(4, &[ref_marker]);
        let pred_state_send = tcx.intern_list(&[state_self]);
        let pred_rs_wq = tcx.intern_list(&[self_param]);
        let pred_marker_send = tcx.intern_list(&[marker]);
        let pred_t_comp = tcx.intern_list(&[t_param]);
        let tref_comp_marker = tcx.intern_list(&[marker]);
        let tref_ref_t = tcx.intern_list(&[ref_t]);
        let tref_rs_target = tcx.intern_list(&[actor_target]);
        let pred_target_ref_marker = tcx.intern_list(&[ref_marker]);
        let explicit_proj_send = tcx.intern_list(&[state_ref_marker]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),     // 1: auto trait Send
                (dk::TRAIT, 0, 2),     // 2: Component
                (dk::TRAIT, 0, 3),     // 3: WorldQuery
                (dk::ASSOC_TY, 3, 4),  // 4: WorldQuery::State: Send
                (dk::TRAIT, 0, 5),     // 5: ReleaseStateQueryData: WorldQuery
                (dk::STRUCT, 0, 6),    // 6: Marker
                (dk::STRUCT, 0, 7),    // 7: Other
                (dk::STRUCT, 0, 8),    // 8: ActorTarget
                (dk::IMPL, 0, 9),      // 9: impl Component for Marker where Marker: Send
                (dk::IMPL, 0, 10),     // 10: impl<T: Component> WorldQuery for &T
                (dk::ASSOC_TY, 10, 4), // 11: type State = u32
                (dk::IMPL, 0, 12),     // 12: impl<T: Component> ReleaseStateQueryData for &T
                (dk::IMPL, 0, 13),     // 13: impl ReleaseStateQueryData for ActorTarget where &Marker: ReleaseStateQueryData
            ],
            &[0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0],
        );
        wb.w.dflags[1] = dyf::AUTO;
        wb.w.trait_tys.insert(3, vec![4]);
        wb.pred(4, pk::TRAIT, pk::TAG_BOUND, pred_state_send, 1);
        wb.pred(5, pk::TRAIT, pk::TAG_SUPER, pred_rs_wq, 3);
        wb.imp(imp(&tcx, 9, 2, marker, tref_comp_marker, 0));
        wb.pred(9, pk::TRAIT, pk::TAG_PRED, pred_marker_send, 1);
        wb.imp(imp(&tcx, 10, 3, ref_t, tref_ref_t, 0));
        wb.pred(10, pk::TRAIT, pk::TAG_PRED, pred_t_comp, 2);
        wb.w.ty_of[11] = u32_ty;
        wb.w.assoc.insert((10, super::super::world::NS_TYPE | 4), 11);
        wb.imp(imp(&tcx, 12, 5, ref_t, tref_ref_t, 0));
        wb.pred(12, pk::TRAIT, pk::TAG_PRED, pred_t_comp, 2);
        wb.imp(imp(&tcx, 13, 5, actor_target, tref_rs_target, 0));
        wb.pred(13, pk::TRAIT, pk::TAG_PRED, pred_target_ref_marker, 5);
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        let env_rs = s.env_of_def(13);
        assert_eq!(s.eval(5, &[ref_marker], env_rs).ans.status, Status::Ok);

        // Even an explicit non-item-bound deferred projection clause (`where <&Marker as WorldQuery>::State: Send`)
        // must not suppress structural `Auto` fallback for an unrelated concrete struct `Other: Send`.
        let env_explicit = s.add_env(vec![Clause::Trait { trait_def: 1, args: explicit_proj_send }]);
        assert_eq!(s.eval(1, &[other], env_explicit).ans.status, Status::Ok);
    }

    #[test]
    fn cand_list_inline_heap_and_work_size_stay_compact() {
        assert!(std::mem::size_of::<super::super::solver::Work>() <= 16);
        let mut c = CandList::new();
        assert!(matches!(c, CandList::Inline(_, 0)));
        let a = Cand { kind: CandKind::Impl, id: 1 };
        let b = Cand { kind: CandKind::Env, id: 2 };
        c.push(a);
        c.push(a);
        c.push(b);
        c.push(b);
        assert!(matches!(c, CandList::Inline(_, 4)));
        c.dedup();
        assert_eq!(&*c, &[a, b]);
        c.retain(|x| x.kind == CandKind::Impl);
        assert_eq!(&*c, &[a]);
        for id in 10..15 {
            c.push(Cand { kind: CandKind::Impl, id });
        }
        assert!(matches!(c, CandList::Heap(_)));
        assert_eq!(c.len(), 6);
        c.retain(|x| x.id % 2 == 0);
        assert_eq!(c.into_vec().iter().map(|x| x.id).collect::<Vec<_>>(), vec![10, 12, 14]);
    }

    /// Wave 128 (`#3699` / `wesl + wgsl-parse` `lexical-parse-float` `compute_float<F: Float>`):
    /// An `Env` clause (`<F as Float>::Unsigned: PartialOrd<<F as Float>::Unsigned>`) must NOT winnow away matching
    /// `Impl` candidates (`i32`, `i64`) when `goal` contains inference vars (`?0 (int): PartialOrd<?1>`), otherwise
    /// the solver prematurely binds `?0 := <F as Float>::Unsigned` (`u32`/`u64`) instead of returning `Ambig` until
    /// `&q: &i64` constrains `?1 = i64`.
    #[test]
    fn env_cand_does_not_winnow_impls_when_goal_has_infer_vars() {
        let mut tcx = tcx();
        let f_param = tcx.mk(tk::PARAM, 0, 100);
        let f_unsigned = tcx.alias(3, &[f_param]);
        let i32_ty = ty::INT0 + 2;
        let i64_ty = ty::INT0 + 3;
        let tref_i32 = tcx.intern_list(&[i32_ty, i32_ty]);
        let tref_i64 = tcx.intern_list(&[i64_ty, i64_ty]);
        let env_clause_args = tcx.intern_list(&[f_unsigned, f_unsigned]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),    // 1: PartialOrd<Rhs>
                (dk::TRAIT, 0, 2),    // 2: Float
                (dk::ASSOC_TY, 2, 3), // 3: Float::Unsigned
                (dk::IMPL, 0, 4),     // 4: impl PartialOrd<i32> for i32
                (dk::IMPL, 0, 5),     // 5: impl PartialOrd<i64> for i64
            ],
            &[0, 2, 1, 1, 0, 0],
        );
        wb.imp(imp(&tcx, 4, 1, i32_ty, tref_i32, 0));
        wb.imp(imp(&tcx, 5, 1, i64_ty, tref_i64, 0));
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        let env = s.add_env(vec![Clause::Trait { trait_def: 1, args: env_clause_args }]);
        let q_int = s.tcx.infer(0, 1);
        let q_gen = s.tcx.infer(1, 0);

        // Open goal `?0 (int): PartialOrd<?1>` matches both `Env` and `i32`/`i64` impls -> must stay `Ambig`.
        let sol_open = s.select(1, &[q_int, q_gen], env);
        assert_eq!(sol_open.ans.status, Status::Ambig, "open infer goal must stay Ambig, not hijack to Env");

        // Once `?1` is constrained to `i64`, only `impl PartialOrd<i64> for i64` matches -> binds `?0 = i64`.
        let sol_i64 = s.select(1, &[q_int, i64_ty], env);
        assert_eq!(sol_i64.ans.status, Status::Ok);
        assert_eq!(sol_i64.ans.cand, CandKind::Impl);
        assert_eq!(s.tcx.list(sol_i64.ans.binds), &[i64_ty]);

        // Closed/param goal with no infer vars still prefers `Env`.
        let sol_closed = s.select(1, &[f_unsigned, f_unsigned], env);
        assert_eq!(sol_closed.ans.status, Status::Ok);
        assert_eq!(sol_closed.ans.cand, CandKind::Env);
    }
}
