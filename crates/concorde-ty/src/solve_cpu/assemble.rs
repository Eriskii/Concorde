//! Candidate assembly for a trait goal: impls (index lookup plus header unification), where-clauses, builtin impls and
//! object candidates, then rustc's static winnowing.

use super::consts::dyf;
use super::goal::*;
use super::solver::Solver;
use super::tcx::{Tcx, dyn_parts};
use super::unify::{UState, clause_matches, header_cycle, unify_args};
use crate::consts::{UNSET, pk, tf, tk};
use crate::index::iflag;

pub(crate) struct Assembled {
    pub cands: Vec<Cand>,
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
    /// `(trait def, args)` of the principal of a `dyn` type and of its elaborated supertraits (principal first).
    pub(crate) fn object_traits(&mut self, dyn_ty: u32) -> Vec<(u32, Vec<u32>)> {
        let l = self.tcx.list(self.tcx.ent(dyn_ty)[1]).to_vec();
        let p = dyn_parts(&l);
        // `dyn Send` (auto traits only) has no principal.
        if p.principal == u32::MAX {
            return vec![];
        }
        let mut args = vec![dyn_ty];
        args.extend_from_slice(&l[p.args]);
        self.elaborate(p.principal, &args)
    }

    /// The trait ref `args[0]: tr<..>` and all its supertraits (a worklist, no recursion).
    pub fn elaborate(&mut self, tr: u32, args: &[u32]) -> Vec<(u32, Vec<u32>)> {
        let mut out: Vec<(u32, Vec<u32>)> = vec![(tr, args.to_vec())];
        // (Hierarchies are short: a trait ref already listed is found by a scan, no set is built.)
        let (mut a, mut elems) = (Vec::new(), Vec::new());
        let mut i = 0;
        while i < out.len() && out.len() < 256 {
            let t = out[i].0;
            a.clear();
            a.extend_from_slice(&out[i].1);
            i += 1;
            for &pr in self.preds(t) {
                if pr.kind != pk::TRAIT || pr.neg || pr.tags & pk::TAG_SUPER == 0 {
                    continue;
                }
                elems.clear();
                elems.extend_from_slice(self.tcx.list(pr.a));
                let sub = self.tcx.subst_all(&elems, &a);
                if !out.iter().any(|(t2, a2)| *t2 == pr.b && *a2 == sub) {
                    out.push((pr.b, sub));
                }
            }
        }
        out
    }

    pub(crate) fn match_impl(&self, rec: u32, goal: &[u32]) -> Option<UState> {
        let im = self.w.impls[rec as usize];
        let mut st = UState::new(self.w.gen_total[im.def as usize] as usize);
        (unify_args(&self.tcx, self.tcx.list(im.tref), goal, &mut st, false) && !header_cycle(&self.tcx, &st))
            .then_some(st)
    }

    /// The arguments of the declared bound of the associated type `goal[0]` projects that matches `goal[0]: tr<..>`.
    pub(crate) fn alias_bound_args(&mut self, tr: u32, goal: &[u32]) -> Option<Vec<u32>> {
        self.find_alias_bound(tr, goal[0], |tcx, a2| clause_matches(tcx, a2, goal, &mut UState::new(0)))
    }

    /// Whether the clause `args[0]: tr<args[1..]>` (`args` a list id) is one of the declared bounds of the associated
    /// type `args[0]` projects, elaborated, exactly as `env.rs` adds them (not a where-clause).
    fn is_alias_bound(&mut self, tr: u32, args: u32) -> bool {
        let want = self.tcx.list(args).to_vec();
        self.find_alias_bound(tr, want.first().copied().unwrap_or(0), |_, a2| a2 == want.as_slice()).is_some()
    }

    fn alias_proj_parts(&self, g0: u32) -> Option<(u32, Vec<u32>)> {
        if g0 == 0 || g0 == UNSET || g0 & crate::consts::CONST_TAG != 0 || self.tcx.kind(g0) != tk::ALIAS_PROJ {
            return None;
        }
        let e = self.tcx.ent(g0);
        Some((e[1], self.tcx.list(e[2]).to_vec()))
    }

    /// First declared bound of the associated type `g0` projects (elaborated) for `tr` accepted by `hit` (cap 64).
    fn find_alias_bound(&mut self, tr: u32, g0: u32, hit: impl Fn(&Tcx, &[u32]) -> bool) -> Option<Vec<u32>> {
        let (item, pargs) = self.alias_proj_parts(g0)?;
        for &pr in self.preds(item).iter().take(64) {
            if pr.tags & pk::TAG_BOUND == 0 || pr.neg || pr.a == 0 || pr.kind != pk::TRAIT {
                continue;
            }
            let elems = self.tcx.list(pr.a).to_vec();
            let sub = self.tcx.subst_all(&elems, &pargs);
            for (t, a2) in self.elaborate(pr.b, &sub) {
                if t == tr && hit(&self.tcx, &a2) {
                    return Some(a2);
                }
            }
        }
        None
    }

    /// Term of `<args[0] as Tr>::item` from the bounds of the associated type `args[0]` projects, or `None` (rigid).
    pub(crate) fn alias_bound_proj(&mut self, item: u32, args: &[u32]) -> Option<u32> {
        let (aitem, pargs) = self.alias_proj_parts(args[0])?;
        let mut clauses = vec![];
        for &pr in self.preds(aitem).iter().take(64) {
            if pr.tags & pk::TAG_BOUND == 0 || pr.neg || pr.a == 0 {
                continue;
            }
            match pr.kind {
                pk::TRAIT => {
                    let elems = self.tcx.list(pr.a).to_vec();
                    let sub = self.tcx.subst_all(&elems, &pargs);
                    for (t, a2) in self.elaborate(pr.b, &sub) {
                        clauses.extend(self.super_projs(t, &a2));
                    }
                }
                pk::PROJ => clauses.extend(self.proj_clause(pr, &pargs)),
                _ => {}
            }
        }
        clauses.into_iter().find_map(|c| match c {
            Clause::Proj { item: it, args: a, term }
                if it == item && clause_matches(&self.tcx, self.tcx.list(a), args, &mut UState::new(0)) =>
            {
                Some(term)
            }
            _ => None,
        })
    }

    pub(crate) fn assemble(&mut self, tr: u32, goal: &[u32], env: u32) -> Assembled {
        let mut a = Assembled { cands: Vec::new(), neg: false, reserved: false };
        // where-clauses
        for (i, c) in super::solver::env_clauses(self.table.envs, &self.envs, env).iter().enumerate() {
            // Clauses of other traits are skipped before their types are read (envs reach hundreds of clauses).
            if let Clause::Trait { trait_def, args } = *c
                && trait_def == tr
            {
                // Skip clauses on projections for concrete goals, or concrete-head clauses for rigid param-rooted projections (docs/TYPES.md rule 664).
                let (c0, g0) = (self.tcx.list(args)[0], self.tcx.kind(goal[0]));
                if self.tcx.kind(c0) == tk::ALIAS_PROJ && !matches!(g0, tk::ALIAS_PROJ | tk::INFER | tk::ERROR) {
                    continue;
                }
                if g0 == tk::ALIAS_PROJ
                    && !matches!(
                        self.tcx.kind(c0),
                        tk::ALIAS_PROJ | tk::ALIAS_OPAQUE | tk::INFER | tk::ERROR | tk::PARAM
                    )
                    && self.tcx.flags(goal[0]) & crate::consts::tf::HAS_INFER == 0
                    && self.rooted_at_param_ref(goal[0])
                {
                    continue;
                }
                if clause_matches(&self.tcx, self.tcx.list(args), goal, &mut UState::new(0)) {
                    a.cands.push(Cand { kind: CandKind::Env, id: i as u32 });
                }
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
            let exact: Vec<bool> = args
                .iter()
                .map(|&l| {
                    let mut st = UState::new(0);
                    l != 0 && clause_matches(&self.tcx, self.tcx.list(l), goal, &mut st) && st.deferred.is_empty()
                })
                .collect();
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
        // builtin
        let lkind = self.w.lk(tr);
        if lkind != 0
            && let Some(nested) = self.builtin_cand(lkind, goal).map(|o| !o.is_empty())
        {
            a.cands.push(Cand { kind: CandKind::Builtin, id: nested as u32 });
        }
        // object
        if self.tcx.kind(goal[0]) == tk::DYN {
            for (t, args) in self.object_traits(goal[0]) {
                if t == tr && unify_args(&self.tcx, &args, goal, &mut UState::new(0), true) {
                    a.cands.push(Cand { kind: CandKind::Object, id: 0 });
                    break;
                }
            }
        }
        // impls: exact simplified type, then blanket
        let simp = simp_of(&self.tcx, goal[0]);
        let (exact, blanket) = self.w.impls_for(tr, simp);
        let mut js: Vec<usize> = exact.chain(blanket).collect();
        // An integer / float variable (`{integer}`) can still be any integer / float type: the impls of each.
        let ge = self.tcx.ent(goal[0]);
        if ge[0] == tk::INFER && matches!(ge[2], 1 | 2) {
            let kinds: Vec<u32> = if ge[2] == 1 {
                (0..6).flat_map(|k| [(5 << 24) | k, (6 << 24) | k]).collect()
            } else {
                (0..4).map(|k| (7 << 24) | k).collect()
            };
            for sp in kinds {
                js.extend(self.w.impls_for(tr, sp).0);
            }
        }
        for j in js {
            let rec = self.w.tent[j][2];
            if let Some(k) = self.cur_krate
                && !self.w.impl_visible(k, rec)
            {
                continue;
            }
            let im = self.w.impls[rec as usize];
            if im.flags & iflag::ERROR != 0 {
                continue;
            }
            if let Some(st) = self.match_impl(rec, goal) {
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
                    a.cands.push(Cand { kind: CandKind::Impl, id: rec });
                }
            }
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
            let global: Vec<bool> = a
                .cands
                .iter()
                .map(|c| {
                    c.kind == CandKind::Env
                        && matches!(cl.get(c.id as usize), Some(&Clause::Trait { args, .. }) if !bound(args)
                            && self.tcx.list(args).iter().all(|&x| {
                                x != 0 && x & crate::consts::CONST_TAG == 0 && self.tcx.flags(x) & NON_GLOBAL == 0
                            }))
                })
                .collect();
            let mut k = 0;
            a.cands.retain(|_| {
                k += 1;
                !global[k - 1]
            });
        }
        self.winnow_static(&mut a.cands);
        a
    }

    /// Static candidate winnowing: env > trivial builtin > object > impl > non-trivial builtin.
    fn winnow_static(&self, c: &mut Vec<Cand>) {
        if c.len() < 2 {
            return;
        }
        let has = |k: CandKind| c.iter().any(|x| x.kind == k);
        let (env, obj) = (has(CandKind::Env), has(CandKind::Object));
        let triv = c.iter().any(|x| x.kind == CandKind::Builtin && x.id == 0);
        let imp = has(CandKind::Impl);
        c.retain(|x| match x.kind {
            CandKind::Env => true,
            _ if env => false,
            CandKind::Impl => !(obj || triv),
            CandKind::Builtin => !(x.id != 0 && (imp || triv)),
            CandKind::Object => !triv,
            _ => true,
        });
        c.dedup();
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
}
