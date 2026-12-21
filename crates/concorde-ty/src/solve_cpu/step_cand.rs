//! `CANDEVAL`: the nested obligations of one candidate of a trait goal, solved with an inference table. The
//! candidate's impl parameters are variables `ng..ng+np` next to the goal's own canonical variables `0..ng`; each
//! obligation becomes a child goal (canonicalized), and each answer binds variables. Obligations that wait on an
//! unbound self type are retried after others made progress; if nothing moves the candidate is ambiguous.

use super::fold::{Fold, Folder};
use super::goal::*;
use super::solver::{Solver, Step, Work};
use super::tcx::Tcx;
use super::unify::{UState, unify_tgt};
use crate::consts::{CONST_TAG, EMPTY_LIST, UNSET, pk, tf, tk};

#[derive(Clone, Debug)]
pub(crate) enum Obl {
    /// `args[0]: def<args[1..]>`
    Trait { def: u32, args: Vec<u32> },
    /// `alias == term`
    Proj { alias: u32, term: u32 },
    /// The two types are equal (after normalization).
    Eq(u32, u32),
}

pub(crate) struct CandWork {
    pub ng: u32,
    pub np: u32,
    pub st: UState,
    pub obls: Vec<Obl>,
    pub done: Vec<bool>,
    pub last: Vec<[Option<Key>; 2]>,
    pub cand: Cand,
    pub env: u32,
}

/// Passes of a candidate that may progress only by bindings of ambiguous answers.
const MAX_BOUND_ONLY: u32 = 4;

enum OblRes {
    Done,
    Stuck,
    /// Still ambiguous, but its answer bound variables (other stuck obligations may move now).
    StuckBound,
    Wait,
    Fail(Answer),
}

impl Solver<'_> {
    /// The where-clauses of impl `def` (its `pred` rows) as obligations, its parameters replaced by `fresh`.
    fn impl_obls(&mut self, def: u32, fresh: &[u32]) -> Vec<Obl> {
        let mut obls = Vec::new();
        for &pr in self.preds(def) {
            if pr.tags & pk::TAG_PRED == 0 || pr.neg {
                continue;
            }
            match pr.kind {
                pk::TRAIT if pr.a != 0 && pr.a != UNSET => {
                    let el = self.tcx.list(pr.a).to_vec();
                    let args = self.tcx.subst_all(&el, fresh);
                    obls.push(Obl::Trait { def: pr.b, args });
                }
                pk::PROJ => {
                    let (alias, term) = (self.tcx.subst(pr.a, fresh), self.tcx.subst(pr.b, fresh));
                    obls.push(Obl::Proj { alias, term });
                }
                _ => {}
            }
        }
        obls
    }

    pub(crate) fn max_var(&self, elems: &[u32]) -> u32 {
        let mut m = 0;
        self.tcx.visit_nodes(elems, tf::HAS_INFER, |tcx, x| {
            if let Some((v, _)) = tcx.as_infer(x) {
                m = m.max(v + 1);
            }
            false
        });
        m
    }

    /// The arguments an impl is instantiated with: variable `base + p` for type parameter `p`, and for a const
    /// parameter the const its header matched (consts are not inferred; one left unmatched becomes the error const
    /// in `subst`).
    fn fresh_params(&mut self, np: u32, base: u32, pbind: &[u32]) -> Vec<u32> {
        (0..np)
            .map(|p| match pbind.get(p as usize) {
                Some(&c) if c != UNSET && c & CONST_TAG != 0 => c,
                _ => self.tcx.infer(base + p, 0),
            })
            .collect()
    }

    pub(crate) fn has_local_var(&self, t: u32, ng: u32) -> bool {
        t != UNSET && self.tcx.any_node(t, tf::HAS_INFER, &|tcx, x| matches!(tcx.as_infer(x), Some((v, _)) if v >= ng))
    }

    /// Class (`0`/`1`/`2`) of each existential response var `ng..` mentioned in `ts` (empty when none are present).
    pub(crate) fn existential_classes(&self, ts: &[u32], ng: u32) -> Vec<u32> {
        let mut classes = Vec::new();
        self.tcx.visit_nodes(ts, tf::HAS_INFER, |tcx, x| {
            if let Some((v, c)) = tcx.as_infer(x)
                && v >= ng
            {
                let idx = (v - ng) as usize;
                if classes.len() <= idx {
                    classes.resize(idx + 1, 0);
                }
                classes[idx] = c;
            }
            false
        });
        classes
    }

    fn init_cand(&mut self, g: u32) -> Result<Box<CandWork>, Answer> {
        let key = self.nodes[g as usize].key;
        let pg = key.0[1];
        let cand = Cand::unpack(key.0[2]);
        let tkey = self.nodes[pg as usize].key;
        let (tr, env) = (tkey.def(), tkey.0[2]);
        let goal = self.tcx.list(tkey.0[1]).to_vec();
        let ng = self.max_var(&goal);
        let mut w =
            CandWork { ng, np: 0, st: UState::new(0), obls: Vec::new(), done: Vec::new(), last: Vec::new(), cand, env };
        match cand.kind {
            CandKind::Impl => {
                let Some(mut st) = self.match_impl(cand.id, &goal) else { return Err(Answer::of(Status::No)) };
                let im = self.w.impls[cand.id as usize];
                let np = self.w.gen_total[im.def as usize];
                let fresh = self.fresh_params(np, ng, &st.pbind);
                st.ivar.resize((ng + np) as usize, UNSET);
                for k in 0..ng as usize {
                    if st.ivar[k] != UNSET && st.is_pat(k) {
                        st.ivar[k] = self.tcx.subst(st.ivar[k], &fresh);
                    }
                }
                for p in 0..np as usize {
                    st.ivar[ng as usize + p] = st.pbind[p];
                }
                let obls = self.impl_obls(im.def, &fresh);
                w.obls.extend(obls);
                for &(p, t, from_pat) in &st.deferred.clone() {
                    let l = if from_pat { self.tcx.subst(p, &fresh) } else { p };
                    w.obls.push(Obl::Eq(l, t));
                }
                w.np = np;
                st.deferred.clear();
                w.st = st;
            }
            CandKind::Builtin => {
                if self.w.kind(tr) == concorde_resolve::consts::dk::TRAIT_ALIAS {
                    w.obls = self.trait_alias_obls(tr, &goal);
                } else {
                    let lkind = self.w.lk(tr);
                    match self.builtin_cand(lkind, &goal) {
                        Some(o) => w.obls = o,
                        None => return Err(Answer::of(Status::No)),
                    }
                }
                w.st.ivar = vec![UNSET; ng as usize];
            }
            CandKind::Auto => {
                match self.auto_cand(tr, goal[0]) {
                    Some(o) => w.obls = o,
                    None => return Err(Answer::of(Status::No)),
                }
                w.st.ivar = vec![UNSET; ng as usize];
            }
            CandKind::Env => {
                let Clause::Trait { args, .. } =
                    super::solver::env_clauses(self.table.envs, &self.envs, env)[cand.id as usize]
                else {
                    return Err(Answer { status: Status::Ok, cand: cand.kind, rec: cand.id, ..Default::default() });
                };
                let mut st = UState::new(0);
                if !super::unify::unify_args(&self.tcx, self.tcx.list(args), &goal, &mut st, true) {
                    return Err(Answer::of(Status::No));
                }
                st.ivar.resize(ng as usize, UNSET);
                for &(p, t, _) in &st.deferred {
                    w.obls.push(Obl::Eq(p, t));
                }
                st.deferred.clear();
                w.st = st;
            }
            _ => return Err(Answer { status: Status::Ok, cand: cand.kind, rec: cand.id, ..Default::default() }),
        }
        w.done = vec![false; w.obls.len()];
        w.last = vec![[None, None]; w.obls.len()];
        Ok(Box::new(w))
    }

    pub(crate) fn step_cand(&mut self, g: u32) -> Step {
        if self.nodes[g as usize].key.op() == op::SPEC {
            return self.step_spec(g);
        }
        let mut w = match std::mem::replace(&mut self.nodes[g as usize].work, Work::None) {
            Work::Cand(w) => w,
            _ => match self.init_cand(g) {
                Ok(w) => w,
                Err(a) => return Step::Done(a),
            },
        };
        match self.run_cand(g, &mut w) {
            Some(a) => Step::Done(a),
            None => {
                self.nodes[g as usize].work = Work::Cand(w);
                Step::Wait
            }
        }
    }

    pub(crate) fn run_cand(&mut self, g: u32, w: &mut CandWork) -> Option<Answer> {
        // Passes whose only progress was bindings from ambiguous answers: such bindings can go on forever
        // (`&?A: PartialEq<?B>` binds `?A = &?C`, then `?C = &?D`, ...), so only a few count.
        let mut bound_only = 0;
        loop {
            let (mut progress, mut waiting, mut bound) = (false, false, false);
            for i in 0..w.obls.len() {
                if w.done[i] {
                    continue;
                }
                match self.obl_step(g, w, i) {
                    OblRes::Done => {
                        w.done[i] = true;
                        progress = true;
                    }
                    OblRes::Stuck => {}
                    OblRes::StuckBound => bound = true,
                    OblRes::Wait => waiting = true,
                    OblRes::Fail(a) => return Some(a),
                }
            }
            if waiting {
                return None;
            }
            if w.done.iter().all(|&d| d) {
                return Some(self.cand_answer(w, Status::Ok));
            }
            if bound && !progress {
                bound_only += 1;
                progress = bound_only <= MAX_BOUND_ONLY;
            }
            if !progress {
                return Some(self.cand_answer(w, Status::Ambig));
            }
        }
    }

    fn cand_answer(&mut self, w: &CandWork, status: Status) -> Answer {
        let vt = w.st.ivar.clone();
        let mut resolved = Vec::with_capacity(w.ng as usize);
        for k in 0..w.ng as usize {
            let t = vt.get(k).copied().unwrap_or(UNSET);
            resolved.push(if t == UNSET { UNSET } else { self.tcx.resolve(t, &vt) });
        }
        // If a goal var `k` resolved directly to a local var `v >= w.ng`, map `v -> k` so any other goal var
        // referencing `v` expresses it in terms of `?k` instead of allocating a fresh existential var.
        let mut local_to_goal: Vec<(u32, u32)> = Vec::new();
        for (k, &r) in resolved.iter().enumerate() {
            if let Some((v, c)) = self.tcx.as_infer(r)
                && v >= w.ng
                && c == 0
                && !local_to_goal.iter().any(|&(lv, _)| lv == v)
            {
                local_to_goal.push((v, k as u32));
            }
        }
        // Renumber remaining existential candidate vars (`>= w.ng`) inside structural bindings (e.g. `?0 = [?fresh; 3]`
        // for `[u8; 3]: Normalize<?0>`) into canonical response vars `w.ng + 0, w.ng + 1, ...` instantiated by callers
        // (`apply_binds` and `Solver::bindings_with`). Bare existential vars convey no structure and stay `UNSET`.
        struct Renumber<'a> {
            ng: u32,
            to_goal: &'a [(u32, u32)],
            resp: Vec<u32>,
        }
        impl Folder for Renumber<'_> {
            fn mask(&self) -> u32 {
                tf::HAS_INFER
            }
            fn visit(&mut self, tcx: &mut Tcx, t: u32) -> Fold {
                if let Some((v, c)) = tcx.as_infer(t)
                    && v >= self.ng
                {
                    if let Some(&(_, gk)) = self.to_goal.iter().find(|&&(lv, _)| lv == v) {
                        return Fold::Replace(tcx.infer(gk, c));
                    }
                    let idx = match self.resp.iter().position(|&rv| rv == v) {
                        Some(i) => i,
                        None => {
                            self.resp.push(v);
                            self.resp.len() - 1
                        }
                    };
                    return Fold::Replace(tcx.infer(self.ng + idx as u32, c));
                }
                Fold::Keep
            }
        }
        let mut ren = Renumber { ng: w.ng, to_goal: &local_to_goal, resp: Vec::new() };
        let mut binds = Vec::with_capacity(w.ng as usize);
        for (k, &r) in resolved.iter().enumerate() {
            if r == UNSET {
                binds.push(UNSET);
            } else if !self.has_local_var(r, w.ng) {
                binds.push(r);
            } else if self.tcx.as_infer(r).is_some() {
                // Bare local var: only emit if it equates this goal var to another goal var `gk != k`.
                let folded = self.tcx.fold(r, &mut ren);
                binds.push(match self.tcx.as_infer(folded) {
                    Some((v, _)) if v < w.ng && v != k as u32 => folded,
                    _ => UNSET,
                });
            } else {
                binds.push(self.tcx.fold(r, &mut ren));
            }
        }
        let binds_l = if w.ng == 0 || binds.iter().all(|&b| b == UNSET) { 0 } else { self.tcx.intern_list(&binds) };
        let mut args = Vec::new();
        for p in 0..w.np as usize {
            let t = vt[w.ng as usize + p];
            let r = if t == UNSET { UNSET } else { self.tcx.resolve(t, &vt) };
            args.push(if r == UNSET || self.has_local_var(r, w.ng) { UNSET } else { r });
        }
        // Open impl params: ambiguous if goal has vars (docs/TYPES.md rule 700), else `Why::Unbound`.
        let status = if status == Status::Ok && args.contains(&UNSET) && w.ng > 0 { Status::Ambig } else { status };
        if status == Status::Ok && args.contains(&UNSET) {
            return Answer::err(Why::Unbound);
        }
        let args_l = if args.is_empty() { EMPTY_LIST } else { self.tcx.intern_list(&args) };
        Answer {
            status,
            cand: w.cand.kind,
            rec: w.cand.id,
            args: args_l,
            binds: binds_l,
            flags: af::EVALUATED,
            ..Default::default()
        }
    }

    /// Binds the variables an answer (over canonical variables, plus any existential response vars `>= vars.len()`)
    /// reports.
    fn apply_binds(&mut self, w: &mut CandWork, ans: &Answer, vars: &[u32]) -> bool {
        if ans.binds == 0 || ans.binds == UNSET || vars.is_empty() {
            return true;
        }
        let b = self.tcx.list(ans.binds).to_vec();
        let ex = self.existential_classes(&b, vars.len() as u32);
        let ext: Vec<u32>;
        let map: &[u32] = if ex.is_empty() {
            vars
        } else {
            let base = w.st.ivar.len() as u32;
            w.st.ivar.resize(w.st.ivar.len() + ex.len(), UNSET);
            let mut v = Vec::with_capacity(vars.len() + ex.len());
            v.extend_from_slice(vars);
            for i in 0..ex.len() as u32 {
                v.push(base + i);
            }
            ext = v;
            &ext
        };
        for (k, &t) in b.iter().enumerate() {
            if t == UNSET || k >= vars.len() {
                continue;
            }
            let val = self.tcx.uncanon(t, map);
            let var = self.tcx.infer(vars[k], 0);
            let v = self.tcx.resolve(var, &w.st.ivar);
            let val = self.tcx.resolve(val, &w.st.ivar);
            if !unify_tgt(&self.tcx, v, val, &mut w.st) {
                return false;
            }
        }
        true
    }

    fn resolved(&mut self, w: &CandWork, t: u32) -> u32 {
        self.tcx.resolve(t, &w.st.ivar)
    }

    /// `t` with the aliases inside it normalized (a `NORM` child, in slot 1 of the obligation), as rustc normalizes
    /// the predicates it instantiates: `t` itself when it has none or the normalization gives no type. `None`: the
    /// child is not done yet.
    fn norm_in_obl(&mut self, g: u32, w: &mut CandWork, i: usize, t: u32) -> Option<u32> {
        if t == UNSET || t & CONST_TAG != 0 || self.tcx.flags(t) & tf::HAS_PROJ == 0 {
            return Some(t);
        }
        let (canon, vars) = self.tcx.canonicalize(&[t]);
        let env = self.child_env(w.env, &canon);
        let key = Key([op::NORM << 24, canon[0], env, 0]);
        match self.child(g, key, &mut w.last[i][1])? {
            (_, a) if matches!(a.status, Status::Ok | Status::Rigid) => Some(self.tcx.uncanon(a.term, &vars)),
            _ => Some(t),
        }
    }

    /// Whether `a` is an unnormalized rigid projection (no inference variable, survived `NORM`) and `b` a type of
    /// another non-alias head.
    fn rigid_against_other(&self, a: u32, b: u32) -> bool {
        if a == UNSET || b == UNSET || a == 0 || b == 0 || (a | b) & CONST_TAG != 0 {
            return false;
        }
        self.tcx.kind(a) == tk::ALIAS_PROJ
            && self.tcx.flags(a) & tf::HAS_INFER == 0
            && !matches!(
                self.tcx.kind(b),
                tk::ALIAS_PROJ | tk::ALIAS_OPAQUE | tk::ALIAS_INHERENT | tk::ALIAS_FREE | tk::INFER | tk::ERROR
            )
    }

    /// Whether `t` is a projection whose arguments still hold inference variables (it may normalize once they are known).
    fn open_alias(&self, t: u32) -> bool {
        t != UNSET && t & CONST_TAG == 0 && self.tcx.kind(t) == tk::ALIAS_PROJ && self.tcx.flags(t) & tf::HAS_INFER != 0
    }

    /// `norm_in_obl` of each of `elems`; `None` while one is not done.
    fn norm_all_in_obl(&mut self, g: u32, w: &mut CandWork, i: usize, elems: &mut [u32]) -> Option<()> {
        for e in elems.iter_mut() {
            *e = self.norm_in_obl(g, w, i, *e)?;
        }
        Some(())
    }

    fn obl_step(&mut self, g: u32, w: &mut CandWork, i: usize) -> OblRes {
        match w.obls[i].clone() {
            Obl::Trait { def, args } => {
                let mut elems: Vec<u32> = args.iter().map(|&a| self.resolved(w, a)).collect();
                if self.tcx.as_infer(elems[0]).is_some() {
                    return OblRes::Stuck;
                }
                // `<char as Pattern>::Searcher: DoubleEndedSearcher` (an impl's associated-type bound) is about
                // `CharSearcher`.
                if self.norm_all_in_obl(g, w, i, &mut elems).is_none() {
                    return OblRes::Wait;
                }
                // A projection that cannot normalize yet (`<?B as ToOwned>::Owned: Default`) is undecided, as rustc's
                // ambiguous projection, not false.
                if self.tcx.as_infer(elems[0]).is_some() || self.open_alias(elems[0]) {
                    return OblRes::Stuck;
                }
                let (canon, vars) = self.tcx.canonicalize(&elems);
                let list = self.tcx.intern_list(&canon);
                let env = self.child_env(w.env, &canon);
                let key = Key([op::EVAL << 24 | def & 0xFF_FFFF, list, env, 0]);
                match self.child(g, key, &mut w.last[i][0]) {
                    None => OblRes::Wait,
                    Some((_, a)) => match a.status {
                        Status::Ok | Status::Rigid => {
                            if self.apply_binds(w, &a, &vars) {
                                OblRes::Done
                            } else {
                                OblRes::Fail(Answer::of(Status::No))
                            }
                        }
                        // An ambiguous evaluation of one selected candidate still binds what it determined.
                        Status::Ambig if a.binds != 0 => {
                            let before = w.st.ivar.iter().filter(|&&v| v != UNSET).count();
                            if !self.apply_binds(w, &a, &vars) {
                                return OblRes::Fail(Answer::of(Status::No));
                            }
                            let after = w.st.ivar.iter().filter(|&&v| v != UNSET).count();
                            if after > before { OblRes::StuckBound } else { OblRes::Stuck }
                        }
                        Status::Ambig | Status::None => OblRes::Stuck,
                        Status::No => OblRes::Fail(Answer::of(Status::No)),
                        Status::Err => OblRes::Fail(Answer::err(Why::Child)),
                    },
                }
            }
            Obl::Proj { alias, term } => {
                let al = self.resolved(w, alias);
                let e = self.tcx.ent(al);
                if e[0] != tk::ALIAS_PROJ {
                    let t = self.resolved(w, term);
                    return if unify_tgt(&self.tcx, al, t, &mut w.st) {
                        OblRes::Done
                    } else {
                        OblRes::Fail(Answer::of(Status::No))
                    };
                }
                let mut elems = self.tcx.list(e[2]).to_vec();
                if self.tcx.as_infer(elems[0]).is_some() {
                    return OblRes::Stuck;
                }
                // The projection's own arguments and the term are normalized too: `<<Map<I, F> as Iterator>::Item
                // as IntoIterator>::Item == <<U as IntoIterator>::IntoIter as Iterator>::Item` holds through
                // `<U as IntoIterator>::Item` on both sides.
                let want = self.resolved(w, term);
                let mut want = [want];
                if self.norm_all_in_obl(g, w, i, &mut elems).is_none()
                    || self.norm_all_in_obl(g, w, i, &mut want).is_none()
                {
                    return OblRes::Wait;
                }
                if self.tcx.as_infer(elems[0]).is_some() || self.open_alias(elems[0]) {
                    return OblRes::Stuck;
                }
                let (canon, vars) = self.tcx.canonicalize(&elems);
                let list = self.tcx.intern_list(&canon);
                let env = self.child_env(w.env, &canon);
                let key = Key([op::PROJ << 24 | e[1] & 0xFF_FFFF, list, env, 0]);
                match self.child(g, key, &mut w.last[i][0]) {
                    None => OblRes::Wait,
                    Some((_, a)) => match a.status {
                        Status::Ok | Status::Rigid => {
                            let got = self.tcx.uncanon(a.term, &vars);
                            let got = self.resolved(w, got);
                            let want = self.resolved(w, want[0]);
                            if unify_tgt(&self.tcx, got, want, &mut w.st) {
                                OblRes::Done
                            } else {
                                OblRes::Fail(Answer::of(Status::No))
                            }
                        }
                        Status::Ambig | Status::None => OblRes::Stuck,
                        Status::No => OblRes::Fail(Answer::of(Status::No)),
                        Status::Err => OblRes::Fail(Answer::err(Why::Child)),
                    },
                }
            }
            Obl::Eq(l, r) => {
                let mut side = [l, r];
                let mut ambig = false;
                for s in 0..2 {
                    side[s] = self.resolved(w, side[s]);
                    if side[s] & CONST_TAG == 0 && self.tcx.flags(side[s]) & tf::HAS_PROJ != 0 {
                        let (canon, vars) = self.tcx.canonicalize(&[side[s]]);
                        let env = self.child_env(w.env, &canon);
                        let key = Key([op::NORM << 24, canon[0], env, 0]);
                        match self.child(g, key, &mut w.last[i][s]) {
                            None => return OblRes::Wait,
                            Some((_, a)) if a.status == Status::Ok || a.status == Status::Rigid => {
                                side[s] = self.tcx.uncanon(a.term, &vars)
                            }
                            Some((_, a)) if a.status == Status::Ambig => {
                                if self.tcx.flags(side[s]) & tf::HAS_INFER == 0 {
                                    ambig = true;
                                }
                            }
                            Some(_) => return OblRes::Fail(Answer::err(Why::Child)),
                        }
                    }
                }
                if ambig {
                    return OblRes::Stuck;
                }
                let (a, b) = (self.resolved(w, side[0]), self.resolved(w, side[1]));
                let before = w.st.deferred.len();
                if !unify_tgt(&self.tcx, a, b, &mut w.st) {
                    return OblRes::Fail(Answer::of(Status::No));
                }
                // Re-queue deferred projections whose inference vars were bound by `unify_tgt` above so they normalize
                // before checking rigidity; reject rigid projections matched against another concrete/param head.
                for k in before..w.st.deferred.len() {
                    let (dx, dy, _) = w.st.deferred[k];
                    let (x, y) = (self.resolved(w, dx), self.resolved(w, dy));
                    let gained_binding = |orig: u32, res: u32| {
                        orig != res
                            && orig & CONST_TAG == 0
                            && self.tcx.flags(orig) & tf::HAS_INFER != 0
                            && res & CONST_TAG == 0
                            && self.tcx.flags(res) & tf::HAS_PROJ != 0
                    };
                    if gained_binding(dx, x) || gained_binding(dy, y) {
                        w.obls.push(Obl::Eq(x, y));
                        w.done.push(false);
                        w.last.push([None, None]);
                        continue;
                    }
                    if self.rigid_against_other(x, y) || self.rigid_against_other(y, x) {
                        return OblRes::Fail(Answer::of(Status::No));
                    }
                }
                OblRes::Done
            }
        }
    }
}

impl Solver<'_> {
    /// `SPEC(a, b)`: does impl `a` specialize impl `b`? `b`'s header must cover `a`'s, and `b`'s predicates, with
    /// `b`'s parameters bound by that match, must follow from `a`'s own where-clauses (`a` is the param env).
    pub(crate) fn step_spec(&mut self, g: u32) -> Step {
        let key = self.nodes[g as usize].key;
        let mut w = match std::mem::replace(&mut self.nodes[g as usize].work, Work::None) {
            Work::Cand(w) => w,
            _ => {
                let (a, b) = (self.w.impls[key.0[1] as usize], self.w.impls[key.0[2] as usize]);
                let np = self.w.gen_total[b.def as usize];
                let mut st = UState::new(np as usize);
                if !super::unify::unify_args(&self.tcx, self.tcx.list(b.tref), self.tcx.list(a.tref), &mut st, false) {
                    return Step::Done(Answer::of(Status::No));
                }
                let fresh = self.fresh_params(np, 0, &st.pbind);
                st.ivar = st.pbind.clone();
                let obls = self.impl_obls(b.def, &fresh);
                let env = self.env_of_def(a.def);
                let n = obls.len();
                Box::new(CandWork {
                    ng: 0,
                    np,
                    st,
                    obls,
                    done: vec![false; n],
                    last: vec![[None, None]; n],
                    cand: Cand { kind: CandKind::Impl, id: key.0[2] },
                    env,
                })
            }
        };
        match self.run_cand(g, &mut w) {
            Some(a) => Step::Done(Answer::of(if a.status == Status::Ok { Status::Ok } else { Status::No })),
            None => {
                self.nodes[g as usize].work = Work::Cand(w);
                Step::Wait
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Solver;
    use super::super::test_util::{WorldB, imp, tcx};
    use super::*;
    use crate::consts::{NONE, ck, ty};
    use concorde_resolve::consts::dk;

    #[test]
    fn ambig_cand_reports_existential_structural_binding() {
        let mut tcx = tcx();
        let (u8_ty, f32_ty, f64_ty) = (ty::UINT0, ty::FLOAT0 + 1, ty::FLOAT0 + 2);
        let c3 = tcx.intern_list(&[ck::VALUE, ty::UINT0 + 5, 3, 0]);
        let (u_param, t_param) = (tcx.mk(tk::PARAM, 0, 1), tcx.mk(tk::PARAM, 1, 2));
        let (arr_u_3, arr_t_3, arr_u8_3) =
            (tcx.mk(tk::ARRAY, u_param, c3), tcx.mk(tk::ARRAY, t_param, c3), tcx.mk(tk::ARRAY, u8_ty, c3));
        let (tref_f32, tref_f64, tref_arr, pred_u_norm_t) = (
            tcx.intern_list(&[u8_ty, f32_ty]),
            tcx.intern_list(&[u8_ty, f64_ty]),
            tcx.intern_list(&[arr_u_3, arr_t_3]),
            tcx.intern_list(&[u_param, t_param]),
        );
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 0),
                (dk::IMPL, 0, 0),
                (dk::IMPL, 0, 0),
                (dk::IMPL, 0, 0),
            ],
            &[0, 2, 0, 0, 2],
        );
        wb.pred(4, pk::TRAIT, pk::TAG_PRED, pred_u_norm_t, 1);
        wb.imp(imp(&tcx, 2, 1, u8_ty, tref_f32, 0));
        wb.imp(imp(&tcx, 3, 1, u8_ty, tref_f64, 0));
        wb.imp(imp(&tcx, 4, 1, arr_u_3, tref_arr, 0));
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        let goal_v = s.tcx.infer(42, 0);
        let sol = s.eval(1, &[arr_u8_3, goal_v], 0);
        assert_eq!(sol.ans.status, Status::Ambig);
        assert!(s.bindings(&sol).is_empty(), "plain bindings() must skip existential response vars");
        let mut next_var = 100u32;
        let bs = s.bindings_with(&sol, |class| {
            assert_eq!(class, 0);
            let v = next_var;
            next_var += 1;
            v
        });
        assert_eq!(next_var, 101);
        let want_fresh = s.tcx.infer(100, 0);
        assert_eq!(bs, vec![(42, s.tcx.mk(tk::ARRAY, want_fresh, c3))]);
    }

    #[test]
    fn spec_winnow_does_not_hijack_open_goal_var_with_ambig_specialized_impl() {
        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let (p0, p1) = (tcx.mk(tk::PARAM, 0, 1), tcx.mk(tk::PARAM, 1, 2));
        let (vec_p0, vec_u8, ii_p0_p1) = (tcx.adt(3, &[p0]), tcx.adt(3, &[u8_ty]), tcx.adt(4, &[p0, p1]));
        let (global_adt, other_alloc) = (tcx.adt(9, &[]), tcx.adt(11, &[]));
        let into_iter_u8_global = tcx.adt(4, &[u8_ty, global_adt]);
        let (tref_iter_ii, tref_se_gen, tref_se_spec, tref_alloc_g, tref_alloc_o, pred_p1) = (
            tcx.intern_list(&[ii_p0_p1]),
            tcx.intern_list(&[vec_p0, p0, p1]),
            tcx.intern_list(&[vec_p0, p0, ii_p0_p1]),
            tcx.intern_list(&[global_adt]),
            tcx.intern_list(&[other_alloc]),
            tcx.intern_list(&[p1]),
        );
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 0),
                (dk::TRAIT, 0, 0),
                (dk::STRUCT, 0, 0),
                (dk::STRUCT, 0, 0),
                (dk::TRAIT, 0, 0),
                (dk::IMPL, 0, 0),
                (dk::IMPL, 0, 0),
                (dk::IMPL, 0, 0),
                (dk::STRUCT, 0, 0),
                (dk::IMPL, 0, 0),
                (dk::STRUCT, 0, 0),
                (dk::IMPL, 0, 0),
            ],
            &[0, 1, 1, 1, 2, 3, 2, 2, 2, 0, 0, 0, 0],
        );
        for (owner, tr) in [(6, 2), (7, 1), (8, 2)] {
            wb.pred(owner, pk::TRAIT, pk::TAG_PRED, pred_p1, tr);
        }
        for im in [
            imp(&tcx, 6, 1, ii_p0_p1, tref_iter_ii, 0),
            imp(&tcx, 7, 5, vec_p0, tref_se_gen, 0),
            imp(&tcx, 8, 5, vec_p0, tref_se_spec, 0),
            imp(&tcx, 10, 2, global_adt, tref_alloc_g, 0),
            imp(&tcx, 12, 2, other_alloc, tref_alloc_o, 0),
        ] {
            wb.imp(im);
        }
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        let open_i = s.tcx.infer(7, 0);
        let sol = s.eval(5, &[vec_u8, u8_ty, open_i], 0);
        assert_eq!(sol.ans.status, Status::Ambig);
        assert!(
            s.bindings_with(&sol, |_| panic!("must not hijack open ?I with specialized IntoIter")).is_empty(),
            "ambiguous SpecExtend<u8, ?I> must stay unbound"
        );
        let sol_ok = s.eval(5, &[vec_u8, u8_ty, into_iter_u8_global], 0);
        assert_eq!(sol_ok.ans.status, Status::Ok);
        assert_eq!(sol_ok.ans.rec, 2);
    }

    #[test]
    fn rigid_concrete_projection_env_clause_does_not_match_unrelated_adt() {
        // Reproduces `rustc_middle/src/ty/codec.rs`: a concrete projection env clause
        // (`<TyCtxt as Interner>::IntoIter: Iterator<Item = GenericArg>`) that stays rigid after `NORM` must NOT
        // satisfy `Obl::Eq(..., Range<usize>)` and hijack `<Range<usize> as Iterator>::Item`.
        let mut tcx = tcx();
        let usize_ty = ty::UINT0 + 5;
        let p0 = tcx.mk(tk::PARAM, 0, 1);
        let tcx_adt = tcx.adt(5, &[]);
        let range_p0 = tcx.adt(6, &[p0]);
        let range_usize = tcx.adt(6, &[usize_ty]);
        let gen_arg = tcx.adt(7, &[]);
        let tcx_into_iter = tcx.alias(4, &[tcx_adt]);
        let tref_range_p0 = tcx.intern_list(&[range_p0]);
        let cl_tcx_int = tcx.intern_list(&[tcx_adt]);
        let cl_tcx_iter = tcx.intern_list(&[tcx_into_iter]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),      // 1: Iterator
                (dk::ASSOC_TY, 1, 2),   // 2: Iterator::Item
                (dk::TRAIT, 0, 3),      // 3: Interner
                (dk::ASSOC_TY, 3, 4),   // 4: Interner::IntoIter
                (dk::STRUCT, 0, 5),     // 5: TyCtxt
                (dk::STRUCT, 0, 6),     // 6: Range<A>
                (dk::STRUCT, 0, 7),     // 7: GenericArg
                (dk::IMPL, 0, 8),       // 8: impl<A> Iterator for Range<A> { type Item = A; }
                (dk::ASSOC_TY, 8, 9),   // 9: <Range<A> as Iterator>::Item = A
            ],
            &[0, 1, 1, 1, 1, 0, 1, 0, 1, 1],
        );
        wb.imp(imp(&tcx, 8, 1, range_p0, tref_range_p0, 0));
        wb.w.ty_of[9] = p0;
        wb.w.assoc.insert((8, 2), 9);
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        let env = s.add_env(vec![
            Clause::Trait { trait_def: 3, args: cl_tcx_int },
            Clause::Trait { trait_def: 1, args: cl_tcx_iter },
            Clause::Proj { item: 2, args: cl_tcx_iter, term: gen_arg },
        ]);
        let sol = s.project(2, &[range_usize], env);
        assert_eq!(sol.ans.status, Status::Ok);
        assert_eq!(s.term(&sol), usize_ty);
    }

    #[test]
    fn obl_eq_renormalizes_deferred_projection_after_infer_binding() {
        // Reproduces `rustc_next_trait_solver/src/solve/trait_goals.rs:272,338`:
        // `{fn f<?0, I>}: Fn<(&EvalCtxt<D, I>,)>` where `f`'s input is `&EvalCtxt<D, <D as Delegate>::Interner>`
        // and `env` has `D: Delegate<Interner = I>`. `unify_tgt` binds `?0 = D`, then re-normalizes
        // `<D as Delegate>::Interner` to `I`.
        use super::super::consts::lk;

        let mut tcx = tcx();
        let d_param = tcx.mk(tk::PARAM, 0, 1);
        let i_param = tcx.mk(tk::PARAM, 1, 2);
        let d_interner = tcx.alias(3, &[d_param]);
        let eval_ctxt_d_proj = tcx.adt(4, &[d_param, d_interner]);
        let eval_ctxt_d_i = tcx.adt(4, &[d_param, i_param]);
        let ref_d_proj = tcx.mk(tk::REF, eval_ctxt_d_proj, 0);
        let ref_d_i = tcx.mk(tk::REF, eval_ctxt_d_i, 0);
        let fn_sig = {
            let l = tcx.intern_list(&[0, ref_d_proj, ty::UNIT]);
            tcx.mk(tk::FN_PTR, l, 0)
        };
        let d_list = tcx.intern_list(&[d_param]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),    // 1: Fn<Args>
                (dk::TRAIT, 0, 2),    // 2: Delegate
                (dk::ASSOC_TY, 2, 3), // 3: Delegate::Interner
                (dk::STRUCT, 0, 4),   // 4: EvalCtxt<D, I>
                (dk::FN, 0, 5),       // 5: fn f<D, I>(&EvalCtxt<D, <D as Delegate>::Interner>)
            ],
            &[0, 2, 1, 1, 2, 2],
        );
        wb.lang(1, lk::FN);
        wb.w.ty_of[5] = fn_sig;
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        let env = s.add_env(vec![
            Clause::Trait { trait_def: 2, args: d_list },
            Clause::Proj { item: 3, args: d_list, term: i_param },
        ]);
        let open_d = s.tcx.infer(0, 0);
        let f_ty = s.tcx.mk_list_ty(tk::FN_DEF, 5, &[open_d, i_param]);
        let args_tup = s.tcx.tuple(&[ref_d_i]);
        let sol = s.eval(1, &[f_ty, args_tup], env);
        assert_eq!(sol.ans.status, Status::Ok, "Fn goal failed: {:?}", sol.ans);
        assert_eq!(s.bindings(&sol), vec![(0, d_param)]);
    }

    #[test]
    fn nested_opaque_iterator_proj_clause_does_not_match_outer_opaque() {
        // Reproduces `state_tys(...) -> impl Iterator<Item: Iterator<Item = Ty>>`:
        // `<<O as Iterator>::Item as Iterator>::Item = Ty` must NOT falsely match `<O as Iterator>::Item`.
        let mut tcx = tcx();
        let ty_adt = tcx.adt(4, &[]);
        let opq = tcx.mk_list_ty(tk::ALIAS_OPAQUE, 3, &[]);
        let opq_list = tcx.intern_list(&[opq]);
        let opq_item = tcx.alias(2, &[opq]);
        let opq_item_list = tcx.intern_list(&[opq_item]);

        let wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),    // 1: Iterator
                (dk::ASSOC_TY, 1, 2), // 2: Iterator::Item
                (dk::TY_ALIAS, 0, 3), // 3: opaque O
                (dk::STRUCT, 0, 4),   // 4: Ty
            ],
            &[0, 1, 1, 0, 0],
        );
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        let env = s.add_env(vec![
            Clause::Trait { trait_def: 1, args: opq_list },
            Clause::Trait { trait_def: 1, args: opq_item_list },
            Clause::Proj { item: 2, args: opq_item_list, term: ty_adt },
        ]);
        let outer = s.project(2, &[opq], env);
        assert_eq!(outer.ans.status, Status::Rigid);
        assert_eq!(s.term(&outer), opq_item);
        let inner = s.project(2, &[opq_item], env);
        assert_eq!(inner.ans.status, Status::Ok);
        assert_eq!(s.term(&inner), ty_adt);
    }

    #[test]
    fn proj_self_type_normalizes_for_select_and_eval() {
        // Reproduces `rustc_middle/src/ty/sty.rs:160` (`-> impl Iterator<Item: Iterator<Item = Ty>>`):
        // root goals `select`/`eval(Iterator, &[<OuterIter as Iterator>::Item], 0)` must normalize the projection
        // self type to `InnerIter` so concrete `impl Iterator for InnerIter` is assembled.
        let mut tcx = tcx();
        let u32_ty = ty::UINT0 + 2;
        let outer = tcx.adt(3, &[]);
        let inner = tcx.adt(4, &[]);
        let tref_outer = tcx.intern_list(&[outer]);
        let tref_inner = tcx.intern_list(&[inner]);
        let outer_item = tcx.alias(2, &[outer]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),     // 1: Iterator
                (dk::ASSOC_TY, 1, 2),  // 2: Iterator::Item
                (dk::STRUCT, 0, 3),    // 3: OuterIter
                (dk::STRUCT, 0, 4),    // 4: InnerIter
                (dk::IMPL, 0, 5),      // 5: impl Iterator for OuterIter { type Item = InnerIter; }
                (dk::ASSOC_TY, 5, 6),  // 6: OuterIter::Item = InnerIter
                (dk::IMPL, 0, 7),      // 7: impl Iterator for InnerIter { type Item = u32; }
                (dk::ASSOC_TY, 7, 8),  // 8: InnerIter::Item = u32
            ],
            &[0, 1, 1, 0, 0, 0, 0, 0, 0],
        );
        wb.imp(imp(&tcx, 5, 1, outer, tref_outer, 0));
        wb.w.ty_of[6] = inner;
        wb.w.assoc.insert((5, 2), 6);
        wb.imp(imp(&tcx, 7, 1, inner, tref_inner, 0));
        wb.w.ty_of[8] = u32_ty;
        wb.w.assoc.insert((7, 2), 8);
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        assert_eq!(s.select(1, &[outer_item], 0).ans.status, Status::Ok);
        assert_eq!(s.eval(1, &[outer_item], 0).ans.status, Status::Ok);
        let proj = s.project(2, &[outer_item], 0);
        assert_eq!(proj.ans.status, Status::Ok);
        assert_eq!(s.term(&proj), u32_ty);
    }

    #[test]
    fn infer_rooted_proj_self_type_is_ambig_not_no() {
        // Reproduces `rustc_middle/src/ty/sty.rs:160`: `<?0 as MyIt>::Item: MyIt` before `?0` binds must be `Ambig`
        // (waiting for `?0`), not `No`; an associated type with an explicit alias bound `type Bounded: Marker;` still
        // succeeds immediately.
        let mut tcx = tcx();
        let inf0 = tcx.infer(0, 0);
        let self_param = tcx.mk(tk::PARAM, 0, 0);
        let open_item = tcx.alias(2, &[inf0]);
        let open_bounded = tcx.alias(4, &[inf0]);
        let alias_self_bounded = tcx.alias(4, &[self_param]);
        let bounded_pred_args = tcx.intern_list(&[alias_self_bounded]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),    // 1: MyIt
                (dk::ASSOC_TY, 1, 2), // 2: MyIt::Item (no bound)
                (dk::TRAIT, 0, 3),    // 3: Marker
                (dk::ASSOC_TY, 1, 4), // 4: MyIt::Bounded: Marker
            ],
            &[0, 1, 1, 1, 1],
        );
        wb.pred(4, pk::TRAIT, pk::TAG_BOUND, bounded_pred_args, 3);
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        assert_eq!(s.select(1, &[open_item], 0).ans.status, Status::Ambig);
        assert_eq!(s.eval(1, &[open_item], 0).ans.status, Status::Ambig);
        assert_eq!(s.select(3, &[open_bounded], 0).ans.status, Status::Ok);
        assert_eq!(s.eval(3, &[open_bounded], 0).ans.status, Status::Ok);
    }

    #[test]
    fn child_env_loads_opaque_bounds_discovered_inside_adt_fields() {
        // Reproduces `rustc_middle/src/ty/context.rs:687-688` (`&GlobalCtxt: DynSync` / `DynSend`):
        // root goal `Global: DynSync` does not syntactically mention any opaque type, but auto-trait field traversal
        // discovers `ErasedData<Opaque>` (`unsafe impl<S: Copy> DynSync for ErasedData<S>`), whose child goal
        // `Opaque: Copy` must load `Opaque`'s `Copy` bound into its child env.
        use super::super::consts::dyf;

        let mut tcx = tcx();
        let s_param = tcx.mk(tk::PARAM, 0, 1);
        let erased_s = tcx.adt(3, &[s_param]);
        let opq_copy = tcx.mk_list_ty(tk::ALIAS_OPAQUE, 4, &[]);
        let opq_nocopy = tcx.mk_list_ty(tk::ALIAS_OPAQUE, 5, &[]);
        let erased_copy = tcx.adt(3, &[opq_copy]);
        let erased_nocopy = tcx.adt(3, &[opq_nocopy]);
        let global_ok = tcx.adt(6, &[]);
        let global_bad = tcx.adt(8, &[]);
        let tref_erased_s = tcx.intern_list(&[erased_s]);
        let pred_s_copy = tcx.intern_list(&[s_param]);
        let pred_opq_copy = tcx.intern_list(&[opq_copy]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),   // 1: Copy (plain marker trait)
                (dk::TRAIT, 0, 2),   // 2: auto trait DynSync
                (dk::STRUCT, 0, 3),  // 3: ErasedData<S>
                (dk::TY_ALIAS, 0, 4), // 4: OpaqueCopy (bound: Copy)
                (dk::TY_ALIAS, 0, 5), // 5: OpaqueNoCopy (no bounds)
                (dk::STRUCT, 0, 6),  // 6: GlobalOk { f: ErasedData<OpaqueCopy> }
                (dk::FIELD, 6, 7),   // 7: GlobalOk::f
                (dk::STRUCT, 0, 8),  // 8: GlobalBad { f: ErasedData<OpaqueNoCopy> }
                (dk::FIELD, 8, 9),   // 9: GlobalBad::f
                (dk::IMPL, 0, 10),   // 10: impl<S: Copy> DynSync for ErasedData<S>
            ],
            &[0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1],
        );
        wb.w.dflags[2] = dyf::AUTO;
        wb.pred(4, pk::TRAIT, 0, pred_opq_copy, 1);
        wb.w.fields.insert(6, vec![7]);
        wb.w.ty_of[7] = erased_copy;
        wb.w.fields.insert(8, vec![9]);
        wb.w.ty_of[9] = erased_nocopy;
        wb.imp(imp(&tcx, 10, 2, erased_s, tref_erased_s, 0));
        wb.pred(10, pk::TRAIT, pk::TAG_PRED, pred_s_copy, 1);
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        assert_eq!(s.eval(2, &[global_ok], 0).ans.status, Status::Ok);
        assert_eq!(s.eval(2, &[global_bad], 0).ans.status, Status::No);

        // Concrete opaque-extended envs must strip back to `base` (`0`) for closed, opaque-free child goals
        // (`Ty<'tcx>`, `Lock`, `Global`, ...) so auto-trait traversal across ~500 `DefaultCache<K, Erased<V>>`
        // fields shares the base goal cache instead of re-solving once per distinct opaque type.
        let env_opq = s.env_with_opaques(0, &[erased_copy]);
        assert_ne!(env_opq, 0);
        assert_eq!(s.child_env(env_opq, &[global_ok]), 0);
        assert_eq!(s.child_env(env_opq, &[opq_copy]), env_opq);
    }
}
