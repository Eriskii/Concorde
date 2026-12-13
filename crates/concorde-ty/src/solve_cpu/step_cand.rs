//! `CANDEVAL`: the nested obligations of one candidate of a trait goal, solved with an inference table. The
//! candidate's impl parameters are variables `ng..ng+np` next to the goal's own canonical variables `0..ng`; each
//! obligation becomes a child goal (canonicalized), and each answer binds variables. Obligations that wait on an
//! unbound self type are retried after others made progress; if nothing moves the candidate is ambiguous.

use super::goal::*;
use super::solver::{Solver, Step, Work};
use super::tcx::FxMap;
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
    pub(crate) fn max_var(&self, elems: &[u32]) -> u32 {
        let mut m = 0;
        let mut stack = elems.to_vec();
        let mut kids = Vec::new();
        let mut seen: FxMap<u32, ()> = FxMap::default();
        while let Some(x) = stack.pop() {
            if x == UNSET
                || x == 0
                || x & CONST_TAG != 0
                || self.tcx.flags(x) & tf::HAS_INFER == 0
                || seen.insert(x, ()).is_some()
            {
                continue;
            }
            if let Some((v, _)) = self.tcx.as_infer(x) {
                m = m.max(v + 1);
                continue;
            }
            kids.clear();
            self.tcx.kids(x, &mut kids);
            stack.extend_from_slice(&kids);
        }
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

    fn has_local_var(&self, t: u32, ng: u32) -> bool {
        t != UNSET && self.tcx.any_node(t, tf::HAS_INFER, &|tcx, x| matches!(tcx.as_infer(x), Some((v, _)) if v >= ng))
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
                for pr in self.w.preds_of(im.def).to_vec() {
                    if pr.tags & pk::TAG_PRED == 0 || pr.neg {
                        continue;
                    }
                    match pr.kind {
                        pk::TRAIT if pr.a != 0 && pr.a != UNSET => {
                            let el = self.tcx.list(pr.a).to_vec();
                            let args = self.tcx.subst_all(&el, &fresh);
                            w.obls.push(Obl::Trait { def: pr.b, args });
                        }
                        pk::PROJ => {
                            let (alias, term) = (self.tcx.subst(pr.a, &fresh), self.tcx.subst(pr.b, &fresh));
                            w.obls.push(Obl::Proj { alias, term });
                        }
                        _ => {}
                    }
                }
                for &(p, t, from_pat) in &st.deferred.clone() {
                    let l = if from_pat { self.tcx.subst(p, &fresh) } else { p };
                    w.obls.push(Obl::Eq(l, t));
                }
                w.np = np;
                st.deferred.clear();
                w.st = st;
            }
            CandKind::Builtin => {
                let lkind = self.w.lk(tr);
                match self.builtin_cand(lkind, &goal) {
                    Some(o) => w.obls = o,
                    None => return Err(Answer::of(Status::No)),
                }
                w.st.ivar = vec![UNSET; ng as usize];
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
        let mut binds = Vec::new();
        for k in 0..w.ng as usize {
            let t = vt.get(k).copied().unwrap_or(UNSET);
            let r = if t == UNSET { UNSET } else { self.tcx.resolve(t, &vt) };
            binds.push(if r == UNSET || self.has_local_var(r, w.ng) { UNSET } else { r });
        }
        let binds_l = if w.ng == 0 || binds.iter().all(|&b| b == UNSET) { 0 } else { self.tcx.intern_list(&binds) };
        let mut args = Vec::new();
        for p in 0..w.np as usize {
            let t = vt[w.ng as usize + p];
            let r = if t == UNSET { UNSET } else { self.tcx.resolve(t, &vt) };
            args.push(if r == UNSET || self.has_local_var(r, w.ng) { UNSET } else { r });
        }
        // Impl parameters left open (a projection of the goal's variables, `<?I as Stream>::Token`, normalized to a
        // variable of the candidate): with variables in the goal that is ambiguous, as in rustc, which decides them
        // once the goal's variables are known (rule 700); without, T1 lowered something short (step_trait).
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

    /// Binds the variables an answer (over canonical variables) reports.
    fn apply_binds(&mut self, w: &mut CandWork, ans: &Answer, vars: &[u32]) -> bool {
        if ans.binds == 0 || ans.binds == UNSET || vars.is_empty() {
            return true;
        }
        let b = self.tcx.list(ans.binds).to_vec();
        for (k, &t) in b.iter().enumerate() {
            if t == UNSET || k >= vars.len() {
                continue;
            }
            let val = self.tcx.uncanon(t, vars);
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

    /// Whether `a` is a rigid projection (rooted at a type parameter, no inference variable) and `b` a type of another
    /// head (not an alias, a variable or an error).
    fn rigid_against_other(&self, a: u32, b: u32) -> bool {
        if a == UNSET || b == UNSET || a == 0 || b == 0 || (a | b) & CONST_TAG != 0 {
            return false;
        }
        self.tcx.kind(a) == tk::ALIAS_PROJ
            && self.tcx.flags(a) & tf::HAS_INFER == 0
            && self.rooted_at_param(a)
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
                            Some(_) => return OblRes::Fail(Answer::err(Why::Child)),
                        }
                    }
                }
                let (a, b) = (self.resolved(w, side[0]), self.resolved(w, side[1]));
                let before = w.st.deferred.len();
                if !unify_tgt(&self.tcx, a, b, &mut w.st) {
                    return OblRes::Fail(Answer::of(Status::No));
                }
                // The unification leaves alias pairs to the caller. A projection the normalization above kept (rooted
                // at a type parameter, no inference variable in it) is a rigid type, as in rustc: against a type of
                // another head it is a mismatch. `VecDeque<T>: SpecFromIter<?U, <I as IntoIterator>::IntoIter>` matched
                // the specializing `impl SpecFromIter<T, vec::IntoIter<T>>` and `..<T, vec_deque::IntoIter<T>>` through
                // that pair, and the two left the generic impl ambiguous.
                for k in before..w.st.deferred.len() {
                    let (x, y, _) = w.st.deferred[k];
                    let (x, y) = (self.resolved(w, x), self.resolved(w, y));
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
                let mut obls = Vec::new();
                for pr in self.w.preds_of(b.def).to_vec() {
                    if pr.tags & pk::TAG_PRED == 0 || pr.neg {
                        continue;
                    }
                    match pr.kind {
                        pk::TRAIT if pr.a != 0 && pr.a != UNSET => {
                            let el = self.tcx.list(pr.a).to_vec();
                            let args = self.tcx.subst_all(&el, &fresh);
                            obls.push(Obl::Trait { def: pr.b, args });
                        }
                        pk::PROJ => {
                            let (alias, term) = (self.tcx.subst(pr.a, &fresh), self.tcx.subst(pr.b, &fresh));
                            obls.push(Obl::Proj { alias, term });
                        }
                        _ => {}
                    }
                }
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
