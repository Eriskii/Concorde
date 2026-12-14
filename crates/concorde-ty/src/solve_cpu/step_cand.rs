//! `CANDEVAL`: the nested obligations of one candidate of a trait goal, solved with an inference table. The
//! candidate's impl parameters are variables `ng..ng+np` next to the goal's own canonical variables `0..ng`; each
//! obligation becomes a child goal (canonicalized), and each answer binds variables. Obligations that wait on an
//! unbound self type are retried after others made progress; if nothing moves the candidate is ambiguous.

use super::fold::{Fold, Folder};
use super::goal::*;
use super::solver::{Solver, Step, Work};
use super::tcx::{FxMap, Tcx};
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

    pub(crate) fn has_local_var(&self, t: u32, ng: u32) -> bool {
        t != UNSET && self.tcx.any_node(t, tf::HAS_INFER, &|tcx, x| matches!(tcx.as_infer(x), Some((v, _)) if v >= ng))
    }

    /// Class (`0`/`1`/`2`) of each existential response var `ng..` mentioned in `ts` (empty when none are present).
    pub(crate) fn existential_classes(&self, ts: &[u32], ng: u32) -> Vec<u32> {
        let mut classes = Vec::new();
        let mut stack = Vec::new();
        let mut kids = Vec::new();
        for &t in ts {
            if t != UNSET && self.tcx.arg_flags(t) & tf::HAS_INFER != 0 {
                stack.push(t);
            }
        }
        while let Some(x) = stack.pop() {
            if x & CONST_TAG != 0 {
                continue;
            }
            if let Some((v, c)) = self.tcx.as_infer(x) {
                if v >= ng {
                    let idx = (v - ng) as usize;
                    if classes.len() <= idx {
                        classes.resize(idx + 1, 0);
                    }
                    classes[idx] = c;
                }
                continue;
            }
            if self.tcx.flags(x) & tf::HAS_INFER == 0 {
                continue;
            }
            kids.clear();
            self.tcx.kids(x, &mut kids);
            stack.extend_from_slice(&kids);
        }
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
    use super::super::assemble::simp_of;
    use super::super::world::{DefInfo, ImplRec, Pred, World};
    use super::super::{Solver, Tcx};
    use super::*;
    use crate::consts::{NONE, ck, ty};
    use crate::interner::TyView;
    use concorde_resolve::consts::dk;

    /// `gltf::mesh::util::colors` pattern: `impl<U, T> Normalize<[T; 3]> for [U; 3] where U: Normalize<T>` with
    /// multiple `Normalize` impls for `u8` (`f32`, `f64`). Evaluating `[u8; 3]: Normalize<?42>` is `Ambig`, but
    /// `bindings_with` propagates `[?fresh; 3]` so the caller learns the outer array shape while `bindings` safely
    /// omits existential bindings.
    #[test]
    fn ambig_cand_reports_existential_structural_binding() {
        let mut ents = [[0u32; 4]; ty::N_PRESEEDED as usize];
        ents[ty::UINT0 as usize] = [tk::UINT, 0, 0, 0];
        ents[(ty::UINT0 + 5) as usize] = [tk::UINT, 5, 0, 0];
        ents[(ty::FLOAT0 + 1) as usize] = [tk::FLOAT, 1, 0, 0];
        ents[(ty::FLOAT0 + 2) as usize] = [tk::FLOAT, 2, 0, 0];
        let mut tcx = Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1);

        let u8_ty = ty::UINT0;
        let f32_ty = ty::FLOAT0 + 1;
        let f64_ty = ty::FLOAT0 + 2;
        let c3 = tcx.intern_list(&[ck::VALUE, ty::UINT0 + 5, 3, 0]);
        let u_param = tcx.mk(tk::PARAM, 0, 1);
        let t_param = tcx.mk(tk::PARAM, 1, 2);
        let arr_u_3 = tcx.mk(tk::ARRAY, u_param, c3);
        let arr_t_3 = tcx.mk(tk::ARRAY, t_param, c3);
        let arr_u8_3 = tcx.mk(tk::ARRAY, u8_ty, c3);

        // Defs: 0 mod, 1 trait Normalize<T>, 2 impl Normalize<f32> for u8, 3 impl Normalize<f64> for u8,
        // 4 impl<U, T> Normalize<[T; 3]> for [U; 3] where U: Normalize<T>.
        let tref_f32 = tcx.intern_list(&[u8_ty, f32_ty]);
        let tref_f64 = tcx.intern_list(&[u8_ty, f64_ty]);
        let tref_arr = tcx.intern_list(&[arr_u_3, arr_t_3]);
        let pred_u_norm_t = tcx.intern_list(&[u_param, t_param]);

        let simp_u8 = simp_of(&tcx, u8_ty);
        let simp_arr = simp_of(&tcx, arr_u_3);
        let def = |kind, parent| DefInfo { kind, parent, ..Default::default() };
        let defs = vec![
            def(dk::MOD, NONE),
            def(dk::TRAIT, 0),
            def(dk::IMPL, 0),
            def(dk::IMPL, 0),
            def(dk::IMPL, 0),
        ];
        let impls = vec![
            ImplRec {
                def: 2,
                trait_def: 1,
                self_ty: u8_ty,
                flags: 0,
                simp: simp_u8,
                tref: tref_f32,
                node: 0,
                reservation: false,
            },
            ImplRec {
                def: 3,
                trait_def: 1,
                self_ty: u8_ty,
                flags: 0,
                simp: simp_u8,
                tref: tref_f64,
                node: 0,
                reservation: false,
            },
            ImplRec {
                def: 4,
                trait_def: 1,
                self_ty: arr_u_3,
                flags: 0,
                simp: simp_arr,
                tref: tref_arr,
                node: 0,
                reservation: false,
            },
        ];
        let mut tent = vec![[1, simp_u8, 0], [1, simp_u8, 1], [1, simp_arr, 2]];
        tent.sort_unstable();
        let w = World {
            defs,
            gen_total: vec![0, 2, 0, 0, 2],
            gen_own: vec![0, 2, 0, 0, 2],
            pred_first: vec![0, 0, 0, 0, 0],
            pred_count: vec![0, 0, 0, 0, 1],
            preds: vec![Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: pred_u_norm_t, b: 1 }],
            impls,
            impl_trait: vec![NONE, NONE, 1, 1, 1],
            tent,
            tseg: vec![[NONE; 3], [0, NONE, 3], [NONE; 3], [NONE; 3], [NONE; 3]],
            spec_parent: vec![NONE; 3],
            ..Default::default()
        };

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
        let want_arr = s.tcx.mk(tk::ARRAY, want_fresh, c3);
        assert_eq!(bs, vec![(42, want_arr)]);
    }

    /// `alloc::vec::spec_extend` regression test: `impl<T, I: Iter> SpecExtend<T, I> for Vec<T>` + specialized
    /// `impl<T, B: Alloc> SpecExtend<T, IntoIter<T, B>> for Vec<T>`. When querying `Vec<u8>: SpecExtend<u8, ?0>` with
    /// an unconstrained `?0`, both impls are `Ambig`, so `spec_winnow` must NOT drop the general impl in favor of the
    /// specialized `IntoIter` impl (which would hijack `?0` to `IntoIter<u8, ?fresh>`).
    #[test]
    fn spec_winnow_does_not_hijack_open_goal_var_with_ambig_specialized_impl() {
        let mut ents = [[0u32; 4]; ty::N_PRESEEDED as usize];
        ents[ty::UINT0 as usize] = [tk::UINT, 0, 0, 0];
        let mut tcx = Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1);
        let u8_ty = ty::UINT0;

        // Defs:
        // 0 mod, 1 trait Iter, 2 trait Alloc, 3 struct Vec<T>, 4 struct IntoIter<T, B>,
        // 5 trait SpecExtend<T, I>,
        // 6 impl<T, B: Alloc> Iter for IntoIter<T, B>,
        // 7 impl<T, I: Iter> SpecExtend<T, I> for Vec<T>,
        // 8 impl<T, B: Alloc> SpecExtend<T, IntoIter<T, B>> for Vec<T>,
        // 9 struct Global, 10 impl Alloc for Global, 11 struct OtherAlloc, 12 impl Alloc for OtherAlloc.
        let p0 = tcx.mk(tk::PARAM, 0, 1);
        let p1 = tcx.mk(tk::PARAM, 1, 2);
        let vec_p0 = tcx.adt(3, &[p0]);
        let vec_u8 = tcx.adt(3, &[u8_ty]);
        let into_iter_p0_p1 = tcx.adt(4, &[p0, p1]);
        let global_adt = tcx.adt(9, &[]);
        let other_alloc = tcx.adt(11, &[]);
        let into_iter_u8_global = tcx.adt(4, &[u8_ty, global_adt]);

        let tref_iter_ii = tcx.intern_list(&[into_iter_p0_p1]);
        let tref_se_gen = tcx.intern_list(&[vec_p0, p0, p1]);
        let tref_se_spec = tcx.intern_list(&[vec_p0, p0, into_iter_p0_p1]);
        let tref_alloc_global = tcx.intern_list(&[global_adt]);
        let tref_alloc_other = tcx.intern_list(&[other_alloc]);
        let pred_p1_alloc = tcx.intern_list(&[p1]);
        let pred_p1_iter = tcx.intern_list(&[p1]);

        let simp_ii = simp_of(&tcx, into_iter_p0_p1);
        let simp_vec = simp_of(&tcx, vec_p0);
        let simp_global = simp_of(&tcx, global_adt);
        let simp_other = simp_of(&tcx, other_alloc);

        let def = |kind, parent| DefInfo { kind, parent, ..Default::default() };
        let defs = vec![
            def(dk::MOD, NONE),
            def(dk::TRAIT, 0),
            def(dk::TRAIT, 0),
            def(dk::STRUCT, 0),
            def(dk::STRUCT, 0),
            def(dk::TRAIT, 0),
            def(dk::IMPL, 0),
            def(dk::IMPL, 0),
            def(dk::IMPL, 0),
            def(dk::STRUCT, 0),
            def(dk::IMPL, 0),
            def(dk::STRUCT, 0),
            def(dk::IMPL, 0),
        ];
        let impls = vec![
            ImplRec {
                def: 6,
                trait_def: 1,
                self_ty: into_iter_p0_p1,
                flags: 0,
                simp: simp_ii,
                tref: tref_iter_ii,
                node: 0,
                reservation: false,
            },
            ImplRec {
                def: 7,
                trait_def: 5,
                self_ty: vec_p0,
                flags: 0,
                simp: simp_vec,
                tref: tref_se_gen,
                node: 0,
                reservation: false,
            },
            ImplRec {
                def: 8,
                trait_def: 5,
                self_ty: vec_p0,
                flags: 0,
                simp: simp_vec,
                tref: tref_se_spec,
                node: 0,
                reservation: false,
            },
            ImplRec {
                def: 10,
                trait_def: 2,
                self_ty: global_adt,
                flags: 0,
                simp: simp_global,
                tref: tref_alloc_global,
                node: 0,
                reservation: false,
            },
            ImplRec {
                def: 12,
                trait_def: 2,
                self_ty: other_alloc,
                flags: 0,
                simp: simp_other,
                tref: tref_alloc_other,
                node: 0,
                reservation: false,
            },
        ];
        let mut tent = vec![
            [1, simp_ii, 0],
            [2, simp_global, 3],
            [2, simp_other, 4],
            [5, simp_vec, 1],
            [5, simp_vec, 2],
        ];
        tent.sort_unstable();
        let mut tseg = vec![[NONE; 3]; 13];
        tseg[1] = [0, NONE, 1];
        tseg[2] = [1, NONE, 3];
        tseg[5] = [3, NONE, 5];
        let w = World {
            defs,
            gen_total: vec![0, 1, 1, 1, 2, 3, 2, 2, 2, 0, 0, 0, 0],
            gen_own: vec![0, 1, 1, 1, 2, 3, 2, 2, 2, 0, 0, 0, 0],
            pred_first: vec![0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 3, 3, 3],
            pred_count: vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],
            preds: vec![
                Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: pred_p1_alloc, b: 2 },
                Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: pred_p1_iter, b: 1 },
                Pred { kind: pk::TRAIT, tags: pk::TAG_PRED, neg: false, a: pred_p1_alloc, b: 2 },
            ],
            impls,
            impl_trait: vec![NONE, NONE, NONE, NONE, NONE, NONE, 1, 5, 5, NONE, 2, NONE, 2],
            tent,
            tseg,
            spec_parent: vec![NONE; 5],
            ..Default::default()
        };

        let mut s = Solver::new(&w, tcx);
        let open_i = s.tcx.infer(7, 0);
        let sol = s.eval(5, &[vec_u8, u8_ty, open_i], 0);
        assert_eq!(sol.ans.status, Status::Ambig);
        assert!(
            s.bindings_with(&sol, |_| panic!("must not hijack open ?I with specialized IntoIter")).is_empty(),
            "ambiguous SpecExtend<u8, ?I> must stay unbound"
        );

        // Once the iterator IS concrete `IntoIter<u8, Global>`, specialization still picks the specialized impl (rec 2).
        let sol_ok = s.eval(5, &[vec_u8, u8_ty, into_iter_u8_global], 0);
        assert_eq!(sol_ok.ans.status, Status::Ok);
        assert_eq!(sol_ok.ans.rec, 2);
    }
}
