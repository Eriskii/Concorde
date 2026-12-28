//! `TRAIT` (selection) and `EVAL` (selection plus the nested obligations of the choice).
//!
//! Selection assembles candidates and winnows them. One candidate is taken as it is, unless an impl parameter is
//! left for the nested obligations to determine. Several candidates are evaluated (one `CANDEVAL` child each, in
//! the same round), those that fail drop out, and the most specialized impl wins; what is still ambiguous stays so.

use super::goal::*;
use super::solver::{Solver, Step, Work};
use super::tcx::FxMap;
use super::unify::{UState, unify_args, with_ustate};
use crate::consts::{EMPTY_LIST, UNSET, tf, tk};
use concorde_cpu::FxSet;

pub(crate) struct TraitWork {
    pub cands: Vec<Cand>,
    pub last: Vec<Option<Key>>,
    pub reserved: bool,
    pub spec_last: Vec<Option<Key>>,
    /// Self-type projection normalization slots (`[norm_key, delegated_key]`) and completion flag.
    pub norm_last: [Option<Key>; 2],
    pub norm_done: bool,
}

/// Compact wait state for `step_eval` only while `try_norm_self_goal` is waiting on `NORM` / delegated `EVAL`.
pub(crate) struct EvalNormWork {
    pub norm_last: [Option<Key>; 2],
}

const EVAL_ASKED_TRAIT: u8 = 1 << 0;
const EVAL_ASKED_CAND: u8 = 1 << 1;

enum NormSelf {
    /// No normalization applied (not an alias proj, exact env clause matched, or rigid); continue normally.
    Proceed,
    /// Waiting on `NORM` or the delegated normalized goal.
    Wait,
    /// Solved via the delegated normalized goal (or `Ambig` from an open self projection).
    Done(Answer),
}

impl Solver<'_> {
    /// Binds over the goal's canonical variables from a header unification whose parameters are all bound.
    pub(crate) fn header_binds(&mut self, st: &UState, ng: usize) -> u32 {
        if ng == 0 {
            return 0;
        }
        if ng <= 8 {
            let mut conv = [UNSET; 8];
            let mut any = false;
            for k in 0..ng {
                let mut v = st.var(k as u32);
                if v != UNSET {
                    if st.is_pat(k) {
                        v = self.tcx.subst(v, &st.pbind);
                    }
                    conv[k] = v;
                    any = true;
                }
            }
            if !any {
                return 0;
            }
            let mut b = [UNSET; 8];
            let mut any_b = false;
            for k in 0..ng {
                if conv[k] != UNSET {
                    b[k] = self.tcx.resolve(conv[k], &conv[..ng]);
                    any_b |= b[k] != UNSET;
                }
            }
            return if !any_b { 0 } else { self.tcx.intern_args_list(&b[..ng]) };
        }
        let mut conv: Vec<u32> = (0..ng).map(|k| st.var(k as u32)).collect();
        for k in 0..ng {
            if conv[k] != UNSET && st.is_pat(k) {
                conv[k] = self.tcx.subst(conv[k], &st.pbind);
            }
        }
        let b: Vec<u32> =
            (0..ng).map(|k| if conv[k] == UNSET { UNSET } else { self.tcx.resolve(conv[k], &conv) }).collect();
        if b.iter().all(|&x| x == UNSET) { 0 } else { self.tcx.intern_args_list(&b) }
    }

    /// The answer for a lone candidate when no nested obligation is needed to complete it.
    fn lone(&mut self, tr: u32, goal: &[u32], c: Cand, env: u32) -> Option<Answer> {
        let mut a = Answer { status: Status::Ok, cand: c.kind, rec: c.id, ..Default::default() };
        match c.kind {
            CandKind::Impl => {
                let ng = self.max_var(goal) as usize;
                let (args, binds) = with_ustate(0, |st| {
                    if !self.match_impl_into(c.id, goal, st) || !st.deferred.is_empty() || st.pbind.contains(&UNSET) {
                        return None;
                    }
                    let args = if st.pbind.is_empty() { EMPTY_LIST } else { self.tcx.intern_args_list(&st.pbind) };
                    let binds = self.header_binds(st, ng);
                    Some((args, binds))
                })?;
                a.args = args;
                a.binds = binds;
                // An unconditional impl (0 active where-clauses, 0 deferred equalities, all params bound) is already
                // fully evaluated — letting `step_eval` skip creating and solving a redundant `CANDEVAL` child node.
                if !self.impl_has_obls(self.w.impls[c.id as usize].def) {
                    a.flags |= af::EVALUATED;
                }
            }
            CandKind::Env => {
                if self.env_cand_needs_eval(c.id, goal, env) {
                    return None;
                }
                let ng = self.max_var(goal) as usize;
                if ng == 0 {
                    return Some(a);
                }
                let Clause::Trait { args, .. } =
                    super::solver::env_clauses(self.table.envs, &self.envs, env)[c.id as usize]
                else {
                    return Some(a);
                };
                a.binds = with_ustate(0, |st| {
                    unify_args(&self.tcx, self.tcx.list(args), goal, st, true);
                    self.header_binds(st, ng)
                });
            }
            CandKind::Object => {
                // With no goal inference variables, `header_binds` is always `0` and multiple matching supertrait refs
                // cannot disagree on bindings — skip `object_traits` + `elaborate` + TLS completely.
                let ng = self.max_var(goal) as usize;
                if ng == 0 {
                    return Some(a);
                }
                // The object's trait ref binds the goal's variables (`dyn Fn(&[u8]): Fn<(?A,)>` gives `?A = &[u8]`).
                // Two of its trait refs that fit with different bindings (`dyn Both: PartialEq<?R>` with `trait Both:
                // PartialEq<Foo> + PartialEq<Bar>`) are rustc's two object candidates: ambiguous, nothing bound.
                let traits = self.object_traits(goal[0]);
                let mut first = None;
                let ambig = with_ustate(0, |st| {
                    for (t, args) in &traits {
                        if *t != tr {
                            continue;
                        }
                        st.reset(0);
                        if unify_args(&self.tcx, args, goal, st, true) {
                            let b = self.header_binds(st, ng);
                            match &first {
                                None => first = Some(b),
                                Some(f) if *f == b => {}
                                Some(_) => return true,
                            }
                        }
                    }
                    false
                });
                if ambig {
                    return Some(Answer { status: Status::Ambig, ..a });
                }
                if let Some(b) = first {
                    a.binds = b;
                }
            }
            CandKind::Builtin | CandKind::Auto if c.id != 0 => a.flags |= af::NESTED,
            // An alias bound (`assemble`, `alias_bound_args`) binds the goal's variables as a where-clause does:
            // `<F as Family>::Member<u8>: Collection<?T>` by `type Member<T>: Collection<T>` gives `?T = u8`.
            CandKind::Builtin if self.w.lk(tr) == 0 => {
                let ng = self.max_var(goal) as usize;
                if ng == 0 {
                    return Some(a);
                }
                if let Some(args) = self.alias_bound_args(tr, goal) {
                    a.binds = with_ustate(0, |st| {
                        unify_args(&self.tcx, &args, goal, st, true);
                        self.header_binds(st, ng)
                    });
                }
            }
            _ => {}
        }
        Some(a)
    }

    /// Whether `env` has a `Clause::Trait` for `tr` whose exact self type is `me`.
    fn env_has_exact_trait_self(&self, tr: u32, me: u32, env: u32) -> bool {
        super::solver::env_clauses(self.table.envs, &self.envs, env).iter().any(|c| {
            matches!(*c, Clause::Trait { trait_def, args } if trait_def == tr && self.tcx.list(args).first() == Some(&me))
        })
    }

    /// Remaps `binds` (indexed by `0..vars2.len()`) back to the outer canonical space `0..ng`.
    fn remap_delegated_binds(&mut self, binds: u32, vars2: &[u32], ng: usize) -> u32 {
        if binds == 0 || binds == UNSET || ng == 0 {
            return 0;
        }
        let bs = self.tcx.list(binds).to_vec();
        let ex = self.existential_classes(&bs, vars2.len() as u32);
        let mut map = Vec::with_capacity(vars2.len() + ex.len());
        map.extend_from_slice(vars2);
        for k in 0..ex.len() as u32 {
            map.push(ng as u32 + k);
        }
        let mut out = vec![UNSET; ng];
        for (j, &bt) in bs.iter().enumerate() {
            if bt != UNSET && j < vars2.len() {
                let ov = vars2[j] as usize;
                if ov < ng {
                    out[ov] = self.tcx.uncanon(bt, &map);
                }
            }
        }
        if out.iter().all(|&x| x == UNSET) { 0 } else { self.tcx.intern_args_list(&out) }
    }

    /// If `goal[0]` is a normalizable `ALIAS_PROJ` (without an exact `env` trait clause on `goal[0]`), normalizes it
    /// via `NORM` and delegates `op_code` (`TRAIT` or `EVAL`) to the normalized goal so concrete impls are assembled.
    fn try_norm_self_goal(
        &mut self,
        g: u32,
        op_code: u32,
        tr: u32,
        goal: &[u32],
        env: u32,
        norm_last: &mut [Option<Key>; 2],
    ) -> NormSelf {
        let me = goal[0];
        if me == 0
            || me == UNSET
            || me & crate::consts::CONST_TAG != 0
            || self.tcx.kind(me) != tk::ALIAS_PROJ
            || self.env_has_exact_trait_self(tr, me, env)
        {
            return NormSelf::Proceed;
        }
        // An open projection rooted at an inference variable (`<?0 as Iterator>::Item: Iterator`) cannot normalize
        // until `?0` is bound; unless an alias bound already decides it, treat it as ambiguous instead of falling
        // through to blanket-only assembly and falsely answering `No`.
        if self.tcx.flags(me) & crate::consts::tf::HAS_INFER != 0 && self.infer_rooted(me) {
            return if self.alias_bound_args(tr, goal).is_some() {
                NormSelf::Proceed
            } else {
                NormSelf::Done(Answer::of(Status::Ambig))
            };
        }
        let (cme, mvars) = self.tcx.canonicalize_one_small(me);
        let nenv = self.child_env(env, &[cme]);
        let nkey = Key([op::NORM << 24, cme, nenv, 0]);
        let Some((_, na)) = self.child(g, nkey, &mut norm_last[0]) else {
            return NormSelf::Wait;
        };
        if na.status == Status::Ambig {
            return if self.alias_bound_args(tr, goal).is_some() {
                NormSelf::Proceed
            } else {
                NormSelf::Done(Answer::of(Status::Ambig))
            };
        }
        if na.status != Status::Ok {
            return NormSelf::Proceed;
        }
        let norm_me = self.tcx.uncanon(na.term, &mvars);
        if norm_me == me {
            return NormSelf::Proceed;
        }
        let mut ngo_stack = [0u32; 8];
        let mut ngo_heap: Vec<u32>;
        let ngo: &mut [u32] = if goal.len() <= 8 {
            ngo_stack[..goal.len()].copy_from_slice(goal);
            ngo_stack[0] = norm_me;
            &mut ngo_stack[..goal.len()]
        } else {
            ngo_heap = goal.to_vec();
            ngo_heap[0] = norm_me;
            &mut ngo_heap
        };
        let vars2 = self.tcx.canonicalize_in_place_small(ngo);
        let l2 = self.tcx.intern_args_list(ngo);
        let env2 = self.child_env(env, ngo);
        let dkey = Key([op_code << 24 | tr & 0xFF_FFFF, l2, env2, 0]);
        let Some((_, mut ans)) = self.child(g, dkey, &mut norm_last[1]) else {
            return NormSelf::Wait;
        };
        if ans.binds != 0 && ans.binds != UNSET {
            let ng = self.max_var(goal) as usize;
            ans.binds = self.remap_delegated_binds(ans.binds, &vars2, ng);
        }
        NormSelf::Done(ans)
    }

    /// Zero-alloc slice core for [`Self::winnow_env_cands`]: winnows `alive[..*n_alive]` in place without allocating
    /// a `Vec` on the `n_cands <= 8` stack fast path.
    fn winnow_env_cands_slice(
        &self,
        goal: &[u32],
        env: u32,
        alive: &mut [(Cand, Option<Answer>)],
        n_alive: &mut usize,
    ) {
        let len = *n_alive;
        let self_is_infer = goal
            .first()
            .is_some_and(|&me| me != 0 && me & crate::consts::CONST_TAG == 0 && self.tcx.kind(me) == tk::INFER);
        if len <= 1
            || self_is_infer
            || !alive[..len].iter().any(|(c, e)| c.kind == CandKind::Env && e.is_none_or(|a| a.status == Status::Ok))
        {
            return;
        }
        let mut non_env = alive[..len].iter().filter(|(c, _)| c.kind != CandKind::Env);
        let unique_impl = non_env
            .next()
            .is_some_and(|(c, e)| c.kind == CandKind::Impl && e.is_none_or(|a| a.status == Status::Ok))
            && non_env.next().is_none();
        let is_global = |&t: &u32| {
            self.tcx.arg_flags(t)
                & (tf::HAS_PARAM | tf::HAS_INFER | tf::HAS_OPAQUE | tf::HAS_FREE_ALIAS | tf::HAS_ERROR)
                == 0
        };
        let clauses = super::solver::env_clauses(self.table.envs, &self.envs, env);
        let prefer_impl = unique_impl
            && goal.iter().all(is_global)
            && alive[..len].iter().all(|(c, _)| {
                c.kind != CandKind::Env
                    || matches!(clauses[c.id as usize], Clause::Trait { args, .. } if self.tcx.list(args).iter().all(is_global))
            });
        let mut w = 0usize;
        for r in 0..len {
            let (c, e) = alive[r];
            let keep = if prefer_impl {
                c.kind == CandKind::Impl
            } else {
                c.kind == CandKind::Env && e.is_none_or(|a| a.status == Status::Ok)
            };
            if keep {
                alive[w] = (c, e);
                w += 1;
            }
        }
        *n_alive = w;
    }

    /// Winnows `CandKind::Env` against other surviving candidates: prefers `Env` unless the goal and all surviving
    /// `Env` clauses are closed/global and a unique passing `CandKind::Impl` exists (matching rustc's global-where
    /// winnowing, since different elaborated projections can yield identical closed trait refs without fixing
    /// associated types).
    fn winnow_env_cands(&self, goal: &[u32], env: u32, alive: &mut Vec<(Cand, Option<Answer>)>) {
        let mut n = alive.len();
        self.winnow_env_cands_slice(goal, env, alive.as_mut_slice(), &mut n);
        alive.truncate(n);
    }

    /// Zero-alloc fast path for a single-candidate `step_trait` goal (avoids `Box<TraitWork>`, `Vec<Cand>`, and
    /// `Vec<Option<Key>>` by storing `Work::TraitOne` inline in the 16-byte `Work` enum while waiting on `CANDEVAL`).
    fn finish_single_cand(
        &mut self,
        g: u32,
        tr: u32,
        goal: &[u32],
        env: u32,
        c: Cand,
        reserved: bool,
        asked: bool,
    ) -> Step {
        let needs_eval = asked
            || c.kind == CandKind::Impl
            || (matches!(c.kind, CandKind::Builtin | CandKind::Auto) && c.id != 0)
            || (c.kind == CandKind::Env && self.env_cand_needs_eval(c.id, goal, env));
        let ev = if !needs_eval {
            None
        } else {
            let ckey = Key([op::CANDEVAL << 24, g, c.pack(), 0]);
            let mut last = if asked { Some(ckey) } else { None };
            match self.child(g, ckey, &mut last) {
                None => {
                    self.nodes[g as usize].work = Work::TraitOne { packed: c.pack(), reserved };
                    return Step::Wait;
                }
                Some((_, a)) => Some(a),
            }
        };
        match ev {
            Some(a) => match a.status {
                Status::Ok | Status::Ambig => {
                    if a.status == Status::Ambig && self.tcx.list(a.args).contains(&UNSET) {
                        if goal.iter().any(|&x| self.tcx.arg_flags(x) & crate::consts::tf::HAS_INFER != 0) {
                            return Step::Done(Answer { flags: 0, ..a });
                        }
                        return Step::Done(Answer::err(Why::Unbound));
                    }
                    Step::Done(Answer {
                        flags: if a.status == Status::Ok { af::EVALUATED } else { 0 },
                        status: Status::Ok,
                        ..a
                    })
                }
                Status::Err => Step::Done(Answer::err(Why::Child)),
                _ => Step::Done(Answer::of(if reserved { Status::Ambig } else { Status::No })),
            },
            None => Step::Done(self.lone(tr, goal, c, env).unwrap_or(Answer {
                status: Status::Ok,
                cand: c.kind,
                rec: c.id,
                ..Default::default()
            })),
        }
    }

    pub(crate) fn step_trait(&mut self, g: u32) -> Step {
        let key = self.nodes[g as usize].key;
        let (tr, env) = (key.def(), key.0[2]);
        let mut goal_stack = [0u32; 8];
        let goal_heap: Vec<u32>;
        let goal: &[u32] = {
            let l = self.tcx.list(key.0[1]);
            if l.len() <= 8 {
                goal_stack[..l.len()].copy_from_slice(l);
                &goal_stack[..l.len()]
            } else {
                goal_heap = l.to_vec();
                &goal_heap
            }
        };
        let mut tw = match std::mem::replace(&mut self.nodes[g as usize].work, Work::None) {
            Work::TraitOne { packed, reserved } => {
                return self.finish_single_cand(g, tr, goal, env, Cand::unpack(packed), reserved, true);
            }
            Work::Trait(mut t) if !t.norm_done => {
                match self.try_norm_self_goal(g, op::TRAIT, tr, goal, env, &mut t.norm_last) {
                    NormSelf::Wait => {
                        self.nodes[g as usize].work = Work::Trait(t);
                        return Step::Wait;
                    }
                    NormSelf::Done(a) => return Step::Done(a),
                    NormSelf::Proceed => {}
                }
                let asm = self.assemble(tr, goal, env, key.0[3] != 0);
                if asm.neg || asm.cands.is_empty() {
                    return Step::Done(Answer::of(if asm.reserved && !asm.neg { Status::Ambig } else { Status::No }));
                }
                if asm.cands.len() == 1 {
                    let c = asm.cands[0];
                    if let Some(a) = self.lone(tr, goal, c, env) {
                        return Step::Done(a);
                    }
                    return self.finish_single_cand(g, tr, goal, env, c, asm.reserved, false);
                }
                t.last = vec![None; asm.cands.len()];
                t.cands = asm.cands.into_vec();
                t.reserved = asm.reserved;
                t.norm_done = true;
                t
            }
            Work::Trait(t) => t,
            _ => {
                let me = goal[0];
                // A general variable decides nothing; an integer / float variable can still select the integer impls.
                if self.tcx.kind(me) == tk::INFER && !matches!(self.tcx.as_infer(me), Some((_, 1 | 2))) {
                    return Step::Done(Answer::of(Status::Ambig));
                }
                // `Unsize<U>` depends on the target's outer constructor (`[T]`, `dyn Tr`, `Adt`); an open target var is
                // ambiguous rather than rejected before unification determines `U`.
                if self.w.lk(tr) == super::consts::lk::UNSIZE
                    && goal
                        .get(1)
                        .is_some_and(|&t| t != 0 && t & crate::consts::CONST_TAG == 0 && self.tcx.kind(t) == tk::INFER)
                {
                    return Step::Done(Answer::of(Status::Ambig));
                }
                if self.tcx.kind(me) == tk::ERROR && self.is_poisoned(me) {
                    return Step::Done(Answer::err(Why::Unsupported));
                }
                let mut norm_last = [None, None];
                match self.try_norm_self_goal(g, op::TRAIT, tr, goal, env, &mut norm_last) {
                    NormSelf::Wait => {
                        self.nodes[g as usize].work = Work::Trait(Box::new(TraitWork {
                            cands: Vec::new(),
                            last: Vec::new(),
                            reserved: false,
                            spec_last: Vec::new(),
                            norm_last,
                            norm_done: false,
                        }));
                        return Step::Wait;
                    }
                    NormSelf::Done(a) => return Step::Done(a),
                    NormSelf::Proceed => {}
                }
                let asm = self.assemble(tr, goal, env, key.0[3] != 0);
                if asm.neg || asm.cands.is_empty() {
                    return Step::Done(Answer::of(if asm.reserved && !asm.neg { Status::Ambig } else { Status::No }));
                }
                if asm.cands.len() == 1 {
                    let c = asm.cands[0];
                    if let Some(a) = self.lone(tr, goal, c, env) {
                        return Step::Done(a);
                    }
                    return self.finish_single_cand(g, tr, goal, env, c, asm.reserved, false);
                }
                Box::new(TraitWork {
                    last: vec![None; asm.cands.len()],
                    cands: asm.cands.into_vec(),
                    reserved: asm.reserved,
                    spec_last: Vec::new(),
                    norm_last,
                    norm_done: true,
                })
            }
        };
        let n_cands = tw.cands.len();
        let mut evals_stack = [None; 8];
        let mut evals_heap: Vec<Option<Answer>> = if n_cands > 8 { Vec::with_capacity(n_cands) } else { Vec::new() };
        let mut waiting = false;
        for i in 0..n_cands {
            let c = tw.cands[i];
            let needs_eval = c.kind == CandKind::Impl
                || (matches!(c.kind, CandKind::Builtin | CandKind::Auto) && c.id != 0)
                || (c.kind == CandKind::Env && self.env_cand_needs_eval(c.id, goal, env));
            let val = if !needs_eval {
                None
            } else {
                match self.child(g, Key([op::CANDEVAL << 24, g, c.pack(), 0]), &mut tw.last[i]) {
                    None => {
                        waiting = true;
                        None
                    }
                    Some((_, a)) => Some(a),
                }
            };
            if n_cands <= 8 {
                evals_stack[i] = val;
            } else {
                evals_heap.push(val);
            }
        }
        if waiting {
            self.nodes[g as usize].work = Work::Trait(tw);
            return Step::Wait;
        }
        let evals: &[Option<Answer>] = if n_cands <= 8 { &evals_stack[..n_cands] } else { &evals_heap };
        let (c, e) = if n_cands <= 8 {
            let mut alive_stack = [(Cand { kind: CandKind::None, id: 0 }, None); 8];
            let mut n_alive = 0usize;
            let mut any_err = false;
            for (cand, &ev) in tw.cands.iter().zip(evals) {
                match ev.map(|a| a.status) {
                    None | Some(Status::Ok) | Some(Status::Ambig) => {
                        alive_stack[n_alive] = (*cand, ev);
                        n_alive += 1;
                    }
                    Some(Status::Err) => any_err = true,
                    _ => {}
                }
            }
            if n_alive == 0 {
                return Step::Done(if any_err {
                    Answer::err(Why::Child)
                } else {
                    Answer::of(if tw.reserved { Status::Ambig } else { Status::No })
                });
            }
            if n_alive > 1 {
                self.winnow_env_cands_slice(goal, env, &mut alive_stack, &mut n_alive);
            }
            if n_alive == 1 {
                alive_stack[0]
            } else {
                let mut alive: Vec<(Cand, Option<Answer>)> = alive_stack[..n_alive].to_vec();
                if alive.len() > 1 && !self.spec_winnow(g, &mut tw, &mut alive) {
                    self.nodes[g as usize].work = Work::Trait(tw);
                    return Step::Wait;
                }
                if alive.len() > 1 {
                    return Step::Done(Answer::of(Status::Ambig));
                }
                alive[0]
            }
        } else {
            let mut alive: Vec<(Cand, Option<Answer>)> = Vec::with_capacity(n_cands);
            let mut any_err = false;
            for (cand, &ev) in tw.cands.iter().zip(evals) {
                match ev.map(|a| a.status) {
                    None | Some(Status::Ok) | Some(Status::Ambig) => alive.push((*cand, ev)),
                    Some(Status::Err) => any_err = true,
                    _ => {}
                }
            }
            if alive.is_empty() {
                return Step::Done(if any_err {
                    Answer::err(Why::Child)
                } else {
                    Answer::of(if tw.reserved { Status::Ambig } else { Status::No })
                });
            }
            self.winnow_env_cands(goal, env, &mut alive);
            if alive.len() > 1 && !self.spec_winnow(g, &mut tw, &mut alive) {
                self.nodes[g as usize].work = Work::Trait(tw);
                return Step::Wait;
            }
            if alive.len() > 1 {
                return Step::Done(Answer::of(Status::Ambig));
            }
            alive[0]
        };
        if let Some(a) = e {
            // Parameters nothing determined (T1 does not lower associated bounds like `I: Iterator<Item: Tr<X = U>>`).
            // With inference variables in the goal that is only ambiguous, as rustc's evaluation is, and the
            // candidate's bindings of the goal's variables stand (rule 700): winnow's `(P1, P2): Parser<?I, ?O, ?E>`
            // with `P1` the opaque type of `opt(b"..")`, whose output `<I as Stream>::Slice` waits for `?I`, leaves
            // the impl's `O1` open (toml_edit's `(..).void()` was "method not found").
            if a.status == Status::Ambig && self.tcx.list(a.args).contains(&UNSET) {
                if goal.iter().any(|&x| self.tcx.arg_flags(x) & crate::consts::tf::HAS_INFER != 0) {
                    return Step::Done(Answer { flags: 0, ..a });
                }
                return Step::Done(Answer::err(Why::Unbound));
            }
        }
        Step::Done(match e {
            Some(a) => {
                Answer { flags: if a.status == Status::Ok { af::EVALUATED } else { 0 }, status: Status::Ok, ..a }
            }
            None => self.lone(tr, &goal, c, env).unwrap_or(Answer {
                status: Status::Ok,
                cand: c.kind,
                rec: c.id,
                ..Default::default()
            }),
        })
    }

    pub(crate) fn step_eval(&mut self, g: u32) -> Step {
        let key = self.nodes[g as usize].key;
        let (tr, env) = (key.def(), key.0[2]);
        let (norm_done, mut flags, norm_box) = match std::mem::replace(&mut self.nodes[g as usize].work, Work::None)
        {
            Work::EvalFast(f) => (true, f, None),
            Work::EvalNorm(b) => (false, 0, Some(b)),
            _ => (false, 0, None),
        };
        if !norm_done {
            let me = self.tcx.list(key.0[1]).first().copied().unwrap_or(0);
            let may_norm =
                me != 0 && me != UNSET && me & crate::consts::CONST_TAG == 0 && self.tcx.kind(me) == tk::ALIAS_PROJ;
            if may_norm {
                let mut goal_stack = [0u32; 8];
                let goal_heap: Vec<u32>;
                let goal: &[u32] = {
                    let l = self.tcx.list(key.0[1]);
                    if l.len() <= 8 {
                        goal_stack[..l.len()].copy_from_slice(l);
                        &goal_stack[..l.len()]
                    } else {
                        goal_heap = l.to_vec();
                        &goal_heap
                    }
                };
                let mut norm_last = norm_box.as_ref().map_or([None, None], |b| b.norm_last);
                match self.try_norm_self_goal(g, op::EVAL, tr, goal, env, &mut norm_last) {
                    NormSelf::Wait => {
                        let mut b = norm_box.unwrap_or_else(|| Box::new(EvalNormWork { norm_last }));
                        b.norm_last = norm_last;
                        self.nodes[g as usize].work = Work::EvalNorm(b);
                        return Step::Wait;
                    }
                    NormSelf::Done(a) => return Step::Done(a),
                    NormSelf::Proceed => {}
                }
            }
        }
        let tkey = Key([super::goal::op::TRAIT << 24 | key.def(), key.0[1], key.0[2], key.0[3]]);
        let mut last0 = if flags & EVAL_ASKED_TRAIT != 0 { Some(tkey) } else { None };
        let Some((tid, sel)) = self.child(g, tkey, &mut last0) else {
            self.nodes[g as usize].work = Work::EvalFast(flags | EVAL_ASKED_TRAIT);
            return Step::Wait;
        };
        flags |= EVAL_ASKED_TRAIT;
        if sel.status != Status::Ok {
            return Step::Done(Answer { flags: sel.flags & !af::CYCLE, ..sel });
        }
        let needs = sel.flags & af::EVALUATED == 0 && (sel.cand == CandKind::Impl || sel.flags & af::NESTED != 0);
        if !needs {
            return Step::Done(Answer { flags: sel.flags | af::EVALUATED, ..sel });
        }
        let c = Cand { kind: sel.cand, id: sel.rec };
        let ckey = Key([op::CANDEVAL << 24, tid, c.pack(), 0]);
        let mut last1 = if flags & EVAL_ASKED_CAND != 0 { Some(ckey) } else { None };
        match self.child(g, ckey, &mut last1) {
            None => {
                self.nodes[g as usize].work = Work::EvalFast(flags | EVAL_ASKED_CAND);
                Step::Wait
            }
            Some((_, a)) => Step::Done(match a.status {
                Status::Ok => Answer { status: Status::Ok, flags: af::EVALUATED, ..a },
                _ => Answer { flags: 0, ..a },
            }),
        }
    }

    /// Whether `general`'s header covers `specific`'s (specific is an instance of general).
    fn header_covers(&mut self, general: u32, specific: u32) -> bool {
        if let Some(&c) = self.covers.get(&(general, specific)) {
            return c;
        }
        let (g, s) = (self.w.impls[general as usize], self.w.impls[specific as usize]);
        let c = with_ustate(self.w.gen_total[g.def as usize] as usize, |st| {
            unify_args(&self.tcx, self.tcx.list(g.tref), self.tcx.list(s.tref), st, false)
        });
        self.covers.insert((general, specific), c);
        c
    }

    /// Drops impl candidates that another alive impl specializes. Impls with equal headers are ordered by their
    /// predicates (`SPEC` goals); returns false when those goals are still open (children were requested).
    fn spec_winnow(&mut self, g: u32, tw: &mut TraitWork, alive: &mut Vec<(Cand, Option<Answer>)>) -> bool {
        // An impl `a` can specialize and drop a more general impl `b` only when `a` actually holds (`Status::Ok`)
        // without constraining goal inference variables beyond what `b` also constrained (`aa.binds == 0` or
        // `aa.binds == ba.binds`): otherwise `Vec<u8, Global>: SpecExtend<u8, ?0>` drops the general `I: Iterator`
        // impl in favor of the `Status::Ambig` `IntoIter<T, A2>` impl and hijacks `?0` to `IntoIter<u8, _>`.
        let impls: Vec<(u32, Option<Answer>)> =
            alive.iter().filter(|(c, _)| c.kind == CandKind::Impl).map(|(c, a)| (c.id, *a)).collect();
        if impls.len() < 2 {
            return true;
        }
        let can_drop = |aa: Option<Answer>, ba: Option<Answer>| -> bool {
            let Some(aa) = aa else { return true };
            if aa.status != Status::Ok {
                return false;
            }
            aa.binds == 0 || ba.is_some_and(|ba| aa.binds == ba.binds)
        };
        let droppers: Vec<(u32, Option<Answer>)> =
            impls.iter().copied().filter(|&(_, aa)| aa.is_none_or(|a| a.status == Status::Ok)).collect();
        if droppers.is_empty() {
            return true;
        }
        // Both equal-header pairs and strictly-more-specific pairs require `SPEC(a, b)` to prove `b`'s where-clauses
        // follow from `a`'s (rustc's specialization graph holds overlapping impls only). Equal-header pairs also need
        // `SPEC(b, a)` so tie-breaking (`SPEC(a, b) && !SPEC(b, a)`) stays symmetric.
        let mut drop_pairs: Vec<(u32, u32)> = Vec::new();
        let mut spec_goals: Vec<(u32, u32)> = Vec::new();
        let mut seen_goal: FxSet<(u32, u32)> = FxSet::default();
        for &(a, aa) in &droppers {
            for &(b, ba) in &impls {
                if a != b && can_drop(aa, ba) && self.header_covers(b, a) {
                    drop_pairs.push((a, b));
                    if seen_goal.insert((a, b)) {
                        spec_goals.push((a, b));
                    }
                    if self.header_covers(a, b) && seen_goal.insert((b, a)) {
                        spec_goals.push((b, a));
                    }
                }
            }
        }
        if drop_pairs.is_empty() {
            return true;
        }
        tw.spec_last.resize(spec_goals.len(), None);
        let mut res: FxMap<(u32, u32), bool> = FxMap::default();
        let mut waiting = false;
        for (i, &(a, b)) in spec_goals.iter().enumerate() {
            match self.child(g, Key([op::SPEC << 24, a, b, 0]), &mut tw.spec_last[i]) {
                None => waiting = true,
                Some((_, ans)) => {
                    res.insert((a, b), ans.status == Status::Ok);
                }
            }
        }
        if waiting {
            return false;
        }
        let mut drop_set: FxSet<u32> = FxSet::default();
        for &(a, b) in &drop_pairs {
            if !res.get(&(a, b)).copied().unwrap_or(false) {
                continue;
            }
            if !self.header_covers(a, b) || !res.get(&(b, a)).copied().unwrap_or(false) {
                drop_set.insert(b);
            }
        }
        if !drop_set.is_empty() {
            alive.retain(|(c, _)| !(c.kind == CandKind::Impl && drop_set.contains(&c.id)));
        }
        true
    }
}
