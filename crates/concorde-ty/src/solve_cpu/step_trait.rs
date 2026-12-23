//! `TRAIT` (selection) and `EVAL` (selection plus the nested obligations of the choice).
//!
//! Selection assembles candidates and winnows them. One candidate is taken as it is, unless an impl parameter is
//! left for the nested obligations to determine. Several candidates are evaluated (one `CANDEVAL` child each, in
//! the same round), those that fail drop out, and the most specialized impl wins; what is still ambiguous stays so.

use super::goal::*;
use super::solver::{Solver, Step, Work};
use super::tcx::FxMap;
use super::unify::{UState, unify_args};
use crate::consts::{EMPTY_LIST, UNSET, tk};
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
    fn header_binds(&mut self, st: &UState, ng: usize) -> u32 {
        let mut conv: Vec<u32> = (0..ng).map(|k| st.var(k as u32)).collect();
        for k in 0..ng {
            if conv[k] != UNSET && st.is_pat(k) {
                conv[k] = self.tcx.subst(conv[k], &st.pbind);
            }
        }
        let b: Vec<u32> =
            (0..ng).map(|k| if conv[k] == UNSET { UNSET } else { self.tcx.resolve(conv[k], &conv) }).collect();
        if b.iter().all(|&x| x == UNSET) { 0 } else { self.tcx.intern_list(&b) }
    }

    /// The answer for a lone candidate when no nested obligation is needed to complete it.
    fn lone(&mut self, tr: u32, goal: &[u32], c: Cand, env: u32) -> Option<Answer> {
        let ng = self.max_var(goal) as usize;
        let mut a = Answer { status: Status::Ok, cand: c.kind, rec: c.id, ..Default::default() };
        match c.kind {
            CandKind::Impl => {
                let st = self.match_impl(c.id, goal)?;
                if !st.deferred.is_empty() || st.pbind.contains(&UNSET) {
                    return None;
                }
                a.args = if st.pbind.is_empty() { EMPTY_LIST } else { self.tcx.intern_list(&st.pbind) };
                a.binds = self.header_binds(&st, ng);
            }
            CandKind::Env => {
                if self.env_cand_needs_eval(c.id, goal, env) {
                    return None;
                }
                let Clause::Trait { args, .. } =
                    super::solver::env_clauses(self.table.envs, &self.envs, env)[c.id as usize]
                else {
                    return Some(a);
                };
                let mut st = UState::new(0);
                unify_args(&self.tcx, self.tcx.list(args), goal, &mut st, true);
                a.binds = self.header_binds(&st, ng);
            }
            CandKind::Object => {
                // The object's trait ref binds the goal's variables (`dyn Fn(&[u8]): Fn<(?A,)>` gives `?A = &[u8]`).
                // Two of its trait refs that fit with different bindings (`dyn Both: PartialEq<?R>` with `trait Both:
                // PartialEq<Foo> + PartialEq<Bar>`) are rustc's two object candidates: ambiguous, nothing bound.
                let mut first = None;
                for (t, args) in self.object_traits(goal[0]) {
                    let mut st = UState::new(0);
                    if t == tr && unify_args(&self.tcx, &args, goal, &mut st, true) {
                        let b = self.header_binds(&st, ng);
                        match &first {
                            None => first = Some(b),
                            Some(f) if *f == b => {}
                            Some(_) => return Some(Answer { status: Status::Ambig, ..a }),
                        }
                    }
                }
                if let Some(b) = first {
                    a.binds = b;
                }
            }
            CandKind::Builtin | CandKind::Auto if c.id != 0 => a.flags |= af::NESTED,
            // An alias bound (`assemble`, `alias_bound_args`) binds the goal's variables as a where-clause does:
            // `<F as Family>::Member<u8>: Collection<?T>` by `type Member<T>: Collection<T>` gives `?T = u8`.
            CandKind::Builtin if self.w.lk(tr) == 0 => {
                if let Some(args) = self.alias_bound_args(tr, goal) {
                    let mut st = UState::new(0);
                    unify_args(&self.tcx, &args, goal, &mut st, true);
                    a.binds = self.header_binds(&st, ng);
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
        if out.iter().all(|&x| x == UNSET) { 0 } else { self.tcx.intern_list(&out) }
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
        let (cme, mvars) = self.tcx.canonicalize_one(me);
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
        let mut ngo = goal.to_vec();
        ngo[0] = norm_me;
        let (canon2, vars2) = self.tcx.canonicalize_cow(&ngo);
        let l2 = self.tcx.intern_list(&canon2);
        let env2 = self.child_env(env, &canon2);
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
            Work::Trait(mut t) if !t.norm_done => {
                match self.try_norm_self_goal(g, op::TRAIT, tr, &goal, env, &mut t.norm_last) {
                    NormSelf::Wait => {
                        self.nodes[g as usize].work = Work::Trait(t);
                        return Step::Wait;
                    }
                    NormSelf::Done(a) => return Step::Done(a),
                    NormSelf::Proceed => {}
                }
                let asm = self.assemble(tr, &goal, env);
                if asm.neg || asm.cands.is_empty() {
                    return Step::Done(Answer::of(if asm.reserved && !asm.neg { Status::Ambig } else { Status::No }));
                }
                if asm.cands.len() == 1
                    && let Some(a) = self.lone(tr, &goal, asm.cands[0], env)
                {
                    return Step::Done(a);
                }
                t.last = vec![None; asm.cands.len()];
                t.cands = asm.cands;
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
                match self.try_norm_self_goal(g, op::TRAIT, tr, &goal, env, &mut norm_last) {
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
                let asm = self.assemble(tr, &goal, env);
                if asm.neg || asm.cands.is_empty() {
                    return Step::Done(Answer::of(if asm.reserved && !asm.neg { Status::Ambig } else { Status::No }));
                }
                if asm.cands.len() == 1
                    && let Some(a) = self.lone(tr, &goal, asm.cands[0], env)
                {
                    return Step::Done(a);
                }
                Box::new(TraitWork {
                    last: vec![None; asm.cands.len()],
                    cands: asm.cands,
                    reserved: asm.reserved,
                    spec_last: Vec::new(),
                    norm_last,
                    norm_done: true,
                })
            }
        };
        let mut evals: Vec<Option<Answer>> = Vec::new();
        let mut waiting = false;
        for i in 0..tw.cands.len() {
            let c = tw.cands[i];
            let needs_eval = c.kind == CandKind::Impl
                || (matches!(c.kind, CandKind::Builtin | CandKind::Auto) && c.id != 0)
                || (c.kind == CandKind::Env && self.env_cand_needs_eval(c.id, &goal, env));
            if !needs_eval {
                evals.push(None);
                continue;
            }
            match self.child(g, Key([op::CANDEVAL << 24, g, c.pack(), 0]), &mut tw.last[i]) {
                None => waiting = true,
                Some((_, a)) => evals.push(Some(a)),
            }
        }
        if waiting {
            self.nodes[g as usize].work = Work::Trait(tw);
            return Step::Wait;
        }
        let mut alive: Vec<(Cand, Option<Answer>)> = Vec::new();
        let mut any_err = false;
        for (c, e) in tw.cands.iter().zip(evals) {
            match e.map(|a| a.status) {
                None | Some(Status::Ok) | Some(Status::Ambig) => alive.push((*c, e)),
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
        if alive.len() > 1
            && alive.iter().any(|(c, e)| c.kind == CandKind::Env && e.is_none_or(|a| a.status == Status::Ok))
        {
            alive.retain(|(c, e)| c.kind == CandKind::Env && e.is_none_or(|a| a.status == Status::Ok));
        }
        if alive.len() > 1 && !self.spec_winnow(g, &mut tw, &mut alive) {
            self.nodes[g as usize].work = Work::Trait(tw);
            return Step::Wait;
        }
        if alive.len() > 1 {
            return Step::Done(Answer::of(Status::Ambig));
        }
        let (c, e) = alive[0];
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
        let mut tw = match std::mem::replace(&mut self.nodes[g as usize].work, Work::None) {
            Work::Trait(t) => t,
            _ => Box::new(TraitWork {
                cands: Vec::new(),
                last: vec![None, None],
                reserved: false,
                spec_last: Vec::new(),
                norm_last: [None, None],
                norm_done: false,
            }),
        };
        if !tw.norm_done {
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
            match self.try_norm_self_goal(g, op::EVAL, tr, goal, env, &mut tw.norm_last) {
                NormSelf::Wait => {
                    self.nodes[g as usize].work = Work::Trait(tw);
                    return Step::Wait;
                }
                NormSelf::Done(a) => return Step::Done(a),
                NormSelf::Proceed => tw.norm_done = true,
            }
        }
        let tkey = Key([super::goal::op::TRAIT << 24 | key.def(), key.0[1], key.0[2], 0]);
        let Some((tid, sel)) = self.child(g, tkey, &mut tw.last[0]) else {
            self.nodes[g as usize].work = Work::Trait(tw);
            return Step::Wait;
        };
        if sel.status != Status::Ok {
            return Step::Done(Answer { flags: sel.flags & !af::CYCLE, ..sel });
        }
        let needs = sel.flags & af::EVALUATED == 0 && (sel.cand == CandKind::Impl || sel.flags & af::NESTED != 0);
        if !needs {
            return Step::Done(Answer { flags: sel.flags | af::EVALUATED, ..sel });
        }
        let c = Cand { kind: sel.cand, id: sel.rec };
        match self.child(g, Key([op::CANDEVAL << 24, tid, c.pack(), 0]), &mut tw.last[1]) {
            None => {
                self.nodes[g as usize].work = Work::Trait(tw);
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
        let mut st = UState::new(self.w.gen_total[g.def as usize] as usize);
        let c = unify_args(&self.tcx, self.tcx.list(g.tref), self.tcx.list(s.tref), &mut st, false);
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
