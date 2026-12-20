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

pub(crate) struct TraitWork {
    pub cands: Vec<Cand>,
    pub last: Vec<Option<Key>>,
    pub reserved: bool,
    pub spec_last: Vec<Option<Key>>,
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
            CandKind::Builtin if c.id != 0 => a.flags |= af::NESTED,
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

    pub(crate) fn step_trait(&mut self, g: u32) -> Step {
        let key = self.nodes[g as usize].key;
        let (tr, env) = (key.def(), key.0[2]);
        let goal = self.tcx.list(key.0[1]).to_vec();
        let mut tw = match std::mem::replace(&mut self.nodes[g as usize].work, Work::None) {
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
                // An auto trait is assumed to hold, except for a type parameter: it holds for one only through a
                // where-clause (specialization asks whether `T: FreezeMarker` follows from an impl's bounds).
                if self.is_auto(tr) && self.tcx.kind(me) != tk::PARAM {
                    return Step::Done(Answer {
                        status: Status::Ok,
                        cand: CandKind::Auto,
                        flags: af::AUTO_ASSUMED,
                        ..Default::default()
                    });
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
                })
            }
        };
        let mut evals: Vec<Option<Answer>> = Vec::new();
        let mut waiting = false;
        for i in 0..tw.cands.len() {
            let c = tw.cands[i];
            let needs_eval = c.kind == CandKind::Impl
                || (c.kind == CandKind::Builtin && c.id != 0)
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
        let mut tw = match std::mem::replace(&mut self.nodes[g as usize].work, Work::None) {
            Work::Trait(t) => t,
            _ => Box::new(TraitWork {
                cands: Vec::new(),
                last: vec![None, None],
                reserved: false,
                spec_last: Vec::new(),
            }),
        };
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
        let impls: Vec<u32> = alive.iter().filter(|(c, _)| c.kind == CandKind::Impl).map(|(c, _)| c.id).collect();
        if impls.len() < 2 {
            return true;
        }
        // Both equal-header pairs and strictly-more-specific pairs require `SPEC(a, b)` to prove `b`'s where-clauses
        // follow from `a`'s (rustc's specialization graph holds overlapping impls only).
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for &a in &impls {
            for &b in &impls {
                if a != b && self.header_covers(b, a) {
                    pairs.push((a, b));
                }
            }
        }
        tw.spec_last.resize(pairs.len(), None);
        let mut res: FxMap<(u32, u32), bool> = FxMap::default();
        let mut waiting = false;
        for (i, &(a, b)) in pairs.iter().enumerate() {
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
        let spec = |s: &mut Self, a: u32, b: u32| -> bool {
            if a == b || !s.header_covers(b, a) {
                return false;
            }
            if !s.header_covers(a, b) {
                return res.get(&(a, b)).copied().unwrap_or(false);
            }
            res.get(&(a, b)).copied().unwrap_or(false) && !res.get(&(b, a)).copied().unwrap_or(false)
        };
        // An impl `a` can specialize and drop a more general impl `b` only when `a` actually holds (`Status::Ok`)
        // without constraining goal inference variables beyond what `b` also constrained (`aa.binds == 0` or
        // `aa.binds == ba.binds`): otherwise `Vec<u8, Global>: SpecExtend<u8, ?0>` drops the general `I: Iterator`
        // impl in favor of the `Status::Ambig` `IntoIter<T, A2>` impl and hijacks `?0` to `IntoIter<u8, _>`.
        let ans_of = |id: u32| -> Option<Answer> {
            alive.iter().find(|(c, _)| c.kind == CandKind::Impl && c.id == id).and_then(|(_, e)| *e)
        };
        let can_drop = |a: u32, b: u32| -> bool {
            let Some(aa) = ans_of(a) else { return true };
            if aa.status != Status::Ok {
                return false;
            }
            aa.binds == 0 || ans_of(b).is_some_and(|ba| aa.binds == ba.binds)
        };
        let drop: Vec<u32> = impls
            .iter()
            .copied()
            .filter(|&b| impls.iter().any(|&a| can_drop(a, b) && spec(self, a, b)))
            .collect();
        alive.retain(|(c, _)| !(c.kind == CandKind::Impl && drop.contains(&c.id)));
        true
    }
}
