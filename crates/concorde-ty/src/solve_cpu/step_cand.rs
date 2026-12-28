//! `CANDEVAL`: the nested obligations of one candidate of a trait goal, solved with an inference table. The
//! candidate's impl parameters are variables `ng..ng+np` next to the goal's own canonical variables `0..ng`; each
//! obligation becomes a child goal (canonicalized), and each answer binds variables. Obligations that wait on an
//! unbound self type are retried after others made progress; if nothing moves the candidate is ambiguous.

use super::fold::{Fold, Folder};
use super::goal::*;
use super::solver::{Solver, Step, Work};
use super::tcx::Tcx;
use super::unify::{UState, unify_tgt};
use crate::consts::{CONST_TAG, EMPTY_LIST, UNSET, ck, pk, tf, tk};

/// Inline-small argument list for [`Obl::Trait`]: avoids a heap `Vec<u32>` on 99.9% of trait obligations (`len <= 4`).
#[derive(Clone, Debug)]
pub(crate) enum OblArgs {
    Inline([u32; 4], u8),
    Heap(Vec<u32>),
}

impl OblArgs {
    #[inline]
    pub(crate) fn one(a0: u32) -> Self {
        Self::Inline([a0, 0, 0, 0], 1)
    }

    #[inline]
    pub(crate) fn from_vec(v: Vec<u32>) -> Self {
        if v.len() <= 4 {
            let mut buf = [0u32; 4];
            buf[..v.len()].copy_from_slice(&v);
            Self::Inline(buf, v.len() as u8)
        } else {
            Self::Heap(v)
        }
    }

    #[inline]
    pub(crate) fn from_subst(tcx: &mut Tcx, elems: &[u32], subst: &[u32]) -> Self {
        if elems.len() <= 4 {
            let mut buf = [0u32; 4];
            for (k, &e) in elems.iter().enumerate() {
                buf[k] = tcx.subst(e, subst);
            }
            Self::Inline(buf, elems.len() as u8)
        } else {
            Self::Heap(tcx.subst_all(elems, subst))
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline(buf, n) => &buf[..*n as usize],
            Self::Heap(v) => v,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Obl {
    /// `args[0]: def<args[1..]>`
    Trait { def: u32, args: OblArgs },
    /// `alias == term`
    Proj { alias: u32, term: u32 },
    /// The two types are equal (after normalization).
    Eq(u32, u32),
}

/// Inline 64-bit completion mask for [`CandWork`]: zero heap allocations for `<= 64` obligations (~99.99% of impls)
/// and O(1) `all_done()` bitmask check.
pub(crate) struct DoneBits {
    lo: u64,
    hi: Vec<bool>,
    len: usize,
}

impl DoneBits {
    #[inline]
    pub(crate) fn new(len: usize) -> Self {
        Self { lo: 0, hi: if len > 64 { vec![false; len - 64] } else { Vec::new() }, len }
    }

    #[inline]
    pub(crate) fn is_done(&self, i: usize) -> bool {
        if i < 64 { (self.lo >> i) & 1 != 0 } else { self.hi[i - 64] }
    }

    #[inline]
    pub(crate) fn set_done(&mut self, i: usize) {
        if i < 64 {
            self.lo |= 1u64 << i;
        } else {
            self.hi[i - 64] = true;
        }
    }

    #[inline]
    pub(crate) fn push_false(&mut self) {
        if self.len >= 64 {
            self.hi.push(false);
        }
        self.len += 1;
    }

    #[inline]
    pub(crate) fn all_done(&self) -> bool {
        if self.len == 0 {
            true
        } else if self.len <= 64 {
            self.lo == (u64::MAX >> (64 - self.len))
        } else {
            self.lo == u64::MAX && self.hi.iter().all(|&b| b)
        }
    }
}

/// Inline 4-slot child-key tracker for [`CandWork`]: zero heap allocations for `<= 4` obligations (~95% of impls).
pub(crate) enum OblLast {
    Inline([[Option<Key>; 2]; 4], u8),
    Heap(Vec<[Option<Key>; 2]>),
}

impl OblLast {
    #[inline]
    pub(crate) fn new(len: usize) -> Self {
        if len <= 4 {
            Self::Inline([[None, None]; 4], len as u8)
        } else {
            Self::Heap(vec![[None, None]; len])
        }
    }

    #[inline]
    pub(crate) fn slot_mut(&mut self, i: usize, s: usize) -> &mut Option<Key> {
        match self {
            Self::Inline(buf, _) => &mut buf[i][s],
            Self::Heap(v) => &mut v[i][s],
        }
    }

    #[inline]
    pub(crate) fn push_empty(&mut self) {
        match self {
            Self::Inline(buf, n) if (*n as usize) < 4 => {
                buf[*n as usize] = [None, None];
                *n += 1;
            }
            Self::Inline(buf, n) => {
                let mut v = Vec::with_capacity(8);
                v.extend_from_slice(&buf[..*n as usize]);
                v.push([None, None]);
                *self = Self::Heap(v);
            }
            Self::Heap(v) => v.push([None, None]),
        }
    }
}

pub(crate) struct CandWork {
    pub ng: u32,
    pub np: u32,
    pub st: UState,
    pub obls: Vec<Obl>,
    pub done: DoneBits,
    pub last: OblLast,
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
    /// Whether impl `def` declares any active where-clause obligation (`pk::TRAIT` or `pk::PROJ`).
    #[inline]
    pub(crate) fn impl_has_obls(&self, def: u32) -> bool {
        self.preds(def).iter().any(|pr| {
            pr.tags & pk::TAG_PRED != 0
                && !pr.neg
                && ((pr.kind == pk::TRAIT && pr.a != 0 && pr.a != UNSET) || pr.kind == pk::PROJ)
        })
    }

    /// The where-clauses of impl `def` (its `pred` rows) as obligations, its parameters replaced by `fresh`.
    fn impl_obls(&mut self, def: u32, fresh: &[u32]) -> Vec<Obl> {
        let mut obls = Vec::with_capacity(self.preds(def).len().min(8));
        for &pr in self.preds(def) {
            if pr.tags & pk::TAG_PRED == 0 || pr.neg {
                continue;
            }
            match pr.kind {
                pk::TRAIT if pr.a != 0 && pr.a != UNSET => {
                    let mut el_stack = [0u32; 8];
                    let el_heap: Vec<u32>;
                    let el: &[u32] = {
                        let l = self.tcx.list(pr.a);
                        if l.len() <= 8 {
                            el_stack[..l.len()].copy_from_slice(l);
                            &el_stack[..l.len()]
                        } else {
                            el_heap = l.to_vec();
                            &el_heap
                        }
                    };
                    let args = OblArgs::from_subst(&mut self.tcx, el, fresh);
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
        for &e in elems {
            if e != UNSET && e != 0 && e & CONST_TAG != 0 {
                if let [ck::INFER, v, 2, ..] = *self.tcx.list(e & !CONST_TAG) {
                    m = m.max(v + 1);
                }
            }
        }
        self.tcx.visit_nodes(elems, tf::HAS_INFER, |tcx, x| {
            if let Some((v, _)) = tcx.as_infer(x) {
                m = m.max(v + 1);
            } else {
                let e = tcx.ent(x);
                match e[0] {
                    tk::ARRAY => {
                        if let [ck::INFER, v, 2, ..] = *tcx.list(e[2]) {
                            m = m.max(v + 1);
                        }
                    }
                    tk::ADT
                    | tk::ALIAS_PROJ
                    | tk::ALIAS_OPAQUE
                    | tk::ALIAS_INHERENT
                    | tk::ALIAS_FREE
                    | tk::FN_DEF
                    | tk::CLOSURE
                        if e[2] != 0 && e[2] != UNSET =>
                    {
                        for &a in tcx.list(e[2]) {
                            if a & CONST_TAG != 0
                                && let [ck::INFER, v, 2, ..] = *tcx.list(a & !CONST_TAG)
                            {
                                m = m.max(v + 1);
                            }
                        }
                    }
                    _ => {}
                }
            }
            false
        });
        m
    }

    /// Bitmask of impl parameter indices `p < 64` that appear in a const-parameter position (`ck::PARAM`) within
    /// `def`'s active where-clause predicates or header-deferred pairs. Only called when an impl leaves at least one
    /// parameter unbound by its header.
    fn impl_const_param_mask(&self, def: u32, deferred: &[(u32, u32, bool)]) -> u64 {
        let mut mask = 0u64;
        let mut stack = Vec::new();
        for &pr in self.preds(def) {
            if pr.tags & pk::TAG_PRED == 0 || pr.neg {
                continue;
            }
            match pr.kind {
                pk::TRAIT if pr.a != 0 && pr.a != UNSET => {
                    for &x in self.tcx.list(pr.a) {
                        if self.tcx.arg_flags(x) & tf::HAS_PARAM != 0 {
                            stack.push(x);
                        }
                    }
                }
                pk::PROJ => {
                    if self.tcx.arg_flags(pr.a) & tf::HAS_PARAM != 0 {
                        stack.push(pr.a);
                    }
                    if self.tcx.arg_flags(pr.b) & tf::HAS_PARAM != 0 {
                        stack.push(pr.b);
                    }
                }
                _ => {}
            }
        }
        for &(p, _, from_pat) in deferred {
            if from_pat && self.tcx.arg_flags(p) & tf::HAS_PARAM != 0 {
                stack.push(p);
            }
        }
        let mut kids = Vec::new();
        while let Some(x) = stack.pop() {
            if x == 0 || x == UNSET {
                continue;
            }
            if x & CONST_TAG != 0 {
                let l = self.tcx.list(x & !CONST_TAG);
                if l.len() >= 2 && l[0] == ck::PARAM && l[1] < 64 {
                    mask |= 1u64 << l[1];
                } else {
                    for a in self.tcx.uneval_args(x) {
                        if self.tcx.arg_flags(a) & tf::HAS_PARAM != 0 {
                            stack.push(a);
                        }
                    }
                }
                continue;
            }
            if self.tcx.flags(x) & tf::HAS_PARAM == 0 {
                continue;
            }
            kids.clear();
            self.tcx.kids(x, &mut kids);
            for &k in &kids {
                if self.tcx.arg_flags(k) & tf::HAS_PARAM != 0 {
                    stack.push(k);
                }
            }
        }
        mask
    }

    /// The arguments an impl is instantiated with: variable `base + p` for type parameter `p`, for a matched const
    /// parameter the const its header matched, and for an unmatched const parameter (`const_mask` bit set) a
    /// solver-local const inference variable `[ck::INFER, base + p, 1, 0]` so where-clauses can bind it.
    fn fresh_params(&mut self, np: u32, base: u32, pbind: &[u32], const_mask: u64) -> Vec<u32> {
        (0..np)
            .map(|p| match pbind.get(p as usize) {
                Some(&c) if c != UNSET && c & CONST_TAG != 0 => c,
                _ if p < 64 && (const_mask >> p) & 1 != 0 => {
                    CONST_TAG | self.tcx.intern_list(&[ck::INFER, base + p, 1, 0])
                }
                _ => self.tcx.infer(base + p, 0),
            })
            .collect()
    }

    pub(crate) fn has_local_var(&self, t: u32, ng: u32) -> bool {
        if t == UNSET || t == 0 {
            return false;
        }
        if t & CONST_TAG != 0 {
            return matches!(self.tcx.list(t & !CONST_TAG), [ck::INFER, v, 1, ..] if *v >= ng);
        }
        self.tcx.any_node(t, tf::HAS_INFER, &|tcx, x| {
            if matches!(tcx.as_infer(x), Some((v, _)) if v >= ng) {
                return true;
            }
            let e = tcx.ent(x);
            match e[0] {
                tk::ARRAY => matches!(tcx.list(e[2]), [ck::INFER, v, 1, ..] if *v >= ng),
                tk::ADT
                | tk::ALIAS_PROJ
                | tk::ALIAS_OPAQUE
                | tk::ALIAS_INHERENT
                | tk::ALIAS_FREE
                | tk::FN_DEF
                | tk::CLOSURE
                    if e[2] != 0 && e[2] != UNSET =>
                {
                    tcx.list(e[2]).iter().any(|&a| {
                        a & CONST_TAG != 0
                            && matches!(tcx.list(a & !CONST_TAG), [ck::INFER, v, 1, ..] if *v >= ng)
                    })
                }
                _ => false,
            }
        })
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

    fn init_cand(&mut self, g: u32) -> Result<CandWork, Answer> {
        let key = self.nodes[g as usize].key;
        let pg = key.0[1];
        let cand = Cand::unpack(key.0[2]);
        let tkey = self.nodes[pg as usize].key;
        let (tr, env) = (tkey.def(), tkey.0[2]);
        let mut goal_stack = [0u32; 8];
        let goal_heap: Vec<u32>;
        let goal: &[u32] = {
            let l = self.tcx.list(tkey.0[1]);
            if l.len() <= 8 {
                goal_stack[..l.len()].copy_from_slice(l);
                &goal_stack[..l.len()]
            } else {
                goal_heap = l.to_vec();
                &goal_heap
            }
        };
        let ng = self.max_var(goal);
        let mut w = CandWork {
            ng,
            np: 0,
            st: UState::new(0),
            obls: Vec::new(),
            done: DoneBits::new(0),
            last: OblLast::new(0),
            cand,
            env,
        };
        match cand.kind {
            CandKind::Impl => {
                let im = self.w.impls[cand.id as usize];
                let has_obls = self.impl_has_obls(im.def);
                let np = self.w.gen_total[im.def as usize];
                let mut ivar = Vec::new();
                let mut obls = Vec::new();
                // Single-unification pass: resolves unconditional impls (0 where-clauses, 0 deferred equalities, all
                // params bound) and failed header matches with zero heap allocations, and otherwise extracts `ivar` +
                // `obls` directly from the same `UState` without re-matching the impl header.
                let quick: Option<Answer> = super::unify::with_ustate(0, |st| {
                    if !self.match_impl_into(cand.id, goal, st) {
                        return Some(Answer::of(Status::No));
                    }
                    if !has_obls && st.deferred.is_empty() && !st.pbind.contains(&UNSET) {
                        let args = if st.pbind.is_empty() {
                            EMPTY_LIST
                        } else {
                            self.tcx.intern_args_list(&st.pbind)
                        };
                        let binds = self.header_binds(st, ng as usize);
                        return Some(Answer {
                            status: Status::Ok,
                            cand: CandKind::Impl,
                            rec: cand.id,
                            args,
                            binds,
                            flags: af::EVALUATED,
                            ..Default::default()
                        });
                    }
                    let const_mask = if (has_obls || !st.deferred.is_empty()) && st.pbind.contains(&UNSET) {
                        self.impl_const_param_mask(im.def, &st.deferred)
                    } else {
                        0
                    };
                    let mut fresh_stack = [0u32; 8];
                    let fresh_heap: Vec<u32>;
                    let fresh: &[u32] = if np <= 8 {
                        for p in 0..np as usize {
                            fresh_stack[p] = match st.pbind.get(p) {
                                Some(&c) if c != UNSET && c & CONST_TAG != 0 => c,
                                _ if p < 64 && (const_mask >> p) & 1 != 0 => {
                                    CONST_TAG | self.tcx.intern_list(&[ck::INFER, ng + p as u32, 1, 0])
                                }
                                _ => self.tcx.infer(ng + p as u32, 0),
                            };
                        }
                        &fresh_stack[..np as usize]
                    } else {
                        fresh_heap = self.fresh_params(np, ng, &st.pbind, const_mask);
                        &fresh_heap
                    };
                    let total_vars = (ng + np) as usize;
                    if total_vars > 0 {
                        ivar.resize(total_vars, UNSET);
                        let copy_n = st.ivar.len().min(ng as usize);
                        for k in 0..copy_n {
                            let v = st.ivar[k];
                            if v != UNSET {
                                ivar[k] = if st.is_pat(k) { self.tcx.subst(v, fresh) } else { v };
                            }
                        }
                        for p in 0..np as usize {
                            ivar[ng as usize + p] = st.pbind[p];
                        }
                    }
                    if has_obls {
                        obls = self.impl_obls(im.def, fresh);
                    }
                    for &(p, t, from_pat) in &st.deferred {
                        let l = if from_pat { self.tcx.subst(p, fresh) } else { p };
                        obls.push(Obl::Eq(l, t));
                    }
                    None
                });
                if let Some(ans) = quick {
                    return Err(ans);
                }
                w.np = np;
                w.st.ivar = ivar;
                w.obls = obls;
            }
            CandKind::Builtin => {
                if self.w.kind(tr) == concorde_resolve::consts::dk::TRAIT_ALIAS {
                    w.obls = self.trait_alias_obls(tr, goal);
                } else {
                    let lkind = self.w.lk(tr);
                    match self.builtin_cand(lkind, goal) {
                        Some(o) => w.obls = o,
                        None => return Err(Answer::of(Status::No)),
                    }
                }
                if ng > 0 {
                    w.st.ivar = vec![UNSET; ng as usize];
                }
            }
            CandKind::Auto => {
                match self.auto_cand(tr, goal[0]) {
                    Some(o) => w.obls = o,
                    None => return Err(Answer::of(Status::No)),
                }
                if ng > 0 {
                    w.st.ivar = vec![UNSET; ng as usize];
                }
            }
            CandKind::Env => {
                let Clause::Trait { args, .. } =
                    super::solver::env_clauses(self.table.envs, &self.envs, env)[cand.id as usize]
                else {
                    return Err(Answer { status: Status::Ok, cand: cand.kind, rec: cand.id, ..Default::default() });
                };
                let mut ivar = Vec::new();
                let matched = super::unify::with_ustate(0, |st| {
                    if !super::unify::unify_args(&self.tcx, self.tcx.list(args), goal, st, true) {
                        return false;
                    }
                    if ng > 0 {
                        ivar.resize(ng as usize, UNSET);
                        let copy_n = st.ivar.len().min(ng as usize);
                        ivar[..copy_n].copy_from_slice(&st.ivar[..copy_n]);
                    }
                    for &(p, t, _) in &st.deferred {
                        w.obls.push(Obl::Eq(p, t));
                    }
                    true
                });
                if !matched {
                    return Err(Answer::of(Status::No));
                }
                w.st.ivar = ivar;
            }
            _ => return Err(Answer { status: Status::Ok, cand: cand.kind, rec: cand.id, ..Default::default() }),
        }
        w.done = DoneBits::new(w.obls.len());
        w.last = OblLast::new(w.obls.len());
        Ok(w)
    }

    pub(crate) fn step_cand(&mut self, g: u32) -> Step {
        if self.nodes[g as usize].key.op() == op::SPEC {
            return self.step_spec(g);
        }
        match std::mem::replace(&mut self.nodes[g as usize].work, Work::None) {
            Work::Cand(mut w) => match self.run_cand(g, &mut w) {
                Some(a) => Step::Done(a),
                None => {
                    self.nodes[g as usize].work = Work::Cand(w);
                    Step::Wait
                }
            },
            _ => {
                let mut w = match self.init_cand(g) {
                    Ok(w) => w,
                    Err(a) => return Step::Done(a),
                };
                match self.run_cand(g, &mut w) {
                    Some(a) => Step::Done(a),
                    None => {
                        self.nodes[g as usize].work = Work::Cand(Box::new(w));
                        Step::Wait
                    }
                }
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
                if w.done.is_done(i) {
                    continue;
                }
                match self.obl_step(g, w, i) {
                    OblRes::Done => {
                        w.done.set_done(i);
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
            if w.done.all_done() {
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
        let vt = &w.st.ivar;
        let binds_l = if w.ng == 0 {
            0
        } else {
            let mut res_stack = [UNSET; 8];
            let mut res_heap: Vec<u32>;
            let resolved: &[u32] = if w.ng <= 8 {
                for k in 0..w.ng as usize {
                    let t = vt.get(k).copied().unwrap_or(UNSET);
                    res_stack[k] = if t == UNSET { UNSET } else { self.tcx.resolve(t, vt) };
                }
                &res_stack[..w.ng as usize]
            } else {
                res_heap = Vec::with_capacity(w.ng as usize);
                for k in 0..w.ng as usize {
                    let t = vt.get(k).copied().unwrap_or(UNSET);
                    res_heap.push(if t == UNSET { UNSET } else { self.tcx.resolve(t, vt) });
                }
                &res_heap
            };
            if !resolved.iter().any(|&r| self.has_local_var(r, w.ng)) {
                if resolved.iter().all(|&b| b == UNSET) { 0 } else { self.tcx.intern_args_list(resolved) }
            } else {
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
                if binds.iter().all(|&b| b == UNSET) { 0 } else { self.tcx.intern_args_list(&binds) }
            }
        };
        let mut args_stack = [UNSET; 8];
        let mut args_heap: Vec<u32>;
        let args: &[u32] = if w.np <= 8 {
            for p in 0..w.np as usize {
                let t = vt[w.ng as usize + p];
                let r = if t == UNSET { UNSET } else { self.tcx.resolve(t, vt) };
                args_stack[p] = if r == UNSET || self.has_local_var(r, w.ng) { UNSET } else { r };
            }
            &args_stack[..w.np as usize]
        } else {
            args_heap = Vec::with_capacity(w.np as usize);
            for p in 0..w.np as usize {
                let t = vt[w.ng as usize + p];
                let r = if t == UNSET { UNSET } else { self.tcx.resolve(t, vt) };
                args_heap.push(if r == UNSET || self.has_local_var(r, w.ng) { UNSET } else { r });
            }
            &args_heap
        };
        // Open impl params: ambiguous if goal has vars (docs/TYPES.md rule 700), else `Why::Unbound`.
        let has_unset = args.contains(&UNSET);
        let status = if status == Status::Ok && has_unset && w.ng > 0 { Status::Ambig } else { status };
        if status == Status::Ok && has_unset {
            return Answer::err(Why::Unbound);
        }
        let args_l = if args.is_empty() { EMPTY_LIST } else { self.tcx.intern_args_list(args) };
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
        let mut b_stack = [0u32; 8];
        let b_heap: Vec<u32>;
        let b: &[u32] = {
            let l = self.tcx.list(ans.binds);
            if l.len() <= 8 {
                b_stack[..l.len()].copy_from_slice(l);
                &b_stack[..l.len()]
            } else {
                b_heap = l.to_vec();
                &b_heap
            }
        };
        let ex = self.existential_classes(b, vars.len() as u32);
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
            if t == UNSET || k >= vars.len() || vars[k] & CONST_TAG != 0 {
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
        let (canon, vars) = self.tcx.canonicalize_one(t);
        let env = self.child_env(w.env, &[canon]);
        let key = Key([op::NORM << 24, canon, env, 0]);
        match self.child(g, key, w.last.slot_mut(i, 1))? {
            (_, a) if matches!(a.status, Status::Ok | Status::Rigid) => Some(self.tcx.uncanon(a.term, &vars)),
            _ => Some(t),
        }
    }

    /// Whether `a` is an unnormalized rigid projection (no inference variable, survived `NORM`) and `b` a type of
    /// another non-alias head (or an integer/float class var, which can only bind to primitive numbers).
    fn rigid_against_other(&self, a: u32, b: u32) -> bool {
        if a == UNSET || b == UNSET || a == 0 || b == 0 || (a | b) & CONST_TAG != 0 {
            return false;
        }
        self.tcx.kind(a) == tk::ALIAS_PROJ
            && self.tcx.flags(a) & tf::HAS_INFER == 0
            && (!matches!(
                self.tcx.kind(b),
                tk::ALIAS_PROJ | tk::ALIAS_OPAQUE | tk::ALIAS_INHERENT | tk::ALIAS_FREE | tk::INFER | tk::ERROR
            ) || matches!(self.tcx.as_infer(b), Some((_, 1 | 2))))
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
        let (trait_def, proj_pair, eq_pair) = match &w.obls[i] {
            Obl::Trait { def, .. } => (Some(*def), None, None),
            &Obl::Proj { alias, term } => (None, Some((alias, term)), None),
            &Obl::Eq(l, r) => (None, None, Some((l, r))),
        };
        if let Some(def) = trait_def {
            let mut elems_stack = [0u32; 8];
            let mut elems_heap: Vec<u32>;
            let elems: &mut [u32] = {
                let Obl::Trait { args, .. } = &w.obls[i] else { unreachable!() };
                let args = args.as_slice();
                if args.len() <= 8 {
                    for (j, &a) in args.iter().enumerate() {
                        elems_stack[j] = self.tcx.resolve(a, &w.st.ivar);
                    }
                    &mut elems_stack[..args.len()]
                } else {
                    elems_heap = args.iter().map(|&a| self.tcx.resolve(a, &w.st.ivar)).collect();
                    &mut elems_heap
                }
            };
            // Only a general inference variable (`class == 0`) is stuck; integer / float class variables
            // (`{integer}`, `{float}`) evaluate against the primitive impls (matching `step_trait`), so
            // e.g. `{integer}: core::error::Error` rejects with `Status::No` instead of staying `Ambig`.
            if matches!(self.tcx.as_infer(elems[0]), Some((_, 0))) {
                return OblRes::Stuck;
            }
            // `<char as Pattern>::Searcher: DoubleEndedSearcher` (an impl's associated-type bound) is about
            // `CharSearcher`.
            if self.norm_all_in_obl(g, w, i, elems).is_none() {
                return OblRes::Wait;
            }
            // A projection that cannot normalize yet (`<?B as ToOwned>::Owned: Default`) is undecided, as rustc's
            // ambiguous projection, not false.
            if matches!(self.tcx.as_infer(elems[0]), Some((_, 0))) || self.open_alias(elems[0]) {
                return OblRes::Stuck;
            }
            let vars = self.tcx.canonicalize_in_place_small(elems);
            let list = self.tcx.intern_args_list(elems);
            let env = self.child_env(w.env, elems);
            let key = Key([op::EVAL << 24 | def & 0xFF_FFFF, list, env, 0]);
            return match self.child(g, key, w.last.slot_mut(i, 0)) {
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
            };
        }
        if let Some((alias, term)) = proj_pair {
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
            if let Some((_, cls)) = self.tcx.as_infer(elems[0]) {
                // Float class variable (`{float}`): probe the two stable float primitives (`f32`, `f64`) when the
                // projection's other args and target `term` are concrete (`bevy_math` `Vec<{float}>: TryStableInterpolate`
                // via `impl<V: NormedVectorSpace<Scalar = f32>> StableInterpolate for V`!).
                if cls == 2 {
                    let orig_self = elems[0];
                    let mut want = [self.resolved(w, term)];
                    if self.norm_all_in_obl(g, w, i, &mut elems[1..]).is_none()
                        || self.norm_all_in_obl(g, w, i, &mut want).is_none()
                    {
                        return OblRes::Wait;
                    }
                    let want = want[0];
                    if self.tcx.arg_flags(want) & (tf::HAS_INFER | tf::HAS_PROJ) == 0
                        && elems[1..].iter().all(|&x| self.tcx.arg_flags(x) & (tf::HAS_INFER | tf::HAS_PROJ) == 0)
                    {
                        let f32_ty = crate::consts::ty::FLOAT0 + 1;
                        let f64_ty = crate::consts::ty::FLOAT0 + 2;
                        elems[0] = f32_ty;
                        let l32 = self.tcx.intern_args_list(elems);
                        let env32 = self.child_env(w.env, elems);
                        let k32 = Key([op::PROJ << 24 | e[1] & 0xFF_FFFF, l32, env32, 0]);
                        elems[0] = f64_ty;
                        let l64 = self.tcx.intern_args_list(elems);
                        let env64 = self.child_env(w.env, elems);
                        let k64 = Key([op::PROJ << 24 | e[1] & 0xFF_FFFF, l64, env64, 0]);
                        let r32 = self.child(g, k32, w.last.slot_mut(i, 0));
                        let r64 = self.child(g, k64, w.last.slot_mut(i, 1));
                        let (Some((_, a32)), Some((_, a64))) = (r32, r64) else {
                            return OblRes::Wait;
                        };
                        let check = |a: Answer| -> Option<bool> {
                            match a.status {
                                Status::Ok | Status::Rigid => {
                                    if a.term == UNSET
                                        || a.term == 0
                                        || self.tcx.arg_flags(a.term) & tf::HAS_INFER != 0
                                    {
                                        None
                                    } else {
                                        Some(a.term == want)
                                    }
                                }
                                Status::No | Status::Err => Some(false),
                                Status::Ambig | Status::None => None,
                            }
                        };
                        return match (check(a32), check(a64)) {
                            (Some(true), Some(false)) => {
                                if unify_tgt(&self.tcx, orig_self, f32_ty, &mut w.st) {
                                    OblRes::Done
                                } else {
                                    OblRes::Fail(Answer::of(Status::No))
                                }
                            }
                            (Some(false), Some(true)) => {
                                if unify_tgt(&self.tcx, orig_self, f64_ty, &mut w.st) {
                                    OblRes::Done
                                } else {
                                    OblRes::Fail(Answer::of(Status::No))
                                }
                            }
                            (Some(false), Some(false)) => OblRes::Fail(Answer::of(Status::No)),
                            _ => OblRes::Stuck,
                        };
                    }
                }
                return OblRes::Stuck;
            }
            // The projection's own arguments and the term are normalized too: `<<Map<I, F> as Iterator>::Item
            // as IntoIterator>::Item == <<U as IntoIterator>::IntoIter as Iterator>::Item` holds through
            // `<U as IntoIterator>::Item` on both sides.
            let want = self.resolved(w, term);
            let mut want = [want];
            if self.norm_all_in_obl(g, w, i, elems).is_none()
                || self.norm_all_in_obl(g, w, i, &mut want).is_none()
            {
                return OblRes::Wait;
            }
            if self.tcx.as_infer(elems[0]).is_some() || self.open_alias(elems[0]) {
                return OblRes::Stuck;
            }
            let vars = self.tcx.canonicalize_in_place_small(elems);
            let list = self.tcx.intern_args_list(elems);
            let env = self.child_env(w.env, elems);
            let key = Key([op::PROJ << 24 | e[1] & 0xFF_FFFF, list, env, 0]);
            return match self.child(g, key, w.last.slot_mut(i, 0)) {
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
            };
        }
        let (l, r) = eq_pair.unwrap();
        let mut side = [l, r];
        let mut ambig = false;
        for s in 0..2 {
            side[s] = self.resolved(w, side[s]);
            if side[s] & CONST_TAG == 0 && self.tcx.flags(side[s]) & tf::HAS_PROJ != 0 {
                let (canon, vars) = self.tcx.canonicalize_one(side[s]);
                let env = self.child_env(w.env, &[canon]);
                let key = Key([op::NORM << 24, canon, env, 0]);
                match self.child(g, key, w.last.slot_mut(i, s)) {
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
        let mut stuck_class_proj = false;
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
                w.done.push_false();
                w.last.push_empty();
                continue;
            }
            if self.rigid_against_other(x, y) || self.rigid_against_other(y, x) {
                return OblRes::Fail(Answer::of(Status::No));
            }
            if (self.open_alias(x) && matches!(self.tcx.as_infer(y), Some((_, 1 | 2))))
                || (self.open_alias(y) && matches!(self.tcx.as_infer(x), Some((_, 1 | 2))))
            {
                stuck_class_proj = true;
            }
        }
        if stuck_class_proj { OblRes::Stuck } else { OblRes::Done }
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
                let const_mask = if st.pbind.contains(&UNSET) {
                    self.impl_const_param_mask(b.def, &st.deferred)
                } else {
                    0
                };
                let fresh = self.fresh_params(np, 0, &st.pbind, const_mask);
                st.ivar = st.pbind.clone();
                let obls = self.impl_obls(b.def, &fresh);
                let env = self.env_of_def(a.def);
                let n = obls.len();
                Box::new(CandWork {
                    ng: 0,
                    np,
                    st,
                    obls,
                    done: DoneBits::new(n),
                    last: OblLast::new(n),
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

    #[test]
    fn tower_map_future_projects_bound_assoc_ty_while_other_impl_params_wait_on_infer() {
        // Reproduces `tower::util::BoxCloneSyncService::new` (`let inner = inner.map_future(|f| Box::pin(f) as _);
        // BoxCloneSyncService(Box::new(inner))`) -> `boxed_clone_sync::{impl#3}::clone_box`:
        // `impl<R, S, F, T, E, Fut> Service<R> for MapFuture<S, F>` binds `Fut = ?0` from `F: FnMut(S::Future) -> Fut`
        // while `T` and `E` wait on `?0: Future<Output = Result<T, E>>`. Projecting `<MapFuture<S, F> as Service<R>>::Future`
        // must succeed with `?0` so `Unsize` unifies `?0 = Pin<Box<dyn Future<Output = Result<Resp, Err>>>>` and breaks
        // the cycle, while `<MapFuture<S, F> as Service<R>>::Response` (which depends on unbound `T`) stays `Ambig`.
        use super::super::consts::lk;
        use super::super::world::NS_TYPE;

        let mut tcx = tcx();
        // Def IDs:
        // 0: mod
        // 1: FnOnce<Args>, 2: FnOnce::Output
        // 3: FnMut<Args>
        // 4: Future, 5: Future::Output
        // 6: Deref, 7: Deref::Target
        // 8: DerefMut
        // 9: From<T>
        // 10: Service<R>, 11: Service::Response, 12: Service::Error, 13: Service::Future
        // 14: CloneService<R>: Service<R>
        // 15: Result<T, E>, 16: Box<T>, 17: Pin<P>, 18: MapFuture<S, F>
        // 19: MySvc, 20: ReadyFut, 21: Req, 22: Resp, 23: ErrTy
        // 24: impl<T> From<T> for T
        // 25: impl<T> Deref for Box<T>, 26: assoc Target = T
        // 27: impl<T> DerefMut for Box<T>
        // 28: impl<P> Future for Pin<P>, 29: assoc Output = <<P as Deref>::Target as Future>::Output
        // 30: impl Service<Req> for MySvc, 31: Response = Resp, 32: Error = ErrTy, 33: Future = ReadyFut
        // 34: impl<R, S, F, T, E, Fut> Service<R> for MapFuture<S, F>, 35: Response = T, 36: Error = E, 37: Future = Fut
        // 38: closure def
        let p0 = tcx.mk(tk::PARAM, 0, 1);
        let p1 = tcx.mk(tk::PARAM, 1, 2);
        let p2 = tcx.mk(tk::PARAM, 2, 3);
        let p3 = tcx.mk(tk::PARAM, 3, 4);
        let p4 = tcx.mk(tk::PARAM, 4, 5);
        let p5 = tcx.mk(tk::PARAM, 5, 6);

        let my_svc = tcx.adt(19, &[]);
        let ready_fut = tcx.adt(20, &[]);
        let req_ty = tcx.adt(21, &[]);
        let resp_ty = tcx.adt(22, &[]);
        let err_ty = tcx.adt(23, &[]);

        let box_p0 = tcx.adt(16, &[p0]);
        let pin_p0 = tcx.adt(17, &[p0]);
        let map_fut_s_f = tcx.adt(18, &[p1, p2]);
        let res_t_e = tcx.adt(15, &[p3, p4]);
        let res_resp_err = tcx.adt(15, &[resp_ty, err_ty]);

        let p0_deref_target = tcx.alias(7, &[p0]);
        let pin_fut_out = tcx.alias(5, &[p0_deref_target]);
        let s_svc_fut = tcx.alias(13, &[p1, p0]);
        let s_svc_err = tcx.alias(12, &[p1, p0]);
        let s_svc_fut_tup = tcx.tuple(&[s_svc_fut]);
        let f_fn_out = tcx.alias(2, &[p2, s_svc_fut_tup]);
        let fut_out = tcx.alias(5, &[p5]);

        let tref_from = tcx.intern_list(&[p0, p0]);
        let tref_deref_box = tcx.intern_list(&[box_p0]);
        let tref_deref_mut_box = tcx.intern_list(&[box_p0]);
        let tref_fut_pin = tcx.intern_list(&[pin_p0]);
        let pred_pin_deref_mut = tcx.intern_list(&[p0]);
        let pred_pin_target_fut = tcx.intern_list(&[p0_deref_target]);
        let tref_svc_mysvc = tcx.intern_list(&[my_svc, req_ty]);
        let tref_svc_map = tcx.intern_list(&[map_fut_s_f, p0]);
        let pred_s_svc = tcx.intern_list(&[p1, p0]);
        let pred_f_fnmut = tcx.intern_list(&[p2, s_svc_fut_tup]);
        let pred_e_from = tcx.intern_list(&[p4, s_svc_err]);
        let pred_fut_fut = tcx.intern_list(&[p5]);
        let super_clone_svc = tcx.intern_list(&[p0, p1]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),       // 0
                (dk::TRAIT, 0, 1),        // 1: FnOnce
                (dk::ASSOC_TY, 1, 2),     // 2: FnOnce::Output
                (dk::TRAIT, 0, 3),        // 3: FnMut
                (dk::TRAIT, 0, 4),        // 4: Future
                (dk::ASSOC_TY, 4, 5),     // 5: Future::Output
                (dk::TRAIT, 0, 6),        // 6: Deref
                (dk::ASSOC_TY, 6, 7),     // 7: Deref::Target
                (dk::TRAIT, 0, 8),        // 8: DerefMut
                (dk::TRAIT, 0, 9),        // 9: From
                (dk::TRAIT, 0, 10),       // 10: Service
                (dk::ASSOC_TY, 10, 11),   // 11: Service::Response
                (dk::ASSOC_TY, 10, 12),   // 12: Service::Error
                (dk::ASSOC_TY, 10, 13),   // 13: Service::Future
                (dk::TRAIT, 0, 14),       // 14: CloneService
                (dk::ENUM, 0, 15),        // 15: Result
                (dk::STRUCT, 0, 16),      // 16: Box
                (dk::STRUCT, 0, 17),      // 17: Pin
                (dk::STRUCT, 0, 18),      // 18: MapFuture
                (dk::STRUCT, 0, 19),      // 19: MySvc
                (dk::STRUCT, 0, 20),      // 20: ReadyFut
                (dk::STRUCT, 0, 21),      // 21: Req
                (dk::STRUCT, 0, 22),      // 22: Resp
                (dk::STRUCT, 0, 23),      // 23: ErrTy
                (dk::IMPL, 0, 24),        // 24: impl From<T> for T
                (dk::IMPL, 0, 25),        // 25: impl Deref for Box<T>
                (dk::ASSOC_TY, 25, 7),    // 26: Box::Target
                (dk::IMPL, 0, 27),        // 27: impl DerefMut for Box<T>
                (dk::IMPL, 0, 28),        // 28: impl Future for Pin<P>
                (dk::ASSOC_TY, 28, 5),    // 29: Pin::Output
                (dk::IMPL, 0, 30),        // 30: impl Service<Req> for MySvc
                (dk::ASSOC_TY, 30, 11),   // 31: MySvc::Response
                (dk::ASSOC_TY, 30, 12),   // 32: MySvc::Error
                (dk::ASSOC_TY, 30, 13),   // 33: MySvc::Future
                (dk::IMPL, 0, 34),        // 34: impl Service<R> for MapFuture<S, F>
                (dk::ASSOC_TY, 34, 11),   // 35: MapFuture::Response
                (dk::ASSOC_TY, 34, 12),   // 36: MapFuture::Error
                (dk::ASSOC_TY, 34, 13),   // 37: MapFuture::Future
                (dk::STRUCT, 0, 38),      // 38: closure def
            ],
            &[
                0, 2, 2, 2, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 1, 1, 2, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0,
                6, 6, 6, 6, 0,
            ],
        );
        wb.lang(1, lk::FN_ONCE);
        wb.lang(2, lk::FN_ONCE_OUTPUT);
        wb.lang(3, lk::FN_MUT);
        wb.lang(4, lk::FUTURE);
        wb.lang(5, lk::FUTURE_OUTPUT);
        wb.pred(14, pk::TRAIT, pk::TAG_SUPER, super_clone_svc, 10);

        wb.imp(imp(&tcx, 24, 9, p0, tref_from, 0));
        wb.imp(imp(&tcx, 25, 6, box_p0, tref_deref_box, 0));
        wb.w.assoc.insert((25, NS_TYPE | 7), 26);
        wb.w.ty_of[26] = p0;
        wb.imp(imp(&tcx, 27, 8, box_p0, tref_deref_mut_box, 0));
        wb.imp(imp(&tcx, 28, 4, pin_p0, tref_fut_pin, 0));
        wb.pred(28, pk::TRAIT, pk::TAG_PRED, pred_pin_deref_mut, 8);
        wb.pred(28, pk::TRAIT, pk::TAG_PRED, pred_pin_target_fut, 4);
        wb.w.assoc.insert((28, NS_TYPE | 5), 29);
        wb.w.ty_of[29] = pin_fut_out;
        wb.imp(imp(&tcx, 30, 10, my_svc, tref_svc_mysvc, 0));
        wb.w.assoc.insert((30, NS_TYPE | 11), 31);
        wb.w.assoc.insert((30, NS_TYPE | 12), 32);
        wb.w.assoc.insert((30, NS_TYPE | 13), 33);
        wb.w.ty_of[31] = resp_ty;
        wb.w.ty_of[32] = err_ty;
        wb.w.ty_of[33] = ready_fut;
        wb.imp(imp(&tcx, 34, 10, map_fut_s_f, tref_svc_map, 0));
        wb.pred(34, pk::TRAIT, pk::TAG_PRED, pred_s_svc, 10);
        wb.pred(34, pk::TRAIT, pk::TAG_PRED, pred_f_fnmut, 3);
        wb.pred(34, pk::PROJ, pk::TAG_PRED, f_fn_out, p5);
        wb.pred(34, pk::TRAIT, pk::TAG_PRED, pred_e_from, 9);
        wb.pred(34, pk::TRAIT, pk::TAG_PRED, pred_fut_fut, 4);
        wb.pred(34, pk::PROJ, pk::TAG_PRED, fut_out, res_t_e);
        wb.w.assoc.insert((34, NS_TYPE | 11), 35);
        wb.w.assoc.insert((34, NS_TYPE | 12), 36);
        wb.w.assoc.insert((34, NS_TYPE | 13), 37);
        wb.w.ty_of[35] = p3;
        wb.w.ty_of[36] = p4;
        wb.w.ty_of[37] = p5;

        let w = wb.build();
        let mut s = Solver::new(&w, tcx);

        // Closure `|f| Box::pin(f) as _`: open return infer var `?7`!
        let cast_v = s.tcx.infer(7, 0);
        let mysvc_fut_alias = s.tcx.alias(13, &[my_svc, req_ty]);
        let open_fnptr_l = s.tcx.intern_list(&[0, mysvc_fut_alias, cast_v]);
        let open_fnptr = s.tcx.mk(tk::FN_PTR, open_fnptr_l, 0);
        let open_closure = s.tcx.mk_list_ty(tk::CLOSURE, 38, &[ty::INT0, open_fnptr, ty::UNIT]);
        let mf_open = s.tcx.adt(18, &[my_svc, open_closure]);

        // 1. `<MapFuture<MySvc, Closure(-> ?7)> as Service<Req>>::Future` MUST project to `?7` (`Status::Ok`),
        //    breaking the `BoxCloneSyncService::new` cycle!
        let sol_fut = s.project(13, &[mf_open, req_ty], 0);
        assert_eq!(sol_fut.ans.status, Status::Ok, "bound assoc Future must project even when T/E are UNSET");
        assert_eq!(s.term(&sol_fut), cast_v, "Future projection must resolve to the closure return var ?7");

        // 2. `<MapFuture<MySvc, Closure(-> ?7)> as Service<Req>>::Response` depends on unbound `T` -> must stay `Ambig`.
        let sol_resp = s.project(11, &[mf_open, req_ty], 0);
        assert_eq!(sol_resp.ans.status, Status::Ambig, "unbound assoc Response must stay Ambig");

        // 3. Once `?7` unifies with `Pin<Box<dyn Future<Output = Result<Resp, ErrTy>>>>`, normalizing
        //    `Box<dyn CloneService<Req, Response = T::Response, Error = T::Error, Future = T::Future>>` succeeds!
        let dyn_fut_l = s.tcx.intern_list(&[4, 0, 0, 1, 5, res_resp_err]);
        let dyn_fut = s.tcx.mk(tk::DYN, dyn_fut_l, 0);
        let box_dyn_fut = s.tcx.adt(16, &[dyn_fut]);
        let box_fut = s.tcx.adt(17, &[box_dyn_fut]);
        let closed_fnptr_l = s.tcx.intern_list(&[0, mysvc_fut_alias, box_fut]);
        let closed_fnptr = s.tcx.mk(tk::FN_PTR, closed_fnptr_l, 0);
        let closed_closure = s.tcx.mk_list_ty(tk::CLOSURE, 38, &[ty::INT0, closed_fnptr, ty::UNIT]);
        let mf_closed = s.tcx.adt(18, &[my_svc, closed_closure]);

        let p_resp = s.tcx.alias(11, &[mf_closed, req_ty]);
        let p_err = s.tcx.alias(12, &[mf_closed, req_ty]);
        let p_fut = s.tcx.alias(13, &[mf_closed, req_ty]);
        let raw_dyn_l = s.tcx.intern_list(&[14, 0, 1, req_ty, 3, 11, p_resp, 12, p_err, 13, p_fut]);
        let raw_dyn = s.tcx.mk(tk::DYN, raw_dyn_l, 0);
        let raw_box_dyn = s.tcx.adt(16, &[raw_dyn]);
        let want_dyn_l = s.tcx.intern_list(&[14, 0, 1, req_ty, 3, 11, resp_ty, 12, err_ty, 13, box_fut]);
        let want_dyn = s.tcx.mk(tk::DYN, want_dyn_l, 0);
        let want_box_dyn = s.tcx.adt(16, &[want_dyn]);

        let sol_norm = s.normalize(raw_box_dyn, 0);
        assert_eq!(sol_norm.ans.status, Status::Ok);
        assert_eq!(s.term(&sol_norm), want_box_dyn);

        // 4. Generic `BoxCloneSyncService::new<S>` param-env check (`S: Service<T, Response = U, Error = E>`,
        //    `S::Future` rigid): `<MapFuture<S, Closure(-> ?9)> as Service<T>>::Future` must STILL project to `?9`,
        //    and once `?9` binds to `Pin<Box<dyn Future<Output = Result<U, E>>>>`, `Response` & `Error` resolve to `U`/`E`!
        let gp_t = s.tcx.mk(tk::PARAM, 0, 100);
        let gp_u = s.tcx.mk(tk::PARAM, 1, 101);
        let gp_e = s.tcx.mk(tk::PARAM, 2, 102);
        let gp_s = s.tcx.mk(tk::PARAM, 3, 103);
        let s_t_args = s.tcx.intern_list(&[gp_s, gp_t]);
        let env_clauses = vec![
            super::super::goal::Clause::Trait { trait_def: 10, args: s_t_args },
            super::super::goal::Clause::Proj { item: 11, args: s_t_args, term: gp_u },
            super::super::goal::Clause::Proj { item: 12, args: s_t_args, term: gp_e },
        ];
        let env_new = s.add_env(env_clauses);

        let cast_gen = s.tcx.infer(9, 0);
        let gs_fut_alias = s.tcx.alias(13, &[gp_s, gp_t]);
        let gen_open_fnptr_l = s.tcx.intern_list(&[0, gs_fut_alias, cast_gen]);
        let gen_open_fnptr = s.tcx.mk(tk::FN_PTR, gen_open_fnptr_l, 0);
        let gen_open_cl = s.tcx.mk_list_ty(tk::CLOSURE, 38, &[ty::INT0, gen_open_fnptr, ty::UNIT]);
        let gen_mf_open = s.tcx.adt(18, &[gp_s, gen_open_cl]);
        let sol_gen_fut = s.project(13, &[gen_mf_open, gp_t], env_new);
        assert_eq!(sol_gen_fut.ans.status, Status::Ok);
        assert_eq!(s.term(&sol_gen_fut), cast_gen);

        let res_u_e = s.tcx.adt(15, &[gp_u, gp_e]);
        let dyn_fut_ue_l = s.tcx.intern_list(&[4, 0, 0, 1, 5, res_u_e]);
        let dyn_fut_ue = s.tcx.mk(tk::DYN, dyn_fut_ue_l, 0);
        let box_dyn_ue = s.tcx.adt(16, &[dyn_fut_ue]);
        let box_fut_ue = s.tcx.adt(17, &[box_dyn_ue]);
        let gen_cl_fnptr_l = s.tcx.intern_list(&[0, gs_fut_alias, box_fut_ue]);
        let gen_cl_fnptr = s.tcx.mk(tk::FN_PTR, gen_cl_fnptr_l, 0);
        let gen_cl = s.tcx.mk_list_ty(tk::CLOSURE, 38, &[ty::INT0, gen_cl_fnptr, ty::UNIT]);
        let gen_mf_closed = s.tcx.adt(18, &[gp_s, gen_cl]);
        let sol_gen_resp = s.project(11, &[gen_mf_closed, gp_t], env_new);
        assert_eq!(sol_gen_resp.ans.status, Status::Ok);
        assert_eq!(s.term(&sol_gen_resp), gp_u);
        let sol_gen_err = s.project(12, &[gen_mf_closed, gp_t], env_new);
        assert_eq!(sol_gen_err.ans.status, Status::Ok);
        assert_eq!(s.term(&sol_gen_err), gp_e);
    }

    /// Wave 74 (`smallvec` `From<&[A::Item]>` / `From<Vec<A::Item>>` / `FromIterator<A::Item>`):
    /// An integer class variable (`{integer}`) matched against an unnormalized projection (`A::Item`) in an impl
    /// header must defer normalization instead of immediately failing `class_ok`, then bind `{integer} = u32` once
    /// `<[u32; 2] as Array>::Item` normalizes to `u32` (and cleanly reject when it normalizes to `bool`!).
    #[test]
    fn class_var_matches_impl_header_projection_and_normalizes() {
        let mut tcx = tcx();
        let u32_ty = ty::UINT0 + 2;
        let bool_ty = ty::BOOL;
        let c2 = tcx.intern_list(&[ck::VALUE, ty::UINT0 + 5, 2, 0]);
        let p0 = tcx.mk(tk::PARAM, 0, 1);

        // Defs: 0=mod, 1=trait Array, 2=assoc Array::Item (name=2), 3=trait From<T>, 4=struct SmallVec<A>,
        //       5=impl<T> Array for [T; 2], 6=impl<A: Array> From<&[A::Item]> for SmallVec<A>,
        //       7=impl Array::Item for [T; 2]
        let arr_p0_2 = tcx.mk(tk::ARRAY, p0, c2);
        let arr_u32_2 = tcx.mk(tk::ARRAY, u32_ty, c2);
        let arr_bool_2 = tcx.mk(tk::ARRAY, bool_ty, c2);
        let sv_a = tcx.adt(4, &[p0]);
        let sv_u32 = tcx.adt(4, &[arr_u32_2]);
        let sv_bool = tcx.adt(4, &[arr_bool_2]);
        let a_item = tcx.alias(2, &[p0]);
        let slice_a_item = tcx.mk(tk::SLICE, a_item, 0);
        let ref_slice_a_item = tcx.mk(tk::REF, slice_a_item, 0);

        let tref_arr_impl = tcx.intern_list(&[arr_p0_2]);
        let tref_from_impl = tcx.intern_list(&[sv_a, ref_slice_a_item]);
        let pred_a_array = tcx.intern_list(&[p0]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),
                (dk::ASSOC_TY, 1, 2),
                (dk::TRAIT, 0, 3),
                (dk::STRUCT, 0, 4),
                (dk::IMPL, 0, 5),
                (dk::IMPL, 0, 6),
                (dk::ASSOC_TY, 5, 2),
            ],
            &[0, 1, 1, 2, 1, 1, 1, 1],
        );
        wb.imp(imp(&tcx, 5, 1, arr_p0_2, tref_arr_impl, 0));
        wb.w.assoc.insert((5, concorde_resolve::consts::NS_TYPE | 2), 7);
        wb.w.ty_of[7] = p0;
        wb.pred(6, pk::TRAIT, pk::TAG_PRED, pred_a_array, 1);
        wb.imp(imp(&tcx, 6, 3, sv_a, tref_from_impl, 0));
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        let int_var = s.tcx.infer(7, 1);
        let slice_int = s.tcx.mk(tk::SLICE, int_var, 0);
        let ref_slice_int = s.tcx.mk(tk::REF, slice_int, 0);

        // `SmallVec<[u32; 2]>: From<&[{integer}]>` -> Ok, binding `?7 = u32`!
        let sol_ok = s.eval(3, &[sv_u32, ref_slice_int], 0);
        assert_eq!(sol_ok.ans.status, Status::Ok);
        assert_eq!(s.bindings(&sol_ok), vec![(7, u32_ty)]);

        // `SmallVec<[bool; 2]>: From<&[{integer}]>` -> No (`bool` fails integer `class_ok`)!
        let sol_no = s.eval(3, &[sv_bool, ref_slice_int], 0);
        assert_eq!(sol_no.ans.status, Status::No);
    }

    /// Wave 74 (`anyhow!({ 0 })` autoref specialization):
    /// A nested trait obligation `{integer}: StdError` inside `CANDEVAL` (e.g. `TraitKind` -> `Into<Error>` ->
    /// `Error: From<{integer}>` -> `{integer}: StdError`) must evaluate against integer primitive impls and return
    /// `Status::No` (not `OblRes::Stuck` -> `Status::Ambig`) when no integer primitive implements `StdError`!
    #[test]
    fn class_var_nested_trait_obl_rejects_unsatisfied_error_bound() {
        let mut tcx = tcx();
        let p0 = tcx.mk(tk::PARAM, 0, 1);
        let ref_p0 = tcx.mk(tk::REF, p0, 0);

        // Defs: 0=mod, 1=trait StdError, 2=trait TraitKind, 3=impl<E: StdError> TraitKind for E,
        //       4=impl<T: StdError> StdError for &T
        let tref_tk = tcx.intern_list(&[p0]);
        let tref_ref_err = tcx.intern_list(&[ref_p0]);
        let pred_p0_err = tcx.intern_list(&[p0]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 0),
                (dk::TRAIT, 0, 0),
                (dk::IMPL, 0, 0),
                (dk::IMPL, 0, 0),
            ],
            &[0, 1, 1, 1, 1],
        );
        wb.pred(3, pk::TRAIT, pk::TAG_PRED, pred_p0_err, 1);
        wb.imp(imp(&tcx, 3, 2, p0, tref_tk, 0));
        wb.pred(4, pk::TRAIT, pk::TAG_PRED, pred_p0_err, 1);
        wb.imp(imp(&tcx, 4, 1, ref_p0, tref_ref_err, 0));
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        let int_var = s.tcx.infer(0, 1);
        let ref_int = s.tcx.mk(tk::REF, int_var, 0);

        assert_eq!(s.eval(2, &[int_var], 0).ans.status, Status::No);
        assert_eq!(s.eval(2, &[ref_int], 0).ans.status, Status::No);
    }

    #[test]
    fn done_bits_and_obl_last_handle_inline_and_spill_boundaries() {
        let mut d0 = DoneBits::new(0);
        assert!(d0.all_done());
        d0.push_false();
        assert!(!d0.all_done());
        d0.set_done(0);
        assert!(d0.all_done());

        let mut d64 = DoneBits::new(64);
        assert!(d64.hi.is_empty());
        for i in 0..64 {
            assert!(!d64.is_done(i));
            d64.set_done(i);
            assert!(d64.is_done(i));
        }
        assert!(d64.all_done());
        d64.push_false();
        assert!(!d64.all_done());
        assert!(!d64.is_done(64));
        d64.set_done(64);
        assert!(d64.all_done());

        let mut last = OblLast::new(4);
        assert!(matches!(last, OblLast::Inline(_, 4)));
        let k0 = Key([1, 2, 3, 4]);
        let k4 = Key([5, 6, 7, 8]);
        *last.slot_mut(0, 1) = Some(k0);
        last.push_empty();
        assert!(matches!(last, OblLast::Heap(_)));
        assert_eq!(*last.slot_mut(0, 1), Some(k0));
        *last.slot_mut(4, 0) = Some(k4);
        assert_eq!(*last.slot_mut(4, 0), Some(k4));
    }

    /// Wave 123 (`#3459` `bevy_math-0.20.1` `Vec<{float}>: TryStableInterpolate` via `NormedVectorSpace<Scalar = f32>`):
    /// A `{float}` class variable constrained by a projection equality `<{float} as VectorSpace>::Scalar == f32`
    /// where `f32` projects to `f32` and `f64` projects to `f64` must disambiguate `{float} = f32` instead of
    /// staying `Ambig` and falling back to `f64`!
    #[test]
    fn float_class_var_proj_equality_disambiguates_f32_vs_f64() {
        let mut tcx = tcx();
        let f32_ty = ty::FLOAT0 + 1;
        let f64_ty = ty::FLOAT0 + 2;
        let u8_ty = ty::UINT0;
        let p0 = tcx.mk(tk::PARAM, 0, 1);
        let p1 = tcx.mk(tk::PARAM, 1, 2);

        // Defs:
        // 0: mod
        // 1: trait VS { type Scalar; } (2: VS::Scalar)
        // 3: trait NVS: VS {}
        // 4: trait SI {}
        // 5: trait TSI { type Error; } (6: TSI::Error)
        // 7: struct Vec<T>
        // 8: struct Infallible
        // 9: struct VecErr<E>
        // 10: impl VS for f32 (11: type Scalar = f32)
        // 12: impl VS for f64 (13: type Scalar = f64)
        // 14: impl NVS for f32
        // 15: impl NVS for f64
        // 16: impl<V: NVS + <V as VS>::Scalar == f32> SI for V
        // 17: impl<T: SI> TSI for T (18: type Error = Infallible)
        // 19: impl<E, T: TSI + <T as TSI>::Error == E> TSI for Vec<T> (20: type Error = VecErr<E>)
        // 21: trait SameScalar {} (both f32 and f64 project to f32 -> stays Ambig!)
        // 22: impl<V: NVS + <V as VS>::Scalar == u8> BadSI for V (neither matches -> Status::No!)
        let vec_p1 = tcx.adt(7, &[p1]);
        let inf_ty = tcx.adt(8, &[]);
        let vec_err_p0 = tcx.adt(9, &[p0]);
        let vec_err_inf = tcx.adt(9, &[inf_ty]);

        let tr_f32 = tcx.intern_list(&[f32_ty]);
        let tr_f64 = tcx.intern_list(&[f64_ty]);
        let tr_p0 = tcx.intern_list(&[p0]);
        let tr_p1 = tcx.intern_list(&[p1]);
        let tr_vec_p1 = tcx.intern_list(&[vec_p1]);

        let vs_scalar_p0 = tcx.alias(2, &[p0]);
        let tsi_err_p1 = tcx.alias(6, &[p1]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),    // 1: VS
                (dk::ASSOC_TY, 1, 2), // 2: VS::Scalar
                (dk::TRAIT, 0, 3),    // 3: NVS
                (dk::TRAIT, 0, 4),    // 4: SI
                (dk::TRAIT, 0, 5),    // 5: TSI
                (dk::ASSOC_TY, 5, 6), // 6: TSI::Error
                (dk::STRUCT, 0, 7),   // 7: Vec<T>
                (dk::STRUCT, 0, 8),   // 8: Infallible
                (dk::STRUCT, 0, 9),   // 9: VecErr<E>
                (dk::IMPL, 0, 10),    // 10: impl VS for f32
                (dk::ASSOC_TY, 10, 2), // 11: Scalar = f32
                (dk::IMPL, 0, 12),    // 12: impl VS for f64
                (dk::ASSOC_TY, 12, 2), // 13: Scalar = f64
                (dk::IMPL, 0, 14),    // 14: impl NVS for f32
                (dk::IMPL, 0, 15),    // 15: impl NVS for f64
                (dk::IMPL, 0, 16),    // 16: impl<V: NVS<Scalar=f32>> SI for V
                (dk::IMPL, 0, 17),    // 17: impl<T: SI> TSI for T
                (dk::ASSOC_TY, 17, 6), // 18: Error = Infallible
                (dk::IMPL, 0, 19),    // 19: impl<E, T: TSI<Error=E>> TSI for Vec<T>
                (dk::ASSOC_TY, 19, 6), // 20: Error = VecErr<E>
                (dk::TRAIT, 0, 21),   // 21: BadSI (Scalar == u8)
                (dk::IMPL, 0, 22),    // 22: impl<V: NVS<Scalar=u8>> BadSI for V
            ],
            &[0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 2, 0, 1, 1],
        );
        wb.imp(imp(&tcx, 10, 1, f32_ty, tr_f32, 0));
        wb.w.assoc.insert((10, 2), 11);
        wb.w.ty_of[11] = f32_ty;
        wb.imp(imp(&tcx, 12, 1, f64_ty, tr_f64, 0));
        wb.w.assoc.insert((12, 2), 13);
        wb.w.ty_of[13] = f64_ty;
        wb.imp(imp(&tcx, 14, 3, f32_ty, tr_f32, 0));
        wb.imp(imp(&tcx, 15, 3, f64_ty, tr_f64, 0));

        wb.imp(imp(&tcx, 16, 4, p0, tr_p0, 0));
        wb.pred(16, pk::TRAIT, pk::TAG_PRED, tr_p0, 3);
        wb.pred(16, pk::PROJ, pk::TAG_PRED, vs_scalar_p0, f32_ty);

        wb.imp(imp(&tcx, 17, 5, p0, tr_p0, 0));
        wb.pred(17, pk::TRAIT, pk::TAG_PRED, tr_p0, 4);
        wb.w.assoc.insert((17, 6), 18);
        wb.w.ty_of[18] = inf_ty;

        wb.imp(imp(&tcx, 19, 5, vec_p1, tr_vec_p1, 0));
        wb.pred(19, pk::TRAIT, pk::TAG_PRED, tr_p1, 5);
        wb.pred(19, pk::PROJ, pk::TAG_PRED, tsi_err_p1, p0);
        wb.w.assoc.insert((19, 6), 20);
        wb.w.ty_of[20] = vec_err_p0;

        wb.imp(imp(&tcx, 22, 21, p0, tr_p0, 0));
        wb.pred(22, pk::TRAIT, pk::TAG_PRED, tr_p0, 3);
        wb.pred(22, pk::PROJ, pk::TAG_PRED, vs_scalar_p0, u8_ty);

        let w = wb.build();
        let mut s = Solver::new(&w, tcx);

        // 1. `{float}: SI`, `{float}: TSI`, and `Vec<{float}>: TSI` MUST succeed and bind `{float} = f32`!
        let flt_var = s.tcx.infer(7, 2);
        let sol_si = s.eval(4, &[flt_var], 0);
        assert_eq!((sol_si.ans.status, s.bindings(&sol_si)), (Status::Ok, vec![(7, f32_ty)]));
        let sol_tsi = s.eval(5, &[flt_var], 0);
        assert_eq!((sol_tsi.ans.status, s.bindings(&sol_tsi)), (Status::Ok, vec![(7, f32_ty)]));
        let vec_flt = s.tcx.adt(7, &[flt_var]);
        let sol = s.eval(5, &[vec_flt], 0);
        assert_eq!(sol.ans.status, Status::Ok);
        assert_eq!(s.bindings(&sol), vec![(7, f32_ty)]);

        // 2. `<Vec<f32> as TSI>::Error` normalizes to `VecErr<Infallible>`!
        let vec_f32 = s.tcx.adt(7, &[f32_ty]);
        let proj = s.project(6, &[vec_f32], 0);
        assert_eq!((proj.ans.status, proj.ans.term), (Status::Ok, vec_err_inf));

        // 3. `{float}: BadSI` (`Scalar == u8`, neither `f32` nor `f64` matches) MUST fail with `Status::No`!
        let bad = s.eval(21, &[flt_var], 0);
        assert_eq!(bad.ans.status, Status::No);
    }

    /// `palette-0.7.7` (`src/hsl.rs:608` / `src/alpha/alpha.rs:789`):
    /// `impl<'a, C, T, const N: usize> TryFrom<&'a [T]> for &'a Alpha<C, T> where Alpha<C, T>: ArrayCast<Array = [T; N]>`
    /// leaves `const N: usize` absent from the impl header; where-clause projection equality binds `N = 4` so both
    /// trait evaluation (`&Alpha<u8, f32>: TryFrom<&[f32]>`) and associated-type projection (`type Error = [T; N]`)
    /// succeed, while conflicting const bounds (`4` vs `5`) reject with `Status::No`.
    #[test]
    fn where_clause_proj_binds_unconstrained_const_param() {
        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let f32_ty = ty::FLOAT0 + 1;
        let usize_ty = ty::UINT0 + 5;
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let p1 = tcx.mk(tk::PARAM, 1, 0);
        let n_param = tcx.intern_list(&[ck::PARAM, 2, 0, 0]);
        let c4 = tcx.intern_list(&[ck::VALUE, usize_ty, 4, 0]);
        let c5 = tcx.intern_list(&[ck::VALUE, usize_ty, 5, 0]);

        // Defs:
        //  1: trait ArrayCast { type Array (2); }
        //  3: trait OtherCast { type Array (4); }
        //  5: trait MyTryFrom<U> { type Err (6); }
        //  7: trait ConflictTryFrom<U> {}
        //  8: trait UnboundTryFrom<U> {}
        //  9: struct Alpha<C, T>
        // 10: impl<C, T> ArrayCast for Alpha<C, T> (11: type Array = [T; 4])
        // 12: impl<C, T> OtherCast for Alpha<C, T> (13: type Array = [T; 5])
        // 14: impl<C, T, const N: usize> MyTryFrom<&[T]> for &Alpha<C, T>
        //     where Alpha<C, T>: ArrayCast<Array = [T; N]> (15: type Err = [T; N])
        // 16: impl<C, T, const N: usize> ConflictTryFrom<&[T]> for &Alpha<C, T>
        //     where Alpha<C, T>: ArrayCast<Array = [T; N]>, Alpha<C, T>: OtherCast<Array = [T; N]>
        // 17: impl<C, T, const N: usize> UnboundTryFrom<&[T]> for &Alpha<C, T>
        //     where Alpha<C, T>: ArrayCast (N never constrained -> Why::Unbound!)
        let alpha_p0_p1 = tcx.adt(9, &[p0, p1]);
        let ref_alpha_p = tcx.mk(tk::REF, alpha_p0_p1, 0);
        let slice_p1 = tcx.mk(tk::SLICE, p1, 0);
        let ref_slice_p1 = tcx.mk(tk::REF, slice_p1, 0);
        let arr_p1_4 = tcx.mk(tk::ARRAY, p1, c4);
        let arr_p1_5 = tcx.mk(tk::ARRAY, p1, c5);
        let arr_p1_n = tcx.mk(tk::ARRAY, p1, n_param);

        let tr_alpha_p = tcx.intern_list(&[alpha_p0_p1]);
        let tr_try_p = tcx.intern_list(&[ref_alpha_p, ref_slice_p1]);
        let proj_ac_alpha = tcx.mk(tk::ALIAS_PROJ, 2, tr_alpha_p);
        let proj_oc_alpha = tcx.mk(tk::ALIAS_PROJ, 4, tr_alpha_p);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, 0, 0),       // 0
                (dk::TRAIT, 0, 1),     // 1: ArrayCast
                (dk::ASSOC_TY, 1, 2),  // 2: ArrayCast::Array
                (dk::TRAIT, 0, 3),     // 3: OtherCast
                (dk::ASSOC_TY, 3, 4),  // 4: OtherCast::Array
                (dk::TRAIT, 0, 5),     // 5: MyTryFrom
                (dk::ASSOC_TY, 5, 6),  // 6: MyTryFrom::Err
                (dk::TRAIT, 0, 7),     // 7: ConflictTryFrom
                (dk::TRAIT, 0, 8),     // 8: UnboundTryFrom
                (dk::STRUCT, 0, 9),    // 9: Alpha
                (dk::IMPL, 0, 10),     // 10: impl ArrayCast for Alpha<C, T>
                (dk::ASSOC_TY, 10, 2), // 11: Array = [T; 4]
                (dk::IMPL, 0, 12),     // 12: impl OtherCast for Alpha<C, T>
                (dk::ASSOC_TY, 12, 4), // 13: Array = [T; 5]
                (dk::IMPL, 0, 14),     // 14: impl MyTryFrom
                (dk::ASSOC_TY, 14, 6), // 15: Err = [T; N]
                (dk::IMPL, 0, 16),     // 16: impl ConflictTryFrom
                (dk::IMPL, 0, 17),     // 17: impl UnboundTryFrom
            ],
            &[0, 1, 0, 1, 0, 2, 0, 2, 2, 2, 2, 0, 2, 0, 3, 0, 3, 3],
        );

        wb.imp(imp(&tcx, 10, 1, alpha_p0_p1, tr_alpha_p, 0));
        wb.w.assoc.insert((10, 2), 11);
        wb.w.ty_of[11] = arr_p1_4;
        wb.imp(imp(&tcx, 12, 3, alpha_p0_p1, tr_alpha_p, 0));
        wb.w.assoc.insert((12, 4), 13);
        wb.w.ty_of[13] = arr_p1_5;

        wb.imp(imp(&tcx, 14, 5, ref_alpha_p, tr_try_p, 0));
        wb.pred(14, pk::TRAIT, pk::TAG_PRED, tr_alpha_p, 1);
        wb.pred(14, pk::PROJ, pk::TAG_PRED, proj_ac_alpha, arr_p1_n);
        wb.w.assoc.insert((14, 6), 15);
        wb.w.ty_of[15] = arr_p1_n;

        wb.imp(imp(&tcx, 16, 7, ref_alpha_p, tr_try_p, 0));
        wb.pred(16, pk::TRAIT, pk::TAG_PRED, tr_alpha_p, 1);
        wb.pred(16, pk::PROJ, pk::TAG_PRED, proj_ac_alpha, arr_p1_n);
        wb.pred(16, pk::TRAIT, pk::TAG_PRED, tr_alpha_p, 3);
        wb.pred(16, pk::PROJ, pk::TAG_PRED, proj_oc_alpha, arr_p1_n);

        wb.imp(imp(&tcx, 17, 8, ref_alpha_p, tr_try_p, 0));
        wb.pred(17, pk::TRAIT, pk::TAG_PRED, tr_alpha_p, 1);

        let w = wb.build();
        let mut s = Solver::new(&w, tcx);

        let alpha_u8_f32 = s.tcx.adt(9, &[u8_ty, f32_ty]);
        let ref_alpha = s.tcx.mk(tk::REF, alpha_u8_f32, 0);
        let slice_f32 = s.tcx.mk(tk::SLICE, f32_ty, 0);
        let ref_slice = s.tcx.mk(tk::REF, slice_f32, 0);
        let arr_f32_4 = s.tcx.mk(tk::ARRAY, f32_ty, c4);

        // 1. Positive: `&Alpha<u8, f32>: MyTryFrom<&[f32]>` binds `N = 4` and projects `Err = [f32; 4]`!
        let sol = s.eval(5, &[ref_alpha, ref_slice], 0);
        assert_eq!(sol.ans.status, Status::Ok);
        assert_eq!(s.tcx.list(sol.ans.args), &[u8_ty, f32_ty, CONST_TAG | c4]);
        let proj = s.project(6, &[ref_alpha, ref_slice], 0);
        assert_eq!((proj.ans.status, proj.ans.term), (Status::Ok, arr_f32_4));

        // 2. Soundness: conflicting `Array = [T; N]` (`4` vs `5`) MUST fail with `Status::No`!
        let bad = s.eval(7, &[ref_alpha, ref_slice], 0);
        assert_eq!(bad.ans.status, Status::No);

        // 3. Unconstrained `const N: usize` with no binding obligation MUST remain `Status::Err`!
        let unb = s.eval(8, &[ref_alpha, ref_slice], 0);
        assert_eq!(unb.ans.status, Status::Err);
    }

    /// `palette-0.7.7` (`src/rgb.rs:381` + `src/cast/as_components_traits.rs:222`):
    /// An `Env` trait clause on a concrete/structural type (`Srgb: RgbStandard<Space = Srgb>`, `[T; N]: ArrayExt`)
    /// that does NOT bind this associated item (`TransferFn`, `Item`) falls back to the concrete `Impl` instead of
    /// returning `Status::Rigid`, while a bare type parameter (`P: RgbStandard`) remains strictly `Status::Rigid`.
    #[test]
    fn structural_env_clause_without_item_binding_falls_back_to_impl_proj() {
        let mut tcx = tcx();
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let n_param = tcx.intern_list(&[ck::PARAM, 1, 0, 0]);
        let arr_p0_n = tcx.mk(tk::ARRAY, p0, n_param);

        // Defs:
        //  1: trait RgbStandard { type Space (2); type TransferFn (3); }
        //  4: struct Srgb
        //  5: impl RgbStandard for Srgb (6: Space = Srgb, 7: TransferFn = Srgb)
        //  8: trait ArrayExt { type Item (9); }
        // 10: impl<T, const N: usize> ArrayExt for [T; N] (11: Item = T)
        let srgb = tcx.adt(4, &[]);
        let tr_srgb = tcx.intern_list(&[srgb]);
        let tr_arr = tcx.intern_list(&[arr_p0_n]);
        let tr_p0 = tcx.intern_list(&[p0]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, 0, 0),       // 0
                (dk::TRAIT, 0, 1),     // 1: RgbStandard
                (dk::ASSOC_TY, 1, 2),  // 2: Space
                (dk::ASSOC_TY, 1, 3),  // 3: TransferFn
                (dk::STRUCT, 0, 4),    // 4: Srgb
                (dk::IMPL, 0, 5),      // 5: impl RgbStandard for Srgb
                (dk::ASSOC_TY, 5, 2),  // 6: Space = Srgb
                (dk::ASSOC_TY, 5, 3),  // 7: TransferFn = Srgb
                (dk::TRAIT, 0, 8),     // 8: ArrayExt
                (dk::ASSOC_TY, 8, 9),  // 9: Item
                (dk::IMPL, 0, 10),     // 10: impl<T, const N> ArrayExt for [T; N]
                (dk::ASSOC_TY, 10, 9), // 11: Item = T
            ],
            &[0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 2, 0],
        );
        wb.imp(imp(&tcx, 5, 1, srgb, tr_srgb, 0));
        wb.w.assoc.insert((5, 2), 6);
        wb.w.ty_of[6] = srgb;
        wb.w.assoc.insert((5, 3), 7);
        wb.w.ty_of[7] = srgb;

        wb.imp(imp(&tcx, 10, 8, arr_p0_n, tr_arr, 0));
        wb.w.assoc.insert((10, 9), 11);
        wb.w.ty_of[11] = p0;

        let w = wb.build();
        let mut s = Solver::new(&w, tcx);
        let env = s.add_env(vec![
            Clause::Trait { trait_def: 1, args: tr_srgb },
            Clause::Proj { item: 2, args: tr_srgb, term: srgb },
            Clause::Trait { trait_def: 8, args: tr_arr },
            Clause::Trait { trait_def: 1, args: tr_p0 },
            Clause::Proj { item: 2, args: tr_p0, term: srgb },
        ]);

        // 1. `<Srgb as RgbStandard>::TransferFn` normalizes to `Srgb` even though `Env` only binds `Space`!
        let p_tf = s.project(3, &[srgb], env);
        assert_eq!((p_tf.ans.status, p_tf.ans.term), (Status::Ok, srgb));

        // 2. `<[T; N] as ArrayExt>::Item` normalizes to `T` even though `[T; N]: ArrayExt` is in `Env`!
        let p_item = s.project(9, &[arr_p0_n], env);
        assert_eq!((p_item.ans.status, p_item.ans.term), (Status::Ok, p0));

        // 3. Soundness: bare param `<P as RgbStandard>::TransferFn` MUST remain `Status::Rigid`!
        let p_rigid = s.project(3, &[p0], env);
        assert_eq!(p_rigid.ans.status, Status::Rigid);
    }

    /// `palette-0.7.7` (`src/blend/pre_alpha.rs:332`):
    /// `impl<C: Premultiply, const N: usize> MyAsRef<[C::Scalar]> for PreAlpha<C>
    ///  where PreAlpha<C>: ArrayCast<Array = [C::Scalar; N]>`
    /// has a projection (`C::Scalar`) inside the `want` term `[C::Scalar; ?N]` of `Obl::Proj`. `Canon`/`Uncanon`
    /// must preserve the solver-local const infer var `[ck::INFER, v, 1, 0]` across `op::NORM` so `unify_tgt` binds
    /// `N` to the outer `ck::PARAM`!
    #[test]
    fn const_param_survives_proj_containing_want_normalization() {
        let mut tcx = tcx();
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let n_param = tcx.intern_list(&[ck::PARAM, 1, 0, 0]);

        // Defs:
        // 1: trait Premultiply { type Scalar (2); }
        // 3: trait ArrayCast { type Array (4); }
        // 5: trait MyAsRef<U> {}
        // 6: struct PreAlpha<C>
        // 7: impl<C: Premultiply, const N: usize> MyAsRef<[C::Scalar]> for PreAlpha<C>
        //    where PreAlpha<C>: ArrayCast<Array = [C::Scalar; N]>
        let tr_p0 = tcx.intern_list(&[p0]);
        let scalar_p0 = tcx.mk(tk::ALIAS_PROJ, 2, tr_p0);
        let slice_scalar = tcx.mk(tk::SLICE, scalar_p0, 0);
        let arr_scalar_n = tcx.mk(tk::ARRAY, scalar_p0, n_param);
        let pre_p0 = tcx.adt(6, &[p0]);
        let tr_pre_p0 = tcx.intern_list(&[pre_p0]);
        let proj_ac_pre = tcx.mk(tk::ALIAS_PROJ, 4, tr_pre_p0);
        let tr_asref_p = tcx.intern_list(&[pre_p0, slice_scalar]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, 0, 0),      // 0
                (dk::TRAIT, 0, 1),    // 1: Premultiply
                (dk::ASSOC_TY, 1, 2), // 2: Scalar
                (dk::TRAIT, 0, 3),    // 3: ArrayCast
                (dk::ASSOC_TY, 3, 4), // 4: Array
                (dk::TRAIT, 0, 5),    // 5: MyAsRef
                (dk::STRUCT, 0, 6),   // 6: PreAlpha
                (dk::IMPL, 0, 7),     // 7: impl MyAsRef
            ],
            &[0, 1, 0, 1, 0, 2, 1, 2],
        );
        wb.imp(imp(&tcx, 7, 5, pre_p0, tr_asref_p, 0));
        wb.pred(7, pk::TRAIT, pk::TAG_PRED, tr_p0, 1);
        wb.pred(7, pk::TRAIT, pk::TAG_PRED, tr_pre_p0, 3);
        wb.pred(7, pk::PROJ, pk::TAG_PRED, proj_ac_pre, arr_scalar_n);

        let w = wb.build();
        let mut s = Solver::new(&w, tcx);
        let env = s.add_env(vec![
            Clause::Trait { trait_def: 1, args: tr_p0 },
            Clause::Trait { trait_def: 3, args: tr_pre_p0 },
            Clause::Proj { item: 4, args: tr_pre_p0, term: arr_scalar_n },
        ]);

        let sol = s.eval(5, &[pre_p0, slice_scalar], env);
        assert_eq!(sol.ans.status, Status::Ok);
        assert_eq!(s.tcx.list(sol.ans.args), &[p0, CONST_TAG | n_param]);
    }

    /// `palette-0.7.7` (`src/blend/test.rs:22` `Alpha<Rgb<Linear<Srgb>, ?0>, ?0>: BlendWith`):
    /// `impl<C: Premultiply> BlendWith for Alpha<C, C::Scalar>` matched against `Alpha<Rgb<S, ?0>, ?0>` where `?0`
    /// is a general inference var (`class == 0`) must defer the pattern-side projection `(C::Scalar, ?0)` instead of
    /// binding `?0 = C::Scalar` eagerly and triggering a false `header_cycle` (`?0 -> C -> ?0`)!
    #[test]
    fn impl_header_proj_matched_against_general_infer_var_defers_instead_of_header_cycle() {
        let mut tcx = tcx();
        let f32_ty = ty::FLOAT0 + 1;
        let f64_ty = ty::FLOAT0 + 2;
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let p1 = tcx.mk(tk::PARAM, 1, 0);

        // Defs:
        //  1: trait Real {}
        //  2: trait Premultiply { type Scalar (3); }
        //  4: trait BlendWith {}
        //  5: struct Rgb<S, T>
        //  6: struct Alpha<C, T>
        //  7: struct Srgb
        //  8: impl Real for f32
        //  9: impl Real for f64
        // 10: impl<S, T: Real> Premultiply for Rgb<S, T> (11: type Scalar = T)
        // 12: impl<C: Premultiply> BlendWith for Alpha<C, C::Scalar>
        let tr_f32 = tcx.intern_list(&[f32_ty]);
        let tr_f64 = tcx.intern_list(&[f64_ty]);
        let tr_p0 = tcx.intern_list(&[p0]);
        let tr_p1 = tcx.intern_list(&[p1]);
        let rgb_p0_p1 = tcx.adt(5, &[p0, p1]);
        let tr_rgb_p = tcx.intern_list(&[rgb_p0_p1]);
        let scalar_p0 = tcx.mk(tk::ALIAS_PROJ, 3, tr_p0);
        let alpha_p0_scalar = tcx.adt(6, &[p0, scalar_p0]);
        let tr_alpha_p = tcx.intern_list(&[alpha_p0_scalar]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, 0, 0),       // 0
                (dk::TRAIT, 0, 1),     // 1: Real
                (dk::TRAIT, 0, 2),     // 2: Premultiply
                (dk::ASSOC_TY, 2, 3),  // 3: Scalar
                (dk::TRAIT, 0, 4),     // 4: BlendWith
                (dk::STRUCT, 0, 5),    // 5: Rgb
                (dk::STRUCT, 0, 6),    // 6: Alpha
                (dk::STRUCT, 0, 7),    // 7: Srgb
                (dk::IMPL, 0, 8),      // 8: impl Real for f32
                (dk::IMPL, 0, 9),      // 9: impl Real for f64
                (dk::IMPL, 0, 10),     // 10: impl Premultiply for Rgb<S, T>
                (dk::ASSOC_TY, 10, 3), // 11: Scalar = T
                (dk::IMPL, 0, 12),     // 12: impl BlendWith for Alpha<C, C::Scalar>
            ],
            &[0, 1, 1, 0, 1, 2, 2, 0, 0, 0, 2, 0, 1],
        );
        wb.imp(imp(&tcx, 8, 1, f32_ty, tr_f32, 0));
        wb.imp(imp(&tcx, 9, 1, f64_ty, tr_f64, 0));
        wb.imp(imp(&tcx, 10, 2, rgb_p0_p1, tr_rgb_p, 0));
        wb.pred(10, pk::TRAIT, pk::TAG_PRED, tr_p1, 1);
        wb.w.assoc.insert((10, 3), 11);
        wb.w.ty_of[11] = p1;
        wb.imp(imp(&tcx, 12, 4, alpha_p0_scalar, tr_alpha_p, 0));
        wb.pred(12, pk::TRAIT, pk::TAG_PRED, tr_p0, 2);

        let w = wb.build();
        let mut s = Solver::new(&w, tcx);

        let srgb = s.tcx.adt(7, &[]);
        let v0 = s.tcx.infer(0, 0); // general infer var (`class == 0`)!
        let rgb_v0 = s.tcx.adt(5, &[srgb, v0]);
        let alpha_v0 = s.tcx.adt(6, &[rgb_v0, v0]);

        // Must be `Status::Ambig` (matching `Alpha`'s impl at deref step 0), NEVER `Status::No`!
        let amb = s.eval(4, &[alpha_v0], 0);
        assert_eq!(amb.ans.status, Status::Ambig);

        // Once `?0` resolves to `f32`, `Alpha<Rgb<Srgb, f32>, f32>: BlendWith` succeeds with `Status::Ok`!
        let rgb_f32 = s.tcx.adt(5, &[srgb, f32_ty]);
        let alpha_f32 = s.tcx.adt(6, &[rgb_f32, f32_ty]);
        let ok = s.eval(4, &[alpha_f32], 0);
        assert_eq!(ok.ans.status, Status::Ok);
    }

    /// `hybrid-array-0.4.15` (`src/lib.rs:219, 224` + `src/traits.rs:27-38`, unblocks `aes`):
    /// `trait ArraySize { type ArrayType<T>: IntoIterator<Item = T>; }` with lang trait `Iterator` (`lk::ITERATOR`):
    /// projecting `<<<U as ArraySize>::ArrayType<T> as IntoIterator>::IntoIter as Iterator>::Item` must follow the
    /// alias-bound selection on lang trait `Iterator` -> `<<U as ArraySize>::ArrayType<T> as IntoIterator>::Item`
    /// -> `T` instead of failing with `Status::Err(Why::Builtin)`!
    #[test]
    fn gat_alias_bound_normalizes_lang_trait_iterator_item() {
        let mut tcx = tcx();
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let p1 = tcx.mk(tk::PARAM, 1, 0);

        // Defs:
        // 1: trait Iterator (lang: lk::ITERATOR) { type Item (2); }
        // 3: trait IntoIterator { type Item (4); type IntoIter (5): Iterator<Item = Self::Item>; }
        // 6: trait ArraySize { type ArrayType<T> (7): IntoIterator<Item = T>; }
        // 8: trait PlainIter { type It (9): Iterator; } (unconstrained Item -> stays Rigid, not Why::Builtin!)
        let tr_p0 = tcx.intern_list(&[p0]);
        let tr_p0_p1 = tcx.intern_list(&[p0, p1]);
        let into_item_p0 = tcx.mk(tk::ALIAS_PROJ, 4, tr_p0);
        let into_iter_p0 = tcx.mk(tk::ALIAS_PROJ, 5, tr_p0);
        let tr_into_iter_p0 = tcx.intern_list(&[into_iter_p0]);
        let iter_item_of_into_iter = tcx.mk(tk::ALIAS_PROJ, 2, tr_into_iter_p0);

        let arr_type_p0_p1 = tcx.mk(tk::ALIAS_PROJ, 7, tr_p0_p1);
        let tr_arr_type = tcx.intern_list(&[arr_type_p0_p1]);
        let into_item_of_arr = tcx.mk(tk::ALIAS_PROJ, 4, tr_arr_type);

        let plain_it_p0 = tcx.mk(tk::ALIAS_PROJ, 9, tr_p0);
        let tr_plain_it = tcx.intern_list(&[plain_it_p0]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, 0, 0),      // 0
                (dk::TRAIT, 0, 1),    // 1: Iterator (lang)
                (dk::ASSOC_TY, 1, 2), // 2: Iterator::Item
                (dk::TRAIT, 0, 3),    // 3: IntoIterator
                (dk::ASSOC_TY, 3, 4), // 4: IntoIterator::Item
                (dk::ASSOC_TY, 3, 5), // 5: IntoIterator::IntoIter
                (dk::TRAIT, 0, 6),    // 6: ArraySize
                (dk::ASSOC_TY, 6, 7), // 7: ArraySize::ArrayType<T>
                (dk::TRAIT, 0, 8),    // 8: PlainIter
                (dk::ASSOC_TY, 8, 9), // 9: PlainIter::It
            ],
            &[0, 1, 1, 1, 1, 1, 1, 2, 1, 1],
        );
        wb.lang(1, super::super::consts::lk::ITERATOR);
        // `IntoIterator::IntoIter: Iterator<Item = Self::Item>`
        wb.pred(5, pk::TRAIT, pk::TAG_BOUND, tr_into_iter_p0, 1);
        wb.pred(5, pk::PROJ, pk::TAG_BOUND, iter_item_of_into_iter, into_item_p0);
        // `ArraySize::ArrayType<T>: IntoIterator<Item = T>`
        wb.pred(7, pk::TRAIT, pk::TAG_BOUND, tr_arr_type, 3);
        wb.pred(7, pk::PROJ, pk::TAG_BOUND, into_item_of_arr, p1);
        // `PlainIter::It: Iterator` (no `Item = ...` bound)
        wb.pred(9, pk::TRAIT, pk::TAG_BOUND, tr_plain_it, 1);

        let w = wb.build();
        let mut s = Solver::new(&w, tcx);
        let env = s.add_env(vec![
            Clause::Trait { trait_def: 6, args: tr_p0 }, // U: ArraySize
            Clause::Trait { trait_def: 8, args: tr_p0 }, // P: PlainIter
        ]);

        // 1. `<<<U as ArraySize>::ArrayType<T> as IntoIterator>::IntoIter as Iterator>::Item` -> `T`!
        let u_arr_t = s.tcx.mk(tk::ALIAS_PROJ, 7, tr_p0_p1);
        let tr_u_arr_t = s.tcx.intern_list(&[u_arr_t]);
        let u_into_iter = s.tcx.mk(tk::ALIAS_PROJ, 5, tr_u_arr_t);
        let p = s.project(2, &[u_into_iter], env);
        assert_eq!((p.ans.status, p.ans.term), (Status::Ok, p1));

        // 2. Unconstrained `<<P as PlainIter>::It as Iterator>::Item` stays `Status::Rigid` (NOT `Why::Builtin`)!
        let pr = s.project(2, &[plain_it_p0], env);
        assert_eq!(pr.ans.status, Status::Rigid);
    }

    /// Regression test for `#3538`/`#3539`/`#3540`/`#3537`:
    /// `step_proj`'s `Env -> Impl` fallback MUST evaluate where-clauses via `op::EVAL` AND reject blanket impls
    /// (`self_ty == tk::PARAM`):
    /// - `where &'a F: IntoIterator<Item = u8>` with `impl<I: Iterator> IntoIterator for I { type IntoIter = I; }`
    ///   (`derive_more-2.1.1`, `strsim::generic_jaro`) MUST keep `<&'a F as IntoIterator>::IntoIter` `Status::Rigid`!
    /// - `where [T]: Index<I>` with conditional non-blanket `impl<T, I: SliceIndex<[T]>> Index<I> for [T]
    ///   { type Output = <I as SliceIndex<[T]>>::Output; }` (`hybrid-array-0.4.15`) MUST keep
    ///   `<[T] as Index<I>>::Output` `Status::Rigid` (NOT `Status::Err`!) when `I: SliceIndex<[T]>` is not in `env`!
    #[test]
    fn env_proj_fallback_requires_evaluated_non_blanket_impl() {
        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let p1 = tcx.mk(tk::PARAM, 1, 0);
        let ref_p0 = tcx.mk(tk::REF, p0, 0);
        let slice_p0 = tcx.mk(tk::SLICE, p0, 0);

        // Defs:
        //  1: trait Iterator { type Item (2); }
        //  3: trait IntoIterator { type Item (4); type IntoIter (5); }
        //  6: impl<I: Iterator> IntoIterator for I (7: IntoIter = I)
        //  8: trait SliceIndex<T> { type Output (9); }
        // 10: trait Index<I> { type Output (11); }
        // 12: impl<T, I: SliceIndex<[T]>> Index<I> for [T] (13: Output = <I as SliceIndex<[T]>>::Output)
        let tr_p0 = tcx.intern_list(&[p0]);
        let tr_ref_p0 = tcx.intern_list(&[ref_p0]);
        let tr_si_p = tcx.intern_list(&[p1, slice_p0]);
        let tr_idx_p = tcx.intern_list(&[slice_p0, p1]);
        let si_out_p = tcx.mk(tk::ALIAS_PROJ, 9, tr_si_p);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, 0, 0),        // 0
                (dk::TRAIT, 0, 1),      // 1: Iterator
                (dk::ASSOC_TY, 1, 2),   // 2: Iterator::Item
                (dk::TRAIT, 0, 3),      // 3: IntoIterator
                (dk::ASSOC_TY, 3, 4),   // 4: IntoIterator::Item
                (dk::ASSOC_TY, 3, 5),   // 5: IntoIterator::IntoIter
                (dk::IMPL, 0, 6),       // 6: impl<I: Iterator> IntoIterator for I
                (dk::ASSOC_TY, 6, 5),   // 7: IntoIter = I
                (dk::TRAIT, 0, 8),      // 8: SliceIndex<T>
                (dk::ASSOC_TY, 8, 9),   // 9: SliceIndex::Output
                (dk::TRAIT, 0, 10),     // 10: Index<I>
                (dk::ASSOC_TY, 10, 11), // 11: Index::Output
                (dk::IMPL, 0, 12),      // 12: impl<T, I: SliceIndex<[T]>> Index<I> for [T]
                (dk::ASSOC_TY, 12, 11), // 13: Output = <I as SliceIndex<[T]>>::Output
            ],
            &[0, 1, 1, 1, 1, 1, 1, 0, 2, 2, 2, 2, 2, 0],
        );
        wb.imp(imp(&tcx, 6, 3, p0, tr_p0, 0));
        wb.pred(6, pk::TRAIT, pk::TAG_PRED, tr_p0, 1);
        wb.w.assoc.insert((6, 5), 7);
        wb.w.ty_of[7] = p0;

        wb.imp(imp(&tcx, 12, 10, slice_p0, tr_idx_p, 0));
        wb.pred(12, pk::TRAIT, pk::TAG_PRED, tr_si_p, 8);
        wb.w.assoc.insert((12, 11), 13);
        wb.w.ty_of[13] = si_out_p;

        let w = wb.build();
        let mut s = Solver::new(&w, tcx);
        let env = s.add_env(vec![
            Clause::Trait { trait_def: 3, args: tr_ref_p0 },
            Clause::Proj { item: 4, args: tr_ref_p0, term: u8_ty },
            Clause::Trait { trait_def: 10, args: tr_idx_p },
        ]);

        // 1. `<&'a F as IntoIterator>::IntoIter` MUST stay `Status::Rigid` (NOT `&'a F`!).
        let p_into = s.project(5, &[ref_p0], env);
        assert_eq!(p_into.ans.status, Status::Rigid);
        assert_ne!(p_into.ans.term, ref_p0);

        // 2. `<[T] as Index<I>>::Output` MUST stay `Status::Rigid` when `I: SliceIndex<[T]>` is not in `env`!
        let p_idx = s.project(11, &[slice_p0, p1], env);
        assert_eq!(p_idx.ans.status, Status::Rigid);
    }

    /// Wave 127 (`typenum-1.20.1` `src/uint.rs:859`, `#3636`): `step_proj`'s `Env -> Impl` fallback (`skip_env = 1`)
    /// MUST NOT fire when the trait arguments contain an open inference variable (`<UInt<Ul, Bl> as PrivateXor<?0>>::Output`),
    /// otherwise a narrower concrete impl (`impl<U, B> PrivateXor<UTerm> for UInt<U, B> { type Output = Self; }`)
    /// hijacks `?0 = UTerm` away from the `Env` clause `UInt<Ul, Bl>: PrivateXor<Ur>` and falsely projects `UInt<Ul, Bl>`!
    #[test]
    fn env_proj_fallback_does_not_hijack_open_trait_arg_infer_var() {
        let mut tcx = tcx();
        let ul = tcx.mk(tk::PARAM, 0, 1);
        let bl = tcx.mk(tk::PARAM, 1, 2);
        let ur = tcx.mk(tk::PARAM, 2, 3);
        let inf0 = tcx.mk(tk::INFER, 0, 0);
        let uint_ub = tcx.adt(3, &[ul, bl]);
        let uterm = tcx.adt(4, &[]);
        let tr_env = tcx.intern_list(&[uint_ub, ur]);
        let tr_imp = tcx.intern_list(&[uint_ub, uterm]);
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),    // 1: PrivateXor<Rhs>
                (dk::ASSOC_TY, 1, 2), // 2: PrivateXor::Output
                (dk::STRUCT, 0, 3),   // 3: UInt<U, B>
                (dk::STRUCT, 0, 4),   // 4: UTerm
                (dk::IMPL, 0, 5),     // 5: impl<U, B> PrivateXor<UTerm> for UInt<U, B>
                (dk::ASSOC_TY, 5, 2), // 6: type Output = UInt<U, B>
            ],
            &[0, 2, 0, 2, 0, 2, 0],
        );
        wb.imp(imp(&tcx, 5, 1, uint_ub, tr_imp, 0));
        wb.w.ty_of[6] = uint_ub;
        wb.w.assoc.insert((5, super::super::world::NS_TYPE | 2), 6);
        let w = wb.build();
        let mut s = Solver::new(&w, tcx);
        let env = s.add_env(vec![Clause::Trait { trait_def: 1, args: tr_env }]);

        let p = s.project(2, &[uint_ub, inf0], env);
        assert_eq!(p.ans.status, Status::Rigid, "open infer var in trait args must keep Env projection rigid");
        assert_ne!(p.ans.term, uint_ub, "must NOT hijack ?0 = UTerm and project Output = UInt<Ul, Bl>!");
    }

    /// Wave 128 (`elliptic-curve-0.13.8` `src/scalar/nonzero.rs:277`, `#3705`):
    /// `impl<C, I> Reduce<I> for NonZeroScalar<C> { type Bytes = <C::Scalar as Reduce<I>>::Bytes; }` alongside
    /// `where Self: Reduce<I>, C::Scalar: Reduce<I, Bytes = Self::Bytes>`: `step_proj`'s `Env -> Impl` fallback
    /// must NOT invert `Env`'s projection `C::Scalar::Bytes = Self::Bytes` into a cycle `Self::Bytes -> C::Scalar::Bytes
    /// -> Self::Bytes`; both aliases must normalize to the same canonical rigid `<NonZeroScalar<C> as Reduce<I>>::Bytes`!
    #[test]
    fn env_proj_fallback_keeps_rigid_when_env_projects_into_self_alias() {
        let mut tcx = tcx();
        let c_param = tcx.mk(tk::PARAM, 0, 1);
        let i_param = tcx.mk(tk::PARAM, 1, 2);
        let c_scalar = tcx.alias(4, &[c_param]);
        let nzs = tcx.adt(5, &[c_param]);
        let nzs_bytes = tcx.alias(2, &[nzs, i_param]);
        let scalar_bytes = tcx.alias(2, &[c_scalar, i_param]);
        let tr_curve = tcx.intern_list(&[c_param]);
        let tr_nzs = tcx.intern_list(&[nzs, i_param]);
        let tr_scalar = tcx.intern_list(&[c_scalar, i_param]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),    // 1: Reduce<I>
                (dk::ASSOC_TY, 1, 2), // 2: Reduce::Bytes
                (dk::TRAIT, 0, 3),    // 3: Curve
                (dk::ASSOC_TY, 3, 4), // 4: Curve::Scalar
                (dk::STRUCT, 0, 5),   // 5: NonZeroScalar<C>
                (dk::IMPL, 0, 6),     // 6: impl<C, I> Reduce<I> for NonZeroScalar<C>
                (dk::ASSOC_TY, 6, 2), // 7: type Bytes = <C::Scalar as Reduce<I>>::Bytes
            ],
            &[0, 2, 0, 1, 0, 1, 2, 0],
        );
        wb.imp(imp(&tcx, 6, 1, nzs, tr_nzs, 0));
        wb.w.ty_of[7] = scalar_bytes;
        wb.w.assoc.insert((6, super::super::world::NS_TYPE | 2), 7);
        let w = wb.build();

        let mut s = Solver::new(&w, tcx);
        let env = s.add_env(vec![
            Clause::Trait { trait_def: 3, args: tr_curve },
            Clause::Trait { trait_def: 1, args: tr_nzs },
            Clause::Trait { trait_def: 1, args: tr_scalar },
            Clause::Proj { item: 2, args: tr_scalar, term: nzs_bytes },
        ]);

        let n1 = s.normalize(nzs_bytes, env);
        assert_eq!(n1.ans.status, Status::Ok, "Self::Bytes must normalize without cycle error");
        assert_eq!(n1.ans.term, nzs_bytes);

        let n2 = s.normalize(scalar_bytes, env);
        assert_eq!(n2.ans.status, Status::Ok, "C::Scalar::Bytes must normalize cleanly");
        assert_eq!(n2.ans.term, nzs_bytes, "both aliases must normalize to the same canonical term");
    }
}
