//! Method probing: autoderef steps, then per step by value / autoref / autoref-mut, inherent candidates before
//! traits in scope. Candidate tests are read-only matches (impl and trait parameters bind in a scratch state).

use crate::cx::{Adj, Chk, ProbeScratch};
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{CONST_TAG, NONE, UNSET, pk, tf, tk};
use concorde_ty::solve_cpu::consts::lk;
use concorde_ty::solve_cpu::unify::{unify_args, unify_tgt};
use concorde_ty::solve_cpu::{Status, Tcx};

/// Appends all `(trait_def, item)` entries from sorted `all_for_name` whose `trait_def` is in sorted `traits`
/// (or in `dyn_traits`), preserving exact `all_for_name` order. Uses galloping sorted intersection when
/// `dyn_traits` is empty and `all_for_name` is much larger than `traits`.
pub(crate) fn filter_trait_cands(
    all_for_name: &[(u32, u32)],
    traits: &[u32],
    dyn_traits: &[u32],
    out: &mut Vec<(u32, u32)>,
) {
    out.clear();
    if all_for_name.is_empty() || (traits.is_empty() && dyn_traits.is_empty()) {
        return;
    }
    if dyn_traits.is_empty() && all_for_name.len() > traits.len().saturating_mul(2) {
        let mut lo = 0usize;
        let len = all_for_name.len();
        let mut prev = NONE;
        for &tr in traits {
            if tr == prev {
                continue;
            }
            prev = tr;
            lo += all_for_name[lo..].partition_point(|x| x.0 < tr);
            while lo < len && all_for_name[lo].0 == tr {
                out.push(all_for_name[lo]);
                lo += 1;
            }
            if lo >= len {
                break;
            }
        }
        return;
    }
    for &(t, item) in all_for_name {
        if traits.binary_search(&t).is_ok() || (!dyn_traits.is_empty() && dyn_traits.contains(&t)) {
            out.push((t, item));
        }
    }
}

/// Fast read-only structural prefilter matching `unify_args(&[p], &[canon(t)])`: rejects mismatched receiver heads
/// (`&self` vs `T`, `&mut self` vs `&T`, `Box<Self>` vs `Vec<T>`) before canonicalizing `t` or touching `UState`.
#[inline]
pub(crate) fn xform_head_may_match(tcx: &Tcx, p: u32, t: u32, depth: u8) -> bool {
    if p == t {
        return true;
    }
    if p == 0 || t == 0 || p == UNSET || t == UNSET || (p ^ t) & CONST_TAG != 0 {
        return true;
    }
    let (pe, te) = (tcx.ent(p), tcx.ent(t));
    if matches!(pe[0], tk::PARAM | tk::INFER | tk::ALIAS_PROJ | tk::ERROR)
        || matches!(te[0], tk::INFER | tk::ALIAS_PROJ | tk::ERROR)
    {
        return true;
    }
    if pe[0] != te[0] {
        return false;
    }
    match pe[0] {
        tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::SLICE if depth < 2 => {
            xform_head_may_match(tcx, pe[1], te[1], depth + 1)
        }
        tk::ADT
        | tk::FN_DEF
        | tk::CLOSURE
        | tk::ALIAS_OPAQUE
        | tk::ALIAS_INHERENT
        | tk::ALIAS_FREE
        | tk::FOREIGN
        | tk::INT
        | tk::UINT
        | tk::FLOAT => pe[1] == te[1],
        _ => true,
    }
}

#[derive(Clone, Debug)]
pub struct Pick {
    pub item: u32,
    /// Index of the autoderef step the method is found at.
    pub step: usize,
    /// 0 by value, 1 `&`, 2 `&mut`, 3 `*mut T` as `*const T` (rustc's `ToConstPtr`), 4 `Pin<&mut T>` as `Pin<&T>`
    /// (`ReborrowPin`).
    pub mode: u8,
    pub adjusted: u32,
    pub trait_: Option<u32>,
    pub steps: Vec<(u32, bool)>,
    /// `probe_fixed`: the bindings of the item's generic parameters the receiver gives (`UNSET`: none).
    pub pbind: Vec<u32>,
}

impl<'w> Chk<'w> {
    /// Autoderef chain of a resolved type: `(type, produced by an overloaded deref)`, plus whether it ended at an unknown.
    pub fn autoderef(&mut self, bi: usize, t: u32) -> (Vec<(u32, bool)>, bool) {
        let mut steps = Vec::with_capacity(4);
        steps.push((t, false));
        let mut cur = t;
        let mut stuck = false;
        for _ in 0..10 {
            let c = self.shallow(cur);
            if self.is_infer(c) {
                stuck = true;
                break;
            }
            match self.deref_step(bi, c) {
                Some((n, ov)) => {
                    let n = self.resolve(n);
                    steps.push((n, ov));
                    cur = n;
                }
                None => break,
            }
        }
        // Array to slice, at the end.
        let last = self.shallow(steps.last().unwrap().0);
        if self.kind(last) == tk::ARRAY {
            let e = self.ent(last)[1];
            let sl = self.mk(tk::SLICE, e, 0);
            steps.push((sl, false));
        }
        (steps, stuck)
    }

    fn adjusted_ty(&mut self, s: u32, mode: u8) -> u32 {
        match mode {
            0 => s,
            1 => self.ref_(s, false),
            2 => self.ref_(s, true),
            4 => self.pin_reborrow(s).unwrap_or(s),
            _ => {
                let ss = self.shallow(s);
                let pointee = self.ent(ss)[1];
                self.mk(tk::PTR_CONST, pointee, 0)
            }
        }
    }

    /// Does the method `item` (a `self` fn) accept a receiver of type `adj`? Writes the scratch bindings
    /// (`pbind` in the caller's variables) into `out_pbind` when requested and matched.
    fn xform_match_into(&mut self, item: u32, adj: u32, out_pbind: Option<&mut Vec<u32>>) -> bool {
        let sig = self.w.ty_of[item as usize];
        if sig == 0 || self.kind(sig) != tk::FN_PTR {
            return false;
        }
        let l = self.s.tcx.list(self.ent(sig)[1]);
        if l.len() < 2 {
            return false;
        }
        let input0 = l[1];
        // A projection that stays rigid (`<P as Pattern>::Searcher`, `<Cx as TypeInformationCtxt>::TypeckResults`) is
        // an opaque type: only a bare `Self` (or matching projection/opaque) accepts it, including behind `&`/`&mut`/ptrs.
        let (mut p_in, mut p_adj) = (input0, adj);
        while p_in != 0 && p_adj != 0 && p_in != UNSET && p_adj != UNSET && (p_in | p_adj) & CONST_TAG == 0 {
            let (ki, ka) = (self.kind(p_in), self.kind(p_adj));
            if ki == ka && matches!(ki, tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT) {
                p_in = self.ent(p_in)[1];
                p_adj = self.ent(p_adj)[1];
            } else {
                break;
            }
        }
        if matches!(self.kind(p_adj), tk::ALIAS_PROJ | tk::ALIAS_OPAQUE)
            && !matches!(self.kind(p_in), tk::PARAM | tk::ALIAS_PROJ)
            && p_in != p_adj
        {
            return false;
        }
        if !xform_head_may_match(&self.s.tcx, input0, adj, 0) {
            return false;
        }
        let ng = self.w.gen_total[item as usize] as usize;
        // Fast path for bare `self` (`Param(idx)`) and `&self` / `&mut self` (`&Param(idx)` / `&mut Param(idx)`):
        // ~90% of Rust method signatures bind one parameter with zero unification scratch or canonicalization.
        let bind_one = |idx: usize, val: u32, out_pbind: Option<&mut Vec<u32>>| -> bool {
            if idx >= ng {
                return false;
            }
            if let Some(out) = out_pbind {
                out.clear();
                out.resize(ng, UNSET);
                out[idx] = val;
            }
            true
        };
        let is_ty = |t: u32| t != 0 && t != UNSET && t & CONST_TAG == 0;
        if is_ty(adj) {
            let tcx = &self.s.tcx;
            let p0e = tcx.ent(input0);
            if p0e[0] == tk::PARAM {
                return bind_one(p0e[1] as usize, adj, out_pbind);
            }
            if matches!(p0e[0], tk::REF | tk::REF_MUT) {
                let ae = tcx.ent(adj);
                if ae[0] == p0e[0] && is_ty(p0e[1]) && is_ty(ae[1]) && tcx.ent(p0e[1])[0] == tk::PARAM {
                    return bind_one(tcx.ent(p0e[1])[1] as usize, ae[1], out_pbind);
                }
            }
        }
        let has_infer = self.s.tcx.arg_flags(adj) & tf::HAS_INFER != 0;
        let mut st = std::mem::take(&mut self.scratch_tmp.probe_ustate);
        st.reset(ng);
        // Also reject rigid `ALIAS_PROJ` receivers nested inside arbitrary wrappers (`Pin<&P>`, `Box<P>`, `Arc<P>`)
        // that `unify_args` deferred against a concrete non-`PARAM` type (`TypeckResults`, etc.).
        let rigid_proj_mismatch = |st: &concorde_ty::solve_cpu::unify::UState, tcx: &Tcx| {
            st.deferred.iter().any(|&(p, t, _)| {
                p != t
                    && is_ty(p)
                    && is_ty(t)
                    && tcx.kind(t) == tk::ALIAS_PROJ
                    && tcx.flags(t) & tf::HAS_INFER == 0
                    && !matches!(tcx.kind(p), tk::PARAM | tk::INFER | tk::ALIAS_PROJ | tk::ERROR)
            })
        };
        let ok = if !has_infer {
            let matched = unify_args(&self.s.tcx, &[input0], &[adj], &mut st, false)
                && !rigid_proj_mismatch(&st, &self.s.tcx);
            if matched && let Some(out) = out_pbind {
                out.clear();
                out.extend_from_slice(&st.pbind);
            }
            matched
        } else {
            let (canon, vars) = self.s.tcx.canonicalize_one(adj);
            let matched = unify_args(&self.s.tcx, &[input0], &[canon], &mut st, false)
                && !rigid_proj_mismatch(&st, &self.s.tcx);
            if matched && let Some(out) = out_pbind {
                out.clear();
                out.reserve(st.pbind.len());
                for &t in &st.pbind {
                    out.push(if t == UNSET { t } else { self.s.tcx.uncanon(t, &vars) });
                }
            }
            matched
        };
        self.scratch_tmp.probe_ustate = st;
        ok
    }

    #[inline]
    fn xform_matches_bool(&mut self, item: u32, adj: u32) -> bool {
        self.xform_match_into(item, adj, None)
    }

    /// Whether matching `item`'s receiver against `adj` constrains at least one inference variable in `adj`
    /// (so concrete specialization like `GetSpan<Span>::__into_span` waits for `?T`, whereas an unconditional
    /// generic impl like `Vec<T>::as_mut_slice` does not wait for `[T]::as_mut_slice` at a later deref step).
    fn xform_binds_infer(&mut self, item: u32, adj: u32) -> bool {
        self.scratch_tmp.probe_ustate.ivar.clear();
        self.xform_matches_bool(item, adj)
            && self.scratch_tmp.probe_ustate.ivar.iter().any(|&b| b != UNSET)
    }

    fn xform_matches(&mut self, item: u32, adj: u32) -> Option<Vec<u32>> {
        let mut out = Vec::new();
        self.xform_match_into(item, adj, Some(&mut out)).then_some(out)
    }

    /// `Pin<&T>` for a `Pin<&mut T>` (pin_ergonomics' reborrow of a pinned receiver, rustc's `ReborrowPin`).
    fn pin_reborrow(&mut self, s: u32) -> Option<u32> {
        let ss = self.shallow(s);
        let e = self.ent(ss);
        if e[0] != tk::ADT || e[1] != self.lang.pin {
            return None;
        }
        let first = *self.list_ref(e[2]).first()?;
        let r = self.shallow(first);
        if self.kind(r) != tk::REF_MUT {
            return None;
        }
        let t = self.ent(r)[1];
        let shared = self.ref_(t, false);
        Some(self.pin_(shared))
    }

    /// Whether `autoderef` stopped at an unresolved deref target: either an open projection (`<?0 as Deref>::Target`,
    /// produced when `Pin<?0>` projects through `impl<P: Deref> Deref for Pin<P>`) or an ADT holding inference
    /// variables (`Pin<?0>`, `RefMut<?0>`, `MutexGuard<?0>`) whose `Deref::Target` projection is `Status::Ambig`.
    fn deref_tail_open(&mut self, bi: usize, t: u32) -> bool {
        let s = self.shallow(t);
        if self.s.tcx.arg_flags(s) & tf::HAS_INFER == 0 {
            return false;
        }
        let kd = self.kind(s);
        if kd == tk::ALIAS_PROJ {
            return true;
        }
        if kd != tk::ADT || self.lang.deref_target == NONE {
            return false;
        }
        let e = self.ent(s);
        if e[1] == self.lang.boxed {
            return false;
        }
        if !self.bi[bi].has_deref_pred
            && let Some(defs) = self.lang.deref_adts.get().and_then(|o| o.as_deref())
            && defs.binary_search(&e[1]).is_err()
        {
            return false;
        }
        // Confirm `s: Deref` is not already disproven (`Status::No`, e.g. `Either<Range<{int}>, RangeFrom<{int}>>`
        // where `Range<_>` never implements `Deref`): `solve_proj` turns `Why::Child` on `HAS_INFER` args into `Ambig`,
        // which would otherwise falsely hold `iter.count()` past `int_fallback` (`either` `src/lib.rs:1795`).
        let prev_eval = self.use_eval;
        self.use_eval = true;
        let deref_st = self.solve_trait(bi, self.lang.deref, &[s], false);
        self.use_eval = prev_eval;
        if deref_st == Status::No {
            return false;
        }
        self.solve_proj(bi, self.lang.deref_target, &[s]) == Err(Status::Ambig)
    }

    fn trait_applicable(&mut self, bi: usize, tr: u32, pbind: &[u32]) -> bool {
        self.trait_applies(bi, tr, pbind).is_some()
    }

    /// Substitutes a predicate term during read-only method probing without registering projections or binding
    /// caller inference variables; partially known types (`{integer}: Error`, `Vec<_>: Iterator`) can still disprove
    /// impossible bounds.
    fn probe_subst(&mut self, bi: usize, t: u32, pbind: &[u32]) -> Option<u32> {
        let s = if t & CONST_TAG == 0 && self.kind(t) == tk::PARAM {
            pbind.get(self.ent(t)[1] as usize).copied().filter(|&x| x != UNSET)?
        } else {
            self.s.tcx.subst_checked(t, pbind)?
        };
        let flags = self.s.tcx.arg_flags(s);
        if flags & tf::HAS_INFER != 0 {
            (flags & tf::HAS_PROJ == 0 && s & CONST_TAG == 0 && !self.is_unresolved_var(s)).then_some(s)
        } else {
            Some(self.norm_now(bi, s))
        }
    }

    /// Returns true if `owner`'s self ADT already implies `param: Sized` (e.g. `Vec<T>`), so common implicit
    /// `Sized` goals never delay calls on `Vec<_>`, unlike `Wrapper<T: ?Sized>`.
    fn implied_sized(&self, owner: u32, param: u32) -> bool {
        let e = self.ent(self.w.ty_of[owner as usize]);
        if e[0] != tk::ADT || self.kind(param) != tk::PARAM {
            return false;
        }
        let args = self.list_ref(e[2]);
        self.w.preds_of(e[1]).iter().any(|pr| {
            if pr.kind != pk::TRAIT || pr.a == 0 || pr.neg || self.w.lk(pr.b) != lk::SIZED {
                return false;
            }
            let t = self.list_ref(pr.a)[0];
            self.kind(t) == tk::PARAM && args.get(self.ent(t)[1] as usize) == Some(&param)
        })
    }

    /// Returns true if `ty_kind` is unconditionally `Sized` regardless of type arguments (primitives, references,
    /// raw pointers, fn items/ptrs, arrays), avoiding solver/cache probes for trivial `T: Sized` bounds.
    #[inline]
    fn is_always_sized_kind(kind: u32) -> bool {
        matches!(
            kind,
            tk::INT
                | tk::UINT
                | tk::FLOAT
                | tk::BOOL
                | tk::CHAR
                | tk::NEVER
                | tk::REF
                | tk::PTR_CONST
                | tk::PTR_MUT
                | tk::FN_PTR
                | tk::FN_DEF
                | tk::ARRAY
        )
    }

    /// Cached check of whether inherent `imp` has any non-implied where-clause predicate that needs evaluation
    /// during method probing (returns `false` for `impl<T> Vec<T>` / `Option<T>` / `Result<T, E>` whose only
    /// predicates are `T: Sized` already implied by the self ADT).
    #[inline]
    fn imp_has_non_implied_pred(&mut self, imp: u32) -> bool {
        let preds = self.w.preds_of(imp);
        if preds.is_empty() {
            return false;
        }
        if let Some(&cached) = self.scratch_tmp.inh_imp_bounded.get(&imp) {
            return cached;
        }
        let has_real = preds.iter().any(|pr| {
            if pr.tags & pk::TAG_PRED == 0 || pr.neg {
                return false;
            }
            match pr.kind {
                pk::TRAIT if pr.a != 0 && pr.a != UNSET => {
                    let kind = self.w.lk(pr.b);
                    !(matches!(kind, lk::META_SIZED | lk::POINTEE_SIZED)
                        || (kind == lk::SIZED && self.implied_sized(imp, self.list_ref(pr.a)[0])))
                }
                pk::PROJ => true,
                _ => false,
            }
        });
        self.scratch_tmp.inh_imp_bounded.insert(imp, has_real);
        has_real
    }

    /// Evaluates inherent impl where-clauses during probing: a proven failure (`Status::No`) discards the
    /// inherent candidate so a viable trait or autoref method can match; open predicates (`Status::Ambig`) keep
    /// inherent priority. Solver limits are never treated as failures.
    fn inh_predicates(&mut self, bi: usize, owner: u32, pbind: &[u32]) -> Status {
        let mut status = Status::Ok;
        'pred: for pr in self.w.preds_of(owner) {
            if pr.tags & pk::TAG_PRED == 0 || pr.neg {
                continue;
            }
            match pr.kind {
                pk::TRAIT if pr.a != 0 && pr.a != UNSET => {
                    let kind = self.w.lk(pr.b);
                    if matches!(kind, lk::META_SIZED | lk::POINTEE_SIZED)
                        || (kind == lk::SIZED && self.implied_sized(owner, self.list_ref(pr.a)[0]))
                    {
                        continue;
                    }
                    let n = self.list_ref(pr.a).len();
                    let mut buf = [0u32; 8];
                    let mut heap;
                    let args = if n <= buf.len() {
                        &mut buf[..n]
                    } else {
                        heap = vec![0; n];
                        &mut heap[..]
                    };
                    for (j, slot) in args.iter_mut().enumerate() {
                        let t = self.list_ref(pr.a)[j];
                        let Some(s) = self.probe_subst(bi, t, pbind) else {
                            if kind != lk::SIZED {
                                status = Status::Ambig;
                            }
                            continue 'pred;
                        };
                        *slot = s;
                    }
                    if kind == lk::SIZED && args[0] & CONST_TAG == 0 && Self::is_always_sized_kind(self.kind(args[0])) {
                        continue;
                    }
                    if self.is_trivial_copy_clone(pr.b, args) {
                        continue;
                    }
                    // Share proven positive goals with trait-method probes; never discard inherent candidates
                    // based on cached negative entries that may reflect solver limits.
                    let key = self.trait_eval_key(bi, pr.b, args, n);
                    if key.is_some_and(|k| self.trait_eval_cache.get(&k) == Some(&2)) {
                        continue;
                    }
                    self.set_body_krate(bi);
                    self.stats.solver_calls += 1;
                    let ans = self.s.eval(pr.b, args, self.bi[bi].env).ans;
                    if ans.status == Status::No {
                        return Status::No;
                    }
                    if ans.status == Status::Ambig || (ans.binds != 0 && ans.binds != UNSET) {
                        status = Status::Ambig;
                    } else if ans.status == Status::Ok && let Some(k) = key {
                        self.trait_eval_cache.insert(k, 2);
                    }
                }
                pk::PROJ => {
                    let (Some(alias), Some(term)) =
                        (self.probe_subst(bi, pr.a, pbind), self.probe_subst(bi, pr.b, pbind))
                    else {
                        status = Status::Ambig;
                        continue;
                    };
                    if (self.s.tcx.arg_flags(alias) | self.s.tcx.arg_flags(term)) & tf::HAS_INFER != 0 {
                        status = Status::Ambig;
                    } else if alias != term {
                        let st = &mut self.scratch_tmp.probe_ustate;
                        st.reset(0);
                        if !unify_tgt(&self.s.tcx, alias, term, st) {
                            return Status::No;
                        }
                    }
                }
                _ => {}
            }
        }
        status
    }

    /// Method bounds are normally checked after selection, except when multiple inherent candidates exist and a
    /// candidate's return type holds a projection (e.g. `RawList::iter` shadowing `<[T]>::iter`).
    fn inh_where_fails(&mut self, bi: usize, item: u32, pbind: &[u32]) -> bool {
        if self.w.preds_of(item).is_empty() {
            return false;
        }
        let sig = self.w.ty_of[item as usize];
        sig != 0
            && self.kind(sig) == tk::FN_PTR
            && self.list_ref(self.ent(sig)[1]).last().is_some_and(|&ret| self.s.tcx.arg_flags(ret) & tf::HAS_PROJ != 0)
            && self.inh_predicates(bi, item, pbind) == Status::No
    }

    /// Whether trait `tr` has a concrete `&ConcreteType` impl (as in same-trait autoref specialization like
    /// `impl<T: Parse> ManyhowParse<T> for &WhatType<T>`), excluding forwarding ref-blankets (`impl<T> Tr for &T`).
    fn has_concrete_ref_impl(&self, tr: u32) -> bool {
        let Some(&[a, _, e]) = self.w.tseg.get(tr as usize) else { return false };
        (a..e).any(|i| {
            let st = self.w.impls[self.w.tent[i as usize][2] as usize].self_ty;
            self.kind(st) == tk::REF && self.kind(self.ent(st)[1]) != tk::PARAM
        })
    }

    /// Whether a trait candidate fits a later probe position than step `si`, mode `mode` (an autoref of the same step,
    /// or a later step) — including the same `(tr, item)` at `m2 == 1` (`&`) when `tr` has a concrete `&ConcreteType`
    /// specialization impl (like `manyhow`'s `ManyhowParse<T>` on `WhatType<T>` vs `&WhatType<T>`), never triggering
    /// on forwarding blankets like `Iterator for &mut I` or `Clone for &T`.
    #[allow(clippy::too_many_arguments)]
    fn later_trait_fits(
        &mut self,
        bi: usize,
        steps: &[(u32, bool)],
        si: usize,
        mode: u8,
        hit: (u32, u32),
        hit_self: Option<u32>,
        tcands: &[(u32, u32)],
        pb: &mut Vec<u32>,
    ) -> bool {
        let same_trait_ref_spec = self.has_concrete_ref_impl(hit.0);
        for (sj, &(s, _)) in steps.iter().enumerate().skip(si) {
            let first = if sj == si { mode + 1 } else { 0 };
            for m2 in first..3 {
                let adj2 = self.adjusted_ty(s, m2);
                for &(tr, item) in tcands {
                    let is_same = (tr, item) == hit;
                    if is_same && !(sj > si || (m2 == 1 && same_trait_ref_spec)) {
                        continue;
                    }
                    if self.xform_match_into(item, adj2, Some(pb))
                        && (!is_same || pb.first().copied() != hit_self)
                        && self.trait_applicable(bi, tr, pb)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn trait_eval_key(&self, bi: usize, tr: u32, pbind: &[u32], ng: usize) -> Option<(u32, u32, u32, u32)> {
        if let Some(&a0) = pbind.first()
            && a0 != UNSET
            && a0 != NONE
            && a0 & CONST_TAG == 0
            && self.s.tcx.flags(a0) & (tf::HAS_INFER | tf::HAS_OPAQUE) == 0
            && self.kind(a0) != tk::CLOSURE
            && let Some(a1) = (match ng {
                1 => Some(UNSET),
                2 => {
                    let raw1 = pbind.get(1).copied().unwrap_or(UNSET);
                    if raw1 == UNSET {
                        (!self.is_const_arg(tr, 1)).then_some(UNSET)
                    } else if raw1 != NONE
                        && self.s.tcx.arg_flags(raw1) & (tf::HAS_INFER | tf::HAS_OPAQUE) == 0
                        && (raw1 & CONST_TAG != 0 || self.kind(raw1) != tk::CLOSURE)
                    {
                        Some(raw1)
                    } else {
                        None
                    }
                }
                _ => None,
            })
        {
            Some((self.cache_scope(bi), tr, a0, a1))
        } else {
            None
        }
    }

    /// `trait_applicable` with whether the evaluation proved it (`Some(true)`) or found it only ambiguous.
    fn trait_applies(&mut self, bi: usize, tr: u32, pbind: &[u32]) -> Option<bool> {
        let ng = self.w.gen_total[tr as usize] as usize;
        let cache_key = self.trait_eval_key(bi, tr, pbind, ng);
        if let Some(k) = cache_key
            && let Some(&cached) = self.trait_eval_cache.get(&k)
        {
            return match cached {
                2 => Some(true),
                1 => Some(false),
                _ => None,
            };
        }
        // Candidate applicability evaluates the impl's where-clauses too (rustc's probe does), not just its header.
        let mut buf = [0u32; 8];
        let mut heap = Vec::new();
        let args: &mut [u32] = if ng <= 8 {
            &mut buf[..ng]
        } else {
            heap.resize(ng, 0);
            &mut heap
        };
        let self_has_infer = cache_key.is_none()
            && pbind.first().is_some_and(|&a| {
                if a == 0 || a == UNSET {
                    return false;
                }
                let r = self.resolve(a);
                self.s.tcx.arg_flags(r) & tf::HAS_INFER != 0
            });
        let mut n_fresh_tail = 0usize;
        for (i, slot) in args.iter_mut().enumerate() {
            let t = pbind.get(i).copied().unwrap_or(UNSET);
            // A const parameter of the trait (`SpecNextChunk<T, const N: usize>`) gets a const variable.
            *slot = match t {
                UNSET if self.is_const_arg(tr, i) => {
                    if i > 0 {
                        n_fresh_tail += 1;
                    }
                    self.fresh_const()
                }
                UNSET => {
                    if i > 0 {
                        n_fresh_tail += 1;
                    }
                    self.fresh()
                }
                _ => t,
            };
        }
        self.use_eval = true;
        let ans = self.solve_trait_ans(bi, tr, args, false);
        self.use_eval = false;
        // If `Self` holds an unresolved infer var and the impl only succeeded by constraining a caller infer var
        // (e.g. `spez!` autoref specialization `impl Match1 for &&&Match<AnyError>` on `&&&Match<?T>`), treat the
        // candidate as unproven so Phase 0 waits for the receiver's type to settle before committing.
        let binds_self = self_has_infer
            && ans.binds != 0
            && ans.binds != UNSET
            && {
                let l = self.s.tcx.list(ans.binds);
                l.len() > n_fresh_tail && l[..l.len() - n_fresh_tail].iter().any(|&t| t != UNSET)
            };
        let out = match ans.status {
            Status::Ok => Some(!binds_self),
            Status::Ambig => Some(false),
            _ => None,
        };
        if let Some(k) = cache_key {
            let code = match out {
                Some(true) => 2,
                Some(false) => 1,
                None => 0,
            };
            self.trait_eval_cache.insert(k, code);
        }
        out
    }

    /// Collects trait method candidates in scope (plus `dyn` principal/supertraits of `steps`) for `name` into `out`.
    fn collect_tcands_into(
        &mut self,
        bi: usize,
        g: u32,
        name: u32,
        steps: &[(u32, bool)],
        dyn_traits: &mut Vec<u32>,
        out: &mut Vec<(u32, u32)>,
    ) {
        out.clear();
        let facts = self.f;
        let Some(all_for_name) = facts.methods_by_name.get(&name) else {
            return;
        };
        // Methods of the principal trait of a `dyn` receiver (and its supertraits) are candidates whether or not
        // the trait is in scope (rustc's object candidates).
        dyn_traits.clear();
        for &(s, _) in steps {
            let ss = self.shallow(s);
            if self.kind(ss) != tk::DYN {
                continue;
            }
            let p = concorde_ty::solve_cpu::tcx::dyn_parts(self.list_ref(self.ent(ss)[1])).principal;
            let mut todo = vec![p];
            let mut seen = vec![];
            while let Some(t) = todo.pop() {
                if t == NONE || t == 0 || seen.contains(&t) {
                    continue;
                }
                seen.push(t);
                if !dyn_traits.contains(&t) {
                    dyn_traits.push(t);
                }
                for pr in self.w.preds_of(t) {
                    if pr.kind == concorde_ty::consts::pk::TRAIT && pr.tags & concorde_ty::consts::pk::TAG_SUPER != 0 {
                        todo.push(pr.b);
                    }
                }
            }
        }
        let traits = self.traits_for(bi, g);
        filter_trait_cands(all_for_name, &traits, dyn_traits, out);
    }

    /// `steps`: the autoderef chain of `recv`, if the caller made it already.
    pub fn probe(&mut self, bi: usize, g: u32, recv: u32, name: u32, steps: Option<Vec<(u32, bool)>>) -> Option<Pick> {
        let mut ps = std::mem::take(&mut self.scratch_tmp.probe);
        let res = self.probe_with(bi, g, recv, name, steps, false, &mut ps);
        self.scratch_tmp.probe = ps;
        res
    }

    /// Probes trait candidates only (skipping inherent methods), used when an inherent primitive numeric method
    /// mismatches call arity while an in-scope trait method matches (e.g. `{integer}::ilog()` -> `ILog::ilog(self)`).
    pub fn probe_traits_only(
        &mut self,
        bi: usize,
        g: u32,
        recv: u32,
        name: u32,
        steps: Option<Vec<(u32, bool)>>,
    ) -> Option<Pick> {
        let mut ps = std::mem::take(&mut self.scratch_tmp.probe);
        let res = self.probe_with(bi, g, recv, name, steps, true, &mut ps);
        self.scratch_tmp.probe = ps;
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn probe_with(
        &mut self,
        bi: usize,
        g: u32,
        recv: u32,
        name: u32,
        steps: Option<Vec<(u32, bool)>>,
        skip_inherent: bool,
        ps: &mut ProbeScratch,
    ) -> Option<Pick> {
        let steps = steps.unwrap_or_else(|| self.autoderef(bi, recv).0);
        let facts = self.f;
        // rustc assembles the inherent candidates of every step's type up front, so a `&self` method of `T` already
        // matches a `&T` receiver by value at the first step (before an autoref'd trait method there does).
        // Borrow `&'w [(u32, u32)]` directly whenever at most one step has inherent methods for `name` (99%+ of
        // `&T` / `&mut T` / `Box<T>` calls), avoiding both allocation and O(n^2) dedup.
        ps.inh.clear();
        ps.param_cands.clear();
        let extra_steps = if self.bi[bi].arbitrary_self_types { self.receiver_steps(bi, &steps) } else { Vec::new() };
        let mut single_inh: Option<&'w [(u32, u32)]> = None;
        let mut inh_merged = false;
        let mut all_for_name: Option<&'w [(u32, u32)]> = None;
        for s in steps.iter().map(|&(s, _)| s).chain(extra_steps) {
            let ss = self.shallow(s);
            let simp = concorde_ty::solve_cpu::simp_of(&self.s.tcx, ss);
            if !skip_inherent
                && let Some(slice) = facts.inherent_methods.get(&(simp, name))
                && !slice.is_empty()
            {
                let sl = slice.as_slice();
                if !inh_merged {
                    match single_inh {
                        None => single_inh = Some(sl),
                        Some(prev) if prev.as_ptr() == sl.as_ptr() && prev.len() == sl.len() => {}
                        Some(prev) => {
                            ps.inh.extend_from_slice(prev);
                            inh_merged = true;
                        }
                    }
                }
                if inh_merged {
                    for &c in sl {
                        if !ps.inh.contains(&c) {
                            ps.inh.push(c);
                        }
                    }
                }
            }
            // So are the methods of the where-clauses on a type parameter of the chain (rustc's
            // `assemble_inherent_candidates_from_param`): `self.parse_ref(..)` in a default method of `TypedValueParser`
            // is `TypedValueParser::parse_ref`, not the same-named method of another trait in scope that a blanket impl
            // gives every `TypedValueParser` (clap's `AnyValueParser`).
            if self.kind(ss) == tk::PARAM {
                let all_for_name =
                    *all_for_name.get_or_insert_with(|| facts.methods_by_name.get(&name).map_or(&[], Vec::as_slice));
                if !all_for_name.is_empty() {
                    self.param_bound_traits_into(bi, ss, &mut ps.param_traits);
                    for &tr in &ps.param_traits {
                        let mut j = all_for_name.partition_point(|x| x.0 < tr);
                        while j < all_for_name.len() && all_for_name[j].0 == tr {
                            let item = all_for_name[j].1;
                            if !ps.param_cands.contains(&(tr, item, ss)) {
                                ps.param_cands.push((tr, item, ss));
                            }
                            j += 1;
                        }
                    }
                }
            }
        }
        let inh_all: &[(u32, u32)] = if inh_merged { &ps.inh } else { single_inh.unwrap_or(&[]) };
        // Trait candidates are gathered lazily: ~70-80% of calls resolve to an inherent method at step 0 and never
        // need `traits_for` / `methods_by_name` lookup.
        let mut tcands_ready = false;
        let mut unstable_pick: Option<Pick> = None;
        let pin_ergonomics = self.bi[bi].pin_ergonomics;
        for (si, &(s, _)) in steps.iter().enumerate() {
            let ss = self.shallow(s);
            // An autoderef step whose type is still unknown cannot be probed (rustc has inferred earlier statements by now).
            if self.is_unresolved_var(ss) && self.phase < 2 {
                return None;
            }
            let pin_mut = pin_ergonomics && self.pin_reborrow(ss).is_some();
            for mode in 0..5u8 {
                // A `*mut T` receiver also tries `*const T` (`fn f(self: *const Self)`), after the autorefs, and a
                // `Pin<&mut T>` one `Pin<&T>` under pin_ergonomics (`fn f(self: Pin<&Self>)`, the same pointer).
                if (mode == 3 && self.kind(ss) != tk::PTR_MUT) || (mode == 4 && !pin_mut) {
                    continue;
                }
                let adj = self.adjusted_ty(s, mode);
                if !inh_all.is_empty() {
                    let (mut inh_first, mut inh_count) = ((UNSET, false), 0u32);
                    // rustc's unstable candidates: a method of another crate marked unstable under a feature this crate
                    // does not enable is taken only when nothing stable fits (`u32::widen` against libm's `HInt::widen`).
                    let (mut unst_first, mut unst_count) = ((UNSET, false), 0u32);
                    let multi_inh = inh_all.len() > 1;
                    for &(imp, item) in inh_all {
                        // A method not visible here is no candidate (rustc's private candidates): the autoderef goes on
                        // (`bar.f()` outside `Bar`'s module reaches `Bar2::f` through `Deref`).
                        if !self.field_visible(bi, item) {
                            continue;
                        }
                        let bounded = self.imp_has_non_implied_pred(imp);
                        let matched = if bounded || multi_inh {
                            self.xform_match_into(item, adj, Some(&mut ps.pb))
                        } else {
                            self.xform_matches_bool(item, adj)
                        };
                        if !matched {
                            continue;
                        }
                        let applicable = if bounded { self.inh_predicates(bi, imp, &ps.pb) } else { Status::Ok };
                        if applicable == Status::No {
                            continue;
                        }
                        if multi_inh && self.inh_where_fails(bi, item, &ps.pb) {
                            continue;
                        }
                        if self.unstable_here(bi, item) {
                            if unst_count == 0 {
                                unst_first = (item, applicable == Status::Ambig);
                            }
                            unst_count += 1;
                        } else {
                            if inh_count == 0 {
                                inh_first = (item, applicable == Status::Ambig);
                            }
                            inh_count += 1;
                        }
                    }
                    if inh_count == 0 && unst_count > 0 {
                        if !tcands_ready {
                            self.collect_tcands_into(bi, g, name, &steps, &mut ps.dyn_traits, &mut ps.tcands);
                            tcands_ready = true;
                        }
                        let any_trait = ps.tcands.iter().any(|&(tr, item)| {
                            self.xform_match_into(item, adj, Some(&mut ps.pb)) && self.trait_applicable(bi, tr, &ps.pb)
                        });
                        if !any_trait {
                            inh_first = unst_first;
                            inh_count = unst_count;
                        }
                    }
                    if inh_count > 0 {
                        let (item, unproven) = inh_first;
                        // Several impls fit a receiver that still has unknowns: not decidable yet.
                        if inh_count > 1
                            && self.s.tcx.arg_flags(adj) & concorde_ty::consts::tf::HAS_INFER != 0
                            && self.phase < 1
                        {
                            return None;
                        }
                        // Await prior constraints on the receiver before pruning later inherent candidates (rule 465)
                        // or visible trait candidates when open bounds or a receiver-binding inherent match (such as
                        // `Pair<T, T>::pick` / `Either<T, T>::map`) might fail once the receiver finishes typing; if
                        // the receiver remains open in phase 1, inherent priority still wins.
                        if self.phase == 0
                            && self.s.tcx.arg_flags(adj) & tf::HAS_INFER != 0
                            && (unproven || self.xform_binds_infer(item, adj))
                        {
                            if self.other_mode_fits(bi, &steps, si, mode, item, inh_all) {
                                return None;
                            }
                            if !tcands_ready {
                                self.collect_tcands_into(bi, g, name, &steps, &mut ps.dyn_traits, &mut ps.tcands);
                            }
                            let released = self.bi[bi].waiting_method == g && self.bi[bi].probe_limit == NONE;
                            if !ps.tcands.is_empty() && !released {
                                self.wait_for_receiver(bi, g);
                                return None;
                            }
                        }
                        return Some(Pick { item, step: si, mode, adjusted: adj, trait_: None, steps, pbind: vec![] });
                    }
                }
                // (Their `Self` is that parameter: `self.endian()` on `&mut Self` is not `<&mut Self as Reader>`.)
                for &(tr, item, param) in &ps.param_cands {
                    if self.xform_match_into(item, adj, Some(&mut ps.pb))
                        && ps.pb.first().is_some_and(|&x| self.shallow(x) == param)
                    {
                        let pbind = vec![];
                        return Some(Pick { item, step: si, mode, adjusted: adj, trait_: Some(tr), steps, pbind });
                    }
                }
                if !tcands_ready {
                    self.collect_tcands_into(bi, g, name, &steps, &mut ps.dyn_traits, &mut ps.tcands);
                    tcands_ready = true;
                }
                if ps.tcands.is_empty() {
                    continue;
                }
                // `IntoIterator` (`#[rustc_skip_during_method_dispatch(array, boxed_slice)]`) is not a by-value
                // candidate of an array before 2021, nor of a boxed slice before 2024: `array.into_iter()` iterates by
                // reference there (the autoref'd `&[T; N]` impl).
                let skip_into_iter = mode == 0 && {
                    let ed = self.edition(bi);
                    (ed < 2021 && self.kind(ss) == tk::ARRAY) || (ed < 2024 && self.is_boxed_slice(ss))
                };
                ps.hits.clear();
                ps.unproven.clear();
                for &(tr, item) in &ps.tcands {
                    if skip_into_iter && tr == self.lang.into_iterator {
                        continue;
                    }
                    if self.xform_match_into(item, adj, Some(&mut ps.pb))
                        && let Some(proven) = self.trait_applies(bi, tr, &ps.pb)
                    {
                        // A trait method whose impl is still unproven (`Ambig`) cannot be picked while `phase < 2`
                        // when:
                        // - `Self` is an unresolved general infer var (`&?A`) or left unbound (`UNSET`) while `adj`
                        //   holds an infer var (e.g. `Pin<&mut Self>` matched against `Pin<?0>` in
                        //   `Pin::new(&mut self.io).poll_flush(cx)`), or
                        // - the receiver's autoderef chain ended at an unresolved var (`&mut ?V`, `Box<?V>`) or at a
                        //   `HAS_INFER` `Deref` ADT (`Pin<?0>`, `RefMut<?0>`, `MutexGuard<?0>`) whose `Deref::Target`
                        //   projection was `Ambig`.
                        // Phase 0/1 equalities may still decide `?0` so an inherent method on the target wins.
                        if !proven
                            && self.phase < 2
                            && (ps.pb.first().is_some_and(|&x| {
                                (x == UNSET && self.s.tcx.arg_flags(adj) & tf::HAS_INFER != 0)
                                    || (x != UNSET && self.is_unresolved_var(x))
                            }) || steps.last().is_some_and(|&(t, _)| {
                                self.is_unresolved_var(t) || self.deref_tail_open(bi, t)
                            }))
                        {
                            return None;
                        }
                        ps.hits.push((tr, item));
                        if !proven {
                            ps.unproven.push(tr);
                        }
                    }
                }
                self.shadow_supertraits(&mut ps.hits);
                // Autoref specialization (rule 640): a trait whose impl only may hold through the receiver's unknowns
                // (`Wrapper<&?E>: TryCapturePrintable` needs `?E: Copy + Debug`) while another trait fits a later
                // autoref is not decided yet: rustc has checked the receiver before the call, so it knows which.
                // (Beside rule 567's wait below, for an unproven pick while another trait has the method.)
                if ps.hits.len() == 1
                    && !ps.unproven.is_empty()
                    && self.phase < 1
                    && self.s.tcx.arg_flags(adj) & concorde_ty::consts::tf::HAS_INFER != 0
                {
                    let hit_self = self
                        .xform_match_into(ps.hits[0].1, adj, Some(&mut ps.pb))
                        .then(|| ps.pb.first().copied())
                        .flatten();
                    if self.later_trait_fits(bi, &steps, si, mode, ps.hits[0], hit_self, &ps.tcands, &mut ps.later_pb) {
                        return None;
                    }
                }
                // Unstable trait methods (`#[unstable]` in another crate, its feature not enabled here) are no
                // candidates while a stable one is found at this step or a later one (rustc keeps them for the end).
                if ps.hits.iter().any(|&(_, it)| self.unstable_here(bi, it)) {
                    if ps.hits.iter().all(|&(_, it)| self.unstable_here(bi, it)) {
                        let (tr, item) = ps.hits[0];
                        unstable_pick.get_or_insert(Pick {
                            item,
                            step: si,
                            mode,
                            adjusted: adj,
                            trait_: Some(tr),
                            steps: steps.clone(),
                            pbind: vec![],
                        });
                        continue;
                    }
                    ps.hits.retain(|&(_, it)| !self.unstable_here(bi, it));
                }
                if let Some(&(tr, item)) = ps.hits.first() {
                    if ps.hits.len() > 1
                        && self.s.tcx.arg_flags(adj) & concorde_ty::consts::tf::HAS_INFER != 0
                        && self.phase < 1
                    {
                        return None;
                    }
                    // A trait whose impl only the receiver's unknowns may make apply, while another trait in scope
                    // has a method of this name: which one applies is not known yet (rustc has checked the receiver
                    // by then). quote's `x.quote_into_iter()` on `RepInterp<?X>` took `RepIteratorExt` by value
                    // through `impl<T: Iterator> Iterator for RepInterp<T>` before `?X` was the `&[u8; 2]` that only
                    // `RepAsIteratorExt` takes (nested repetitions).
                    if ps.unproven.contains(&tr)
                        && self.phase < 1
                        && self.s.tcx.arg_flags(adj) & concorde_ty::consts::tf::HAS_INFER != 0
                        && ps.tcands.iter().any(|&(t2, _)| t2 != tr)
                    {
                        return None;
                    }
                    let pbind = vec![];
                    return Some(Pick { item, step: si, mode, adjusted: adj, trait_: Some(tr), steps, pbind });
                }
            }
        }
        unstable_pick
    }

    /// Freezes later pending items when the receiver references a local that is also used after this method call,
    /// so later expressions cannot bias the receiver before prior receiver constraints finish solving.
    fn wait_for_receiver(&mut self, bi: usize, g: u32) {
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let Some(recv) = b.first_kid(g - base) else { return };
        let end = b.end(recv) as usize;
        if b.res[recv as usize..end]
            .iter()
            .any(|&r| res::class(r) == res::LOCAL && b.res[end..].contains(&r))
        {
            self.bi[bi].waiting_method = g;
            self.bi[bi].probe_limit = base + end as u32 - 1;
        }
    }

    /// Whether an inherent candidate other than `item` accepts a later mode (autoref, autoref-mut) or a later
    /// autoderef step in `steps` (e.g. `quote 1.0.47`'s `GetSpan<T> -> GetSpanInner<T> -> GetSpanBase<T>`
    /// inherent-method autoderef specialization before `?T` resolves).
    fn other_mode_fits(
        &mut self,
        bi: usize,
        steps: &[(u32, bool)],
        si: usize,
        mode: u8,
        item: u32,
        inh: &[(u32, u32)],
    ) -> bool {
        for (sj, &(s, _)) in steps.iter().enumerate().skip(si) {
            let first = if sj == si { mode + 1 } else { 0 };
            for m2 in first..3 {
                let adj2 = self.adjusted_ty(s, m2);
                for &(_imp, it) in inh {
                    if it != item && self.field_visible(bi, it) && self.xform_matches_bool(it, adj2) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// With `arbitrary_self_types(_pointers)`, rustc assembles method candidates past the end of the deref chain: a
    /// raw pointer's pointee and `<T as Receiver>::Target` of a type that is a `Receiver` but no `Deref`
    /// (`impl Receiver for SmartPtr<T>`), so `fn f(self: SmartPtr<Self>)` of `T` and `fn g(self: *const Self)` are
    /// found on a `SmartPtr<T>` / `*const T` receiver. These steps are not picked at (no adjustment reaches them);
    /// the methods found there are matched against the receiver's own steps (`xform_matches`).
    fn receiver_steps(&mut self, bi: usize, steps: &[(u32, bool)]) -> Vec<u32> {
        let mut out = vec![];
        if !self.bi[bi].arbitrary_self_types || self.lang.receiver_target == u32::MAX {
            return out;
        }
        let mut cur = self.shallow(steps.last().unwrap().0);
        for _ in 0..6 {
            let next = match self.kind(cur) {
                tk::PTR_CONST | tk::PTR_MUT => self.ent(cur)[1],
                tk::REF | tk::REF_MUT => self.ent(cur)[1],
                tk::ADT => match self.deref_step(bi, cur) {
                    Some((t, _)) => t,
                    None => match self.solve_proj(bi, self.lang.receiver_target, &[cur]) {
                        Ok(t) => t,
                        Err(_) => break,
                    },
                },
                _ => break,
            };
            cur = self.shallow(next);
            if self.is_infer(cur) {
                break;
            }
            out.push(cur);
        }
        out
    }

    /// The probe with one candidate, `item` (rustc's `ProbeScope::Single`: a delegated fn's call of its callee, whose
    /// receiver is the target's value): the first autoderef step and mode whose adjusted receiver `item`'s `self`
    /// accepts, with a trait method's trait holding.
    pub fn probe_fixed(&mut self, bi: usize, item: u32, steps: Vec<(u32, bool)>) -> Option<Pick> {
        let p = self.w.parent(item);
        let tr = (self.w.kind(p) == dk::TRAIT).then_some(p);
        let mut found = None;
        'steps: for (si, &(s, _)) in steps.iter().enumerate() {
            let ss = self.shallow(s);
            if self.is_unresolved_var(ss) && self.phase < 2 {
                return None;
            }
            for mode in 0..3u8 {
                let adj = self.adjusted_ty(s, mode);
                if let Some(pb) = self.xform_matches(item, adj)
                    && tr.is_none_or(|tr| self.trait_applicable(bi, tr, &pb))
                {
                    found = Some((si, mode, adj, pb));
                    break 'steps;
                }
            }
        }
        let (step, mode, adjusted, pbind) = found?;
        Some(Pick { item, step, mode, adjusted, trait_: tr, steps, pbind })
    }

    /// For an argument of a delegated fn's call that the target maps (`prep/deleg.rs`, `Deleg::mapped`): the first
    /// autoderef step and mode of `steps` whose adjusted type is `want` (resolved, without variables or parameters).
    pub fn adjust_to(&mut self, item: u32, want: u32, steps: Vec<(u32, bool)>) -> Option<Pick> {
        let mut found = None;
        'steps: for (si, &(s, _)) in steps.iter().enumerate() {
            for mode in 0..3u8 {
                let adj = self.adjusted_ty(s, mode);
                if self.resolve(adj) == want {
                    found = Some((si, mode, adj));
                    break 'steps;
                }
            }
        }
        let (step, mode, adjusted) = found?;
        Some(Pick { item, step, mode, adjusted, trait_: None, steps, pbind: vec![] })
    }

    /// Whether `sup` is a supertrait of the trait `sub` (transitively; not `sub` itself).
    pub fn is_supertrait(&self, sup: u32, sub: u32) -> bool {
        let supers = |t: u32| {
            self.w
                .preds_of(t)
                .iter()
                .filter(|pr| pr.kind == concorde_ty::consts::pk::TRAIT && pr.tags & concorde_ty::consts::pk::TAG_SUPER != 0)
                .map(|pr| pr.b)
        };
        let mut first_direct = [0u32; 8];
        let mut n_dir = 0usize;
        let mut overflow = Vec::new();
        for b in supers(sub) {
            if b == sup {
                return true;
            }
            if n_dir < first_direct.len() {
                if !first_direct[..n_dir].contains(&b) {
                    first_direct[n_dir] = b;
                    n_dir += 1;
                }
            } else if !first_direct.contains(&b) && !overflow.contains(&b) {
                overflow.push(b);
            }
        }
        if n_dir == 0 {
            return false;
        }
        let mut seen: Vec<u32> = first_direct[..n_dir].iter().chain(overflow.iter()).copied().collect();
        let mut todo = seen.clone();
        while let Some(t) = todo.pop() {
            for b in supers(t) {
                if b == sup {
                    return true;
                }
                if seen.len() < 256 && !seen.contains(&b) {
                    seen.push(b);
                    todo.push(b);
                }
            }
        }
        false
    }

    /// rustc's supertrait item shadowing (`supertrait_item_shadowing`): of several `(trait, item)` candidates, those
    /// whose trait is a supertrait of another candidate's trait are dropped (`().hello()` with `trait B: A` both
    /// providing `hello` is `B::hello`). Without the feature such a call is ambiguous in rustc, so nothing changes for
    /// programs it accepts otherwise.
    pub fn shadow_supertraits(&self, hits: &mut Vec<(u32, u32)>) {
        if hits.len() < 2 {
            return;
        }
        let trs: Vec<u32> = hits.iter().map(|h| h.0).collect();
        hits.retain(|&(t, _)| !trs.iter().any(|&o| o != t && self.is_supertrait(t, o)));
    }

    /// The edition of the crate whose body `bi` is.
    pub fn edition(&self, bi: usize) -> u16 {
        self.bi[bi].edition
    }

    /// Whether `t` (shallow-resolved) is `Box<[T]>`.
    fn is_boxed_slice(&mut self, t: u32) -> bool {
        if self.kind(t) != tk::ADT || self.ent(t)[1] != self.lang.boxed {
            return false;
        }
        let Some(&inner) = self.list_ref(self.ent(t)[2]).first() else { return false };
        let inner = self.shallow(inner);
        self.kind(inner) == tk::SLICE
    }

    /// Whether `item` is unstable (`Facts::unstable`) under a feature the crate of body `bi` does not enable, and from
    /// another crate (a crate uses its own unstable items freely).
    fn unstable_here(&self, bi: usize, item: u32) -> bool {
        let Some(feat) = self.f.unstable.get(&item) else { return false };
        let kr = self.f.krate.get(self.bi[bi].def as usize).copied().unwrap_or(u32::MAX);
        if self.f.krate.get(item as usize).copied() == Some(kr) {
            return false;
        }
        !self.f.crate_features.get(kr as usize).is_some_and(|fs| fs.iter().any(|x| x == feat))
    }

    pub fn record_receiver_adjust(&mut self, node: u32, pick: &Pick) {
        for &(_, ov) in pick.steps.iter().take(pick.step + 1).skip(1) {
            self.record_adj(node, Adj::Deref { overloaded: ov });
        }
        let last = self.shallow(pick.steps[pick.step].0);
        let from_array = pick.step > 0 && self.kind(last) == tk::SLICE && {
            let prev = self.shallow(pick.steps[pick.step - 1].0);
            self.kind(prev) == tk::ARRAY
        };
        if from_array {
            self.record_adj(node, Adj::Unsize);
        }
        if pick.mode == 3 {
            self.record_adj(node, Adj::MutToConst);
        } else if pick.mode == 4 {
            // `Pin<&mut T>` as `Pin<&T>`: the same pointer.
        } else if pick.mode > 0 {
            self.record_adj(node, Adj::Borrow { mutable: pick.mode == 2 });
        } else if matches!(self.kind(last), tk::REF | tk::REF_MUT) {
            // A by-value pick on a reference receiver gets a `&*` / `&mut *` reborrow.
            let m = self.kind(last) == tk::REF_MUT;
            self.record_adj(node, Adj::Deref { overloaded: false });
            self.record_adj(node, Adj::Borrow { mutable: m });
        }
    }
}

#[cfg(test)]
mod tests;
