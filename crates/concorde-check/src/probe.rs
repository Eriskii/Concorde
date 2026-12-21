//! Method probing: autoderef steps, then per step by value / autoref / autoref-mut, inherent candidates before
//! traits in scope. Candidate tests are read-only matches (impl and trait parameters bind in a scratch state).

use crate::cx::{Adj, Chk, ProbeScratch};
use concorde_resolve::consts::dk;
use concorde_ty::consts::{CONST_TAG, NONE, UNSET, tf, tk};
use concorde_ty::solve_cpu::unify::unify_args;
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
        st.pbind.clear();
        st.pbind.resize(ng, UNSET);
        st.ivar.clear();
        st.ipat.clear();
        st.deferred.clear();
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
            let (canon, vars) = self.s.tcx.canonicalize(&[adj]);
            let matched = unify_args(&self.s.tcx, &[input0], &canon, &mut st, false)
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
        self.solve_proj(bi, self.lang.deref_target, &[s]) == Err(Status::Ambig)
    }

    fn trait_applicable(&mut self, bi: usize, tr: u32, pbind: &[u32]) -> bool {
        self.trait_applies(bi, tr, pbind).is_some()
    }

    /// When multiple inherent candidates exist across the autoderef chain (e.g. `RawList::iter` shadowing `<[T]>::iter`
    /// in `rustc_middle/src/ty/generic_args.rs:710`), check whether an inherent method whose return type holds a
    /// projection that rustc's probe normalizes (`probe.rs:2036`) has an own where-clause that definitely fails
    /// (`Status::No`) for the receiver's concrete bound parameters `pbind`.
    fn inh_where_fails(&mut self, bi: usize, item: u32, pbind: &[u32]) -> bool {
        let n_item = self.w.preds_of(item).len();
        if n_item == 0 {
            return false;
        }
        let ret_has_proj = {
            let sig = self.w.ty_of[item as usize];
            sig != 0
                && self.kind(sig) == tk::FN_PTR
                && self
                    .list_ref(self.ent(sig)[1])
                    .last()
                    .is_some_and(|&ret| self.s.tcx.arg_flags(ret) & tf::HAS_PROJ != 0)
        };
        if !ret_has_proj {
            return false;
        }
        for pi in 0..n_item {
            let pr = self.w.preds_of(item)[pi];
            if pr.kind != concorde_ty::consts::pk::TRAIT || pr.neg || pr.a == 0 {
                continue;
            }
            let raw = self.list_ref(pr.a).to_vec();
            let mut args = Vec::with_capacity(raw.len());
            let mut complete = true;
            for t in raw {
                let s = if t & CONST_TAG != 0 {
                    t
                } else if self.kind(t) == tk::PARAM {
                    let idx = self.ent(t)[1] as usize;
                    match pbind.get(idx).copied() {
                        Some(v) if v != UNSET => v,
                        _ => {
                            complete = false;
                            break;
                        }
                    }
                } else if self.s.tcx.arg_flags(t) & tf::HAS_PARAM != 0 {
                    if pbind.contains(&UNSET) {
                        complete = false;
                        break;
                    }
                    self.s.tcx.subst(t, pbind)
                } else {
                    t
                };
                if s & CONST_TAG == 0 && self.s.tcx.arg_flags(s) & tf::HAS_INFER != 0 {
                    complete = false;
                    break;
                }
                args.push(s);
            }
            if !complete {
                continue;
            }
            self.use_eval = true;
            let st = self.solve_trait_ans(bi, pr.b, &args, false).status;
            self.use_eval = false;
            if st == Status::No {
                return true;
            }
        }
        false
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
                    if is_same && !(m2 == 1 && same_trait_ref_spec) {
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

    /// `trait_applicable` with whether the evaluation proved it (`Some(true)`) or found it only ambiguous.
    fn trait_applies(&mut self, bi: usize, tr: u32, pbind: &[u32]) -> Option<bool> {
        let ng = self.w.gen_total[tr as usize] as usize;
        let cache_key = if (ng == 1
            || (ng == 2 && pbind.get(1).copied().unwrap_or(UNSET) == UNSET && !self.is_const_arg(tr, 1)))
            && let Some(&a0) = pbind.first()
            && a0 != UNSET
            && a0 != NONE
            && a0 & CONST_TAG == 0
            && self.s.tcx.flags(a0) & (tf::HAS_INFER | tf::HAS_OPAQUE) == 0
            && self.kind(a0) != tk::CLOSURE
        {
            let k = (self.cache_scope(bi), tr, a0);
            if let Some(&cached) = self.trait_eval_cache.get(&k) {
                return match cached {
                    2 => Some(true),
                    1 => Some(false),
                    _ => None,
                };
            }
            Some(k)
        } else {
            None
        };
        // Candidate applicability evaluates the impl's where-clauses too (rustc's probe does), not just its header.
        let mut buf = [0u32; 8];
        let mut heap = Vec::new();
        let args: &mut [u32] = if ng <= 8 {
            &mut buf[..ng]
        } else {
            heap.resize(ng, 0);
            &mut heap
        };
        for (i, slot) in args.iter_mut().enumerate() {
            let t = pbind.get(i).copied().unwrap_or(UNSET);
            // A const parameter of the trait (`SpecNextChunk<T, const N: usize>`) gets a const variable.
            *slot = match t {
                UNSET if self.is_const_arg(tr, i) => self.fresh_const(),
                UNSET => self.fresh(),
                _ => t,
            };
        }
        self.use_eval = true;
        let st = self.solve_trait_ans(bi, tr, args, false).status;
        self.use_eval = false;
        let out = match st {
            Status::Ok => Some(true),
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
        let res = self.probe_with(bi, g, recv, name, steps, &mut ps);
        self.scratch_tmp.probe = ps;
        res
    }

    fn probe_with(
        &mut self,
        bi: usize,
        g: u32,
        recv: u32,
        name: u32,
        steps: Option<Vec<(u32, bool)>>,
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
            if let Some(slice) = facts.inherent_methods.get(&(simp, name))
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
                    for tr in self.param_bound_traits(bi, ss) {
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
                    let (mut inh_first, mut inh_count) = (UNSET, 0u32);
                    // rustc's unstable candidates: a method of another crate marked unstable under a feature this crate
                    // does not enable is taken only when nothing stable fits (`u32::widen` against libm's `HInt::widen`).
                    let (mut unst_first, mut unst_count) = (UNSET, 0u32);
                    let multi_inh = inh_all.len() > 1;
                    for &(_imp, item) in inh_all {
                        // A method not visible here is no candidate (rustc's private candidates): the autoderef goes on
                        // (`bar.f()` outside `Bar`'s module reaches `Bar2::f` through `Deref`).
                        if !self.field_visible(bi, item) {
                            continue;
                        }
                        let matched = if multi_inh {
                            self.xform_match_into(item, adj, Some(&mut ps.pb))
                                && !self.inh_where_fails(bi, item, &ps.pb)
                        } else {
                            self.xform_matches_bool(item, adj)
                        };
                        if matched {
                            if self.unstable_here(bi, item) {
                                if unst_count == 0 {
                                    unst_first = item;
                                }
                                unst_count += 1;
                            } else {
                                if inh_count == 0 {
                                    inh_first = item;
                                }
                                inh_count += 1;
                            }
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
                        let item = inh_first;
                        // Several impls fit a receiver that still has unknowns: not decidable yet.
                        if inh_count > 1
                            && self.s.tcx.arg_flags(adj) & concorde_ty::consts::tf::HAS_INFER != 0
                            && self.phase < 1
                        {
                            return None;
                        }
                        // One impl fits by value only through the receiver's unknowns while another fits it autoref'd:
                        // rustc has checked the receiver by then, so which one applies is not known yet. Alloc's
                        // `insertion_edge.insert_fit(k, v, edge)` on `Handle<NodeRef<_, K, V, ?N>, Edge>` took the leaf
                        // impl's `insert_fit(self, ..)` over the internal one's `(&mut self, ..)`: every `BTreeMap` that
                        // split an internal node lost the edge (rule 465).
                        if self.phase < 1
                            && self.s.tcx.arg_flags(adj) & concorde_ty::consts::tf::HAS_INFER != 0
                            && self.xform_binds_infer(item, adj)
                            && self.other_mode_fits(bi, &steps, si, mode, item, inh_all)
                        {
                            return None;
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
mod tests {
    use super::xform_head_may_match;
    use crate::test_util::base_tcx;
    use concorde_ty::consts::{tk, ty};
    use concorde_ty::solve_cpu::unify::{UState, unify_args};

    #[test]
    fn xform_head_prefilter_never_rejects_unifiable_pair() {
        let mut tcx = base_tcx();
        let u8_ty = ty::UINT0;
        let u32_ty = ty::UINT0 + 2;
        let i32_ty = ty::INT0 + 2;
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let inf0 = tcx.infer(0, 0);
        let inf_int = tcx.infer(1, 1);
        let ref_u8 = tcx.mk(tk::REF, u8_ty, 0);
        let ref_mut_u8 = tcx.mk(tk::REF_MUT, u8_ty, 0);
        let ref_p0 = tcx.mk(tk::REF, p0, 0);
        let ref_mut_p0 = tcx.mk(tk::REF_MUT, p0, 0);
        let ref_inf = tcx.mk(tk::REF, inf0, 0);
        let adt_a_u8 = tcx.adt(10, &[u8_ty]);
        let adt_a_p0 = tcx.adt(10, &[p0]);
        let adt_b_u8 = tcx.adt(11, &[u8_ty]);
        let ref_adt_a_p0 = tcx.mk(tk::REF, adt_a_p0, 0);
        let ref_adt_b_u8 = tcx.mk(tk::REF, adt_b_u8, 0);
        let sl_u8 = tcx.mk(tk::SLICE, u8_ty, 0);
        let sl_p0 = tcx.mk(tk::SLICE, p0, 0);
        let ref_sl_p0 = tcx.mk(tk::REF, sl_p0, 0);
        let ref_sl_u8 = tcx.mk(tk::REF, sl_u8, 0);

        let universe = [
            ty::BOOL,
            u8_ty,
            u32_ty,
            i32_ty,
            ty::ERROR,
            p0,
            inf0,
            inf_int,
            ref_u8,
            ref_mut_u8,
            ref_p0,
            ref_mut_p0,
            ref_inf,
            adt_a_u8,
            adt_a_p0,
            adt_b_u8,
            ref_adt_a_p0,
            ref_adt_b_u8,
            sl_u8,
            ref_sl_p0,
            ref_sl_u8,
        ];
        for &pat in &universe {
            for &arg in &universe {
                let (canon, _) = tcx.canonicalize(&[arg]);
                let mut st = UState::new(2);
                let unified = unify_args(&tcx, &[pat], &canon, &mut st, false);
                let may = xform_head_may_match(&tcx, pat, arg, 0);
                if unified {
                    assert!(may, "prefilter rejected unifiable pair pat={pat} arg={arg}");
                }
            }
        }
        // Confirm common mode/ADT mismatches are rejected without touching `canonicalize` / `UState`.
        assert!(!xform_head_may_match(&tcx, ref_p0, adt_a_u8, 0));
        assert!(!xform_head_may_match(&tcx, ref_mut_p0, ref_u8, 0));
        assert!(!xform_head_may_match(&tcx, adt_a_p0, adt_b_u8, 0));
        assert!(!xform_head_may_match(&tcx, ref_adt_a_p0, ref_adt_b_u8, 0));
        assert!(!xform_head_may_match(&tcx, u8_ty, u32_ty, 0));
    }

    #[test]
    fn filter_trait_cands_galloping_matches_linear_filter() {
        use super::filter_trait_cands;
        let all: Vec<(u32, u32)> = vec![
            (1, 10),
            (3, 30),
            (3, 31),
            (5, 50),
            (10, 100),
            (10, 101),
            (10, 102),
            (15, 150),
            (20, 200),
            (25, 250),
            (30, 300),
        ];
        for (traits, dyn_traits) in [
            (&[][..], &[][..]),
            (&[3u32, 10, 25][..], &[][..]),
            (&[0u32, 1, 3, 3, 10, 30, 99][..], &[][..]),
            (&[1u32, 3, 5, 10, 15, 20, 25, 30][..], &[][..]),
            (&[3u32][..], &[20u32, 5][..]),
        ] {
            let expected: Vec<(u32, u32)> = all
                .iter()
                .copied()
                .filter(|(t, _)| traits.binary_search(t).is_ok() || dyn_traits.contains(t))
                .collect();
            let mut got = vec![(999, 999)];
            filter_trait_cands(&all, traits, dyn_traits, &mut got);
            assert_eq!(got, expected, "mismatch for traits={traits:?} dyn={dyn_traits:?}");
        }
    }

    /// Reproduces `strum_macros`'s `for (_, arms) in built_arms.iter_mut() { if arms.len() ... }`:
    /// in Phase 1 before `FromIterator` binds `?V = Vec<T>`, `&mut ?V` matches blanket
    /// `impl<I: ExactSizeIterator> ExactSizeIterator for &mut I` with `Status::Ambig` (`!proven`)
    /// and `Self = &mut ?V`. Probing must wait in Phase 1 instead of locking `ExactSizeIterator::len`
    /// so inherent `Vec::len` wins once `?V` resolves, while still falling back in Phase 2 if `?V` stays open.
    #[test]
    fn probe_waits_in_phase_1_for_unproven_blanket_impl_on_ref_mut_infer() {
        use crate::ast::{Body, NONE};
        use crate::cx::{Chk, Lang};
        use crate::test_util::{def, empty_facts, empty_world, fn_sig, impl_rec};
        use concorde_resolve::consts::dk;
        use concorde_ty::consts::pk as ppk;
        use concorde_ty::solve_cpu::world::Pred;
        use concorde_ty::solve_cpu::{Solver, simp_of};

        let mut tcx = base_tcx();
        let usize_ty = ty::UINT0 + 5;
        let u8_ty = ty::UINT0;
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let ref_p0 = tcx.mk(tk::REF, p0, 0);
        let ref_mut_p0 = tcx.mk(tk::REF_MUT, p0, 0);
        let vec_p0 = tcx.adt(4, &[p0]);
        let ref_vec_p0 = tcx.mk(tk::REF, vec_p0, 0);
        let vec_u8 = tcx.adt(4, &[u8_ty]);
        let trait_len_sig = fn_sig(&mut tcx, &[ref_p0], usize_ty);
        let vec_len_sig = fn_sig(&mut tcx, &[ref_vec_p0], usize_ty);
        let caller_sig = fn_sig(&mut tcx, &[], ty::UNIT);
        let pred_i_exact = tcx.intern_list(&[p0]);
        let impl_tref = tcx.intern_list(&[ref_mut_p0]);
        tcx.freeze();

        // Defs: 0=mod, 1=trait ExactSizeIterator, 2=ExactSizeIterator::len,
        //       3=impl<I: ExactSizeIterator> ExactSizeIterator for &mut I,
        //       4=struct VecLike<T>, 5=impl<T> VecLike<T>, 6=VecLike::len, 7=fn caller
        let mut w = empty_world(8);
        w.defs[0] = def(dk::MOD, NONE, 0);
        w.defs[1] = def(dk::TRAIT, 0, 0);
        w.gen_total[1] = 1;
        w.defs[2] = def(dk::ASSOC_FN, 1, 1);
        (w.gen_total[2], w.ty_of[2]) = (1, trait_len_sig);
        w.defs[3] = def(dk::IMPL, 0, 0);
        (w.gen_total[3], w.gen_own[3], w.impl_trait[3], w.ty_of[3]) = (1, 1, 1, ref_mut_p0);
        w.defs[4] = def(dk::STRUCT, 0, 0);
        (w.gen_total[4], w.gen_own[4]) = (1, 1);
        w.defs[5] = def(dk::IMPL, 0, 0);
        (w.gen_total[5], w.gen_own[5], w.ty_of[5]) = (1, 1, vec_p0);
        w.defs[6] = def(dk::ASSOC_FN, 5, 1);
        (w.gen_total[6], w.ty_of[6]) = (1, vec_len_sig);
        w.defs[7] = def(dk::FN, 0, 0);
        w.ty_of[7] = caller_sig;

        w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: pred_i_exact, b: 1 });
        w.pred_first[3] = 0;
        w.pred_count[3] = 1;

        let simp_ref_mut = simp_of(&tcx, ref_mut_p0);
        let simp_vec = simp_of(&tcx, vec_p0);
        w.impls.push(impl_rec(3, 1, ref_mut_p0, simp_ref_mut, impl_tref));
        w.tent = vec![[1, simp_ref_mut, 0]];
        w.tseg[1] = [0, NONE, 1];

        let mut f = empty_facts(&w);
        f.has_self[2] = true;
        f.has_self[6] = true;
        f.methods_by_name.insert(1, vec![(1, 2)]);
        f.scope_traits.insert(0, vec![1]);
        f.inherent_methods.insert((simp_vec, 1), vec![(5, 6)]);

        let lang = Lang::new(&f);
        let b = Body { def: 7, ..Default::default() };
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);

        let v = chk.fresh();
        let ref_mut_v = chk.ref_(v, true);

        // Phase 1 with `?V` unresolved: must wait rather than picking unproven `ExactSizeIterator::len`.
        chk.phase = 1;
        assert!(
            chk.probe(0, 0, ref_mut_v, 1, None).is_none(),
            "phase 1 must not pick unproven blanket impl on &mut ?V"
        );

        // Phase 2 fallback still selects `ExactSizeIterator::len` if `?V` never resolves.
        chk.phase = 2;
        let fallback_pick = chk.probe(0, 0, ref_mut_v, 1, None).expect("phase 2 should fall back to blanket impl");
        assert_eq!((fallback_pick.item, fallback_pick.trait_), (2, Some(1)));

        // Once `?V` unifies with `VecLike<u8>` during Phase 1, inherent `VecLike::len` wins.
        chk.phase = 1;
        chk.unify(v, vec_u8);
        chk.inf.drain(&mut chk.s.tcx);
        let resolved = chk.resolve(ref_mut_v);
        let pick = chk.probe(0, 0, resolved, 1, None).expect("resolved &mut VecLike<u8> must pick inherent len");
        assert_eq!((pick.item, pick.trait_), (6, None));
    }

    /// Reproduces `quote 1.0.47` (`#1444`): `GetSpan<T> --Deref--> GetSpanInner<T>` where `impl GetSpan<u32>` has
    /// `into_span(self)` and `impl GetSpanInner<bool>` has `into_span(&self)`. In Phase 0 with `?T` still open,
    /// `other_mode_fits` must scan later autoderef steps so `GetSpan<?T>.into_span()` waits rather than locking
    /// `GetSpan<u32>::into_span` on `GetSpan<bool>`.
    #[test]
    fn other_mode_fits_waits_for_later_deref_step_specialization() {
        use crate::ast::{Body, NONE};
        use crate::cx::{Chk, Lang};
        use crate::test_util::{def, empty_facts, empty_world, fn_sig, impl_rec};
        use concorde_resolve::consts::dk;
        use concorde_ty::solve_cpu::world::NS_TYPE;
        use concorde_ty::solve_cpu::{Solver, simp_of};

        let mut tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        // Defs: 0=mod, 1=trait Deref, 2=Deref::Target, 3=struct GetSpan<T>, 4=struct GetSpanInner<T>,
        //       5=impl<T> Deref for GetSpan<T>, 6=type Target = GetSpanInner<T>,
        //       7=impl GetSpan<u32>, 8=into_span(self),
        //       9=impl GetSpanInner<bool>, 10=into_span(&self), 11=fn caller
        let gs_p0 = tcx.adt(3, &[p0]);
        let gsi_p0 = tcx.adt(4, &[p0]);
        let gs_u32 = tcx.adt(3, &[u32_ty]);
        let gsi_bool = tcx.adt(4, &[ty::BOOL]);
        let ref_gsi_bool = tcx.mk(tk::REF, gsi_bool, 0);
        let gs_bool = tcx.adt(3, &[ty::BOOL]);
        let sig_gs = fn_sig(&mut tcx, &[gs_u32], u32_ty);
        let sig_gsi = fn_sig(&mut tcx, &[ref_gsi_bool], u32_ty);
        let caller_sig = fn_sig(&mut tcx, &[], ty::UNIT);
        let deref_tref = tcx.intern_list(&[gs_p0]);
        tcx.freeze();

        let mut w = empty_world(12);
        w.defs[0] = def(dk::MOD, NONE, 0);
        w.defs[1] = def(dk::TRAIT, 0, 0);
        w.gen_total[1] = 1;
        w.defs[2] = def(dk::ASSOC_TY, 1, 0);
        w.gen_total[2] = 1;
        w.defs[3] = def(dk::STRUCT, 0, 0);
        (w.gen_total[3], w.gen_own[3]) = (1, 1);
        w.defs[4] = def(dk::STRUCT, 0, 0);
        (w.gen_total[4], w.gen_own[4]) = (1, 1);
        w.defs[5] = def(dk::IMPL, 0, 0);
        (w.gen_total[5], w.gen_own[5], w.impl_trait[5], w.ty_of[5]) = (1, 1, 1, gs_p0);
        w.defs[6] = def(dk::ASSOC_TY, 5, 0);
        (w.gen_total[6], w.ty_of[6]) = (1, gsi_p0);
        w.defs[7] = def(dk::IMPL, 0, 0);
        w.ty_of[7] = gs_u32;
        w.defs[8] = def(dk::ASSOC_FN, 7, 1);
        w.ty_of[8] = sig_gs;
        w.defs[9] = def(dk::IMPL, 0, 0);
        w.ty_of[9] = gsi_bool;
        w.defs[10] = def(dk::ASSOC_FN, 9, 1);
        w.ty_of[10] = sig_gsi;
        w.defs[11] = def(dk::FN, 0, 0);
        w.ty_of[11] = caller_sig;

        w.assoc.insert((1, NS_TYPE | 0), 2);
        w.assoc.insert((5, NS_TYPE | 0), 6);
        let simp_gs = simp_of(&tcx, gs_p0);
        let simp_gsi = simp_of(&tcx, gsi_p0);
        w.impls.push(impl_rec(5, 1, gs_p0, simp_gs, deref_tref));
        w.tent = vec![[1, simp_gs, 0]];
        w.tseg[1] = [0, NONE, 1];

        let mut f = empty_facts(&w);
        f.syms = vec!["Target".into(), "into_span".into()];
        f.has_self[8] = true;
        f.has_self[10] = true;
        f.inherent_methods.insert((simp_gs, 1), vec![(7, 8)]);
        f.inherent_methods.insert((simp_gsi, 1), vec![(9, 10)]);

        let mut lang = Lang::new(&f);
        (lang.deref, lang.deref_target) = (1, 2);
        let b = Body { def: 11, ..Default::default() };
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);

        let v = chk.fresh();
        let gs_v = chk.adt(3, &[v]);
        // Phase 0 with `?T` unresolved: must wait because `GetSpanInner<bool>::into_span` fits at deref step 1.
        assert!(
            chk.probe(0, 0, gs_v, 1, None).is_none(),
            "phase 0 must wait when a later autoderef step has another inherent candidate"
        );
        // Once `?T` resolves to `bool`, probing picks `GetSpanInner<bool>::into_span` at step 1, mode 1 (`&self`).
        chk.unify(v, ty::BOOL);
        chk.inf.drain(&mut chk.s.tcx);
        let pick = chk.probe(0, 0, gs_bool, 1, None).expect("resolved GetSpan<bool> must pick GetSpanInner::into_span");
        assert_eq!((pick.item, pick.step, pick.mode), (10, 1, 1));
    }

    /// Regression for `rustc_mir_build/src/builder/matches/mod.rs:1900,1918`:
    /// an unconditional generic inherent impl (`impl<T> VecLike<T> { fn as_mut_slice(&mut self) }`) must NOT wait in
    /// Phase 0 just because a later deref step (`[T]`) also defines `as_mut_slice(&mut self)`.
    #[test]
    fn generic_inherent_impl_does_not_wait_for_later_deref_step() {
        use crate::ast::{Body, NONE};
        use crate::cx::{Chk, Lang};
        use crate::test_util::{def, empty_facts, empty_world, fn_sig, impl_rec};
        use concorde_resolve::consts::dk;
        use concorde_ty::solve_cpu::world::NS_TYPE;
        use concorde_ty::solve_cpu::{Solver, simp_of};

        let mut tcx = base_tcx();
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let vec_p0 = tcx.adt(3, &[p0]);
        let sl_p0 = tcx.mk(tk::SLICE, p0, 0);
        let mut_vec_p0 = tcx.mk(tk::REF_MUT, vec_p0, 0);
        let mut_sl_p0 = tcx.mk(tk::REF_MUT, sl_p0, 0);
        let sig_vec = fn_sig(&mut tcx, &[mut_vec_p0], mut_sl_p0);
        let sig_sl = fn_sig(&mut tcx, &[mut_sl_p0], mut_sl_p0);
        let caller_sig = fn_sig(&mut tcx, &[], ty::UNIT);
        let deref_tref = tcx.intern_list(&[vec_p0]);
        tcx.freeze();

        // Defs: 0=mod, 1=Deref, 2=Target, 3=VecLike<T>, 4=impl<T> Deref for VecLike<T>, 5=Target=[T],
        //       6=impl<T> VecLike<T>, 7=VecLike::as_mut_slice, 8=impl<T> [T], 9=slice::as_mut_slice, 10=fn caller
        let mut w = empty_world(11);
        w.defs[0] = def(dk::MOD, NONE, 0);
        w.defs[1] = def(dk::TRAIT, 0, 0);
        w.gen_total[1] = 1;
        w.defs[2] = def(dk::ASSOC_TY, 1, 0);
        w.gen_total[2] = 1;
        w.defs[3] = def(dk::STRUCT, 0, 0);
        (w.gen_total[3], w.gen_own[3]) = (1, 1);
        w.defs[4] = def(dk::IMPL, 0, 0);
        (w.gen_total[4], w.gen_own[4], w.impl_trait[4], w.ty_of[4]) = (1, 1, 1, vec_p0);
        w.defs[5] = def(dk::ASSOC_TY, 4, 0);
        (w.gen_total[5], w.ty_of[5]) = (1, sl_p0);
        w.defs[6] = def(dk::IMPL, 0, 0);
        (w.gen_total[6], w.gen_own[6], w.ty_of[6]) = (1, 1, vec_p0);
        w.defs[7] = def(dk::ASSOC_FN, 6, 1);
        (w.gen_total[7], w.ty_of[7]) = (1, sig_vec);
        w.defs[8] = def(dk::IMPL, 0, 0);
        (w.gen_total[8], w.gen_own[8], w.ty_of[8]) = (1, 1, sl_p0);
        w.defs[9] = def(dk::ASSOC_FN, 8, 1);
        (w.gen_total[9], w.ty_of[9]) = (1, sig_sl);
        w.defs[10] = def(dk::FN, 0, 0);
        w.ty_of[10] = caller_sig;

        w.assoc.insert((1, NS_TYPE | 0), 2);
        w.assoc.insert((4, NS_TYPE | 0), 5);
        let simp_vec = simp_of(&tcx, vec_p0);
        let simp_sl = simp_of(&tcx, sl_p0);
        w.impls.push(impl_rec(4, 1, vec_p0, simp_vec, deref_tref));
        w.tent = vec![[1, simp_vec, 0]];
        w.tseg[1] = [0, NONE, 1];

        let mut f = empty_facts(&w);
        f.syms = vec!["Target".into(), "as_mut_slice".into()];
        f.has_self[7] = true;
        f.has_self[9] = true;
        f.inherent_methods.insert((simp_vec, 1), vec![(6, 7)]);
        f.inherent_methods.insert((simp_sl, 1), vec![(8, 9)]);

        let mut lang = Lang::new(&f);
        (lang.deref, lang.deref_target) = (1, 2);
        let b = Body { def: 10, ..Default::default() };
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);

        let v = chk.fresh();
        let vec_v = chk.adt(3, &[v]);
        let pick = chk
            .probe(0, 0, vec_v, 1, None)
            .expect("unconditional generic VecLike::as_mut_slice must resolve in Phase 0");
        assert_eq!((pick.item, pick.step, pick.mode), (7, 0, 2));
    }

    /// Regression for `rustc_hir_typeck::expr_use_visitor` (`#1532` / `#1533`):
    /// a rigid projection receiver `P = <C as Ctx>::Handle` with `P: Deref<Target = Inner>` calling
    /// `Inner::get(&self)` must NOT false-match `&Inner` at step 0 (`&P`) and skip `Deref::deref`; it must
    /// advance to step 1 and record `[Adj::Deref { overloaded: true }, Adj::Borrow { mutable: false }]`.
    /// Likewise `Pin<&P>` must not match `Pin<&Inner>` via deferred unification.
    #[test]
    fn rigid_projection_deref_receiver_does_not_false_match_target_method_at_step_0() {
        use crate::ast::{NONE, k};
        use crate::cx::{Adj, Chk, Lang};
        use crate::exec::Verdict;
        use crate::test_util::{Ast, def, empty_facts, empty_world, fn_sig};
        use concorde_resolve::consts::dk;
        use concorde_ty::consts::pk as ppk;
        use concorde_ty::solve_cpu::world::{NS_TYPE, Pred};
        use concorde_ty::solve_cpu::{Solver, simp_of};

        let mut tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        // Defs:
        //   0=mod, 1=trait Deref, 2=Deref::Target, 3=struct Inner, 4=impl Inner, 5=Inner::get(&self) -> u32,
        //   6=trait Ctx, 7=Ctx::Handle, 8=struct Pin<T>, 9=impl Inner (pin), 10=Inner::get_pin(self: Pin<&Self>) -> u32,
        //   11=fn read<C: Ctx>(h: <C as Ctx>::Handle) -> u32
        let inner_ty = tcx.adt(3, &[]);
        let ref_inner = tcx.mk(tk::REF, inner_ty, 0);
        let sig_get = fn_sig(&mut tcx, &[ref_inner], u32_ty);
        let pin_ref_inner = tcx.adt(8, &[ref_inner]);
        let sig_get_pin = fn_sig(&mut tcx, &[pin_ref_inner], u32_ty);

        let handle_proj = tcx.alias(7, &[p0]);
        let ref_handle = tcx.mk(tk::REF, handle_proj, 0);
        let pin_ref_handle = tcx.adt(8, &[ref_handle]);
        let deref_target_proj = tcx.alias(2, &[handle_proj]);
        let deref_pred_list = tcx.intern_list(&[handle_proj]);
        let ctx_pred_list = tcx.intern_list(&[p0]);
        let read_sig = fn_sig(&mut tcx, &[handle_proj], u32_ty);
        tcx.freeze();

        let mut w = empty_world(12);
        w.defs[0] = def(dk::MOD, NONE, 0);
        w.defs[1] = def(dk::TRAIT, 0, 0);
        w.gen_total[1] = 1;
        w.defs[2] = def(dk::ASSOC_TY, 1, 0);
        w.gen_total[2] = 1;
        w.defs[3] = def(dk::STRUCT, 0, 0);
        w.defs[4] = def(dk::IMPL, 0, 0);
        w.ty_of[4] = inner_ty;
        w.defs[5] = def(dk::ASSOC_FN, 4, 1);
        w.ty_of[5] = sig_get;
        w.defs[6] = def(dk::TRAIT, 0, 0);
        w.gen_total[6] = 1;
        w.defs[7] = def(dk::ASSOC_TY, 6, 0);
        w.gen_total[7] = 1;
        w.defs[8] = def(dk::STRUCT, 0, 0);
        (w.gen_total[8], w.gen_own[8]) = (1, 1);
        w.defs[9] = def(dk::IMPL, 0, 0);
        w.ty_of[9] = inner_ty;
        w.defs[10] = def(dk::ASSOC_FN, 9, 2);
        w.ty_of[10] = sig_get_pin;
        w.defs[11] = def(dk::FN, 0, 0);
        (w.gen_total[11], w.gen_own[11], w.ty_of[11]) = (1, 1, read_sig);

        w.assoc.insert((1, NS_TYPE | 0), 2);
        w.preds = vec![
            Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, a: ctx_pred_list, b: 6, neg: false },
            Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, a: deref_pred_list, b: 1, neg: false },
            Pred { kind: ppk::PROJ, tags: ppk::TAG_PRED, a: deref_target_proj, b: inner_ty, neg: false },
        ];
        w.pred_first[11] = 0;
        w.pred_count[11] = 3;

        let simp_inner = simp_of(&tcx, inner_ty);
        let mut f = empty_facts(&w);
        f.syms = vec!["Target".into(), "get".into(), "get_pin".into()];
        f.has_self[5] = true;
        f.has_self[10] = true;
        f.inherent_methods.insert((simp_inner, 1), vec![(4, 5)]);
        f.inherent_methods.insert((simp_inner, 2), vec![(9, 10)]);

        let mut lang = Lang::new(&f);
        (lang.deref, lang.deref_target, lang.pin) = (1, 2, 8);

        let mut recv_node = 0u32;
        let b = Ast::fn_body(11, 0, 1, |a, blk, p| {
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, s| {
                a.wrap(k::E_METHOD, 0, 1, s, |a, m| {
                    recv_node = a.local(m, p[0]);
                    a.node(k::PATH_SEG, 0, 1, m);
                });
            });
        });

        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        // Direct receiver checks: `&P` must not match `&Inner`, and `Pin<&P>` must not match `Pin<&Inner>`.
        assert!(!chk.xform_matches_bool(5, ref_handle), "&P must not match Inner::get(&self)");
        assert!(!chk.xform_matches_bool(10, pin_ref_handle), "Pin<&P> must not match Inner::get_pin(Pin<&Self>)");
        let pick = chk.probe(0, 0, handle_proj, 1, None).expect("P: Deref<Target = Inner> must resolve Inner::get");
        assert_eq!((pick.item, pick.step, pick.mode), (5, 1, 1), "must deref to step 1 before borrowing &self");

        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert!(matches!(verdicts[0], Verdict::Clean), "expected Clean, got {:?}", verdicts[0]);
        assert_eq!(
            typed[0].adj.get(&recv_node).map(Vec::as_slice),
            Some(&[Adj::Deref { overloaded: true }, Adj::Borrow { mutable: false }][..]),
            "receiver must apply overloaded Deref::deref before Borrow"
        );
    }

    /// `Pin::new(&mut self.io).poll_flush()` (`hyper` `proto/h1/conn.rs:859`): while `Pin::new` still has return type
    /// `Pin<?0>`, matching `Write::poll_flush(self: Pin<&mut Self>)` leaves `ps.pb[0] == UNSET` (and a blanket
    /// `impl<P: Deref> Write2 for Pin<P>` has `Pin<?0>` with `Ambig` `Deref::Target`). Both unproven candidates must
    /// defer while `phase < 2` so `?0 = &mut Buffered` resolves and inherent `Buffered::poll_flush(&mut self)` wins.
    #[test]
    fn pin_infer_receiver_defers_unproven_pin_self_trait_method_until_target_resolves() {
        use crate::ast::{NONE, k};
        use crate::cx::{Chk, Lang};
        use crate::exec::Verdict;
        use crate::test_util::{Ast, base_tcx, def, empty_facts, empty_world, fn_sig, impl_rec};
        use concorde_resolve::consts::dk;
        use concorde_ty::consts::{pk as ppk, tk, ty};
        use concorde_ty::solve_cpu::world::{NS_TYPE, NS_VALUE, Pred};
        use concorde_ty::solve_cpu::{Solver, simp_of};

        let mut tcx = base_tcx();
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        // Defs: 0=mod, 1=trait Deref, 2=Deref::Target, 3=struct Pin<P>, 4=impl<P: Deref> Deref for Pin<P>,
        //       5=assoc type Pin::Target = P::Target, 6=impl<T> Deref for &mut T, 7=assoc type Target = T,
        //       8=fn Pin::new<P>(P) -> Pin<P>, 9=trait Write { fn poll_flush(self: Pin<&mut Self>) },
        //       10=Write::poll_flush, 11=trait Write2 { fn flush2(&self) }, 12=Write2::flush2,
        //       13=impl<P: Deref> Write2 for Pin<P> where P::Target: Write2, 14=struct Buffered,
        //       15=impl Buffered, 16=Buffered::poll_flush(&mut self), 17=fn test(b: &mut Buffered)
        let pin_p0 = tcx.adt(3, &[p0]);
        let ref_mut_p0 = tcx.mk(tk::REF_MUT, p0, 0);
        let pin_ref_mut_p0 = tcx.adt(3, &[ref_mut_p0]);
        let ref_p0 = tcx.mk(tk::REF, p0, 0);
        let deref_p0_args = tcx.intern_list(&[p0]);
        let deref_pin_args = tcx.intern_list(&[pin_p0]);
        let deref_ref_mut_args = tcx.intern_list(&[ref_mut_p0]);
        let p0_target = tcx.alias(2, &[p0]);
        let write2_pin_args = tcx.intern_list(&[pin_p0]);
        let write2_target_args = tcx.intern_list(&[p0_target]);
        let buffered_ty = tcx.adt(14, &[]);
        let ref_mut_buf = tcx.mk(tk::REF_MUT, buffered_ty, 0);

        let sig_pin_new = fn_sig(&mut tcx, &[p0], pin_p0);
        let sig_write_flush = fn_sig(&mut tcx, &[pin_ref_mut_p0], ty::UNIT);
        let sig_write2_flush = fn_sig(&mut tcx, &[ref_p0], ty::UNIT);
        let sig_buf_flush = fn_sig(&mut tcx, &[ref_mut_buf], ty::UNIT);
        let sig_test = fn_sig(&mut tcx, &[ref_mut_buf], ty::UNIT);
        tcx.freeze();

        let (sym_target, sym_poll_flush, sym_flush2) = (0u32, 1u32, 2u32);
        let mut w = empty_world(18);
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::TRAIT, 0, 0),
            def(dk::ASSOC_TY, 1, sym_target),
            def(dk::STRUCT, 0, 0),
            def(dk::IMPL, 0, 0),
            def(dk::ASSOC_TY, 4, sym_target),
            def(dk::IMPL, 0, 0),
            def(dk::ASSOC_TY, 6, sym_target),
            def(dk::FN, 0, 0),
            def(dk::TRAIT, 0, 0),
            def(dk::ASSOC_FN, 9, sym_poll_flush),
            def(dk::TRAIT, 0, 0),
            def(dk::ASSOC_FN, 11, sym_flush2),
            def(dk::IMPL, 0, 0),
            def(dk::STRUCT, 0, 0),
            def(dk::IMPL, 0, 0),
            def(dk::ASSOC_FN, 15, sym_poll_flush),
            def(dk::FN, 0, 0),
        ];
        (w.gen_total[1], w.gen_total[2]) = (1, 1);
        (w.gen_total[3], w.gen_own[3]) = (1, 1);
        (w.gen_total[4], w.gen_own[4], w.impl_trait[4], w.ty_of[4]) = (1, 1, 1, pin_p0);
        (w.gen_total[5], w.ty_of[5]) = (1, p0_target);
        (w.gen_total[6], w.gen_own[6], w.impl_trait[6], w.ty_of[6]) = (1, 1, 1, ref_mut_p0);
        (w.gen_total[7], w.ty_of[7]) = (1, p0);
        (w.gen_total[8], w.gen_own[8], w.ty_of[8]) = (1, 1, sig_pin_new);
        (w.gen_total[9], w.gen_total[10], w.ty_of[10]) = (1, 1, sig_write_flush);
        (w.gen_total[11], w.gen_total[12], w.ty_of[12]) = (1, 1, sig_write2_flush);
        (w.gen_total[13], w.gen_own[13], w.impl_trait[13], w.ty_of[13]) = (1, 1, 11, pin_p0);
        (w.ty_of[15], w.ty_of[16], w.ty_of[17]) = (buffered_ty, sig_buf_flush, sig_test);

        w.preds = vec![
            Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: deref_p0_args, b: 1 },
            Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: deref_p0_args, b: 1 },
            Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: write2_target_args, b: 11 },
        ];
        (w.pred_first[4], w.pred_count[4]) = (0, 1);
        (w.pred_first[13], w.pred_count[13]) = (1, 2);

        w.assoc.insert((1, NS_TYPE | sym_target), 2);
        w.assoc.insert((4, NS_TYPE | sym_target), 5);
        w.assoc.insert((6, NS_TYPE | sym_target), 7);
        w.assoc.insert((9, NS_VALUE | sym_poll_flush), 10);
        w.assoc.insert((11, NS_VALUE | sym_flush2), 12);
        w.assoc.insert((15, NS_VALUE | sym_poll_flush), 16);

        let (simp_pin, simp_rm, simp_buf) =
            (simp_of(&tcx, pin_p0), simp_of(&tcx, ref_mut_p0), simp_of(&tcx, buffered_ty));
        w.impls.push(impl_rec(4, 1, pin_p0, simp_pin, deref_pin_args));
        w.impls.push(impl_rec(6, 1, ref_mut_p0, simp_rm, deref_ref_mut_args));
        w.impls.push(impl_rec(13, 11, pin_p0, simp_pin, write2_pin_args));
        w.impls.push(impl_rec(15, NONE, buffered_ty, simp_buf, 0));
        // `w.tent` entries per trait must be sorted by `simp`.
        let mut deref_tent = vec![[1, simp_pin, 0], [1, simp_rm, 1]];
        deref_tent.sort_by_key(|e| e[1]);
        w.tent = vec![deref_tent[0], deref_tent[1], [11, simp_pin, 2]];
        w.tseg[1] = [0, NONE, 2];
        w.tseg[11] = [2, NONE, 3];

        let mut f = empty_facts(&w);
        f.syms = vec!["Target".into(), "poll_flush".into(), "flush2".into()];
        (f.has_self[10], f.has_self[12], f.has_self[16]) = (true, true, true);
        f.scope_traits.insert(0, vec![9, 11]);
        f.methods_by_name.insert(sym_poll_flush, vec![(9, 10)]);
        f.methods_by_name.insert(sym_flush2, vec![(11, 12)]);
        f.inherent_methods.insert((simp_buf, sym_poll_flush), vec![(15, 16)]);

        let mut lang = Lang::new(&f);
        (lang.deref, lang.deref_target, lang.pin) = (1, 2, 3);

        // fn test(b: &mut Buffered) { Pin::new(b).poll_flush() }
        let mut mc_node = 0u32;
        let b = Ast::fn_body(17, 0, 1, |a, blk, ps| {
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, st| {
                mc_node = a.wrap(k::E_METHOD, 0, 0, st, |a, mc| {
                    a.wrap(k::E_CALL, 0, 0, mc, |a, c| {
                        a.def_path(c, 8);
                        a.local(c, ps[0]);
                    });
                    a.node(k::PATH_SEG, 0, sym_poll_flush, mc);
                    mc
                });
            });
        });

        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        let v0 = chk.fresh();
        let pin_v0 = chk.adt(3, &[v0]);
        assert!(
            chk.probe(0, 0, pin_v0, sym_poll_flush, None).is_none(),
            "Pin<?0>.poll_flush() must defer unproven Write::poll_flush(self: Pin<&mut Self>) in phase 0"
        );
        assert!(
            chk.probe(0, 0, pin_v0, sym_flush2, None).is_none(),
            "Pin<?0>.flush2() must defer unproven blanket Write2 for Pin<P> while Deref::Target is Ambig"
        );

        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean], "Pin::new(b).poll_flush() must be Clean: {:?}", verdicts[0]);
        assert_eq!(
            typed[0].callee.get(&mc_node).map(|c| c.0),
            Some(16),
            "must resolve to inherent Buffered::poll_flush (16), not Write::poll_flush (10)"
        );
    }
}
