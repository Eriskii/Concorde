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
        // A projection that stays rigid (`<P as Pattern>::Searcher`) is an opaque type: only a bare `Self` accepts it.
        if matches!(self.kind(adj), tk::ALIAS_PROJ | tk::ALIAS_OPAQUE) && self.kind(input0) != tk::PARAM {
            return false;
        }
        if !xform_head_may_match(&self.s.tcx, input0, adj, 0) {
            return false;
        }
        let ng = self.w.gen_total[item as usize] as usize;
        // Fast path for bare `self` (`Param(idx)`) and `&self` / `&mut self` (`&Param(idx)` / `&mut Param(idx)`):
        // ~90% of Rust method signatures bind one parameter with zero unification scratch or canonicalization.
        if adj != 0 && adj != UNSET && adj & CONST_TAG == 0 {
            let tcx = &self.s.tcx;
            let p0e = tcx.ent(input0);
            if p0e[0] == tk::PARAM {
                let idx = p0e[1] as usize;
                if idx >= ng {
                    return false;
                }
                if let Some(out) = out_pbind {
                    out.clear();
                    out.resize(ng, UNSET);
                    out[idx] = adj;
                }
                return true;
            }
            if matches!(p0e[0], tk::REF | tk::REF_MUT) {
                let ae = tcx.ent(adj);
                if ae[0] == p0e[0] {
                    let (inner_p, inner_t) = (p0e[1], ae[1]);
                    if inner_p != 0
                        && inner_p != UNSET
                        && inner_p & CONST_TAG == 0
                        && inner_t != 0
                        && inner_t != UNSET
                        && inner_t & CONST_TAG == 0
                    {
                        let ipe = tcx.ent(inner_p);
                        if ipe[0] == tk::PARAM {
                            let idx = ipe[1] as usize;
                            if idx >= ng {
                                return false;
                            }
                            if let Some(out) = out_pbind {
                                out.clear();
                                out.resize(ng, UNSET);
                                out[idx] = inner_t;
                            }
                            return true;
                        }
                    }
                }
            }
        }
        if self.s.tcx.arg_flags(adj) & tf::HAS_INFER == 0 {
            let tcx = &self.s.tcx;
            let st = &mut self.scratch_tmp.probe_ustate;
            st.pbind.clear();
            st.pbind.resize(ng, UNSET);
            st.ivar.clear();
            st.ipat.clear();
            st.deferred.clear();
            let matched = unify_args(tcx, &[input0], &[adj], st, false);
            if matched && let Some(out) = out_pbind {
                out.clear();
                out.extend_from_slice(&st.pbind);
            }
            return matched;
        }
        let mut st = std::mem::take(&mut self.scratch_tmp.probe_ustate);
        st.pbind.clear();
        st.pbind.resize(ng, UNSET);
        st.ivar.clear();
        st.ipat.clear();
        st.deferred.clear();
        let (canon, vars) = self.s.tcx.canonicalize(&[adj]);
        let ok = unify_args(&self.s.tcx, &[input0], &canon, &mut st, false);
        if ok && let Some(out) = out_pbind {
            out.clear();
            out.reserve(st.pbind.len());
            for &t in &st.pbind {
                out.push(if t == UNSET { t } else { self.s.tcx.uncanon(t, &vars) });
            }
        }
        self.scratch_tmp.probe_ustate = st;
        ok
    }

    #[inline]
    fn xform_matches_bool(&mut self, item: u32, adj: u32) -> bool {
        self.xform_match_into(item, adj, None)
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

    fn trait_applicable(&mut self, bi: usize, tr: u32, pbind: &[u32]) -> bool {
        self.trait_applies(bi, tr, pbind).is_some()
    }

    /// Whether a trait candidate other than `hit` fits a later probe position than step `si`, mode `mode` (an
    /// autoref of the same step, or a later step).
    #[allow(clippy::too_many_arguments)]
    fn later_trait_fits(
        &mut self,
        bi: usize,
        steps: &[(u32, bool)],
        si: usize,
        mode: u8,
        hit: (u32, u32),
        tcands: &[(u32, u32)],
        pb: &mut Vec<u32>,
    ) -> bool {
        for (sj, &(s, _)) in steps.iter().enumerate().skip(si) {
            let first = if sj == si { mode + 1 } else { 0 };
            for m2 in first..3 {
                let adj2 = self.adjusted_ty(s, m2);
                for &(tr, item) in tcands {
                    if (tr, item) != hit
                        && self.xform_match_into(item, adj2, Some(pb))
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
        let st = if ng <= 8 {
            let mut args = [0u32; 8];
            for i in 0..ng {
                let t = pbind.get(i).copied().unwrap_or(UNSET);
                // A const parameter of the trait (`SpecNextChunk<T, const N: usize>`) gets a const variable: a type
                // variable there matched no impl.
                args[i] = match t {
                    UNSET if self.is_const_arg(tr, i) => self.fresh_const(),
                    UNSET => self.fresh(),
                    _ => t,
                };
            }
            self.use_eval = true;
            let ans = self.solve_trait_ans(bi, tr, &args[..ng], false);
            self.use_eval = false;
            ans.status
        } else {
            let mut args = Vec::with_capacity(ng);
            for i in 0..ng {
                let t = pbind.get(i).copied().unwrap_or(UNSET);
                args.push(match t {
                    UNSET if self.is_const_arg(tr, i) => self.fresh_const(),
                    UNSET => self.fresh(),
                    _ => t,
                });
            }
            self.use_eval = true;
            let ans = self.solve_trait_ans(bi, tr, &args, false);
            self.use_eval = false;
            ans.status
        };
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
                            for &c in sl {
                                if !ps.inh.contains(&c) {
                                    ps.inh.push(c);
                                }
                            }
                            inh_merged = true;
                        }
                    }
                } else {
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
                    for &(_imp, item) in inh_all {
                        // A method not visible here is no candidate (rustc's private candidates): the autoderef goes on
                        // (`bar.f()` outside `Bar`'s module reaches `Bar2::f` through `Deref`).
                        if !self.field_visible(bi, item) {
                            continue;
                        }
                        if self.xform_matches_bool(item, adj) {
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
                            && self.other_mode_fits(bi, s, mode, item, inh_all)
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
                        // when `Self` is an unresolved general infer var (`&?A` in `alloc::str::join_generic_copy`)
                        // or when the receiver's autoderef chain ends in one (`&mut ?V` matching blanket
                        // `impl<I: ExactSizeIterator> ExactSizeIterator for &mut I` in `strum_macros`'s
                        // `for (_, arms) in built_arms.iter_mut() { if arms.len() ... }`, or `Box<?V>`): Phase 1
                        // coercions/obligations may still decide `?V = Vec<T>` / `[T]` so inherent `len` wins,
                        // matching the bare-`?A` wait above.
                        if !proven
                            && self.phase < 2
                            && (ps.pb.first().is_some_and(|&x| x != UNSET && self.is_unresolved_var(x))
                                || steps.last().is_some_and(|&(t, _)| self.is_unresolved_var(t)))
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
                    && self.later_trait_fits(bi, &steps, si, mode, ps.hits[0], &ps.tcands, &mut ps.later_pb)
                {
                    return None;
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

    /// Whether an inherent candidate other than `item` accepts the step's type `s` at a mode after `mode` (autoref,
    /// autoref-mut).
    fn other_mode_fits(&mut self, bi: usize, s: u32, mode: u8, item: u32, inh: &[(u32, u32)]) -> bool {
        for m2 in mode + 1..3 {
            let adj2 = self.adjusted_ty(s, m2);
            for &(_imp, it) in inh {
                if it != item && self.field_visible(bi, it) && self.xform_matches_bool(it, adj2) {
                    return true;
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
        let mut has_direct = false;
        for pr in self.w.preds_of(sub) {
            if pr.kind == concorde_ty::consts::pk::TRAIT && pr.tags & concorde_ty::consts::pk::TAG_SUPER != 0 {
                if pr.b == sup {
                    return true;
                }
                has_direct = true;
            }
        }
        if !has_direct {
            return false;
        }
        let mut todo: Vec<u32> = Vec::new();
        let mut seen: Vec<u32> = Vec::new();
        for pr in self.w.preds_of(sub) {
            if pr.kind == concorde_ty::consts::pk::TRAIT
                && pr.tags & concorde_ty::consts::pk::TAG_SUPER != 0
                && !seen.contains(&pr.b)
            {
                seen.push(pr.b);
                todo.push(pr.b);
            }
        }
        while let Some(t) = todo.pop() {
            for pr in self.w.preds_of(t) {
                if pr.kind == concorde_ty::consts::pk::TRAIT
                    && pr.tags & concorde_ty::consts::pk::TAG_SUPER != 0
                    && !seen.contains(&pr.b)
                {
                    if pr.b == sup {
                        return true;
                    }
                    if seen.len() < 256 {
                        seen.push(pr.b);
                        todo.push(pr.b);
                    }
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
        for (j, &(_, ov)) in pick.steps.iter().enumerate().take(pick.step + 1).skip(1) {
            let _ = j;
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
}
