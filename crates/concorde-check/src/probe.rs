//! Method probing: autoderef steps, then per step by value / autoref / autoref-mut, inherent candidates before
//! traits in scope. Candidate tests are read-only matches (impl and trait parameters bind in a scratch state).

use crate::cx::{Adj, Chk};
use crate::gpu::prof::{self, sp};
use concorde_resolve::consts::dk;
use concorde_ty::consts::{NONE, UNSET, tk};
use concorde_ty::solve_cpu::Status;
use concorde_ty::solve_cpu::unify::{UState, unify_args};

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

impl Chk<'_> {
    /// Autoderef chain of a resolved type: `(type, produced by an overloaded deref)`, plus whether it ended at an unknown.
    pub fn autoderef(&mut self, bi: usize, t: u32) -> (Vec<(u32, bool)>, bool) {
        let _p = prof::span(sp::AUTODEREF);
        let mut steps = vec![(t, false)];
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

    /// Does the method `item` (a `self` fn) accept a receiver of type `adj`? Returns the scratch bindings
    /// (`pbind` in the caller's variables) when it does.
    fn xform_matches(&mut self, item: u32, adj: u32) -> Option<Vec<u32>> {
        let sig = self.w.ty_of[item as usize];
        if sig == 0 || self.kind(sig) != tk::FN_PTR {
            return None;
        }
        let l = self.s.tcx.list(self.ent(sig)[1]);
        if l.len() < 2 {
            return None;
        }
        let input0 = l[1];
        // A projection that stays rigid (`<P as Pattern>::Searcher`) is an opaque type: only a bare `Self` accepts it.
        if matches!(self.kind(adj), tk::ALIAS_PROJ | tk::ALIAS_OPAQUE) && self.kind(input0) != tk::PARAM {
            return None;
        }
        let (canon, vars) = self.s.tcx.canonicalize(&[adj]);
        let mut st = UState::new(self.w.gen_total[item as usize] as usize);
        if !unify_args(&self.s.tcx, &[input0], &canon, &mut st, false) {
            return None;
        }
        let pb = st.pbind.clone();
        Some(pb.into_iter().map(|t| if t == UNSET { t } else { self.s.tcx.uncanon(t, &vars) }).collect())
    }

    /// `Pin<&T>` for a `Pin<&mut T>` (pin_ergonomics' reborrow of a pinned receiver, rustc's `ReborrowPin`).
    fn pin_reborrow(&mut self, s: u32) -> Option<u32> {
        let ss = self.shallow(s);
        let e = self.ent(ss);
        if e[0] != tk::ADT || e[1] != self.lang.pin {
            return None;
        }
        let r = self.shallow(*self.list(e[2]).first()?);
        if self.kind(r) != tk::REF_MUT {
            return None;
        }
        let t = self.ent(r)[1];
        let shared = self.ref_(t, false);
        Some(self.pin_(shared))
    }

    /// Whether the crate of body `bi` enables `#![feature(name)]`.
    fn feature_on(&self, bi: usize, name: &str) -> bool {
        let kr = self.f.krate.get(self.bi[bi].def as usize).copied().unwrap_or(u32::MAX);
        self.f.crate_features.get(kr as usize).is_some_and(|fs| fs.iter().any(|x| x == name))
    }

    fn trait_applicable(&mut self, bi: usize, tr: u32, pbind: &[u32]) -> bool {
        self.trait_applies(bi, tr, pbind).is_some()
    }

    /// Whether a trait candidate other than `hit` fits a later probe position than step `si`, mode `mode` (an
    /// autoref of the same step, or a later step).
    fn later_trait_fits(
        &mut self,
        bi: usize,
        steps: &[(u32, bool)],
        si: usize,
        mode: u8,
        hit: (u32, u32),
        tcands: &[(u32, u32)],
    ) -> bool {
        for (sj, &(s, _)) in steps.iter().enumerate().skip(si) {
            let first = if sj == si { mode + 1 } else { 0 };
            for m2 in first..3 {
                let adj2 = self.adjusted_ty(s, m2);
                for &(tr, item) in tcands {
                    if (tr, item) != hit
                        && let Some(pb) = self.xform_matches(item, adj2)
                        && self.trait_applicable(bi, tr, &pb)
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
        let mut args = vec![];
        for i in 0..ng {
            let t = pbind.get(i).copied().unwrap_or(UNSET);
            // A const parameter of the trait (`SpecNextChunk<T, const N: usize>`) gets a const variable: a type
            // variable there matched no impl.
            args.push(match t {
                UNSET if self.is_const_arg(tr, i) => {
                    self.const_seen = true;
                    self.fresh_const()
                }
                UNSET => self.fresh(),
                _ => t,
            });
        }
        // Candidate applicability evaluates the impl's where-clauses too (rustc's probe does), not just its header.
        self.use_eval = true;
        let ans = self.solve_trait_ans(bi, tr, &args, false);
        let st = ans.status;
        self.use_eval = false;
        if crate::dbg::on(crate::dbg::DEBUG) {
            eprintln!("  applicable {} -> {st:?} ({:?})", self.f.paths[tr as usize], ans.why);
        }
        match st {
            Status::Ok => Some(true),
            Status::Ambig => Some(false),
            _ => None,
        }
    }

    /// `steps`: the autoderef chain of `recv`, if the caller made it already.
    pub fn probe(&mut self, bi: usize, g: u32, recv: u32, name: u32, steps: Option<Vec<(u32, bool)>>) -> Option<Pick> {
        let _p = prof::span(sp::PROBE);
        let steps = steps.unwrap_or_else(|| self.autoderef(bi, recv).0);
        let mut traits = self.traits_for(bi, g);
        // Methods of the principal trait of a `dyn` receiver (and its supertraits) are candidates whether or not
        // the trait is in scope (rustc's object candidates).
        for &(s, _) in &steps {
            let ss = self.shallow(s);
            if self.kind(ss) != tk::DYN {
                continue;
            }
            let l = self.list(self.ent(ss)[1]);
            let p = concorde_ty::solve_cpu::tcx::dyn_parts(&l).principal;
            let mut todo = vec![p];
            while let Some(t) = todo.pop() {
                if t == NONE || t == 0 || traits.contains(&t) {
                    continue;
                }
                traits.push(t);
                for pr in self.w.preds_of(t) {
                    if pr.kind == concorde_ty::consts::pk::TRAIT && pr.tags & concorde_ty::consts::pk::TAG_SUPER != 0 {
                        todo.push(pr.b);
                    }
                }
            }
            traits.sort_unstable();
        }
        let tcands: Vec<(u32, u32)> = self
            .f
            .methods_by_name
            .get(&name)
            .map(|v| v.iter().copied().filter(|(t, _)| traits.binary_search(t).is_ok()).collect())
            .unwrap_or_default();
        // Methods of the principal trait of a `dyn` receiver count like inherent ones (in scope or not).
        if crate::dbg::on(crate::dbg::DEBUG) {
            let pr = concorde_ty::print::Printer::new(self.s.tcx.view(), self.f);
            for (s, ov) in &steps {
                eprintln!("  step {} overloaded={ov}", pr.ty(*s));
            }
            eprintln!(
                "probe name={} steps={} traits_in_scope={} tcands={:?} bound={}",
                self.f.syms[name as usize],
                steps.len(),
                traits.len(),
                tcands,
                self.bi[bi].bound_traits.len()
            );
        }
        // rustc assembles the inherent candidates of every step's type up front, so a `&self` method of `T` already
        // matches a `&T` receiver by value at the first step (before an autoref'd trait method there does).
        let mut inh_all: Vec<(u32, u32)> = vec![];
        let mut assembly: Vec<u32> = steps.iter().map(|&(s, _)| s).collect();
        assembly.extend(self.receiver_steps(bi, &steps));
        // So are the methods of the where-clauses on a type parameter of the chain (rustc's
        // `assemble_inherent_candidates_from_param`): `self.parse_ref(..)` in a default method of `TypedValueParser`
        // is `TypedValueParser::parse_ref`, not the same-named method of another trait in scope that a blanket impl
        // gives every `TypedValueParser` (clap's `AnyValueParser`).
        let mut param_cands: Vec<(u32, u32, u32)> = vec![];
        for &s in &assembly {
            let ss = self.shallow(s);
            let simp = concorde_ty::solve_cpu::simp_of(&self.s.tcx, ss);
            for &c in self.f.inherent_methods.get(&(simp, name)).into_iter().flatten() {
                if !inh_all.contains(&c) {
                    inh_all.push(c);
                }
            }
            if self.kind(ss) == tk::PARAM {
                for tr in self.param_bound_traits(bi, ss) {
                    for &(t, item) in self.f.methods_by_name.get(&name).into_iter().flatten() {
                        if t == tr && !param_cands.contains(&(t, item, ss)) {
                            param_cands.push((t, item, ss));
                        }
                    }
                }
            }
        }
        let mut unstable_pick: Option<Pick> = None;
        for (si, &(s, _)) in steps.iter().enumerate() {
            let ss = self.shallow(s);
            // An autoderef step whose type is still unknown cannot be probed (rustc has inferred earlier statements by now).
            if self.is_unresolved_var(ss) && self.phase < 2 {
                return None;
            }
            let inh = inh_all.clone();
            let pin_mut = self.pin_reborrow(ss).is_some() && self.feature_on(bi, "pin_ergonomics");
            for mode in 0..5u8 {
                // A `*mut T` receiver also tries `*const T` (`fn f(self: *const Self)`), after the autorefs, and a
                // `Pin<&mut T>` one `Pin<&T>` under pin_ergonomics (`fn f(self: Pin<&Self>)`, the same pointer).
                if (mode == 3 && self.kind(ss) != tk::PTR_MUT) || (mode == 4 && !pin_mut) {
                    continue;
                }
                let adj = self.adjusted_ty(s, mode);
                let mut inh_hits = vec![];
                // rustc's unstable candidates: a method of another crate marked unstable under a feature this crate
                // does not enable is taken only when nothing stable fits (`u32::widen` against libm's `HInt::widen`).
                let mut unstable_hits = vec![];
                for &(_imp, item) in &inh {
                    // A method not visible here is no candidate (rustc's private candidates): the autoderef goes on
                    // (`bar.f()` outside `Bar`'s module reaches `Bar2::f` through `Deref`).
                    if !self.field_visible(bi, item) {
                        continue;
                    }
                    if self.xform_matches(item, adj).is_some() {
                        if self.unstable_here(bi, item) {
                            unstable_hits.push(item);
                        } else {
                            inh_hits.push(item);
                        }
                    }
                }
                if inh_hits.is_empty() && !unstable_hits.is_empty() {
                    let any_trait = tcands.iter().any(|&(tr, item)| {
                        self.xform_matches(item, adj).is_some_and(|pb| self.trait_applicable(bi, tr, &pb))
                    });
                    if !any_trait {
                        inh_hits = unstable_hits;
                    }
                }
                if let Some(&item) = inh_hits.first() {
                    // Several impls fit a receiver that still has unknowns: not decidable yet.
                    if inh_hits.len() > 1
                        && self.s.tcx.arg_flags(adj) & concorde_ty::consts::tf::HAS_INFER != 0
                        && self.phase < 1
                    {
                        self.probe_ambiguous = true;
                        return None;
                    }
                    // One impl fits by value only through the receiver's unknowns while another fits it autoref'd:
                    // rustc has checked the receiver by then, so which one applies is not known yet. Alloc's
                    // `insertion_edge.insert_fit(k, v, edge)` on `Handle<NodeRef<_, K, V, ?N>, Edge>` took the leaf
                    // impl's `insert_fit(self, ..)` over the internal one's `(&mut self, ..)`: every `BTreeMap` that
                    // split an internal node lost the edge (rule 465).
                    if self.phase < 1
                        && self.s.tcx.arg_flags(adj) & concorde_ty::consts::tf::HAS_INFER != 0
                        && self.other_mode_fits(bi, s, mode, item, &inh)
                    {
                        self.probe_ambiguous = true;
                        return None;
                    }
                    return Some(Pick { item, step: si, mode, adjusted: adj, trait_: None, steps, pbind: vec![] });
                }
                // (Their `Self` is that parameter: `self.endian()` on `&mut Self` is not `<&mut Self as Reader>`.)
                for &(tr, item, param) in &param_cands {
                    if self
                        .xform_matches(item, adj)
                        .is_some_and(|pb| pb.first().is_some_and(|&x| self.shallow(x) == param))
                    {
                        let pbind = vec![];
                        return Some(Pick { item, step: si, mode, adjusted: adj, trait_: Some(tr), steps, pbind });
                    }
                }
                // `IntoIterator` (`#[rustc_skip_during_method_dispatch(array, boxed_slice)]`) is not a by-value
                // candidate of an array before 2021, nor of a boxed slice before 2024: `array.into_iter()` iterates by
                // reference there (the autoref'd `&[T; N]` impl).
                let skip_into_iter = mode == 0 && {
                    let ed = self.edition(bi);
                    (ed < 2021 && self.kind(ss) == tk::ARRAY) || (ed < 2024 && self.is_boxed_slice(ss))
                };
                let mut hits: Vec<(u32, u32)> = vec![];
                let mut unproven = vec![];
                for &(tr, item) in &tcands {
                    if skip_into_iter && tr == self.lang.into_iterator {
                        continue;
                    }
                    if let Some(pb) = self.xform_matches(item, adj)
                        && let Some(proven) = self.trait_applies(bi, tr, &pb)
                    {
                        hits.push((tr, item));
                        if !proven {
                            unproven.push(tr);
                        }
                    }
                }
                self.shadow_supertraits(&mut hits);
                // Autoref specialization (rule 640): a trait whose impl only may hold through the receiver's unknowns
                // (`Wrapper<&?E>: TryCapturePrintable` needs `?E: Copy + Debug`) while another trait fits a later
                // autoref is not decided yet: rustc has checked the receiver before the call, so it knows which.
                // (Beside rule 567's wait below, for an unproven pick while another trait has the method.)
                if hits.len() == 1
                    && !unproven.is_empty()
                    && self.phase < 1
                    && self.s.tcx.arg_flags(adj) & concorde_ty::consts::tf::HAS_INFER != 0
                    && self.later_trait_fits(bi, &steps, si, mode, hits[0], &tcands)
                {
                    self.probe_ambiguous = true;
                    return None;
                }
                // Unstable trait methods (`#[unstable]` in another crate, its feature not enabled here) are no
                // candidates while a stable one is found at this step or a later one (rustc keeps them for the end).
                if hits.iter().any(|&(_, it)| self.unstable_here(bi, it)) {
                    let stable: Vec<(u32, u32)> =
                        hits.iter().copied().filter(|&(_, it)| !self.unstable_here(bi, it)).collect();
                    if stable.is_empty() {
                        let (tr, item) = hits[0];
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
                    hits = stable;
                }
                if let Some(&(tr, item)) = hits.first() {
                    if hits.len() > 1
                        && self.s.tcx.arg_flags(adj) & concorde_ty::consts::tf::HAS_INFER != 0
                        && self.phase < 1
                    {
                        self.probe_ambiguous = true;
                        return None;
                    }
                    // A trait whose impl only the receiver's unknowns may make apply, while another trait in scope
                    // has a method of this name: which one applies is not known yet (rustc has checked the receiver
                    // by then). quote's `x.quote_into_iter()` on `RepInterp<?X>` took `RepIteratorExt` by value
                    // through `impl<T: Iterator> Iterator for RepInterp<T>` before `?X` was the `&[u8; 2]` that only
                    // `RepAsIteratorExt` takes (nested repetitions).
                    if unproven.contains(&tr)
                        && self.phase < 1
                        && self.s.tcx.arg_flags(adj) & concorde_ty::consts::tf::HAS_INFER != 0
                        && tcands.iter().any(|&(t2, _)| t2 != tr)
                    {
                        self.probe_ambiguous = true;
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
                if it != item && self.field_visible(bi, it) && self.xform_matches(it, adj2).is_some() {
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
        let kr = self.f.krate.get(self.bi[bi].def as usize).copied().unwrap_or(u32::MAX);
        let on =
            self.f.crate_features.get(kr as usize).is_some_and(|fs| {
                fs.iter().any(|x| x == "arbitrary_self_types" || x == "arbitrary_self_types_pointers")
            });
        let mut out = vec![];
        if !on || self.lang.receiver_target == u32::MAX {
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
        let mut todo = vec![sub];
        let mut seen: Vec<u32> = vec![];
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
        let kr = self.f.krate.get(self.bi[bi].def as usize).copied().unwrap_or(u32::MAX);
        self.f.crate_edition.get(kr as usize).copied().unwrap_or(2024)
    }

    /// Whether `t` (shallow-resolved) is `Box<[T]>`.
    fn is_boxed_slice(&mut self, t: u32) -> bool {
        if self.kind(t) != tk::ADT || self.ent(t)[1] != self.lang.boxed {
            return false;
        }
        let Some(&inner) = self.list(self.ent(t)[2]).first() else { return false };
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
        if crate::dbg::on(crate::dbg::CAP) {
            eprintln!(
                "recv adjust node {node}: item {} step {} mode {} steps {}",
                self.f.paths[pick.item as usize],
                pick.step,
                pick.mode,
                pick.steps.len()
            );
        }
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

    #[allow(dead_code)]
    fn kind_of_def(&self, d: u32) -> u32 {
        let _ = dk::FN;
        self.w.kind(d)
    }
}
