//! The wave driver: setup, constraint generation, rounds of unify + fire until nothing changes, fallback phases.

use crate::ast::Body;
use crate::cx::{BodyInfo, Chk, ChkScratch, Lang, TraitScope, cf};
use crate::facts::Facts;
use crate::fire::Fire;
use crate::stats::WaveStats;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{CONST_TAG, NONE, UNSET, pk as ppk, tf, tk, ty};
use concorde_ty::solve_cpu::goal::Clause;
use concorde_ty::solve_cpu::{Solver, Status, World};

pub const MAX_ROUNDS: usize = 400;

fn norm_sig_ty(s: &mut Solver<'_>, env: u32, t: u32) -> u32 {
    if t == 0 || t == UNSET || t & CONST_TAG != 0 || s.tcx.flags(t) & tf::HAS_PROJ == 0 {
        return t;
    }
    let sol = s.normalize(t, env);
    match sol.ans.status {
        Status::Ok | Status::Rigid if sol.ans.term != UNSET && sol.ans.term != 0 => s.term(&sol),
        _ => t,
    }
}

/// Augments `env` with projection-normalized copies of any `Clause::Trait`/`Clause::Proj` whose arguments or term
/// contain a normalizable associated type (e.g. `where P: Fn(Self::Item) -> bool` inside
/// `impl<T: InputIter> InputTakeAtPosition for T { type Item = <T as InputIter>::Item; }`).
/// Returns `env` unchanged when no clause has projections or none normalize further.
fn normalize_env_clauses(s: &mut Solver<'_>, mut env: u32) -> u32 {
    if env == 0 {
        return 0;
    }
    // Iterate to a fixed point (bounded at 4 passes): pass 1 may normalize a `Clause::Proj` LHS
    // (e.g. `<<EntityList as IntoIterator>::IntoIter as Iterator>::Item = <EntityList as IntoIterator>::Item`
    // into `<I as Iterator>::Item = <EntityList as IntoIterator>::Item`), which then lets pass 2 normalize
    // dependent `Clause::Trait` clauses (`<I as Iterator>::Item: EntityEquivalent` ->
    // `<EntityList as IntoIterator>::Item: EntityEquivalent`, `bevy_ecs` `QueryManyUniqueIter::new`).
    for _ in 0..4 {
        let has_proj = s.env_list(env).iter().any(|c| match *c {
            Clause::Trait { args, .. } => {
                s.tcx.list(args).iter().any(|&a| s.tcx.arg_flags(a) & tf::HAS_PROJ != 0)
            }
            Clause::Proj { args, term, .. } => {
                s.tcx.arg_flags(term) & tf::HAS_PROJ != 0
                    || s.tcx.list(args).iter().any(|&a| s.tcx.arg_flags(a) & tf::HAS_PROJ != 0)
            }
        });
        if !has_proj {
            return env;
        }
        let mut clauses: Vec<Clause> = s.env_list(env).to_vec();
        let mut keep = vec![true; clauses.len()];
        let mut any_changed = false;
        for (idx, slot) in clauses.iter_mut().enumerate() {
            match *slot {
                Clause::Trait { trait_def, args } => {
                    let al = s.tcx.list(args);
                    if !al.iter().any(|&a| s.tcx.arg_flags(a) & tf::HAS_PROJ != 0) {
                        continue;
                    }
                    let old = al.to_vec();
                    let mut changed = false;
                    let mut new_al = Vec::with_capacity(old.len());
                    for a in old {
                        let na = norm_sig_ty(s, env, a);
                        changed |= na != a;
                        new_al.push(na);
                    }
                    if changed {
                        // Never emit a `Sized` / `MetaSized` / `PointeeSized` env clause for a structural/concrete type
                        // (`u32: Sized`, `(K, V): Sized`, `Result<T, E>: Sized`), nor any fully concrete `Trait` clause
                        // (`HAS_PARAM == 0`): `Builtin`/`Impl` proves those structurally, whereas putting `(K, V): Sized`
                        // or `Result<T, E>: Sized` or `u32: Sized` in `ParamEnv` hijacks `(?B1, ?B2): Sized` /
                        // `Result<?U, ?E>: Sized` / `{integer}: Sized` and falsely binds the inference variable!
                        let is_sized_lang = matches!(
                            s.w.lk(trait_def),
                            concorde_ty::solve_cpu::consts::lk::SIZED
                                | concorde_ty::solve_cpu::consts::lk::META_SIZED
                                | concorde_ty::solve_cpu::consts::lk::POINTEE_SIZED
                        );
                        let sized_non_param = is_sized_lang
                            && new_al
                                .first()
                                .is_some_and(|&a| !matches!(s.tcx.kind(a), tk::PARAM | tk::ALIAS_PROJ));
                        if sized_non_param {
                            keep[idx] = false;
                            any_changed = true;
                        } else if new_al.iter().any(|&a| s.tcx.arg_flags(a) & tf::HAS_PARAM != 0) {
                            let nl = s.tcx.intern_list(&new_al);
                            *slot = Clause::Trait { trait_def, args: nl };
                            any_changed = true;
                        }
                    }
                }
                Clause::Proj { item, args, term } => {
                    let al = s.tcx.list(args);
                    let args_have_proj = al.iter().any(|&a| s.tcx.arg_flags(a) & tf::HAS_PROJ != 0);
                    let term_has_proj = s.tcx.arg_flags(term) & tf::HAS_PROJ != 0;
                    if !args_have_proj && !term_has_proj {
                        continue;
                    }
                    let old = al.to_vec();
                    let mut changed = false;
                    let mut new_al = Vec::with_capacity(old.len());
                    for a in old {
                        let na = norm_sig_ty(s, env, a);
                        changed |= na != a;
                        new_al.push(na);
                    }
                    let nt = norm_sig_ty(s, env, term);
                    changed |= nt != term;
                    if changed {
                        let lhs = s.tcx.alias(item, &new_al);
                        // Never emit a tautological or cyclic projection clause (`<U as Iterator>::Item == <U as Iterator>::Item`
                        // from normalizing `<<I::Item as IntoIterator>::IntoIter as Iterator>::Item == <I::Item as IntoIterator>::Item`
                        // in `core::iter::adapters::flatten`): a self-referential `Proj` clause loops `Solver::project`
                        // into a cycle and breaks `FlattenCompat<I, U>: Iterator`!
                        if nt == lhs {
                            keep[idx] = false;
                            any_changed = true;
                        } else if nt & CONST_TAG == 0
                            && s.tcx.any_node(nt, tf::HAS_PROJ, &|_, y| y == lhs)
                        {
                            // Cyclic RHS mentions LHS: leave the original clause untouched.
                        } else {
                            let nl = s.tcx.intern_list(&new_al);
                            *slot = Clause::Proj { item, args: nl, term: nt };
                            any_changed = true;
                        }
                    }
                }
            }
        }
        if !any_changed {
            return env;
        }
        // Deduplicate after in-place normalization so no duplicate `FnOnce` / trait clauses exist.
        let mut deduped = Vec::with_capacity(clauses.len());
        for (c, k) in clauses.into_iter().zip(keep) {
            if k && !deduped.contains(&c) {
                deduped.push(c);
            }
        }
        env = s.add_env(deduped);
    }
    env
}

fn is_body_item_kind(kd: u32) -> bool {
    matches!(
        kd,
        dk::FN
            | dk::ASSOC_FN
            | dk::IMPL
            | dk::TRAIT
            | dk::CONST
            | dk::ASSOC_CONST
            | dk::STATIC
            | dk::FIELD
            | dk::STRUCT
            | dk::ENUM
            | dk::UNION
            | dk::VARIANT
    )
}

fn reset_vec<T: Clone>(v: &mut Vec<T>, n: usize, val: T) {
    v.clear();
    v.resize(n, val);
}

macro_rules! clear_all {
    ($($e:expr),+ $(,)?) => { $(if !$e.is_empty() { $e.clear(); })+ };
}

macro_rules! scratch_move {
    ($dst:ident, $src:ident, { $($extra:ident : $val:expr),* $(,)? }, { $($f:ident),+ $(,)? }) => {
        $dst { $($extra: $val,)* $($f: $src.$f,)+ }
    };
}

macro_rules! move_chk_scratch {
    (to_chk $sc:ident, { $($extra:ident : $val:expr),* $(,)? }) => {
        scratch_move!(Chk, $sc, { $($extra: $val,)* scratch_tmp: $sc.tmp }, {
            inf, ty, pexp, bm, pend, alive, by_body, pend_org, callee, adj, target, has_break, const_vars,
            closure_count, closure_path, closure_g, closure_ret, async_ret, closures, tail_coerce, ref_expect,
            padj, pover, pmut, cl_info, cap_copy, cl_expected, cl_required, coro, cl_upvars, never_to, diverging, never_scrut,
            coerce_to, expect_at, opaque_vars, opaque_opened, oblig_ok, deref_cache, proj_cache, trait_eval_cache, infer_ty0,
            infer_ty1, auto_obligs, errs, err_msgs,
        })
    };
    (to_scratch $this:ident) => {
        scratch_move!(ChkScratch, $this, { tmp: $this.scratch_tmp, warm_krate: None }, {
            inf, ty, pexp, bm, pend, alive, by_body, pend_org, callee, adj, target, has_break, const_vars,
            closure_count, closure_path, closure_g, closure_ret, async_ret, closures, tail_coerce, ref_expect,
            padj, pover, pmut, cl_info, cap_copy, cl_expected, cl_required, coro, cl_upvars, never_to, diverging, never_scrut,
            coerce_to, expect_at, opaque_vars, opaque_opened, oblig_ok, deref_cache, proj_cache, trait_eval_cache, infer_ty0,
            infer_ty1, auto_obligs, errs, err_msgs,
        })
    };
}

impl<'w> Chk<'w> {
    pub fn new(f: &'w Facts, w: &'w World, s: Solver<'w>, lang: &'w Lang, bodies: Vec<&'w Body>) -> Chk<'w> {
        Self::new_with_scratch(f, w, s, lang, bodies, ChkScratch::default())
    }

    /// Like [`Chk::new`], reusing per-worker scratch buffers from `sc` (returned via [`Chk::into_parts`]) after
    /// resetting every field so no state can leak across waves.
    pub fn new_with_scratch(
        f: &'w Facts,
        w: &'w World,
        s: Solver<'w>,
        lang: &'w Lang,
        bodies: Vec<&'w Body>,
        sc: ChkScratch,
    ) -> Chk<'w> {
        Self::new_with_scratch_inner(f, w, s, lang, bodies, sc, false)
    }

    /// Like [`Chk::new_with_scratch`], keeping the concrete `ParamEnv`-keyed solver caches (`oblig_ok`, `deref_cache`,
    /// `proj_cache`, `trait_eval_cache`) warm across single-body on-demand checks within the same crate and `Solver`.
    pub(crate) fn new_with_scratch_warm(
        f: &'w Facts,
        w: &'w World,
        s: Solver<'w>,
        lang: &'w Lang,
        bodies: Vec<&'w Body>,
        sc: ChkScratch,
    ) -> Chk<'w> {
        Self::new_with_scratch_inner(f, w, s, lang, bodies, sc, true)
    }

    fn new_with_scratch_inner(
        f: &'w Facts,
        w: &'w World,
        mut s: Solver<'w>,
        lang: &'w Lang,
        bodies: Vec<&'w Body>,
        mut sc: ChkScratch,
        keep_solver_caches: bool,
    ) -> Chk<'w> {
        let mut bi = Vec::with_capacity(bodies.len());
        let mut n = 0u32;
        let has_body_traits = !f.body_traits.is_empty();
        let mut last_kr: Option<Option<u32>> = None;
        let mut single_krate = true;
        let mut last_mod = NONE;
        let mut last_base_scope: &'w [u32] = &[];
        let mut last_has_alias = false;
        let mut last_tr_key: (u32, u32) = (NONE, NONE);
        let mut last_tr: Option<TraitScope<'w>> = None;
        let mut last_has_deref_pred = true;
        let has_crate_flags = !lang.crate_flags.is_empty();
        if !keep_solver_caches || sc.tmp.norm_envs.len() > 8192 {
            if !sc.tmp.norm_envs.is_empty() {
                sc.tmp.norm_envs.clear();
            }
        }
        for b in &bodies {
            let def = b.def;
            let bk = f.krate.get(def as usize).copied();
            if last_kr != Some(bk) {
                if last_kr.is_some() {
                    single_krate = false;
                }
                s.set_krate(bk);
                last_kr = Some(bk);
            }
            let raw_env = s.env_of_def(def);
            let env = if raw_env == 0 {
                0
            } else {
                *sc.tmp.norm_envs.entry((bk, raw_env)).or_insert_with(|| normalize_env_clauses(&mut s, raw_env))
            };
            let (mut params, mut ret, mut unsup) = (vec![], ty::ERROR, None);
            let sig = w.ty_of[def as usize];
            if b.ret_override != 0 {
                ret = b.ret_override;
            } else if matches!(w.kind(def), dk::CONST | dk::ASSOC_CONST | dk::STATIC | dk::FIELD) && sig != 0 {
                ret = norm_sig_ty(&mut s, env, sig);
            } else if sig == 0 || s.tcx.kind(sig) != tk::FN_PTR || s.tcx.flags(sig) & tf::HAS_UNSUPPORTED != 0 {
                unsup = Some("signature not lowered".to_string());
            } else if s.tcx.flags(sig) & tf::HAS_PROJ == 0 {
                let l = s.tcx.list(s.tcx.ent(sig)[1]);
                if l.len() > 2 {
                    params = l[1..l.len() - 1].to_vec();
                }
                ret = l[l.len() - 1];
            } else {
                sc.tmp.sig_list.clear();
                sc.tmp.sig_list.extend_from_slice(s.tcx.list(s.tcx.ent(sig)[1]));
                let l = &sc.tmp.sig_list;
                params = l[1..l.len() - 1].iter().map(|&t| norm_sig_ty(&mut s, env, t)).collect();
                ret = norm_sig_ty(&mut s, env, l[l.len() - 1]);
            }
            let m = f.module_of[def as usize];
            let (base_scope, mut has_alias) = if m == last_mod {
                (last_base_scope, last_has_alias)
            } else {
                let bs: &'w [u32] = f.scope_traits.get(&m).map_or(&[], Vec::as_slice);
                let ha = if keep_solver_caches {
                    *sc.tmp.mod_has_alias.entry(m).or_insert_with(|| bs.iter().any(|&t| w.kind(t) == dk::TRAIT_ALIAS))
                } else {
                    bs.iter().any(|&t| w.kind(t) == dk::TRAIT_ALIAS)
                };
                (last_mod, last_base_scope, last_has_alias) = (m, bs, ha);
                (bs, ha)
            };
            let imp = w.generics_parent(def);
            let par = w.parent(def);
            let same_body_chain = par == imp || (imp == NONE && (par == NONE || !is_body_item_kind(w.kind(par))));
            let sibling_only = !matches!(w.kind(def), dk::TRAIT | dk::IMPL)
                && same_body_chain
                && (!has_body_traits || !f.body_traits.contains_key(&def))
                && !w.preds_of(def).iter().any(|pr| pr.kind == ppk::TRAIT && pr.a != 0);
            let (traits, has_deref_pred) =
                if sibling_only && (m, imp) == last_tr_key && let Some(prev) = &last_tr {
                    (prev.clone(), env != 0 && last_has_deref_pred)
                } else if sibling_only
                    && keep_solver_caches
                    && let Some((cached, hdp_base)) = sc.tmp.sibling_scopes.get(&(m, imp))
                {
                    let scope = match cached {
                        Some(arc) => TraitScope::Shared(arc.clone()),
                        None => TraitScope::Borrowed(base_scope),
                    };
                    (scope, env != 0 && *hdp_base)
                } else {
                sc.tmp.extras.clear();
                let mut push_extra = |t: u32, check_alias: bool| {
                    if t != NONE && base_scope.binary_search(&t).is_err() && !sc.tmp.extras.contains(&t) {
                        if check_alias && w.kind(t) == dk::TRAIT_ALIAS {
                            has_alias = true;
                        }
                        sc.tmp.extras.push(t);
                    }
                };
                // Traits declared in this body or enclosing ones, plus enclosing trait impls (`World::trait_of_impl`).
                let mut o = def;
                for _ in 0..16 {
                    if o == NONE || !is_body_item_kind(w.kind(o)) {
                        break;
                    }
                    if has_body_traits && let Some(ts) = f.body_traits.get(&o) {
                        for &t in ts {
                            push_extra(t, true);
                        }
                    }
                    if w.kind(o) == dk::IMPL {
                        push_extra(w.trait_of_impl(o), false);
                    } else if w.kind(o) == dk::TRAIT {
                        push_extra(o, false);
                    }
                    o = w.parent(o);
                }
                if imp != NONE && w.kind(imp) == dk::IMPL {
                    push_extra(w.trait_of_impl(imp), false);
                }
                // Only compute `bound_traits` (and their supertraits) to detect `Deref` predicates for autoderef.
                // Never add `where`-clause traits or their supertraits into lexical `TraitScope`: per Rust rules,
                // bounds on type parameters (`T: PrimInt` where `PrimInt: NumCast`) are only inherent candidates on
                // that parameter (`param_bound_traits`), never in lexical scope for unrelated types like `usize::from`.
                sc.tmp.bound_traits.clear();
                if env != 0 {
                    let mut d = def;
                    for _ in 0..4 {
                        if d == NONE {
                            break;
                        }
                        if w.kind(d) == dk::TRAIT && !sc.tmp.bound_traits.contains(&d) {
                            sc.tmp.bound_traits.push(d);
                        }
                        for pr in w.preds_of(d) {
                            if pr.kind == ppk::TRAIT && pr.a != 0 && !sc.tmp.bound_traits.contains(&pr.b) {
                                sc.tmp.bound_traits.push(pr.b);
                            }
                        }
                        d = w.generics_parent(d);
                    }
                    let mut i = 0;
                    while i < sc.tmp.bound_traits.len() && sc.tmp.bound_traits.len() < 64 {
                        let t = sc.tmp.bound_traits[i];
                        for pr in w.preds_of(t) {
                            if pr.kind == ppk::TRAIT
                                && pr.tags & ppk::TAG_SUPER != 0
                                && !sc.tmp.bound_traits.contains(&pr.b)
                            {
                                sc.tmp.bound_traits.push(pr.b);
                            }
                        }
                        i += 1;
                    }
                }
                let out = if !has_alias && sc.tmp.extras.is_empty() {
                    TraitScope::Borrowed(base_scope)
                } else if !has_alias && sc.tmp.extras.len() == 1 {
                    let ex = sc.tmp.extras[0];
                    let pos = base_scope.partition_point(|&x| x < ex);
                    let mut v = Vec::with_capacity(base_scope.len() + 1);
                    v.extend_from_slice(&base_scope[..pos]);
                    v.push(ex);
                    v.extend_from_slice(&base_scope[pos..]);
                    TraitScope::Shared(v.into())
                } else {
                    let mut v = Vec::with_capacity(base_scope.len() + sc.tmp.extras.len());
                    v.extend_from_slice(base_scope);
                    v.extend_from_slice(&sc.tmp.extras);
                    // A trait alias in scope brings the traits it names (`use inner::Bar` with `trait Bar = Foo;` makes
                    // `q.foo()` `Foo::foo`), through aliases of aliases.
                    if has_alias {
                        let mut i = 0;
                        while i < v.len() && v.len() < 4096 {
                            let t = v[i];
                            if w.kind(t) == dk::TRAIT_ALIAS {
                                for pr in w.preds_of(t) {
                                    if pr.kind == ppk::TRAIT && pr.tags & ppk::TAG_SUPER != 0 && !v.contains(&pr.b) {
                                        v.push(pr.b);
                                    }
                                }
                            }
                            i += 1;
                        }
                    }
                    v.sort_unstable();
                    v.dedup();
                    TraitScope::Shared(v.into())
                };
                let hdp_base = !sc.tmp.bound_traits.is_empty()
                    && (sc.tmp.bound_traits.len() >= 64
                        || lang.deref == NONE
                        || sc.tmp.bound_traits.contains(&lang.deref)
                        || sc.tmp.bound_traits.iter().any(|&t| w.kind(t) == dk::TRAIT_ALIAS));
                let hdp = env != 0 && hdp_base;
                if sibling_only {
                    if bodies.len() > 1 {
                        last_tr_key = (m, imp);
                        last_has_deref_pred = hdp_base;
                        last_tr = Some(out.clone());
                    } else if keep_solver_caches && sc.tmp.sibling_scopes.len() < 2048 {
                        let cached = match &out {
                            TraitScope::Borrowed(_) => None,
                            TraitScope::Shared(arc) => Some(arc.clone()),
                        };
                        sc.tmp.sibling_scopes.insert((m, imp), (cached, hdp_base));
                    }
                }
                (out, hdp)
            };
            let kr = bk.unwrap_or(u32::MAX);
            let edition = f.crate_edition.get(kr as usize).copied().unwrap_or(2024);
            let (pin_ergonomics, arbitrary_self_types) = if has_crate_flags {
                let cfl = lang.crate_flags.get(kr as usize).copied().unwrap_or(0);
                (cfl & cf::PIN_ERGONOMICS != 0, cfl & cf::ARBITRARY_SELF_TYPES != 0)
            } else {
                let feats = f.crate_features.get(kr as usize).map_or(&[][..], Vec::as_slice);
                (
                    feats.iter().any(|x| x == "pin_ergonomics"),
                    feats.iter().any(|x| x == "arbitrary_self_types" || x == "arbitrary_self_types_pointers"),
                )
            };
            bi.push(BodyInfo {
                base: n,
                len: b.len() as u32,
                env,
                ret,
                params,
                def,
                unsupported: unsup,
                unsupported_node: UNSET,
                traits,
                edition,
                pin_ergonomics,
                arbitrary_self_types,
                has_closure_like: false,
                has_deref_pred,
                waiting_method: NONE,
                probe_limit: NONE,
            });
            n += b.len() as u32;
        }
        let nn = n as usize;
        let stats = WaveStats { bodies: bodies.len(), nodes: nn, ..Default::default() };
        let ents0 = s.tcx.n_ents() as u32;
        lang.coerce_adts.get_or_init(|| Chk::coerce_unsized_adts(w, &s.tcx));
        lang.deref_adts.get_or_init(|| Chk::deref_adts(w, &s.tcx, lang.deref));
        lang.drop_adts.get_or_init(|| Chk::drop_adts(w, &s.tcx, lang.drop));
        // Reset every pooled buffer in `sc` cleanly while preserving heap capacity.
        sc.inf.reset(nn);
        reset_vec(&mut sc.ty, nn, UNSET);
        reset_vec(&mut sc.pexp, nn, UNSET);
        reset_vec(&mut sc.bm, nn, 255);
        reset_vec(&mut sc.target, nn, NONE);
        reset_vec(&mut sc.has_break, nn, false);
        reset_vec(&mut sc.tail_coerce, nn, false);
        if sc.by_body.len() > 256 {
            sc.by_body.truncate(256);
        }
        sc.by_body.iter_mut().for_each(Vec::clear);
        if sc.by_body.len() < bodies.len() {
            sc.by_body.resize_with(bodies.len(), Vec::new);
        }
        clear_all!(
            sc.pend, sc.alive, sc.pend_org, sc.callee, sc.adj, sc.const_vars, sc.closure_count, sc.closure_path,
            sc.closure_g, sc.closure_ret, sc.async_ret, sc.closures, sc.ref_expect, sc.padj, sc.pover, sc.pmut,
            sc.cl_info, sc.cap_copy, sc.cl_expected, sc.cl_required, sc.coro, sc.cl_upvars, sc.never_to, sc.diverging,
            sc.never_scrut, sc.coerce_to, sc.expect_at, sc.opaque_vars, sc.opaque_opened, sc.auto_obligs, sc.errs, sc.err_msgs,
        );
        sc.tmp.arm_wait.clear();
        sc.tmp.arm_wait_epoch = 0;
        if !keep_solver_caches || !single_krate || sc.oblig_ok.len() > 32_768 {
            clear_all!(sc.oblig_ok, sc.deref_cache, sc.proj_cache, sc.trait_eval_cache);
            if !keep_solver_caches {
                sc.tmp.mod_has_alias.clear();
                sc.tmp.sibling_scopes.clear();
                sc.tmp.inh_imp_bounded.clear();
            }
        }
        move_chk_scratch!(to_chk sc, {
            f: f, w: w, s: s, lang: lang, bodies: bodies, bi: bi, n_nodes: nn, stats: stats,
            phase: 0, pat_hold: false, use_eval: false, register_nested: false, closure_next: None,
            ents0: ents0, single_krate: single_krate, skip_concrete_obligs: false,
        })
    }

    pub fn into_solver(self) -> Solver<'w> {
        self.s
    }

    /// Returns the solver and the checker's reusable scratch storage for the worker's next chunk.
    pub fn into_parts(self) -> (Solver<'w>, ChkScratch) {
        let sc = move_chk_scratch!(to_scratch self);
        (self.s, sc)
    }

    /// Rounds until nothing fires. Returns the number of rounds run.
    fn rounds(&mut self) -> usize {
        let mut r = 0;
        while r < MAX_ROUNDS {
            self.inf.drain(&mut self.s.tcx);
            let alive_len = self.alive.len();
            let live = alive_len as u32;
            self.stats.max_pending = self.stats.max_pending.max(live);
            let mut fired = 0u32;
            let mut w = 0usize;
            self.scratch_tmp.arm_wait_epoch = self.scratch_tmp.arm_wait_epoch.wrapping_add(1);
            for k in 0..alive_len {
                let i = self.alive[k] as usize;
                let before_alive = self.alive.len();
                let before_drains = self.inf.own_drains;
                if self.fire(i) == Fire::Done {
                    self.pend[i].alive = false;
                    fired += 1;
                    self.scratch_tmp.arm_wait_epoch = self.scratch_tmp.arm_wait_epoch.wrapping_add(1);
                } else {
                    self.alive[w] = i as u32;
                    w += 1;
                    if self.alive.len() != before_alive || self.inf.own_drains != before_drains {
                        self.scratch_tmp.arm_wait_epoch = self.scratch_tmp.arm_wait_epoch.wrapping_add(1);
                    }
                }
            }
            let total_alive = self.alive.len();
            let new_items = total_alive > alive_len;
            if w < alive_len {
                if new_items {
                    self.alive.copy_within(alive_len..total_alive, w);
                }
                self.alive.truncate(w + (total_alive - alive_len));
            }
            self.inf.drain(&mut self.s.tcx);
            if !self.inf.deferred.is_empty() {
                self.deferred_aliases();
            }
            self.stats.pending_per_round.push(live);
            self.stats.fired_per_round.push(fired);
            r += 1;
            if fired == 0 && !new_items {
                break;
            }
            if live == 0 {
                break;
            }
        }
        if r >= MAX_ROUNDS {
            self.stats.budget_overflow = true;
        }
        r
    }

    fn deferred_aliases(&mut self) {
        self.deferred_unify();
        self.inf.drain(&mut self.s.tcx);
    }

    /// Normalizes the alias pairs the drains deferred and queues the equalities (the next drain applies them).
    pub(crate) fn deferred_unify(&mut self) {
        let mut d = std::mem::take(&mut self.inf.deferred);
        let mut orgs = std::mem::take(&mut self.inf.deferred_org);
        let has_orgs = orgs.len() == d.len();
        for (idx, &(a, b)) in d.iter().enumerate() {
            let o = if has_orgs { orgs[idx] } else { UNSET };
            let bi_opt = if o == UNSET {
                None
            } else if o & crate::infer::ORG_BODY != 0 {
                Some((o & !crate::infer::ORG_BODY) as usize)
            } else {
                Some(self.body_of(o))
            };
            let env = if let Some(bi) = bi_opt {
                self.set_body_krate(bi);
                self.bi.get(bi).map_or(0, |b| b.env)
            } else {
                0
            };
            let ra = self.resolve(a);
            let rb = self.resolve(b);
            let na = norm_sig_ty(&mut self.s, env, ra);
            let nb = norm_sig_ty(&mut self.s, env, rb);
            if na != ra || nb != rb {
                self.inf.push_org(na, nb, o);
            } else if na != nb
                && na & CONST_TAG == 0
                && nb & CONST_TAG == 0
                && self.kind(na) == tk::ALIAS_PROJ
                && self.kind(nb) == tk::ALIAS_PROJ
                && (self.s.tcx.arg_flags(na) | self.s.tcx.arg_flags(nb)) & tf::HAS_INFER != 0
            {
                // Both sides are rigid projections of the same GAT (e.g.
                // `<<OM as OutputMode>::Output as Mode>::Output<O>` vs `...::Output<?T>`): ONLY when all trait
                // arguments (including `Self`) are identical, equate the GAT arguments so `?T` is inferred from `O`.
                // Never equate `Self` across projections (e.g. `Map<I, F>::Item` vs `I::Item`).
                let (ea, eb) = (self.ent(na), self.ent(nb));
                if ea[1] == eb[1] {
                    let tr = self.w.parent(ea[1]);
                    let ntr = if tr != NONE && (tr as usize) < self.w.gen_total.len() {
                        (self.w.gen_total[tr as usize] as usize).max(1)
                    } else {
                        1
                    };
                    let la = self.list(ea[2]);
                    let lb = self.list(eb[2]);
                    if la.len() == lb.len()
                        && la.len() > ntr
                        && la[..ntr] == lb[..ntr]
                        && la[ntr..].iter().zip(&lb[ntr..]).all(|(&xa, &xb)| {
                            xa == xb
                                || (self.s.tcx.arg_flags(xa) | self.s.tcx.arg_flags(xb)) & tf::HAS_INFER != 0
                        })
                    {
                        for (&xa, &xb) in la[ntr..].iter().zip(&lb[ntr..]) {
                            if xa != xb {
                                self.inf.push_org(xa, xb, o);
                            }
                        }
                    }
                }
            }
        }
        d.clear();
        orgs.clear();
        if self.inf.deferred.is_empty() {
            self.inf.deferred = d;
        }
        if self.inf.deferred_org.is_empty() {
            self.inf.deferred_org = orgs;
        }
    }

    /// Between phases 1 and 2: integer and float variables, then diverging type variables fall back to `()`, or to `!`
    /// in a body of edition 2024 (rustc's `diverging_fallback_behavior`). Variables still targeted by a live
    /// non-diverging coercion or live pattern are deferred until after phase 2 so patterns (e.g. under
    /// `deref_patterns`) can decide them first.
    pub(crate) fn fallback(&mut self) {
        self.int_fallback();
        let mut deferred = Vec::new();
        for i in 0..self.diverging.len() {
            let (v, bi) = self.diverging[i];
            if !self.is_unresolved_var(v) {
                continue;
            }
            let sv = self.shallow(v);
            let blocked = self.has_live_pend(bi, |c, _, q| {
                (q.kind == crate::cx::pk::COERCE && c.shallow(q.b) == sv && {
                    let sa = c.shallow(q.a);
                    c.kind(sa) != tk::NEVER
                }) || (q.kind == crate::cx::pk::PAT
                    && q.node != NONE
                    && c.shallow(c.pexp[q.node as usize]) == sv)
            });
            if blocked {
                deferred.push((v, bi));
            } else {
                self.unify(v, if self.edition(bi as usize) >= 2024 { ty::NEVER } else { ty::UNIT });
            }
        }
        self.diverging = deferred;
    }

    /// After phase 2: any diverging variable deferred past phase 2 that is still unresolved falls back to `()` / `!`.
    fn fallback_deferred_diverging(&mut self) -> bool {
        if self.diverging.is_empty() {
            return false;
        }
        let mut any = false;
        for i in 0..self.diverging.len() {
            let (v, bi) = self.diverging[i];
            if self.is_unresolved_var(v) {
                self.unify(v, if self.edition(bi as usize) >= 2024 { ty::NEVER } else { ty::UNIT });
                any = true;
            }
        }
        self.diverging.clear();
        any
    }

    /// After the last phase: const variables nothing determined are the error const again (no const inference beyond
    /// unification).
    pub(crate) fn settle_consts(&mut self) {
        for i in 0..self.const_vars.len() {
            let v = self.const_vars[i];
            if self.inf.ivar[v as usize] == concorde_ty::consts::UNSET {
                self.inf.ivar[v as usize] = self.error_const();
                self.inf.compressed = false;
            }
        }
        self.const_vars.clear();
    }

    pub(crate) fn int_fallback(&mut self) {
        for v in 0..self.inf.ivar.len() {
            if self.inf.ivar[v] == UNSET {
                match self.inf.class[v] {
                    1 => {
                        self.inf.ivar[v] = ty::INT0 + 2;
                        self.inf.compressed = false;
                    }
                    2 => {
                        self.inf.ivar[v] = ty::FLOAT0 + 2;
                        self.inf.compressed = false;
                    }
                    _ => {}
                }
            }
        }
    }

    fn has_work(&self) -> bool {
        !self.alive.is_empty() || !self.inf.eqs.is_empty() || !self.inf.deferred.is_empty()
    }

    pub fn run(&mut self) {
        self.define_opaque_returns();
        self.gen_all();
        let mut r0 = self.rounds();
        // Expectations that never come, released in rustc's order (rule 1046, `expect_late.rs`).
        if !self.alive.is_empty() {
            for _ in 0..64 {
                if !self.release_first_waits() {
                    break;
                }
                r0 += self.rounds();
            }
        }
        self.stats.rounds = r0;
        let mut total = r0;
        self.phase = 1;
        if self.has_work() {
            self.pat_hold = true;
            total += self.rounds();
            self.pat_hold = false;
            if self.has_work() {
                total += self.rounds();
            }
        }
        self.fallback();
        self.phase = 2;
        if self.has_work() {
            total += self.rounds();
        }
        if self.fallback_deferred_diverging() && self.has_work() {
            total += self.rounds();
        }
        self.stats.fallback_phases = 2;
        self.stats.rounds_total = total;
        if !self.const_vars.is_empty() {
            self.settle_consts();
        }
        self.inf.compress_all(&self.s.tcx);
        for &idx in &self.alive {
            self.stats.stuck[self.pend[idx as usize].kind as usize] += 1;
        }
        if !self.inf.fails.is_empty() || !self.inf.gaps.is_empty() {
            self.collect_errs();
        }
        self.analyze_captures();
        let st = &self.inf.st;
        self.stats.unify_steps = st.steps;
        self.stats.unify_passes = st.passes;
        self.stats.max_chain = st.max_chain;
        self.stats.max_pass_len = st.max_pass_len;
        self.stats.mismatches += st.mismatches;
        if st.budget_hits > 0 {
            self.stats.budget_overflow = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::ast::NONE;
    use crate::cx::{Chk, ChkScratch, Lang, cf};
    use crate::exec::Verdict;
    use crate::test_util::{Ast, base_tcx, def, empty_facts, empty_world, fn_sig};
    use concorde_resolve::consts::dk;
    use concorde_ty::consts::ty;
    use concorde_ty::solve_cpu::Solver;

    #[test]
    fn scratch_reuse_is_bit_identical_and_resets_dirty_state() {
        let mut tcx = base_tcx();
        let (sig_u32, sig_bool) = (fn_sig(&mut tcx, &[], ty::UINT0 + 2), fn_sig(&mut tcx, &[], ty::BOOL));
        tcx.freeze();

        let mut w = empty_world(4);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 0), def(dk::FN, 0, 0), def(dk::FN, 0, 0)];
        (w.ty_of[1], w.ty_of[2], w.ty_of[3]) = (sig_u32, sig_bool, sig_u32);

        let mut f = empty_facts(&w);
        f.crate_features = vec![vec![
            "pin_ergonomics".into(),
            "arbitrary_self_types_pointers".into(),
            "deref_patterns".into(),
            "specialization".into(),
        ]];
        let lang = Lang::new(&f);
        let want_fl = cf::PIN_ERGONOMICS | cf::ARBITRARY_SELF_TYPES | cf::DEREF_PATTERNS | cf::SPECIALIZATION;
        assert_eq!(lang.crate_flags[0] & want_fl, want_fl);

        let ((b_dirty, _), (b_bool, _), (b_clean, _)) =
            (Ast::fn_lit(1, 1, true), Ast::fn_lit(2, 1, true), Ast::fn_lit(3, 42, false));

        let mut fresh = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_clean]);
        fresh.run();
        let (fresh_tb, fresh_v) = fresh.typed_with_verdicts(false);

        let mut chk1 =
            Chk::new_with_scratch(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_dirty, &b_bool], ChkScratch::default());
        chk1.run();
        chk1.never_to.insert(0, ty::UNIT);
        chk1.ref_expect.insert(0, ());
        chk1.expect_at.insert(0, (ty::BOOL, true));
        chk1.coerce_to.insert(0, ty::BOOL);
        chk1.oblig_ok.insert((0, 1, ty::BOOL, super::UNSET), ());
        chk1.deref_cache.insert((0, ty::BOOL), NONE);
        chk1.proj_cache.insert((0, 1, ty::BOOL, super::UNSET), (ty::CHAR, false));
        chk1.trait_eval_cache.insert((0, 1, ty::BOOL, super::UNSET), 2);
        let _ = chk1.typed_with_verdicts(false);
        let (s1, sc) = chk1.into_parts();

        let mut chk2 = Chk::new_with_scratch(&f, &w, s1, &lang, vec![&b_clean], sc);
        assert!(chk2.bi[0].pin_ergonomics && chk2.bi[0].arbitrary_self_types && chk2.deref_patterns(0));
        assert!(
            chk2.never_to.is_empty()
                && chk2.ref_expect.is_empty()
                && chk2.expect_at.is_empty()
                && chk2.oblig_ok.is_empty()
                && chk2.deref_cache.is_empty()
                && chk2.proj_cache.is_empty()
                && chk2.trait_eval_cache.is_empty()
        );
        chk2.run();
        let (reuse_tb, reuse_v) = chk2.typed_with_verdicts(false);
        assert_eq!(fresh_v, vec![Verdict::Clean]);
        assert_eq!(reuse_v, fresh_v);
        assert_eq!(
            (&reuse_tb[0].ty, &reuse_tb[0].pexp, &reuse_tb[0].bm, reuse_tb[0].ret, &reuse_tb[0].errors),
            (&fresh_tb[0].ty, &fresh_tb[0].pexp, &fresh_tb[0].bm, fresh_tb[0].ret, &fresh_tb[0].errors)
        );

        let (_, sc2) = chk2.into_parts();
        assert!(!sc2.infer_ty0.is_empty());
        let mut chk3 = Chk::new_with_scratch(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_clean], sc2);
        let t0 = chk3.vty_cached(0, 0);
        assert_eq!(chk3.s.tcx.as_infer(t0), Some((0, 0)));
        assert_eq!(chk3.vty_cached(0, 0), t0);
        chk3.run();
        let (swap_tb, swap_v) = chk3.typed_with_verdicts(false);
        assert_eq!(swap_v, fresh_v);
        assert_eq!(swap_tb[0].ty, fresh_tb[0].ty);
    }

    #[test]
    fn nested_fn_inside_trait_impl_inherits_trait_without_body_traits_map() {
        let mut tcx = base_tcx();
        let sig_u32 = fn_sig(&mut tcx, &[], ty::UINT0 + 2);
        tcx.freeze();

        let mut w = empty_world(5);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::TRAIT, 0, 1), def(dk::IMPL, 0, 2), def(dk::ASSOC_FN, 2, 3), def(dk::FN, 3, 4)];
        (w.impl_trait[2], w.ty_of[3], w.ty_of[4]) = (1, sig_u32, sig_u32);
        let f = empty_facts(&w);
        let lang = Lang::new(&f);
        let ((b_method, _), (b_nested, _)) = (Ast::fn_lit(3, 1, false), Ast::fn_lit(4, 2, false));
        let chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b_method, &b_nested]);
        assert!(chk.bi[0].traits.contains(&1));
        assert!(chk.bi[1].traits.contains(&1));
    }

    #[test]
    fn inert_structural_nodes_leave_zero_ty_and_skip_fix() {
        let mut tcx = base_tcx();
        let sig_u32 = fn_sig(&mut tcx, &[], ty::UINT0 + 2);
        tcx.freeze();
        let base = crate::merge::Base::of(&tcx);

        let mut w = empty_world(2);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 0)];
        w.ty_of[1] = sig_u32;
        let f = empty_facts(&w);
        let lang = Lang::new(&f);
        let (b, _) = Ast::fn_lit(1, 7, false);

        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b]);
        chk.run();
        let (mut typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        // Nodes: 0=FN (inert), 1=PARAMS (inert), 2=E_BLOCK (u32), 3=STMT_EXPR (inert), 4=E_LIT (u32).
        assert_eq!(typed[0].ty, vec![0, 0, ty::UINT0 + 2, 0, ty::UINT0 + 2]);

        let mut ex = crate::merge::Export::new(&chk.s.tcx, base);
        ex.body(&mut typed[0]);
        let d = ex.finish();
        assert_eq!(d.body_needs_fix, vec![false], "base-only fn must not need Map::body fixup");
        let mut dst = tcx.clone();
        let before = (dst.n_ents(), dst.pool_len());
        let _ = crate::merge::Import::new(&mut dst, base, 100).chunk(&d);
        assert_eq!((dst.n_ents(), dst.pool_len()), before, "base-only fn must export zero delta types/lists");
    }

    #[test]
    fn single_extra_trait_inserts_sorted_without_sort() {
        let mut tcx = base_tcx();
        let sig_u32 = fn_sig(&mut tcx, &[], ty::UINT0 + 2);
        tcx.freeze();

        let mut w = empty_world(16);
        w.defs[0] = def(dk::MOD, NONE, 0);
        for tr in [1usize, 3, 5, 7, 9] {
            w.defs[tr] = def(dk::TRAIT, 0, tr as u32);
        }
        for (imp, tr, fn_d) in [(10usize, 1u32, 13usize), (11, 5, 14), (12, 9, 15)] {
            w.defs[imp] = def(dk::IMPL, 0, imp as u32);
            w.impl_trait[imp] = tr;
            w.defs[fn_d] = def(dk::ASSOC_FN, imp as u32, fn_d as u32);
            w.ty_of[fn_d] = sig_u32;
        }
        let mut f = empty_facts(&w);
        f.scope_traits.insert(0, vec![3, 7]);
        let lang = Lang::new(&f);
        let ((b0, _), (b1, _), (b2, _)) = (Ast::fn_lit(13, 1, false), Ast::fn_lit(14, 2, false), Ast::fn_lit(15, 3, false));
        let chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b0, &b1, &b2]);
        assert_eq!(&*chk.bi[0].traits, &[1u32, 3, 7][..]);
        assert_eq!(&*chk.bi[1].traits, &[3u32, 5, 7][..]);
        assert_eq!(&*chk.bi[2].traits, &[3u32, 7, 9][..]);
    }

    #[test]
    fn warm_single_body_reuses_sibling_scope_and_lang_clone_shares_oncelock() {
        let mut tcx = base_tcx();
        let sig_u32 = fn_sig(&mut tcx, &[], ty::UINT0 + 2);
        tcx.freeze();

        let mut w = empty_world(12);
        w.defs[0] = def(dk::MOD, NONE, 0);
        w.defs[1] = def(dk::TRAIT, 0, 1);
        w.defs[2] = def(dk::TRAIT, 0, 2);
        w.defs[3] = def(dk::IMPL, 0, 3);
        w.impl_trait[3] = 1;
        w.defs[4] = def(dk::ASSOC_FN, 3, 4);
        w.defs[5] = def(dk::ASSOC_FN, 3, 5);
        w.ty_of[4] = sig_u32;
        w.ty_of[5] = sig_u32;

        let mut f = empty_facts(&w);
        f.scope_traits.insert(0, vec![2]);
        let lang = Lang::new(&f);
        let lang_clone = lang.clone();
        let ((b4, _), (b5, _)) = (Ast::fn_lit(4, 1, false), Ast::fn_lit(5, 2, false));

        let chk1 = Chk::new_with_scratch_warm(&f, &w, Solver::new(&w, tcx), &lang, vec![&b4], ChkScratch::default());
        assert_eq!(&*chk1.bi[0].traits, &[1u32, 2][..]);
        // `Lang::clone()` must share `Arc<OnceLock<...>>` so ADT impl tables initialize once across all shards.
        assert!(lang_clone.coerce_adts.get().is_some());
        assert!(lang_clone.deref_adts.get().is_some());
        assert!(lang_clone.drop_adts.get().is_some());
        let ptr1 = chk1.bi[0].traits.as_ptr();
        let (s, sc) = chk1.into_parts();
        assert!(sc.tmp.sibling_scopes.contains_key(&(0, 3)));

        let chk2 = Chk::new_with_scratch_warm(&f, &w, s, &lang_clone, vec![&b5], sc);
        assert_eq!(&*chk2.bi[0].traits, &[1u32, 2][..]);
        assert_eq!(chk2.bi[0].traits.as_ptr(), ptr1, "warm sibling body must reuse cached Arc<[u32]> trait scope");
    }

    /// Regression for `rav1e-0.8.1` (`#3788`): `T: PrimInt` where `PrimInt: NumCast` must NOT leak unimported
    /// supertrait `NumCast` into lexical `TraitScope` (where `usize: NumCast` would hijack prelude `usize::from`),
    /// while `T::from(...)` still finds `NumCast::from` via `param_bound_traits`.
    #[test]
    fn where_clause_supertrait_does_not_leak_into_lexical_scope() {
        use crate::ast::k;
        use concorde_resolve::consts::res;
        use concorde_ty::consts::{pk as ppk, tk};
        use concorde_ty::solve_cpu::goal::Clause;
        use concorde_ty::solve_cpu::world::{NS_VALUE, Pred};

        let mut tcx = base_tcx();
        let usize_ty = ty::UINT0 + 5;
        let p0 = tcx.mk(tk::PARAM, 0, 7);
        let p1 = tcx.mk(tk::PARAM, 1, 0);
        let tref_self_numcast = tcx.intern_list(&[p0]);
        let tref_usize_numcast = tcx.intern_list(&[usize_ty]);
        let tref_usize_from_bool = tcx.intern_list(&[usize_ty, ty::BOOL]);
        let tref_t_primint = tcx.intern_list(&[p0]);
        let numcast_from_sig = fn_sig(&mut tcx, &[p1], ty::UNIT);
        let from_from_sig = fn_sig(&mut tcx, &[p1], usize_ty);
        let setup_sig = fn_sig(&mut tcx, &[ty::BOOL], usize_ty);
        let setup_t_sig = fn_sig(&mut tcx, &[ty::BOOL], ty::UNIT);
        tcx.freeze();

        let mut w = empty_world(11);
        let sym_from = 1u32;
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::TRAIT, 0, 2),      // 1: NumCast (NOT imported)
            def(dk::TRAIT, 0, 3),      // 2: PrimInt: NumCast (imported)
            def(dk::TRAIT, 0, 4),      // 3: From<T> (prelude / imported)
            def(dk::FN, 0, 5),         // 4: fn setup<T: PrimInt>(a: bool) -> usize
            def(dk::ASSOC_FN, 1, sym_from), // 5: NumCast::from<U>(U) -> ()
            def(dk::ASSOC_FN, 3, sym_from), // 6: From::from(T) -> Self
            def(dk::IMPL, 0, 0),       // 7: impl NumCast for usize
            def(dk::IMPL, 0, 0),       // 8: impl From<bool> for usize
            def(dk::FN, 0, 6),         // 9: fn setup_t<T: PrimInt>(a: bool) -> ()
            def(dk::TY_PARAM, 4, 7),   // 10: T
        ];
        w.gen_total[1] = 1;
        w.gen_total[2] = 1;
        w.gen_total[3] = 2;
        (w.gen_total[4], w.gen_own[4], w.ty_of[4]) = (1, 1, setup_sig);
        (w.gen_total[5], w.gen_own[5], w.ty_of[5]) = (2, 1, numcast_from_sig);
        (w.gen_total[6], w.gen_own[6], w.ty_of[6]) = (2, 0, from_from_sig);
        (w.impl_trait[7], w.ty_of[7]) = (1, usize_ty);
        (w.impl_trait[8], w.ty_of[8]) = (3, usize_ty);
        (w.gen_total[9], w.gen_own[9], w.ty_of[9]) = (1, 1, setup_t_sig);

        // Pred 0: PrimInt: NumCast (TAG_SUPER); Pred 1: setup<T: PrimInt>; Pred 2: setup_t<T: PrimInt>.
        w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_SUPER, neg: false, a: tref_self_numcast, b: 1 });
        w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: tref_t_primint, b: 2 });
        w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: tref_t_primint, b: 2 });
        (w.pred_first[2], w.pred_count[2]) = (0, 1);
        (w.pred_first[4], w.pred_count[4]) = (1, 1);
        (w.pred_first[9], w.pred_count[9]) = (2, 1);

        let simp_usize = concorde_ty::solve_cpu::simp_of(&tcx, usize_ty);
        w.impls.push(crate::test_util::impl_rec(7, 1, usize_ty, simp_usize, tref_usize_numcast));
        w.impls.push(crate::test_util::impl_rec(8, 3, usize_ty, simp_usize, tref_usize_from_bool));
        w.tent = vec![[1, simp_usize, 0], [3, simp_usize, 1]];
        w.tseg[1] = [0, 0, 1];
        w.tseg[3] = [1, 1, 2];
        w.assoc.insert((1, NS_VALUE | sym_from), 5);
        w.assoc.insert((3, NS_VALUE | sym_from), 6);
        let mut env_of = concorde_ty::solve_cpu::tcx::FxMap::default();
        env_of.insert(4, 1);
        env_of.insert(9, 1);
        w.set_envs(
            vec![
                vec![],
                vec![
                    Clause::Trait { trait_def: 2, args: tref_t_primint },
                    Clause::Trait { trait_def: 1, args: tref_t_primint },
                ],
            ],
            env_of,
        );

        let mut f = empty_facts(&w);
        f.syms = ["", "from", "NumCast", "PrimInt", "From", "setup", "setup_t", "T"]
            .into_iter()
            .map(String::from)
            .collect();
        // Only PrimInt (2) and From (3) are in scope; NumCast (1) is NOT.
        f.scope_traits.insert(0, vec![2, 3]);
        f.param_index.insert(10, 0);

        let mut path_usize_from = 0;
        let b_usize = Ast::fn_body(4, 1, 0, |a, blk, _| {
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, st| {
                a.wrap(k::E_CALL, 0, 0, st, |a, call| {
                    path_usize_from = a.wrap(k::E_PATH, 0, 0, call, |a, p| {
                        a.0.res[p as usize] = res::make(res::PRIM, 11); // usize
                        a.0.rest[p as usize] = 1;
                        a.node(k::PATH_SEG, 0, sym_from, p);
                        p
                    });
                    a.lit(call, crate::ast::lit::BOOL, 1);
                });
            });
        });

        let mut path_t_from = 0;
        let b_param = Ast::fn_body(9, 1, 0, |a, blk, _| {
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, st| {
                a.wrap(k::E_CALL, 0, 0, st, |a, call| {
                    path_t_from = a.wrap(k::E_PATH, 0, 0, call, |a, p| {
                        a.0.res[p as usize] = res::make(res::DEF, 10); // T
                        a.0.rest[p as usize] = 1;
                        a.node(k::PATH_SEG, 0, sym_from, p);
                        p
                    });
                    a.lit(call, crate::ast::lit::BOOL, 1);
                });
            });
        });

        let lang = Lang::new(&f);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b_usize, &b_param]);
        assert!(!chk.bi[0].traits.contains(&1), "unimported supertrait NumCast must NOT leak into TraitScope");
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean, Verdict::Clean]);
        assert_eq!(
            typed[0].callee.get(&path_usize_from).map(|&(d, _)| d),
            Some(6),
            "usize::from(bool) must resolve to From::from"
        );
        assert_eq!(
            typed[1].callee.get(&path_t_from).map(|&(d, _)| d),
            Some(5),
            "T::from(bool) must resolve to NumCast::from via param_bound_traits"
        );
    }
}
