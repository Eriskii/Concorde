//! Fn delegation (`reuse`, fn_delegation): `reuse path [as name] [{ target }]` and each suffix of `reuse
//! prefix::{a, b as c}` is a fn (an `FN` of the merged arena, `concorde-front/src/splice/deleg.rs`) whose signature,
//! generics and where-clauses are inherited and whose body calls the callee, as rustc desugars it:
//!
//! - In a trait impl the signature is the implemented trait item's (with the impl's trait arguments), its own generic
//!   parameters are the trait item's, and the call passes them on to the callee's own parameters when the counts
//!   agree and the path gives none.
//! - Elsewhere (a module, a block, a trait, an inherent impl) the signature is the callee's. Its parameters the path
//!   does not give become the delegated fn's own, in rustc's order: `Self` of a trait method (in a module or a block,
//!   unless `<T as Trait>::` names it; in a trait or an impl `Self` is the context's), the trait's parameters, the
//!   callee's own, its `impl Trait` parameters last. The where-clauses are the callee's and its trait's, so
//!   instantiated; `Self: Trait` only for a `Self` of its own.
//! - The body is `callee(arg0, arg1, ..)`, the callee's arguments fixed as above (`Deleg::args`, applied where the
//!   checker types the callee path). With a target block `{ stmts; tail }` the statements come first and the tail is
//!   the first argument, with `self` the first parameter; a callee that takes `self` gets the tail as a method
//!   receiver (autoderef and autoref toward the callee alone: `Chk::probe_fixed`).
//!
//! `synth_deleg` runs after the other signature post-passes (`synth.rs`) on the collected tables; `deleg_body.rs` makes
//! the flat body at body preparation.

use crate::ast::{NONE, k};
use crate::facts::Facts;
use concorde_expand::driver::Expander;
use concorde_resolve::Resolved;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{CONST_TAG, UNSET, ck, pk as ppk, tk, ty};
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::world::{NS_VALUE, Pred};
use concorde_ty::solve_cpu::{Tcx, World};

/// A delegated fn, as `synth_deleg` made it.
#[derive(Clone, Debug, Default)]
pub struct Deleg {
    /// The merged arena's `FN` of the delegation, and the `REUSE` that holds the callee path and the target: the
    /// same node for `reuse path`, the list's for one of its suffixes.
    pub node: u32,
    pub reuse: u32,
    /// The callee (`NONE` if the path names no fn).
    pub callee: u32,
    /// The callee's generic arguments the delegation fixes, in the delegated fn's parameter space (`UNSET`: inferred
    /// at the call): the path's explicit arguments, the `T` of `<T as Trait>::`, the parameters it passes on.
    pub args: Vec<u32>,
    /// The callee takes `self` (the target's tail is its receiver).
    pub method: bool,
    /// The delegation has a target block, and passes its tail (a list's or a glob's callee without `self` gets none:
    /// rustc removes it from static fns).
    pub target: bool,
    /// One of the fns of a glob delegation (`reuse prefix::*`, `reuse impl`).
    pub glob: bool,
    /// In a trait impl with a target: the inputs after the first the target maps too (their type in the trait item
    /// mentions `Self`), and whether the output does (`From::from(Self(call))`, `deleg_body.rs`).
    pub mapped: Vec<bool>,
    pub wrap: bool,
    /// The def the delegated fn is an item of.
    pub ctx: u32,
    /// Inputs of the delegated fn.
    pub n_inputs: u32,
    /// Own generic parameters that a path could give (not the `impl Trait` ones).
    pub n_explicit: u32,
    /// Why the delegated fn has no signature (empty when it has one).
    pub error: String,
}

/// A delegated fn site found in the arena: `(def, its FN node, the REUSE node, the suffix symbol or NONE)`.
pub(super) type DelegSite = (u32, u32, u32, u32);

/// The delegated fns of the merged arena: `(def, its FN node, the REUSE node, the suffix symbol or NONE)`; a glob's
/// fns are children of its `REUSE`, named by their payload. One pass over the defs (a lookup of the expander node of
/// each fn's node), reading only `dump`, `ex` and `merged_old` so it runs beside `SWorld::build`.
pub(super) fn find_sites(dump: &Dump<'_>, ex: &Expander, merged_old: &[u32]) -> Vec<DelegSite> {
    let parent = dump.c.parsed.ast.parent.as_slice();
    let mut out = vec![];
    for def in &dump.defs {
        if !matches!(def.kind, dk::FN | dk::ASSOC_FN) || def.node == NONE {
            continue;
        }
        let n = def.node;
        let Some(&old) = merged_old.get(n as usize) else { continue };
        match ex.arena.kind(old as usize) {
            k::REUSE if k::flags_of(ex.arena.head[old as usize]) & k::F_REUSE_GLOB != 0 => {
                out.push((def.id, n, parent[n as usize], dump.payload(n)))
            }
            k::REUSE => out.push((def.id, n, n, NONE)),
            k::REUSE_ITEM => out.push((def.id, n, parent[n as usize], ex.arena.payload[old as usize])),
            _ => {}
        }
    }
    out
}

/// The generic arguments a path segment gives, lowered by the type stage (lifetimes left out; `_` is `UNSET`).
fn seg_args(dump: &Dump<'_>, seg: u32) -> Option<Vec<u32>> {
    if dump.flags(seg) & k::F_ANGLE == 0 {
        return None;
    }
    let mut v = vec![];
    for c in dump.children(seg) {
        let kd = dump.kind(c);
        if kd == k::TY_INFER {
            v.push(UNSET);
        } else if (k::TY_PATH..=k::TY_TYPEOF).contains(&kd) {
            v.push(dump.out_of(c).unwrap_or(ty::ERROR));
        } else if kd == k::CONST_ARG {
            v.push(dump.out_of(c).map_or(UNSET, |x| x | CONST_TAG));
        }
    }
    Some(v)
}

/// Whether generic argument `i` of `def` (counting its parents') is a const parameter.
fn is_const(f: &Facts, w: &World, def: u32, i: u32) -> bool {
    let mut d = def;
    for _ in 0..4 {
        if d == NONE {
            break;
        }
        if f.const_params.get(&d).is_some_and(|v| v.contains(&i)) {
            return true;
        }
        d = w.generics_parent(d);
    }
    false
}

/// The name of generic parameter `i` of `def` (its parents' counted): its def's, a delegated fn's copy's, `Self` of a
/// trait; the synthetic `impl Trait` ones are `impl_sym`.
fn param_name(f: &Facts, w: &World, tcx: &Tcx, def: u32, i: u32, impl_sym: u32) -> u32 {
    let mut d = def;
    for _ in 0..4 {
        if d == NONE {
            break;
        }
        if w.kind(d) == dk::TRAIT && i == 0 {
            return concorde_lex::sym::KW_SELF_UPPER;
        }
        for &p in f.param_defs.get(&d).into_iter().flatten() {
            if f.param_index.get(&p) == Some(&i) {
                return w.defs[p as usize].name;
            }
        }
        if let Some(own) = f.own_idents.get(&d) {
            let off = w.gen_total[d as usize] - w.gen_own[d as usize];
            if let Some(&t) = i.checked_sub(off).and_then(|j| own.get(j as usize)) {
                return if t & CONST_TAG != 0 { tcx.list(t & !CONST_TAG)[2] } else { tcx.ent(t)[2] };
            }
        }
        d = w.generics_parent(d);
    }
    impl_sym
}

/// The own generic parameters a path can give of fn `c`: its parameter defs (a delegated fn's are in `Facts::deleg`).
fn explicit(f: &Facts, c: u32) -> u32 {
    match f.deleg.get(&c) {
        Some(x) => x.n_explicit,
        None => f.param_defs.get(&c).map_or(0, |v| v.len() as u32),
    }
}

/// A parameter of a delegated fn: `PARAM(idx, name)`, or the const parameter of that index.
fn param(tcx: &mut Tcx, idx: u32, name: u32, cst: bool) -> u32 {
    if cst { CONST_TAG | tcx.intern_list(&[ck::PARAM, idx, name, 0]) } else { tcx.mk(tk::PARAM, idx, name) }
}

/// `p` with `args` substituted (a trait clause's argument list, a projection's alias and term).
fn subst_pred(tcx: &mut Tcx, p: &Pred, args: &[u32]) -> Pred {
    match p.kind {
        ppk::TRAIT => {
            let l: Vec<u32> = tcx.list(p.a).to_vec();
            let l: Vec<u32> = l.into_iter().map(|e| tcx.subst(e, args)).collect();
            Pred { kind: p.kind, tags: ppk::TAG_PRED, neg: p.neg, a: tcx.intern_list(&l), b: p.b }
        }
        _ => Pred { kind: p.kind, tags: ppk::TAG_PRED, neg: p.neg, a: tcx.subst(p.a, args), b: tcx.subst(p.b, args) },
    }
}

/// What one delegated fn gets.
struct Made {
    sig: u32,
    /// Own parameters: identity arguments.
    own: Vec<u32>,
    preds: Vec<Pred>,
    args: Vec<u32>,
    has_self: bool,
    n_explicit: u32,
    /// Which inputs of the signature's source (the trait item, in a trait impl) mention `Self`, and its output.
    self_ins: Vec<bool>,
    self_out: bool,
}

/// The callee's path as the delegation writes it: the explicit arguments of the callee's own segment and of its
/// trait's, and the `T` of `<T as Trait>::`.
struct Written {
    own: Option<Vec<u32>>,
    parent: Option<Vec<u32>>,
    qself: Option<u32>,
}

fn written(dump: &Dump<'_>, path: u32, list: bool) -> Written {
    if path == NONE {
        return Written { own: None, parent: None, qself: None };
    }
    let kids = dump.children(path);
    let segs: Vec<u32> = kids.iter().copied().filter(|&c| dump.kind(c) == k::PATH_SEG).collect();
    let qs = dump.flags(path) & k::F_QSELF != 0;
    let qself =
        if qs { kids.iter().find(|&&c| dump.kind(c) != k::PATH_SEG).and_then(|&c| dump.out_of(c)) } else { None };
    // The callee's segment is the path's last (a list's suffix has no arguments); its trait's is the one before, or
    // the last of `<T as Trait>`'s trait path.
    let n = segs.len();
    let own = if list { None } else { segs.last().and_then(|&s| seg_args(dump, s)) };
    let tseg = if qs {
        let nt = dump.payload(path) as usize;
        (nt >= 1).then(|| segs.get(nt - 1)).flatten()
    } else if list {
        segs.last()
    } else {
        n.checked_sub(2).and_then(|i| segs.get(i))
    };
    Written { own, parent: tseg.and_then(|&s| seg_args(dump, s)), qself }
}

/// The delegated fn `d` in a trait impl: the trait item's signature with the impl's trait arguments.
#[allow(clippy::too_many_arguments)]
fn in_trait_impl(
    f: &Facts,
    w: &World,
    tcx: &mut Tcx,
    d: u32,
    c: u32,
    imp: u32,
    wr: &Written,
    impl_sym: u32,
) -> Result<Made, String> {
    let tr = w.trait_of_impl(imp);
    let name = w.defs[d as usize].name;
    let t = *w.assoc.get(&(tr, NS_VALUE | (name & 0x7FFF_FFFF))).ok_or("the trait has no item of this name")?;
    if w.kind(t) != dk::ASSOC_FN {
        return Err("the trait's item of this name is not a fn".into());
    }
    let tref = w.impls.iter().find(|im| im.def == imp).map(|im| im.tref).ok_or("impl without a trait reference")?;
    let mut targs: Vec<u32> = tcx.list(tref).to_vec();
    let (t_own, t_par) = (w.gen_own[t as usize], w.gen_total[t as usize] - w.gen_own[t as usize]);
    targs.resize(t_par as usize, ty::ERROR);
    let base = w.gen_total[imp as usize];
    let mut own = vec![];
    for j in 0..t_own {
        let (cst, nm) = (is_const(f, w, t, t_par + j), param_name(f, w, tcx, t, t_par + j, impl_sym));
        own.push(param(tcx, base + j, nm, cst));
    }
    targs.extend(&own);
    let sig = tcx.subst(w.ty_of[t as usize], &targs);
    let preds: Vec<Pred> = w.preds_of(t).iter().filter(|p| p.tags & ppk::TAG_PRED != 0).copied().collect();
    let preds = preds.iter().map(|p| subst_pred(tcx, p, &targs)).collect();
    // The callee's arguments: its own from the path, else the trait item's passed on (as many as it has).
    let (c_own, c_par) = (w.gen_own[c as usize], w.gen_total[c as usize] - w.gen_own[c as usize]);
    let mut args = vec![UNSET; (c_par + c_own) as usize];
    let (ce, te) = (explicit(f, c), explicit(f, t));
    match &wr.own {
        Some(g) => {
            for (i, &a) in g.iter().enumerate().take(c_own as usize) {
                args[(c_par as usize) + i] = a;
            }
        }
        None if ce > 0 && ce == te => {
            for i in 0..ce as usize {
                args[c_par as usize + i] = own[i];
            }
        }
        None => {}
    }
    trait_parent_args(w, c, wr, &mut args);
    // Which inputs and whether the output of the trait item mention `Self`: the target maps them (rustc).
    let l: Vec<u32> = tcx.list(tcx.ent(w.ty_of[t as usize])[1]).to_vec();
    let mentions = |tcx: &Tcx, x: u32| x & CONST_TAG == 0 && tcx.any_node(x, u32::MAX, &|_, y| y == ty::SELF_PARAM);
    let n = l.len();
    let self_ins = l[1..n.saturating_sub(1).max(1)].iter().map(|&x| mentions(tcx, x)).collect();
    let self_out = n >= 2 && mentions(tcx, l[n - 1]);
    let has_self = f.has_self[t as usize];
    Ok(Made { sig, own, preds, args, has_self, n_explicit: te, self_ins, self_out })
}

/// The arguments of a trait method callee's trait the path gives: `<T as Trait<..>>::` or `Trait::<..>::`.
fn trait_parent_args(w: &World, c: u32, wr: &Written, args: &mut [u32]) {
    let cp = w.generics_parent(c);
    if cp == NONE || w.kind(cp) != dk::TRAIT {
        return;
    }
    if let Some(q) = wr.qself {
        args[0] = q;
    }
    if let Some(g) = &wr.parent {
        let n = w.gen_total[cp as usize] as usize;
        for (i, &a) in g.iter().enumerate() {
            if 1 + i < n {
                args[1 + i] = a;
            }
        }
    }
}

/// The delegated fn `d` anywhere but in a trait impl: the callee's signature, its parameters the path does not give
/// as `d`'s own.
#[allow(clippy::too_many_arguments)]
fn elsewhere(f: &Facts, w: &World, tcx: &mut Tcx, d: u32, c: u32, wr: &Written, impl_sym: u32, this: u32) -> Made {
    let ctx = w.generics_parent(d);
    let (pbase, ctx_self) = match w.kind(ctx) {
        dk::IMPL => (w.gen_total[ctx as usize], w.ty_of[ctx as usize]),
        dk::TRAIT => (w.gen_total[ctx as usize], ty::SELF_PARAM),
        _ => (0, NONE),
    };
    let (c_own, c_tot) = (w.gen_own[c as usize], w.gen_total[c as usize]);
    let c_par = c_tot - c_own;
    let cp = w.generics_parent(c);
    let cp_trait = cp != NONE && w.kind(cp) == dk::TRAIT;
    let mut sig_args = vec![UNSET; c_tot as usize];
    let mut given = vec![UNSET; c_tot as usize];
    trait_parent_args(w, c, wr, &mut given);
    if let Some(g) = &wr.own {
        for (i, &a) in g.iter().enumerate().take(c_own as usize) {
            given[(c_par as usize) + i] = a;
        }
    }
    let mut own: Vec<u32> = vec![];
    let slot = |tcx: &mut Tcx, own: &mut Vec<u32>, i: u32, name: u32| -> u32 {
        let p = param(tcx, pbase + own.len() as u32, name, is_const(f, w, c, i));
        own.push(p);
        p
    };
    let mut self_slot = false;
    for i in 0..c_tot {
        let g = given[i as usize];
        // A trait method's `Self` in the signature: the context's (an impl's self type, a trait's `Self`) even when
        // `<T as Trait>::` names another for the call, else that, else a parameter of its own.
        sig_args[i as usize] = if i == 0 && cp_trait && ctx_self != NONE {
            ctx_self
        } else if g != UNSET {
            g
        } else if i == 0 && cp_trait {
            self_slot = true;
            slot(tcx, &mut own, 0, this)
        } else {
            let nm = param_name(f, w, tcx, c, i, impl_sym);
            slot(tcx, &mut own, i, nm)
        };
    }
    // The body passes on what the path gave and the new parameters; a context's `Self` is the target's (the call's
    // `Self` is what `<T as Trait>::` names, else what the receiver or the arguments make it).
    let args: Vec<u32> = (0..c_tot as usize)
        .map(|i| if i == 0 && cp_trait && ctx_self != NONE { given[0] } else { sig_args[i] })
        .collect();
    let sig = tcx.subst(w.ty_of[c as usize], &sig_args);
    let mut preds = vec![];
    let mut o = c;
    for _ in 0..4 {
        if o == NONE {
            break;
        }
        let rows: Vec<Pred> = w.preds_of(o).iter().filter(|p| p.tags & ppk::TAG_PRED != 0).copied().collect();
        preds.extend(rows.iter().map(|p| subst_pred(tcx, p, &sig_args)));
        if w.kind(o) == dk::TRAIT && self_slot {
            let n = w.gen_total[o as usize] as usize;
            let a = tcx.intern_list(&sig_args[..n]);
            preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a, b: o });
        }
        o = w.generics_parent(o);
    }
    // The explicit ones: all but the callee's `impl Trait` parameters (the last of its own).
    let n_synth = c_own - explicit(f, c);
    let n_explicit = (own.len() as u32).saturating_sub(n_synth);
    let has_self = f.has_self[c as usize];
    Made { sig, own, preds, args, has_self, n_explicit, self_ins: vec![], self_out: false }
}

/// The signatures of the delegated fns (`ty_of`, generics counts, where-clauses, `has_self`, the method indices) and
/// `Facts::deleg`.
pub fn synth_deleg(
    dump: &Dump<'_>,
    r: &Resolved,
    ex: &Expander,
    merged_old: &[u32],
    f: &mut Facts,
    w: &mut World,
    tcx: &mut Tcx,
) {
    let found = find_sites(dump, ex, merged_old);
    synth_deleg_sites(dump, r, f, w, tcx, &found);
}

/// `synth_deleg` taking pre-scanned [`find_sites`] results (built beside `SWorld::build`).
pub(super) fn synth_deleg_sites(
    dump: &Dump<'_>,
    r: &Resolved,
    f: &mut Facts,
    w: &mut World,
    tcx: &mut Tcx,
    found: &[DelegSite],
) {
    if found.is_empty() {
        return;
    }
    let ast = &dump.c.parsed.ast;
    let arena = concorde_resolve::twin::Arena {
        head: ast.head.as_slice(),
        parent: ast.parent.as_slice(),
        size: ast.size.as_slice(),
        tok_lo: ast.tok_lo.as_slice(),
        payload: ast.payload.as_slice(),
        tok_ctx: &[],
        ctx_crate: &[],
        ctx_site: &[],
        ctx_strip: &[],
        ctx_def: &[],
    };
    let this = f.syms.len() as u32;
    f.syms.push("This".to_string());
    let impl_sym = f.impl_sym;
    // The callee of each, then each after the delegated fns it reads (its callee, the trait item it implements).
    let mut todo: Vec<(u32, Deleg, u32)> = vec![];
    for &(d, node, reuse, suffix) in found {
        let path = dump.children(reuse).into_iter().find(|&c| dump.kind(c) == k::E_PATH);
        let target = dump.children(reuse).into_iter().any(|c| dump.kind(c) == k::FN_BODY);
        let glob = reuse != node && dump.flags(reuse) & k::F_REUSE_GLOB != 0;
        let mut x = Deleg { node, reuse, callee: NONE, target, glob, ..Default::default() };
        // `reuse impl Trait for T`: the impl's trait's fn.
        let ctx = w.parent(d);
        if path.is_none() && glob && w.trait_of_impl(ctx) != NONE {
            let c = w.assoc.get(&(w.trait_of_impl(ctx), NS_VALUE | (suffix & 0x7FFF_FFFF))).copied();
            x.callee = c.filter(|&c| w.kind(c) == dk::ASSOC_FN).unwrap_or(NONE);
        }
        if let Some(path) = path {
            let p = concorde_resolve::twin::resolve_item_path(
                r,
                &arena,
                node,
                path,
                suffix,
                concorde_resolve::consts::NS_VALUE,
            );
            let c = res::payload(p.res);
            if res::class(p.res) == res::DEF && p.rest == 0 && matches!(w.kind(c), dk::FN | dk::ASSOC_FN) {
                x.callee = c;
            }
        }
        if x.callee == NONE {
            x.error = "fn delegation: the path names no fn".into();
        }
        todo.push((d, x, path.unwrap_or(NONE)));
    }
    let is_deleg: concorde_cpu::FxSet<u32> = found.iter().map(|x| x.0).collect();
    let mut done: concorde_cpu::FxSet<u32> = concorde_cpu::FxSet::default();
    for _ in 0..=todo.len() {
        let mut progress = false;
        for (d, x, path) in todo.iter_mut() {
            let d = *d;
            if done.contains(&d) {
                continue;
            }
            let ctx = w.parent(d);
            let in_trait_impl = w.kind(ctx) == dk::IMPL && w.trait_of_impl(ctx) != NONE;
            let item = in_trait_impl.then(|| {
                w.assoc.get(&(w.trait_of_impl(ctx), NS_VALUE | (w.defs[d as usize].name & 0x7FFF_FFFF))).copied()
            });
            let waits = |e: u32| e != NONE && e != d && is_deleg.contains(&e) && !done.contains(&e);
            if waits(x.callee) || item.flatten().is_some_and(waits) {
                continue;
            }
            done.insert(d);
            progress = true;
            if x.callee == NONE {
                continue;
            }
            let c = x.callee;
            let sig_c = w.ty_of[c as usize];
            if sig_c == 0 || tcx.kind(sig_c) != tk::FN_PTR {
                x.error = "fn delegation: the callee's signature was not lowered".into();
                continue;
            }
            let list = x.reuse != x.node;
            x.target = x.target && (!list || f.has_self[c as usize]);
            let wr = written(dump, *path, list);
            let made = if in_trait_impl {
                match self::in_trait_impl(f, w, tcx, d, c, ctx, &wr, impl_sym) {
                    Ok(m) => m,
                    Err(e) => {
                        x.error = format!("fn delegation: {e}");
                        continue;
                    }
                }
            } else {
                elsewhere(f, w, tcx, d, c, &wr, impl_sym, this)
            };
            install(f, w, d, &made);
            x.ctx = ctx;
            x.mapped = made.self_ins.iter().enumerate().map(|(i, &m)| i > 0 && m && x.target).collect();
            x.wrap = made.self_out && x.target;
            x.args = made.args;
            x.method = f.has_self[c as usize];
            x.n_explicit = made.n_explicit;
            let l = tcx.list(tcx.ent(made.sig)[1]);
            x.n_inputs = l.len().saturating_sub(2) as u32;
        }
        if !progress {
            break;
        }
    }
    let bad_globs = check_globs(r, &arena, w, &todo);
    for (d, mut x, _) in todo {
        if !done.contains(&d) {
            x.error = "fn delegation: a cycle of delegations".into();
        }
        if bad_globs.contains(&x.reuse) {
            x.error = "glob fn delegation: the trait the front found by its name is not the one the path names".into();
        }
        f.deleg.insert(d, x);
    }
}

/// The glob delegations whose trait the splice guessed wrong (`concorde-front/src/splice/deleg.rs` finds it by its
/// name before resolve): the path's trait (for `reuse impl`, the impl's) has a fn that no item of the impl defines.
fn check_globs(
    r: &Resolved,
    arena: &concorde_resolve::twin::Arena<'_>,
    w: &World,
    todo: &[(u32, Deleg, u32)],
) -> Vec<u32> {
    let mut bad = vec![];
    let mut seen = vec![];
    for (d, x, path) in todo {
        if !x.glob || seen.contains(&x.reuse) {
            continue;
        }
        seen.push(x.reuse);
        let imp = w.parent(*d);
        let tr = if *path == NONE {
            w.trait_of_impl(imp)
        } else {
            let p = concorde_resolve::twin::resolve_item_path(
                r,
                arena,
                x.node,
                *path,
                NONE,
                concorde_resolve::consts::NS_TYPE,
            );
            if res::class(p.res) == res::DEF && p.rest == 0 { res::payload(p.res) } else { NONE }
        };
        let ok = tr != NONE
            && w.kind(tr) == dk::TRAIT
            && w.trait_fns
                .get(&tr)
                .into_iter()
                .flatten()
                .all(|&m| w.assoc.contains_key(&(imp, NS_VALUE | (w.defs[m as usize].name & 0x7FFF_FFFF))));
        if !ok {
            bad.push(x.reuse);
        }
    }
    bad
}

/// Puts what `d` got into the tables.
fn install(f: &mut Facts, w: &mut World, d: u32, m: &Made) {
    let du = d as usize;
    let own = m.own.len() as u32;
    let par = w.gen_total[du] - w.gen_own[du];
    w.gen_own[du] = own;
    w.gen_total[du] = par + own;
    f.gen_total[du] = par + own;
    let consts: Vec<u32> = (0..own).filter(|&j| m.own[j as usize] & CONST_TAG != 0).map(|j| par + j).collect();
    if !consts.is_empty() {
        f.const_params.insert(d, consts);
    }
    f.own_idents.insert(d, m.own.clone());
    w.ty_of[du] = m.sig;
    w.pred_first[du] = w.preds.len() as u32;
    w.pred_count[du] = m.preds.len() as u32;
    w.preds.extend(m.preds.iter().copied());
    f.has_self[du] = m.has_self;
    if !m.has_self {
        return;
    }
    // The method indices (`facts_world`), sorted as it leaves them.
    let ctx = w.parent(d);
    let name = w.defs[du].name & 0x7FFF_FFFF;
    if w.kind(ctx) == dk::TRAIT {
        let v = f.methods_by_name.entry(name).or_default();
        v.push((ctx, d));
        v.sort_unstable();
    } else if w.kind(ctx) == dk::IMPL
        && w.trait_of_impl(ctx) == NONE
        && let Some(simp) = w.impls.iter().find(|im| im.def == ctx && im.simp != u32::MAX).map(|im| im.simp)
    {
        let v = f.inherent_methods.entry((simp, name)).or_default();
        v.push((ctx, d));
        v.sort_unstable();
    }
}
