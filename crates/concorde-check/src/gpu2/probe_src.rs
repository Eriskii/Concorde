//! The method-probe workload of a build (`dump`, `probe.bin`): every method call of every checked body with its final
//! receiver type, name, the body's param env and traits in scope at the call, and the method today's checker picked;
//! the inherent and trait method tables as sorted arrays; and the answers the CPU solver gives to the `Deref::Target`
//! goals of every receiver's autoderef chain (the build-wide goal table the GPU would read), with the `[T]` of every
//! array that ends a chain.

use super::probe::{ProbeData, flag};
use crate::ast::k;
use crate::cx::Lang;
use crate::facts::Facts;
use crate::typed::TypedBody;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{NONE, UNSET, pk as ppk, tf, tk};
use concorde_ty::solve_cpu::tcx::{FxMap, dyn_parts};
use concorde_ty::solve_cpu::{Solver, Status, Tcx, World};
use std::sync::Arc;

/// The traits in scope in a body of `def` (`round.rs`, `Chk::new`: the module's, the bodies' around it, trait aliases'
/// traits, the implemented trait) and the traits its where-clauses bound (with supertraits).
pub fn body_traits(f: &Facts, w: &World, def: u32) -> (Vec<u32>, Vec<u32>) {
    let mut scope = f.scope_traits.get(&f.module_of[def as usize]).cloned().unwrap_or_default();
    let mut o = def;
    for _ in 0..16 {
        if o == NONE
            || !matches!(
                w.kind(o),
                dk::FN | dk::ASSOC_FN | dk::IMPL | dk::TRAIT | dk::CONST | dk::ASSOC_CONST | dk::STATIC
            )
        {
            break;
        }
        if let Some(ts) = f.body_traits.get(&o) {
            scope.extend(ts.iter().copied().filter(|t| !scope.contains(t)).collect::<Vec<_>>());
        }
        if w.kind(o) == dk::IMPL {
            let tr = w.trait_of_impl(o);
            if tr != NONE && !scope.contains(&tr) {
                scope.push(tr);
            }
        }
        o = w.parent(o);
    }
    let mut i = 0;
    while i < scope.len() && scope.len() < 4096 {
        let t = scope[i];
        if w.kind(t) == dk::TRAIT_ALIAS {
            for pr in w.preds_of(t) {
                if pr.kind == ppk::TRAIT && pr.tags & ppk::TAG_SUPER != 0 && !scope.contains(&pr.b) {
                    scope.push(pr.b);
                }
            }
        }
        i += 1;
    }
    let imp = w.generics_parent(def);
    if imp != NONE && w.kind(imp) == dk::IMPL {
        let tr = w.trait_of_impl(imp);
        if tr != NONE && !scope.contains(&tr) {
            scope.push(tr);
        }
    }
    let mut bound = vec![];
    let mut d = def;
    for _ in 0..4 {
        if d == NONE {
            break;
        }
        if w.kind(d) == dk::TRAIT {
            bound.push(d);
        }
        for pr in w.preds_of(d) {
            if pr.kind == ppk::TRAIT && pr.a != 0 {
                bound.push(pr.b);
            }
        }
        d = w.generics_parent(d);
    }
    let mut i = 0;
    while i < bound.len() && bound.len() < 64 {
        let t = bound[i];
        for pr in w.preds_of(t) {
            if pr.kind == ppk::TRAIT && pr.tags & ppk::TAG_SUPER != 0 && !bound.contains(&pr.b) {
                bound.push(pr.b);
            }
        }
        i += 1;
    }
    (scope, bound)
}

/// A `dyn` step's principal trait and its supertraits (the probe's object candidates count as in scope).
fn dyn_traits(w: &World, tcx: &Tcx, t: u32, out: &mut Vec<u32>) {
    let p = dyn_parts(tcx.list(tcx.ent(t)[1])).principal;
    let mut todo = vec![p];
    while let Some(t) = todo.pop() {
        if t == NONE || t == 0 || out.contains(&t) {
            continue;
        }
        out.push(t);
        for pr in w.preds_of(t) {
            if pr.kind == ppk::TRAIT && pr.tags & ppk::TAG_SUPER != 0 {
                todo.push(pr.b);
            }
        }
    }
}

/// `Chk::deref_step` against the solver, recording every `Deref::Target` answer by `(env, type)` (`UNSET`: none).
fn deref_step(s: &mut Solver, lang: &Lang, env: u32, t: u32, table: &mut FxMap<(u32, u32), u32>) -> Option<u32> {
    let e = s.tcx.ent(t);
    match e[0] {
        tk::REF | tk::REF_MUT => return Some(e[1]),
        tk::ADT if e[1] == lang.boxed => return s.tcx.list(e[2]).first().copied(),
        tk::ADT | tk::PARAM | tk::ALIAS_PROJ | tk::ALIAS_OPAQUE => {}
        _ => return None,
    }
    if let Some(&x) = table.get(&(env, t)) {
        return (x != UNSET).then_some(x);
    }
    let ok = e[0] == tk::ADT || s.select(lang.deref, &[t], env).ans.status == Status::Ok;
    let mut r = UNSET;
    if ok {
        let sol = s.project(lang.deref_target, &[t], env);
        if matches!(sol.ans.status, Status::Ok | Status::Rigid) {
            let x = s.term(&sol);
            if x != UNSET && x != 0 {
                r = x;
            }
        }
    }
    table.insert((env, t), r);
    (r != UNSET).then_some(r)
}

/// A key of a method table and its `(impl or trait, item)` pairs.
type MethodsOf<'a, K> = (&'a K, &'a Vec<(u32, u32)>);

/// Builds `ProbeData` from a check's results (`dst` is the interner they are in).
pub fn extract(f: &Facts, w: &World, dst: &Tcx, typed: &[Arc<TypedBody>]) -> ProbeData {
    let lang = Lang::new(f);
    let mut s = Solver::new(w, dst.clone());
    let mut deref: FxMap<(u32, u32), u32> = FxMap::default();
    let mut slices: FxMap<u32, u32> = FxMap::default();
    let (mut recv, mut name, mut env, mut pick, mut flags) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut sc_off, mut scope, mut ch_off, mut chain) = (vec![0u32], vec![], vec![0u32], vec![]);
    let mut env_of: FxMap<u32, u32> = FxMap::default();
    for tb in typed {
        let b = &tb.body;
        let def = b.def;
        let mut traits: Option<(Vec<u32>, Vec<u32>)> = None;
        for g in 0..b.len() as u32 {
            if b.kind[g as usize] != k::E_METHOD {
                continue;
            }
            let kids = b.kid_list(g);
            if kids.len() < 2 {
                continue;
            }
            let (rn, seg) = (kids[0], kids[1]);
            let rt = tb.ty.get(rn as usize).copied().unwrap_or(UNSET);
            let (sc, bd) = traits.get_or_insert_with(|| body_traits(f, w, def));
            let e = *env_of.entry(def).or_insert_with(|| s.env_of_def(def));
            let mut fl = 0u32;
            let mut steps = vec![];
            if rt == UNSET || rt == 0 || rt & concorde_ty::consts::CONST_TAG != 0 {
                fl |= flag::BAD_RECV;
            } else if s.tcx.flags(rt) & tf::HAS_INFER != 0 {
                fl |= flag::INFER;
            } else {
                steps.push(rt);
                let mut cur = rt;
                for _ in 0..10 {
                    match deref_step(&mut s, &lang, e, cur, &mut deref) {
                        Some(n) if s.tcx.flags(n) & tf::HAS_INFER == 0 => {
                            steps.push(n);
                            cur = n;
                        }
                        Some(_) => {
                            fl |= flag::INFER;
                            break;
                        }
                        None => break,
                    }
                }
                let last = *steps.last().unwrap();
                if s.tcx.kind(last) == tk::ARRAY {
                    let el = s.tcx.ent(last)[1];
                    let sl = s.tcx.mk(tk::SLICE, el, 0);
                    slices.insert(last, sl);
                    steps.push(sl);
                }
            }
            let mut v = sc.clone();
            v.extend_from_slice(bd);
            v.extend(b.block_traits.iter().filter(|x| x[0] <= g && g < x[1]).map(|x| x[2]));
            for &st in &steps {
                match s.tcx.kind(st) {
                    tk::DYN => dyn_traits(w, &s.tcx, st, &mut v),
                    tk::PARAM | tk::ALIAS_PROJ | tk::ALIAS_OPAQUE => fl |= flag::PARAM_STEP,
                    _ => {}
                }
            }
            v.sort_unstable();
            v.dedup();
            recv.push(rt);
            name.push(b.payload[seg as usize]);
            env.push(e);
            pick.push(tb.callee.get(&g).map_or(UNSET, |c| c.0));
            flags.push(fl);
            scope.extend_from_slice(&v);
            sc_off.push(scope.len() as u32);
            chain.extend_from_slice(&steps);
            ch_off.push(chain.len() as u32);
        }
    }
    let tcx = &s.tcx;
    // The deref table, sorted by (env, type).
    let mut d: Vec<((u32, u32), u32)> = deref.into_iter().collect();
    d.sort_unstable();
    let mut sl: Vec<(u32, u32)> = slices.into_iter().collect();
    sl.sort_unstable();
    // Inherent methods by (simplified self type, name), trait methods by name: sorted keys, ranges of values (each
    // key's values in the order the facts list them).
    let mut ih: Vec<MethodsOf<'_, (u32, u32)>> = f.inherent_methods.iter().collect();
    ih.sort_unstable_by_key(|x| *x.0);
    let (mut ik_s, mut ik_n, mut i_off, mut i_imp, mut i_item) = (vec![], vec![], vec![0u32], vec![], vec![]);
    for (key, v) in ih {
        ik_s.push(key.0);
        ik_n.push(key.1);
        i_imp.extend(v.iter().map(|x| x.0));
        i_item.extend(v.iter().map(|x| x.1));
        i_off.push(i_item.len() as u32);
    }
    let mut mb: Vec<MethodsOf<'_, u32>> = f.methods_by_name.iter().collect();
    mb.sort_unstable_by_key(|x| *x.0);
    let (mut m_name, mut m_off, mut m_tr, mut m_item) = (vec![], vec![0u32], vec![], vec![]);
    for (n, v) in mb {
        m_name.push(*n);
        m_tr.extend(v.iter().map(|x| x.0));
        m_item.extend(v.iter().map(|x| x.1));
        m_off.push(m_item.len() as u32);
    }
    // Per def: the method's first input (its receiver type, over its parameters) and its generics' count.
    let n_defs = w.ty_of.len();
    let mut input0 = vec![UNSET; n_defs];
    for (d, &sig) in w.ty_of.iter().enumerate() {
        if sig != 0 && (sig as usize) < tcx.n_ents() && tcx.kind(sig) == tk::FN_PTR {
            let l = tcx.list(tcx.ent(sig)[1]);
            if l.len() >= 2 {
                input0[d] = l[1];
            }
        }
    }
    ProbeData {
        ents: tcx.to_ents_vec(),
        pool: tcx.to_pool_vec(),
        recv,
        name,
        env,
        pick,
        flags,
        scope_off: sc_off,
        scope,
        chain_off: ch_off,
        chain,
        dr_env: d.iter().map(|x| x.0.0).collect(),
        dr_ty: d.iter().map(|x| x.0.1).collect(),
        dr_val: d.iter().map(|x| x.1).collect(),
        sl_key: sl.iter().map(|x| x.0).collect(),
        sl_val: sl.iter().map(|x| x.1).collect(),
        ih_simp: ik_s,
        ih_name: ik_n,
        ih_off: i_off,
        ih_impl: i_imp,
        ih_item: i_item,
        mb_name: m_name,
        mb_off: m_off,
        mb_trait: m_tr,
        mb_item: m_item,
        def_input0: input0,
        def_ngen: w.gen_total.clone(),
        boxed: lang.boxed,
    }
}
