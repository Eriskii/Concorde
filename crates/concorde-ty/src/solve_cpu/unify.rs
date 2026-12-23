//! Unification over interned types with an explicit stack of pairs.
//!
//! Two modes meet in one engine. `Pat`: the left side is an impl header whose `PARAM`s are bindable (`pbind[index]`);
//! the right side is a goal, whose inference variables bind into `ivar`. `Tgt`: both sides are goal types, only
//! inference variables bind; `PARAM`s are rigid. Aliases that block a decision are recorded in `deferred` and
//! assumed equal for now (the caller normalizes them and compares).

use super::tcx::{Tcx, dyn_parts};
use crate::consts::{CONST_TAG, UNSET, ck, tf, tk};

#[derive(Clone, Default, Debug)]
pub struct UState {
    /// Bindings of the pattern parameters (`UNSET` = unbound).
    pub pbind: Vec<u32>,
    /// Bindings of inference variables, indexed by variable.
    pub ivar: Vec<u32>,
    /// Whether `ivar[v]` is a type of the pattern side (its `PARAM`s are pattern parameters).
    pub ipat: Vec<bool>,
    /// Alias pairs whose equality is left to the caller.
    /// `(left, right, left is in pattern space)`.
    pub deferred: Vec<(u32, u32, bool)>,
}

impl UState {
    pub fn new(nparams: usize) -> UState {
        UState { pbind: vec![UNSET; nparams], ivar: Vec::new(), ipat: Vec::new(), deferred: Vec::new() }
    }

    /// Resets all bindings for a new unification with `nparams` pattern parameters while keeping allocated capacity.
    #[inline]
    pub fn reset(&mut self, nparams: usize) {
        self.pbind.clear();
        self.pbind.resize(nparams, UNSET);
        self.ivar.clear();
        self.ipat.clear();
        self.deferred.clear();
    }

    pub fn var(&self, v: u32) -> u32 {
        self.ivar.get(v as usize).copied().unwrap_or(UNSET)
    }

    fn set_var(&mut self, v: u32, t: u32, pat: bool) {
        if self.ivar.len() <= v as usize {
            self.ivar.resize(v as usize + 1, UNSET);
        }
        if self.ipat.len() <= v as usize {
            self.ipat.resize(v as usize + 1, false);
        }
        self.ivar[v as usize] = t;
        self.ipat[v as usize] = pat;
    }

    pub fn is_pat(&self, v: usize) -> bool {
        self.ipat.get(v).copied().unwrap_or(false)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Pat,
    Tgt,
}

/// The pair stack and kid buffers of `run`, kept per thread: a unification is a few steps, and allocating them for
/// each one (every candidate's header match, every where-clause tried) was most of the solver's allocations.
#[derive(Default)]
struct Scratch {
    stack: Vec<(u32, u32, Mode)>,
    kp: Vec<u32>,
    kt: Vec<u32>,
    occ: Vec<u32>,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::default();
}

/// Runs `f` on this thread's scratch (a fresh one if it is in use: a unification inside another's).
fn with_scratch<R>(f: impl FnOnce(&mut Scratch) -> R) -> R {
    SCRATCH.with(|c| match c.try_borrow_mut() {
        Ok(mut s) => f(&mut s),
        Err(_) => f(&mut Scratch::default()),
    })
}

/// Follows variable bindings at the head of `t`.
fn shallow(tcx: &Tcx, st: &UState, mut t: u32) -> u32 {
    for _ in 0..64 {
        match tcx.as_infer(t) {
            Some((v, _)) if st.var(v) != UNSET => t = st.var(v),
            _ => break,
        }
    }
    t
}

#[inline]
fn occurs(tcx: &Tcx, st: &UState, v: u32, t: u32, occ: &mut Vec<u32>) -> bool {
    if t == UNSET || t == 0 {
        return false;
    }
    if t & CONST_TAG == 0 {
        if tcx.flags(t) & tf::HAS_INFER == 0 {
            return false;
        }
        let x = shallow(tcx, st, t);
        if x == UNSET || x == 0 || tcx.flags(x) & tf::HAS_INFER == 0 {
            return false;
        }
        if let Some((w, _)) = tcx.as_infer(x) {
            return w == v;
        }
        occ.clear();
        tcx.kids(x, occ);
    } else {
        occ.clear();
        occ.push(t);
    }
    let mut n = 0u32;
    while let Some(x) = occ.pop() {
        n += 1;
        if n > 4096 {
            return true;
        }
        // A const: the arguments of an `UNEVAL` (a generic signature's anonymous const) may hold the variable.
        if x & CONST_TAG != 0 {
            occ.extend(tcx.uneval_args(x));
            continue;
        }
        let x = shallow(tcx, st, x);
        if x == UNSET || x == 0 || tcx.flags(x) & tf::HAS_INFER == 0 {
            continue;
        }
        if let Some((w, _)) = tcx.as_infer(x) {
            if w == v {
                return true;
            }
            continue;
        }
        tcx.kids(x, occ);
    }
    false
}

fn class_ok(tcx: &Tcx, class: u32, t: u32) -> bool {
    match class {
        1 => matches!(tcx.kind(t), tk::INT | tk::UINT | tk::INFER | tk::ERROR),
        2 => matches!(tcx.kind(t), tk::FLOAT | tk::INFER | tk::ERROR),
        _ => true,
    }
}

/// Unifies `pat[i]` with `tgt[i]` for every `i` (arguments: types or tagged consts). `rigid`: the left side's
/// parameters are ordinary types (where-clause matching, header comparison).
pub fn unify_args(tcx: &Tcx, pat: &[u32], tgt: &[u32], st: &mut UState, rigid: bool) -> bool {
    if pat.len() != tgt.len() {
        return false;
    }
    let mode = if rigid { Mode::Tgt } else { Mode::Pat };
    with_scratch(|sc| {
        sc.stack.clear();
        sc.stack.extend(pat.iter().zip(tgt).rev().map(|(&p, &t)| (p, t, mode)));
        run(tcx, sc, st)
    })
}

/// Whether header-match bindings (`Pat` mode) cycle through impl parameters (e.g. `?0 = Ratio<T>`, `T = &?0`).
pub fn header_cycle(tcx: &Tcx, st: &UState) -> bool {
    let (nv, np) = (st.ivar.len(), st.pbind.len());
    // Graph nodes: variables `0..nv`, then parameters. An edge to every variable (and, for a variable bound to a
    // header type, every parameter) its binding names.
    if !(0..nv).any(|v| st.ivar[v] != UNSET && st.is_pat(v)) {
        return false;
    }
    let mut edges: Vec<Vec<u32>> = vec![Vec::new(); nv + np];
    for (v, e) in edges[..nv].iter_mut().enumerate() {
        if st.ivar[v] != UNSET {
            *e = names(tcx, st.ivar[v], st.is_pat(v), nv, np);
        }
    }
    for (p, e) in edges[nv..].iter_mut().enumerate() {
        if st.pbind[p] != UNSET {
            *e = names(tcx, st.pbind[p], false, nv, np);
        }
    }
    // Depth first with colours (0 new, 1 on the path, 2 done), an explicit stack of (node, next edge).
    let mut colour = vec![0u8; nv + np];
    for s in 0..nv + np {
        if colour[s] != 0 {
            continue;
        }
        let mut stack = vec![(s, 0usize)];
        colour[s] = 1;
        while let Some(&mut (n, ref mut k)) = stack.last_mut() {
            if *k < edges[n].len() {
                let m = edges[n][*k] as usize;
                *k += 1;
                match colour[m] {
                    0 => {
                        colour[m] = 1;
                        stack.push((m, 0));
                    }
                    1 => return true,
                    _ => {}
                }
            } else {
                colour[n] = 2;
                stack.pop();
            }
        }
    }
    false
}

/// The graph nodes `t` names for `header_cycle`: its inference variables, and with `params` (a header type) its
/// parameters as `nv + index` (of the `np`). Constants are not looked into.
fn names(tcx: &Tcx, t: u32, params: bool, nv: usize, np: usize) -> Vec<u32> {
    let mut out = Vec::new();
    let mask = if params { tf::HAS_INFER | tf::HAS_PARAM } else { tf::HAS_INFER };
    tcx.visit_nodes(&[t], mask, |tcx, x| {
        let e = tcx.ent(x);
        if e[0] == tk::INFER && (e[1] as usize) < nv {
            out.push(e[1]);
        } else if params && e[0] == tk::PARAM && (e[1] as usize) < np {
            out.push((nv + e[1] as usize) as u32);
        }
        false
    });
    out
}

/// Rigid where-clause match: rejects deferred pairs between a param-rooted projection and a param or another rigid item.
pub fn clause_matches(tcx: &Tcx, clause: &[u32], goal: &[u32], st: &mut UState) -> bool {
    clause_matches_at(tcx, clause, goal, st, 0)
}

fn clause_matches_at(tcx: &Tcx, clause: &[u32], goal: &[u32], st: &mut UState, depth: u32) -> bool {
    let on_param = |e: [u32; 4]| {
        let mut s = tcx.list(e[2]).first().copied().unwrap_or(0);
        for _ in 0..16 {
            if s == 0 || s & crate::consts::CONST_TAG != 0 || tcx.kind(s) != tk::ALIAS_PROJ {
                break;
            }
            s = tcx.list(tcx.ent(s)[2]).first().copied().unwrap_or(0);
        }
        s != 0 && s & crate::consts::CONST_TAG == 0 && tcx.kind(s) == tk::PARAM
    };
    unify_args(tcx, clause, goal, st, true)
        && st.deferred.iter().all(|&(a, b, _)| {
            let (ea, eb) = (tcx.ent(a), tcx.ent(b));
            match (ea[0], eb[0]) {
                (tk::PARAM, tk::ALIAS_PROJ) => !on_param(eb),
                (tk::ALIAS_PROJ, tk::PARAM) => !on_param(ea),
                (tk::ALIAS_PROJ, tk::ALIAS_PROJ) => {
                    if !(on_param(ea) && on_param(eb)) {
                        return true;
                    }
                    ea[1] == eb[1]
                        && (depth >= 8
                            || clause_matches_at(tcx, tcx.list(ea[2]), tcx.list(eb[2]), &mut UState::new(0), depth + 1))
                }
                _ => true,
            }
        })
}

/// Unifies two goal types (inference variables bind, parameters are rigid).
pub fn unify_tgt(tcx: &Tcx, a: u32, b: u32, st: &mut UState) -> bool {
    with_scratch(|sc| {
        sc.stack.clear();
        sc.stack.push((a, b, Mode::Tgt));
        run(tcx, sc, st)
    })
}

/// Unifies the pairs on `sc.stack` (it is left empty unless a pair fails).
fn run(tcx: &Tcx, sc: &mut Scratch, st: &mut UState) -> bool {
    let mut fuel = 200_000u32;
    let Scratch { stack, kp, kt, occ } = sc;
    run_fuel(tcx, stack, kp, kt, occ, st, &mut fuel)
}

#[inline]
fn push_list_pairs(stack: &mut Vec<(u32, u32, Mode)>, lp: &[u32], lt: &[u32], mode: Mode) -> bool {
    if lp.len() != lt.len() {
        return false;
    }
    for i in (0..lp.len()).rev() {
        stack.push((lp[i], lt[i], mode));
    }
    true
}

fn run_fuel(
    tcx: &Tcx,
    stack: &mut Vec<(u32, u32, Mode)>,
    kp: &mut Vec<u32>,
    kt: &mut Vec<u32>,
    occ: &mut Vec<u32>,
    st: &mut UState,
    fuel: &mut u32,
) -> bool {
    while let Some((p, t, mode)) = stack.pop() {
        *fuel -= 1;
        if *fuel == 0 {
            return false;
        }
        // Identical ids are equal, except that a pattern's parameters must still be bound (a trait ref compared with
        // itself, both written over the parameters `T`, `I`).
        if p == t && !(mode == Mode::Pat && p != UNSET && p != 0 && tcx.arg_flags(p) & tf::HAS_PARAM != 0) {
            continue;
        }
        if p == UNSET || t == UNSET || p == 0 || t == 0 {
            return false;
        }
        if (p ^ t) & CONST_TAG != 0 {
            // A const against a type: only an error on either side is tolerated.
            let (c, o) = if p & CONST_TAG != 0 { (p, t) } else { (t, p) };
            if tcx.list(c & !CONST_TAG).first().is_none_or(|&k| k == ck::ERROR || k == ck::INFER)
                || tcx.kind(o) == tk::ERROR
            {
                continue;
            }
            return false;
        }
        if p & CONST_TAG != 0 {
            // An empty list is the error const (a header the lowering could not make).
            let pc: &[u32] = match tcx.list(p & !CONST_TAG) {
                [] => &[ck::ERROR, 0, 0, 0],
                l => l,
            };
            let tc: &[u32] = match tcx.list(t & !CONST_TAG) {
                [] => &[ck::ERROR, 0, 0, 0],
                l => l,
            };
            if mode == Mode::Pat && pc[0] == ck::PARAM {
                let idx = pc[1] as usize;
                if idx >= st.pbind.len() {
                    return false;
                }
                let open = |c: u32| tcx.list(c & !CONST_TAG).first().is_none_or(|&k| k == ck::INFER || k == ck::ERROR);
                if st.pbind[idx] == UNSET {
                    st.pbind[idx] = t;
                } else if open(st.pbind[idx]) && !open(t) {
                    // The checker's const variable matches anything here; a const met later decides the parameter
                    // (`[u8; ?N]: PartialEq<[i32; 10]>` binds `N` to 10, which the checker then gives `?N`).
                    st.pbind[idx] = t;
                } else {
                    stack.push((st.pbind[idx], t, Mode::Tgt));
                }
                continue;
            }
            // The checker's const variables are not canonicalized: they match anything here, as errors do.
            if [pc[0], tc[0]].iter().any(|&k| matches!(k, ck::ERROR | ck::UNEVAL | ck::INFER)) {
                continue;
            }
            return false;
        }
        let p = shallow(tcx, st, p);
        let t = shallow(tcx, st, t);
        if p == t && !(mode == Mode::Pat && tcx.flags(p) & tf::HAS_PARAM != 0) {
            continue;
        }
        let (pe, te) = (tcx.ent(p), tcx.ent(t));
        if mode == Mode::Pat && pe[0] == tk::PARAM {
            let idx = pe[1] as usize;
            if idx >= st.pbind.len() {
                return false;
            }
            if st.pbind[idx] == UNSET {
                st.pbind[idx] = t;
            } else {
                stack.push((st.pbind[idx], t, Mode::Tgt));
            }
            continue;
        }
        // Inference variables on either side.
        match (pe[0] == tk::INFER, te[0] == tk::INFER) {
            (true, true) => {
                let (lo, hi) = if pe[2] >= te[2] { (pe, te) } else { (te, pe) };
                if lo[2] != 0 && hi[2] != 0 && lo[2] != hi[2] {
                    return false;
                }
                // Bind the more general variable to the more specific one; of two of the same class, the younger one
                // (a candidate's own parameters are numbered after the goal's variables, so they bind to those and
                // the answer can report them).
                let bind_p = if pe[2] != te[2] { pe[2] < te[2] } else { pe[1] > te[1] };
                st.set_var(if bind_p { pe[1] } else { te[1] }, if bind_p { t } else { p }, false);
                continue;
            }
            (true, false) | (false, true) => {
                let (v, other) = if pe[0] == tk::INFER { (pe, t) } else { (te, p) };
                if v[2] != 0 && tcx.kind(other) == tk::ALIAS_PROJ {
                    // An integer/float class variable cannot bind directly to an unnormalized projection
                    // (e.g. `impl<A: Array> From<&[A::Item]> for SmallVec<A>` matched against `&[{integer}]`);
                    // defer so `CANDEVAL` normalizes the projection first and then checks `class_ok`.
                    st.deferred.push((p, t, mode == Mode::Pat));
                    continue;
                }
                let from_pat = mode == Mode::Pat && pe[0] != tk::INFER;
                if !class_ok(tcx, v[2], other) || occurs(tcx, st, v[1], other, occ) {
                    return false;
                }
                st.set_var(v[1], other, from_pat);
                continue;
            }
            _ => {}
        }
        if pe[0] == tk::ALIAS_PROJ || te[0] == tk::ALIAS_PROJ {
            st.deferred.push((p, t, mode == Mode::Pat));
            continue;
        }
        if pe[0] != te[0] {
            return false;
        }
        match pe[0] {
            tk::PARAM => return false,
            tk::ERROR => continue,
            tk::FOREIGN | tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::STR | tk::NEVER => return false,
            tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => {
                stack.push((pe[1], te[1], mode));
                continue;
            }
            tk::ARRAY => {
                stack.push((CONST_TAG | pe[2], CONST_TAG | te[2], mode));
                stack.push((pe[1], te[1], mode));
                continue;
            }
            tk::TUPLE => {
                if !push_list_pairs(stack, tcx.list(pe[1]), tcx.list(te[1]), mode) {
                    return false;
                }
                continue;
            }
            tk::ADT | tk::FN_DEF | tk::CLOSURE | tk::ALIAS_OPAQUE | tk::ALIAS_INHERENT | tk::ALIAS_FREE => {
                if pe[1] != te[1] {
                    return false;
                }
                let lp = if pe[2] != 0 && pe[2] != UNSET { tcx.list(pe[2]) } else { &[] };
                let lt = if te[2] != 0 && te[2] != UNSET { tcx.list(te[2]) } else { &[] };
                if !push_list_pairs(stack, lp, lt, mode) {
                    return false;
                }
                continue;
            }
            // Higher-ranked types match only with the same binder signature (`binder.rs`): rustc's leak check
            // keeps `impl Tr for fn(&'static u8)` from `for<'a> fn(&'a u8)` and the other way round.
            tk::FN_PTR => {
                let (lp, lt) = (tcx.list(pe[1]), tcx.list(te[1]));
                if lp[0] != lt[0] || pe[2] != te[2] || !push_list_pairs(stack, &lp[1..], &lt[1..], mode) {
                    return false;
                }
                continue;
            }
            tk::DYN if pe[2] != te[2] => return false,
            tk::DYN => {
                let (lp, lt) = (tcx.list(pe[1]), tcx.list(te[1]));
                let (dp, dt) = (dyn_parts(lp), dyn_parts(lt));
                let same_binds = dp.binds.len() == dt.binds.len()
                    && lp[dp.binds.clone()].chunks(2).zip(lt[dt.binds.clone()].chunks(2)).all(|(a, b)| a[0] == b[0]);
                // Auto traits are a set: `dyn Tr + Send + Send` is `dyn Tr + Send` (the header kernel keeps an impl
                // header's duplicate).
                let dedup = |s: &[u32]| {
                    let mut v = s.to_vec();
                    v.dedup();
                    v
                };
                if dp.principal != dt.principal
                    || (lp[dp.autos.clone()] != lt[dt.autos.clone()]
                        && dedup(&lp[dp.autos.clone()]) != dedup(&lt[dt.autos.clone()]))
                    || dp.args.len() != dt.args.len()
                    || !same_binds
                {
                    return false;
                }
            }
            _ => {}
        }
        kp.clear();
        kt.clear();
        tcx.kids(p, kp);
        tcx.kids(t, kt);
        if kp.len() != kt.len() {
            return false;
        }
        for i in (0..kp.len()).rev() {
            stack.push((kp[i], kt[i], mode));
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interner::TyView;

    /// Two variables of one class: the younger binds to the older, whichever side it is on. A candidate's own
    /// parameters are numbered after the goal's variables, so an impl parameter only a where-clause determines
    /// (`B` of `impl<B, I, F: FnMut(I::Item) -> B> Iterator for Map<I, F>`, against a closure whose return type is
    /// still a goal variable) binds to that variable, and the answer can report it.
    #[test]
    fn younger_variable_binds_to_older() {
        let mut t = Tcx::from_view(TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        let (goal, local) = (t.infer(1, 0), t.infer(5, 0));
        for (a, b) in [(goal, local), (local, goal)] {
            let mut st = UState::new(0);
            assert!(unify_tgt(&t, a, b, &mut st));
            assert_eq!(st.var(5), goal);
            assert_eq!(st.var(1), UNSET);
        }
        // Of different classes, the more general one still binds to the more specific one.
        let int = t.infer(5, 1);
        let mut st = UState::new(0);
        assert!(unify_tgt(&t, int, goal, &mut st));
        assert_eq!((st.var(1), st.var(5)), (int, UNSET));
    }
}
