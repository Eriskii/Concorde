//! The checker's structured output for lowering: per body, the final type of every node (ids in the solver's interner,
//! projections normalized, closure types completed with their kind and upvar tuple), callees, adjustments, binding
//! modes and closure captures. `result.rs` prints the same facts as text for the oracle comparison.

use crate::ast::Body;
use crate::capture_place::{MUT, PK, UNIQUE, VALUE};
use crate::cx::{Adj, Chk};
use crate::errors::{TypeErr, ek};
use crate::exec::Verdict;
use concorde_ty::consts::{CONST_TAG, UNSET, tf, tk, ty};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::tcx::FxMap;

/// One captured place of a closure: root local (binding node), projections, capture kind (`IMM` 0, `UNIQUE` 1, `MUT` 2,
/// `VALUE` 3), the type of the place and the type of the upvar field (`&T`, `&mut T` or `T`).
#[derive(Clone, Debug)]
pub struct CapT {
    pub var: u32,
    pub projs: Vec<PK>,
    pub kind: u8,
    pub place_ty: u32,
    pub field_ty: u32,
}

#[derive(Clone, Debug)]
pub struct ClosT {
    /// The stand-in def of the closure type.
    pub def: u32,
    /// The `E_CLOSURE` node.
    pub node: u32,
    /// 0 `Fn`, 1 `FnMut`, 2 `FnOnce`.
    pub kind: u8,
    pub caps: Vec<CapT>,
    /// The completed closure type (with the generics of the owner as arguments).
    pub ty: u32,
    pub params: Vec<u32>,
    pub ret: u32,
}

#[derive(Clone, Default)]
pub struct TypedBody {
    pub body: Body,
    pub def: u32,
    pub ty: Vec<u32>,
    /// Pattern nodes: the type of the matched value.
    pub pexp: Vec<u32>,
    /// Pattern nodes: binding mode, 0 move, 1 ref, 2 ref mut.
    pub bm: Vec<u8>,
    pub callee: FxMap<u32, (u32, Vec<u32>)>,
    pub adj: FxMap<u32, Vec<Adj>>,
    /// Pattern nodes: number of references peeled by default binding modes.
    pub padj: FxMap<u32, u32>,
    /// Pattern nodes with deref-pattern derefs (`deref_patterns`): bit `i` (`i < 30`) set when peel step `i` is a smart
    /// pointer's deref, an entry for every `deref!(p)`; bit 31 set when those derefs are `DerefMut` ones (the pattern
    /// binds by `ref mut` inside).
    pub pderef: FxMap<u32, u32>,
    /// Nodes with adjustments: the type after the coercion (valid for `Unsize`, `NeverToAny`, `Reify`).
    pub coerce_to: FxMap<u32, u32>,
    pub closures: Vec<ClosT>,
    pub params: Vec<u32>,
    pub ret: u32,
    pub unsupported: Option<String>,
    /// The body's type errors (`errors.rs`), nodes local; the unsupported reason and the first node with an error
    /// type or a variable left are among them. Empty for a clean body.
    pub errors: Vec<crate::errors::TypeErr>,
}

/// Completes closure types: `CLOSURE(def, [.., kind, sig, upvars])` as the checker built it carries a placeholder kind
/// and `()` upvars; `map` has the final trailing arguments per closure def.
pub fn complete_closures(tcx: &mut Tcx, t: u32, map: &FxMap<u32, (u32, u32)>, memo: &mut FxMap<u32, u32>) -> u32 {
    if t == 0 || t == UNSET || map.is_empty() {
        return t;
    }
    if let Some(&r) = memo.get(&t) {
        return r;
    }
    let mut kids = vec![];
    if t & CONST_TAG == 0 {
        tcx.kids(t, &mut kids);
    }
    let new: Vec<u32> = kids.iter().map(|&k| complete_closures(tcx, k, map, memo)).collect();
    let mut r = if new == kids { t } else { tcx.rebuild(t, &new) };
    // The by-move future of an `async` closure (`coro::CL_MOVE`) shares its body's def, not its kind and upvars.
    let by_move = |tcx: &Tcx, r: u32| tcx.coro_of(r).is_some_and(|c| c.cl == concorde_ty::consts::coro::CL_MOVE);
    if r & CONST_TAG == 0 && tcx.kind(r) == tk::CLOSURE && !by_move(tcx, r) {
        let e = tcx.ent(r);
        if let Some(&(kind, ups)) = map.get(&e[1]) {
            let mut a = tcx.list(e[2]).to_vec();
            let n = a.len();
            a[n - 3] = kind;
            a[n - 1] = ups;
            let l = tcx.intern_list(&a);
            r = tcx.mk(tk::CLOSURE, e[1], l);
        }
    }
    memo.insert(t, r);
    r
}

/// `complete_closures` for one chunk, skipping the types that hold none of its closures (most of them): the closures'
/// defs are the chunk's own, so their types were interned during the chunk, at ids from `lo` (the interner's length
/// when the chunk started) on, and a type holds one only if it is one or a kid of it does. Kids are interned before
/// the types made of them, so one forward pass over the chunk's types (`has`, extended as the interner grows) says
/// which types hold one.
struct Completer {
    map: FxMap<u32, (u32, u32)>,
    memo: FxMap<u32, u32>,
    lo: u32,
    /// Per type from `lo` on: it is or holds a closure type of a def in `map`.
    has: Vec<bool>,
    kids: Vec<u32>,
}

impl Completer {
    fn from_scratch(
        lo: u32,
        map: FxMap<u32, (u32, u32)>,
        memo: FxMap<u32, u32>,
        mut has: Vec<bool>,
        mut kids: Vec<u32>,
    ) -> Completer {
        has.clear();
        kids.clear();
        Completer { map, memo, lo, has, kids }
    }

    /// Whether `t` (a type) is or holds a closure type of a def in `map`. Valid while `map` does not change.
    fn holds(&mut self, tcx: &Tcx, t: u32) -> bool {
        if t < self.lo {
            return false;
        }
        let i = (t - self.lo) as usize;
        if i >= self.has.len() {
            for id in self.lo + self.has.len() as u32..tcx.n_ents() as u32 {
                let e = tcx.ent(id);
                let mut h = e[0] == tk::CLOSURE && self.map.contains_key(&e[1]);
                if !h {
                    self.kids.clear();
                    tcx.kids(id, &mut self.kids);
                    let (lo, has) = (self.lo, &self.has);
                    h = self.kids.iter().any(|&k| {
                        k & CONST_TAG == 0 && k != UNSET && k >= lo && has.get((k - lo) as usize) == Some(&true)
                    });
                }
                self.has.push(h);
            }
        }
        self.has[i]
    }

    #[inline]
    fn complete(&mut self, tcx: &mut Tcx, t: u32) -> u32 {
        if t == 0 || t == UNSET || self.map.is_empty() || (t & CONST_TAG == 0 && !self.holds(tcx, t)) {
            return t;
        }
        complete_closures(tcx, t, &self.map, &mut self.memo)
    }
}

/// Resolved types of a chunk's variables, each computed once: `resolve` per node walked every node's chain again and
/// folded a bound type again for every node bound to it. The variable table does not change while the results are
/// built, so a variable's resolved type is that of its chain's end, the same for every node and variable on the chain.
struct VarRes {
    memo: Vec<u32>,
    path: Vec<u32>,
}

impl VarRes {
    /// Longer chains are resolved without the memo (`Tcx::resolve_all` follows at most 4,096 links per node; the
    /// memo would follow them all).
    const MAX_CHAIN: usize = 1024;

    fn from_scratch(n_vars: usize, mut memo: Vec<u32>, mut path: Vec<u32>) -> VarRes {
        memo.clear();
        memo.resize(n_vars, UNSET);
        path.clear();
        VarRes { memo, path }
    }

    /// `tcx.resolve_all(t, ivar)`.
    #[inline]
    fn resolve(&mut self, tcx: &mut Tcx, ivar: &[u32], t: u32) -> u32 {
        if t == UNSET || t == 0 || t & CONST_TAG != 0 {
            return tcx.resolve_all(t, ivar);
        }
        let Some((v, _)) = tcx.as_infer(t) else {
            return if tcx.flags(t) & tf::HAS_INFER == 0 { t } else { tcx.resolve_all(t, ivar) };
        };
        let vu = v as usize;
        if vu >= ivar.len() || vu >= self.memo.len() {
            // Not a variable of the table: unbound, as for `resolve_all`.
            return t;
        }
        let m = self.memo[vu];
        if m != UNSET {
            return m;
        }
        let b = ivar[vu];
        if b == UNSET {
            return t;
        }
        if b & CONST_TAG == 0 {
            let eb = tcx.ent(b);
            if eb[3] & tf::HAS_INFER == 0 {
                self.memo[vu] = b;
                return b;
            }
            if eb[0] == tk::INFER {
                let v1 = eb[1] as usize;
                if v1 < ivar.len() && v1 < self.memo.len() {
                    let m1 = self.memo[v1];
                    if m1 != UNSET {
                        self.memo[vu] = m1;
                        return m1;
                    }
                    let b1 = ivar[v1];
                    if b1 != UNSET && b1 & CONST_TAG == 0 && tcx.flags(b1) & tf::HAS_INFER == 0 {
                        self.memo[v1] = b1;
                        self.memo[vu] = b1;
                        return b1;
                    }
                }
            }
        }
        self.resolve_slow(tcx, ivar, t, v, b)
    }

    #[cold]
    fn resolve_slow(&mut self, tcx: &mut Tcx, ivar: &[u32], t: u32, v0: u32, mut x: u32) -> u32 {
        self.path.clear();
        self.path.push(v0);
        let r = loop {
            let Some((v, _)) = tcx.as_infer(x) else {
                break if tcx.arg_flags(x) & tf::HAS_INFER == 0 { x } else { tcx.resolve_all(x, ivar) };
            };
            let v = v as usize;
            if v >= ivar.len() || v >= self.memo.len() {
                break x;
            }
            if self.memo[v] != UNSET {
                break self.memo[v];
            }
            self.path.push(v as u32);
            if self.path.len() > VarRes::MAX_CHAIN {
                return tcx.resolve_all(t, ivar);
            }
            match ivar[v] {
                UNSET => {
                    // An unbound variable resolves to the type that names it, which other references may name with
                    // another class: only the variables bound along the chain are memoized.
                    self.path.pop();
                    break x;
                }
                b => x = b,
            }
        };
        for &v in &self.path {
            self.memo[v as usize] = r;
        }
        r
    }
}

impl Chk<'_> {
    pub fn typed(&mut self) -> Vec<TypedBody> {
        self.typed_with(true)
    }

    /// `typed`; without `clone_bodies` each result's `body` is left empty for the caller to move the body in. The
    /// checker's callee, adjustment and coercion maps are moved into the results: it is dropped after this.
    pub fn typed_with(&mut self, clone_bodies: bool) -> Vec<TypedBody> {
        self.typed_with_verdicts(clone_bodies).0
    }

    /// `typed_with`, and each result's verdict (`exec::verdict`), decided while the node types are made.
    pub fn typed_with_verdicts(&mut self, clone_bodies: bool) -> (Vec<TypedBody>, Vec<Verdict>) {
        self.typed_with_verdicts_inner(clone_bodies, true)
    }

    /// Single-body on-demand variant of [`Chk::typed_with_verdicts`]: skips verdict/error formatting and the
    /// per-node `typed_node` error scan since on-demand std/registry bodies are never reported as diagnostics.
    pub(crate) fn typed_for_on_demand(&mut self) -> TypedBody {
        self.typed_with_verdicts_inner(false, false).0.pop().expect("single-body typed result")
    }

    #[inline]
    fn finalize_ty(&mut self, bi: usize, vr: &mut VarRes, cc: &mut Completer, has_cc: bool, t: u32) -> u32 {
        let mut r = vr.resolve(&mut self.s.tcx, &self.inf.ivar, t);
        if self.s.tcx.arg_flags(r) & tf::HAS_PROJ != 0 {
            r = self.norm_now(bi, r);
        }
        if has_cc { cc.complete(&mut self.s.tcx, r) } else { r }
    }

    fn typed_with_verdicts_inner(&mut self, clone_bodies: bool, with_verdicts: bool) -> (Vec<TypedBody>, Vec<Verdict>) {
        self.inf.compress_all(&self.s.tcx);
        // Closure upvar tuples, inner closures first.
        let mut map = std::mem::take(&mut self.scratch_tmp.cc_map);
        let mut memo = std::mem::take(&mut self.scratch_tmp.cc_memo);
        map.clear();
        memo.clear();
        let mut gs: Vec<u32> = Vec::new();
        let mut cl_caps: FxMap<u32, Vec<CapT>> = FxMap::default();
        let mut cl_def: FxMap<u32, u32> = FxMap::default();
        if !self.cl_info.is_empty() {
            gs.extend(self.cl_info.keys().copied());
            gs.sort_by_key(|&g| {
                let bi = self.body_of(g);
                let n = g - self.bi[bi].base;
                (bi, n + self.bodies[bi].size[n as usize], std::cmp::Reverse(n))
            });
            let mut g_to_def: FxMap<u32, u32> = FxMap::with_capacity_and_hasher(self.closures.len(), Default::default());
            for &(d, _) in &self.closures {
                if let Some(&g) = self.closure_g.get(&d) {
                    g_to_def.entry(g).or_insert(d);
                }
            }
            for &g in &gs {
                let bi = self.body_of(g);
                let info = self.cl_info[&g].clone();
                let Some(&def) = g_to_def.get(&g) else {
                    continue;
                };
                let mut caps = Vec::with_capacity(info.caps.len());
                let mut fields = Vec::with_capacity(info.caps.len());
                for c in &info.caps {
                    let pt = {
                        let r = self.resolve(c.place.ty());
                        self.norm_now(bi, r)
                    };
                    let pt = complete_closures(&mut self.s.tcx, pt, &map, &mut memo);
                    let ft = match c.kind {
                        VALUE => pt,
                        MUT | UNIQUE => self.ref_(pt, true),
                        _ => self.ref_(pt, false),
                    };
                    fields.push(ft);
                    caps.push(CapT {
                        var: c.place.var,
                        projs: c.place.projs.iter().map(|p| p.k).collect(),
                        kind: c.kind,
                        place_ty: pt,
                        field_ty: ft,
                    });
                }
                let ups = self.s.tcx.tuple(&fields);
                // A coroutine keeps its marker (`coroutine.rs`), with the yield type resolved.
                let kind_arg = match self.coro.get(&g).copied() {
                    Some(c) => {
                        let y = self.resolve(c.yield_);
                        let y = self.norm_now(bi, y);
                        let y = complete_closures(&mut self.s.tcx, y, &map, &mut memo);
                        c.marker(&mut self.s.tcx, y)
                    }
                    None => ty::INT0 + info.kind as u32,
                };
                map.insert(def, (kind_arg, ups));
                cl_caps.insert(g, caps);
                cl_def.insert(g, def);
            }
        }
        // From here on the map is complete: types that hold none of its closures are skipped.
        let cc_has = std::mem::take(&mut self.scratch_tmp.cc_has);
        let cc_kids = std::mem::take(&mut self.scratch_tmp.cc_kids);
        let mut cc = Completer::from_scratch(self.ents0, map, memo, cc_has, cc_kids);
        let vr_memo = std::mem::take(&mut self.scratch_tmp.vr_memo);
        let vr_path = std::mem::take(&mut self.scratch_tmp.vr_path);
        let mut vr = VarRes::from_scratch(self.inf.ivar.len(), vr_memo, vr_path);
        // Re-evaluate auto-trait obligations (`Send`/`Sync`) on completed closure/coroutine types (now carrying real
        // upvar tuples instead of placeholder `()`), so `thread::spawn(move || drop(rc))` fails with E0277.
        if with_verdicts && !self.auto_obligs.is_empty() && !cc.map.is_empty() {
            let auto_obligs = std::mem::take(&mut self.auto_obligs);
            let mut seen_ok = concorde_cpu::FxSet::default();
            for &(bi_u32, node, tr, raw_self) in &auto_obligs {
                let bi = bi_u32 as usize;
                let completed = self.finalize_ty(bi, &mut vr, &mut cc, true, raw_self);
                if completed == raw_self || completed == 0 || completed == UNSET {
                    continue;
                }
                let dedup_key = (self.cache_scope(bi), tr, completed);
                if seen_ok.contains(&dedup_key) {
                    continue;
                }
                let prev = self.use_eval;
                self.use_eval = true;
                let st = self.solve_trait_resolved_ans(bi, tr, &[completed], false).status;
                self.use_eval = prev;
                if st == concorde_ty::solve_cpu::Status::Ok {
                    seen_ok.insert(dedup_key);
                } else if st == concorde_ty::solve_cpu::Status::No {
                    let l = self.s.tcx.intern_list(&[completed]);
                    self.type_err(bi, ek::OBLIG, node, tr, l);
                }
            }
            self.auto_obligs = auto_obligs;
        }
        let n_bodies = self.bodies.len();
        let mut out = Vec::with_capacity(n_bodies);
        let mut verdicts = if with_verdicts { Vec::with_capacity(n_bodies) } else { Vec::new() };
        // The type errors by body, printed (in the order they were found).
        let strict = crate::errors::strict_all();
        let mut errs_by_body = if !with_verdicts || self.errs.is_empty() {
            Vec::new()
        } else {
            let mut errs: Vec<Vec<TypeErr>> = vec![vec![]; n_bodies];
            let mut raw_errs = std::mem::take(&mut self.errs);
            for e in raw_errs.drain(..) {
                let msg = self.err_msg(&e);
                let bi = e.body as usize;
                // Only an individual error touching an unsupported lowering leaf (`{unsupported:..}`) is lenient;
                // never silence unrelated real type errors in the same body.
                let err_gap = !strict
                    && (msg.contains("{unsupported:")
                        || (e.kind & !ek::LENIENT == ek::MISMATCH
                            && (self.unsupported_side(bi, e.a) || self.unsupported_side(bi, e.b))));
                let kind = if err_gap { e.kind | ek::LENIENT } else { e.kind };
                let node = if e.node == UNSET { UNSET } else { e.node - self.bi[bi].base };
                errs[bi].push(TypeErr { kind, node, msg });
            }
            self.errs = raw_errs;
            errs
        };
        let has_never_to = !self.never_to.is_empty();
        let has_cc = !cc.map.is_empty();
        for bi in 0..n_bodies {
            let base = self.bi[bi].base as usize;
            let len = self.bi[bi].len as usize;
            let body = if clone_bodies { self.bodies[bi].clone() } else { Default::default() };
            let mut tb = TypedBody {
                body,
                def: self.bi[bi].def,
                unsupported: self.bi[bi].unsupported.clone(),
                ..Default::default()
            };
            tb.ty = vec![0; len];
            tb.pexp = vec![0; len];
            if with_verdicts {
                tb.bm = self.bm[base..base + len].to_vec();
            }
            // The first expression or pattern with an error type and with a variable left.
            let (mut err, mut left) = (None, None);
            for l in 0..len {
                let g = base + l;
                let ty_g = self.ty[g];
                if ty_g != UNSET {
                    let mut t = vr.resolve(&mut self.s.tcx, &self.inf.ivar, ty_g);
                    if has_never_to
                        && t == ty::NEVER
                        && let Some(&to) = self.never_to.get(&(g as u32))
                    {
                        let r = self.resolve(to);
                        if !self.is_infer(r) {
                            t = r;
                        }
                    }
                    let mut fl = self.s.tcx.flags(t);
                    if fl & tf::HAS_PROJ != 0 {
                        t = self.norm_now(bi, t);
                        fl = self.s.tcx.flags(t);
                    }
                    if has_cc {
                        let t2 = cc.complete(&mut self.s.tcx, t);
                        if t2 != t {
                            t = t2;
                            fl = self.s.tcx.flags(t);
                        }
                    }
                    tb.ty[l] = t;
                    if with_verdicts
                        && fl & (tf::HAS_ERROR | tf::HAS_INFER) != 0
                        && err.is_none()
                        && crate::exec::typed_node(self.bodies[bi], l as u32)
                    {
                        if fl & tf::HAS_ERROR != 0 {
                            err = Some(l);
                        } else if left.is_none() {
                            left = Some(l);
                        }
                    }
                }
                let pexp_g = self.pexp[g];
                if pexp_g != UNSET {
                    tb.pexp[l] = self.finalize_ty(bi, &mut vr, &mut cc, has_cc, pexp_g);
                }
            }
            let ps = std::mem::take(&mut self.bi[bi].params);
            let params_need_finalize =
                has_cc || ps.iter().any(|&t| self.s.tcx.arg_flags(t) & tf::HAS_INFER != 0);
            tb.params = if !params_need_finalize {
                ps
            } else {
                ps.into_iter().map(|t| self.finalize_ty(bi, &mut vr, &mut cc, has_cc, t)).collect()
            };
            let ret = self.bi[bi].ret;
            tb.ret = self.finalize_ty(bi, &mut vr, &mut cc, has_cc, ret);
            if !with_verdicts {
                out.push(tb);
                continue;
            }
            let mut found = if errs_by_body.is_empty() { Vec::new() } else { std::mem::take(&mut errs_by_body[bi]) };
            // Suppress noisy cascade errors (`STUCK`, `OBLIG`, `PROJ`, `SOLVER`) when a root method/path/field error
            // already poisoned the body.
            let has_root_err = found.iter().any(|e| {
                e.kind & ek::LENIENT == 0
                    && matches!(e.kind, ek::NO_METHOD | ek::UNRESOLVED | ek::NO_FIELD | ek::NO_STRUCT_FIELD)
            });
            if has_root_err {
                found.retain(|e| {
                    e.kind & ek::LENIENT != 0
                        || !matches!(
                            e.kind,
                            ek::STUCK | ek::OBLIG | ek::PROJ | ek::SOLVER | ek::ERROR_TYPE | ek::INFER_LEFT
                        )
                });
            }
            if found.is_empty() && tb.unsupported.is_none() && err.is_none() && left.is_none() {
                verdicts.push(Verdict::Clean);
                out.push(tb);
                continue;
            }
            let has_strict_err = found.iter().any(|e| e.kind & ek::LENIENT == 0);
            let err_unsup = !strict && err.is_some_and(|l| crate::errors::unsupported_leaf(&self.s.tcx, tb.ty[l]));
            let kind_at = |l: usize| concorde_syntax::ast::kind_name(self.bodies[bi].kind[l]);
            let human_at = |l: usize| crate::errors::human_node_kind(self.bodies[bi].kind[l]);
            verdicts.push(match (&tb.unsupported, found.iter().find(|e| e.kind & ek::LENIENT == 0), err, left) {
                (Some(u), ..) => Verdict::Unsupported(u.clone()),
                (None, Some(e), ..) => Verdict::TypeError(e.msg.clone()),
                (None, None, Some(l), _) => Verdict::ErrorType(kind_at(l)),
                (None, None, None, Some(l)) => Verdict::InferLeft(kind_at(l)),
                (None, None, None, None) => Verdict::Clean,
            });
            tb.errors = found;
            if let Some(u) = &tb.unsupported {
                let g = self.bi[bi].unsupported_node;
                let node = if g == UNSET { UNSET } else { g - base as u32 };
                let msg = format!("unsupported: {u}");
                tb.errors.insert(0, TypeErr { kind: ek::UNSUPPORTED, node, msg });
            }
            if !has_strict_err {
                if let Some(l) = err {
                    let msg = format!("cannot determine type of this {}", human_at(l));
                    let kind = if err_unsup { ek::ERROR_TYPE | ek::LENIENT } else { ek::ERROR_TYPE };
                    tb.errors.push(TypeErr { kind, node: l as u32, msg });
                }
                if let Some(l) = left {
                    let msg = format!("type annotations needed: cannot infer type for this {}", human_at(l));
                    tb.errors.push(TypeErr { kind: ek::INFER_LEFT, node: l as u32, msg });
                }
            }
            out.push(tb);
        }
        // The maps are drained into the results (preserving bucket capacity for `ChkScratch`), in the order they iterate in.
        if !self.callee.is_empty() {
            let mut callee = std::mem::take(&mut self.callee);
            for (g, c) in callee.drain() {
                let bi = self.body_of(g);
                let mut args = c.args;
                for a in args.iter_mut() {
                    *a = self.finalize_ty(bi, &mut vr, &mut cc, has_cc, *a);
                }
                let l = g - self.bi[bi].base;
                out[bi].callee.insert(l, (c.def, args));
            }
            self.callee = callee;
        }
        if !self.adj.is_empty() {
            let has_ct = !self.coerce_to.is_empty();
            let mut adj = std::mem::take(&mut self.adj);
            for (g, a) in adj.drain() {
                let bi = self.body_of(g);
                let l = g - self.bi[bi].base;
                out[bi].adj.insert(l, a);
                if has_ct && let Some(t) = self.coerce_to.get(&g).copied() {
                    let r = self.finalize_ty(bi, &mut vr, &mut cc, has_cc, t);
                    out[bi].coerce_to.insert(l, r);
                }
            }
            self.adj = adj;
        }
        if !self.coerce_to.is_empty() {
            self.coerce_to.clear();
        }
        if !self.padj.is_empty() {
            let mut padj = std::mem::take(&mut self.padj);
            for (g, c) in padj.drain() {
                let bi = self.body_of(g);
                out[bi].padj.insert(g - self.bi[bi].base, c);
            }
            self.padj = padj;
        }
        if !self.pover.is_empty() {
            let mut pover = std::mem::take(&mut self.pover);
            for (g, c) in pover.drain() {
                let bi = self.body_of(g);
                let m = if self.pat_has_ref_mut(bi, g) { 1 << 31 } else { 0 };
                out[bi].pderef.insert(g - self.bi[bi].base, c | m);
            }
            self.pover = pover;
        }
        for &g in &gs {
            let Some(&def) = cl_def.get(&g) else { continue };
            let bi = self.body_of(g);
            let l = g - self.bi[bi].base;
            let ct = out[bi].ty[l as usize];
            let info = &self.cl_info[&g];
            let (params, ret) = {
                let e = self.s.tcx.ent(ct);
                let a = self.s.tcx.list(e[2]);
                let sig = self.s.tcx.list(self.s.tcx.ent(a[a.len() - 2])[1]);
                (sig[1..sig.len() - 1].to_vec(), sig[sig.len() - 1])
            };
            let kind = info.kind;
            out[bi].closures.push(ClosT {
                def,
                node: l,
                kind,
                caps: cl_caps.remove(&g).unwrap_or_default(),
                ty: ct,
                params,
                ret,
            });
        }
        self.scratch_tmp.vr_memo = vr.memo;
        self.scratch_tmp.vr_path = vr.path;
        self.scratch_tmp.cc_map = cc.map;
        self.scratch_tmp.cc_memo = cc.memo;
        self.scratch_tmp.cc_has = cc.has;
        self.scratch_tmp.cc_kids = cc.kids;
        (out, verdicts)
    }
}

#[cfg(test)]
mod tests {
    use super::VarRes;
    use crate::test_util::base_tcx;
    use concorde_ty::consts::{UNSET, tk, ty};

    #[test]
    fn var_res_fast_paths_match_resolve_all() {
        let mut tcx = base_tcx();
        let v0 = tcx.infer(0, 0);
        let v1 = tcx.infer(1, 0);
        let v2 = tcx.infer(2, 0);
        let v3 = tcx.infer(3, 0);
        let v4 = tcx.infer(4, 0);
        let ref_v1 = tcx.mk(tk::REF, v1, 0);
        let ref_char = tcx.mk(tk::REF, ty::CHAR, 0);
        let ivar = [
            UNSET,    // 0: unbound
            ty::CHAR, // 1: 1-hop concrete
            v3,       // 2 -> 3 -> 1 -> char (multi-hop)
            v1,       // 3 -> 1 -> char
            ref_v1,   // 4 -> &?1 -> &char (composite with infer)
        ];
        let mut vr = VarRes::from_scratch(ivar.len(), Vec::new(), Vec::new());
        for &t in &[ty::BOOL, v0, v1, v1, v2, v3, v4, ref_v1, ref_char] {
            let got = vr.resolve(&mut tcx, &ivar, t);
            let want = tcx.resolve_all(t, &ivar);
            assert_eq!(got, want, "VarRes::resolve mismatch for type {t}");
        }
        assert_eq!(vr.memo[0], UNSET, "unbound var must not be memoized");
        assert_eq!(vr.memo[1], ty::CHAR);
        assert_eq!(vr.memo[2], ty::CHAR);
        assert_eq!(vr.memo[4], ref_char);
    }
}
