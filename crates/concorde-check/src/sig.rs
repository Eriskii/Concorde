//! Instantiating items: fresh arguments, signatures, alias normalization into pending projections, obligations.

use crate::cx::{Chk, pk};
use crate::infer::CLASS_ANY;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{NONE, pk as ppk, tf, tk};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::fold::{Fold, Folder};
use std::ops::Deref;

/// Stack-inline parameter list for `inst_sig` / `ctor_sig` (zero heap allocation for `<= 8` inputs).
pub enum SigIns {
    Inline([u32; 8], u8),
    Heap(Vec<u32>),
}

impl SigIns {
    #[inline]
    pub fn from_slice(s: &[u32]) -> SigIns {
        if s.len() <= 8 {
            let mut buf = [0u32; 8];
            buf[..s.len()].copy_from_slice(s);
            SigIns::Inline(buf, s.len() as u8)
        } else {
            SigIns::Heap(s.to_vec())
        }
    }
}

impl Deref for SigIns {
    type Target = [u32];

    #[inline]
    fn deref(&self) -> &[u32] {
        match self {
            SigIns::Inline(buf, len) => &buf[..*len as usize],
            SigIns::Heap(v) => v.as_slice(),
        }
    }
}

struct AliasToVar<'a> {
    inf: &'a mut crate::infer::Infer,
    found: Vec<(u32, u32)>,
    /// Only projections that mention inference variables or no parameter at all (those with parameters are rigid
    /// or normalize the same later; a concrete one normalizes now: a solver binding of the trait argument of `impl<A:
    /// Arr> Extend<A::Item> for TinyVec<A>` is `<[u8; 4] as Arr>::Item`, which an integer variable met as a type
    /// that is no integer, so `t.extend([4, 5, 6])` took `[i32; 3]`; tinyvec).
    open_only: bool,
}

impl Folder for AliasToVar<'_> {
    fn mask(&self) -> u32 {
        tf::HAS_PROJ
    }
    fn visit(&mut self, tcx: &mut Tcx, t: u32) -> Fold {
        if t & concorde_ty::consts::CONST_TAG == 0
            && tcx.kind(t) == tk::ALIAS_PROJ
            && (!self.open_only
                || tcx.flags(t) & tf::HAS_INFER != 0
                || tcx.flags(t) & (tf::HAS_PARAM | tf::HAS_OPAQUE | tf::HAS_ERROR) == 0)
        {
            let v = self.inf.fresh(tcx, CLASS_ANY);
            self.found.push((t, v));
            return Fold::Replace(v);
        }
        Fold::Keep
    }
}

impl Chk<'_> {
    /// Whether argument `i` of `def` (counting its parents' parameters) is a const parameter.
    pub fn is_const_arg(&self, def: u32, i: usize) -> bool {
        if self.f.const_params.is_empty() {
            return false;
        }
        let mut d = def;
        for _ in 0..4 {
            if d == NONE {
                break;
            }
            if self.f.const_params.get(&d).is_some_and(|v| v.contains(&(i as u32))) {
                return true;
            }
            d = self.w.generics_parent(d);
        }
        false
    }

    /// Bitmask of const parameter indices `< 64` for `def` and its generic parents in a single 4-hop walk.
    fn const_param_mask(&self, def: u32) -> u64 {
        let mut mask = 0u64;
        let mut d = def;
        for _ in 0..4 {
            if d == NONE {
                break;
            }
            if let Some(v) = self.f.const_params.get(&d) {
                for &idx in v {
                    if idx < 64 {
                        mask |= 1u64 << idx;
                    }
                }
            }
            d = self.w.generics_parent(d);
        }
        mask
    }

    /// A const inference variable: `[ck::INFER, v]` over a slot of the variable table that holds the bound const.
    pub fn fresh_const(&mut self) -> u32 {
        let t = self.fresh();
        let v = self.s.tcx.as_infer(t).map_or(0, |x| x.0);
        self.const_vars.push(v);
        concorde_ty::consts::CONST_TAG | self.s.tcx.intern_list(&[concorde_ty::consts::ck::INFER, v, 0, 0])
    }

    /// The error const (a tagged list `[ERROR, 0, 0, 0]`).
    pub fn error_const(&mut self) -> u32 {
        concorde_ty::consts::CONST_TAG | self.s.tcx.intern_list(&[concorde_ty::consts::ck::ERROR, 0, 0, 0])
    }

    /// Fresh arguments for `def`'s generics: a type variable per type parameter, a const variable per const parameter.
    pub fn fresh_args(&mut self, def: u32) -> Vec<u32> {
        let n = self.w.gen_total[def as usize] as usize;
        if n == 0 {
            return Vec::new();
        }
        if self.f.const_params.is_empty() {
            return (0..n).map(|_| self.fresh()).collect();
        }
        let mask = self.const_param_mask(def);
        if mask == 0 && n <= 64 {
            return (0..n).map(|_| self.fresh()).collect();
        }
        (0..n)
            .map(|i| {
                let is_const = if i < 64 { (mask & (1u64 << i)) != 0 } else { self.is_const_arg(def, i) };
                if is_const { self.fresh_const() } else { self.fresh() }
            })
            .collect()
    }

    /// Replaces every projection in `t` by a fresh variable and queues the projection to be solved for it.
    pub fn norm_aliases(&mut self, bi: usize, t: u32) -> u32 {
        self.alias_vars(bi, t, false)
    }

    /// Like `norm_aliases`, for the projections whose arguments still have inference variables or no parameter: a
    /// solver answer (`(<?A as Iterator>::Item, ..)` for `Zip<?A, ?B>`) never binds a variable to one, which would make
    /// it look rigid (a method probe on it took `<Self as Clone>::clone` with `Self` the alias).
    pub fn norm_open_aliases(&mut self, bi: usize, t: u32) -> u32 {
        self.alias_vars(bi, t, true)
    }

    fn alias_vars(&mut self, bi: usize, t: u32, open_only: bool) -> u32 {
        if self.s.tcx.arg_flags(t) & tf::HAS_PROJ == 0 {
            return t;
        }
        let mut f = AliasToVar { inf: &mut self.inf, found: vec![], open_only };
        let out = self.s.tcx.fold(t, &mut f);
        let found = std::mem::take(&mut f.found);
        for (alias, v) in found {
            self.push_proj(bi, alias, v);
        }
        out
    }

    /// Queues `alias == term`, normalizing the projections inside the alias' own arguments first.
    pub fn push_proj(&mut self, bi: usize, alias: u32, term: u32) {
        // An associated const binding (`T: C<CONST = 2>`, `min_generic_const_args`) is no type projection: nothing
        // to normalize (its list read as an alias's panicked the solver).
        if alias & concorde_ty::consts::CONST_TAG != 0 || self.kind(alias) != tk::ALIAS_PROJ {
            return;
        }
        let e = self.ent(alias);
        if !self.list_ref(e[2]).iter().any(|&a| self.s.tcx.arg_flags(a) & tf::HAS_PROJ != 0) {
            self.push(pk::PROJ, bi, NONE, alias, term, 0);
            return;
        }
        let mut args: Vec<u32> = self.list(e[2]);
        for a in &mut args {
            *a = self.norm_aliases(bi, *a);
        }
        let alias = self.s.tcx.alias(e[1], &args);
        self.push(pk::PROJ, bi, NONE, alias, term, 0);
    }

    /// Whether `(tr, args)` is an unconditionally satisfied concrete `Copy`/`Clone` bound with zero nested
    /// obligations or bindings (`i32`, `&T`, `*const T`, `*mut T`, `()`, fn items/pointers, etc.).
    #[inline]
    pub(crate) fn is_trivial_copy_clone(&self, tr: u32, args: &[u32]) -> bool {
        if args.len() != 1 {
            return false;
        }
        let l = self.w.lk(tr);
        if l != concorde_ty::solve_cpu::consts::lk::COPY && l != concorde_ty::solve_cpu::consts::lk::CLONE {
            return false;
        }
        let a = args[0];
        if a == 0 || a == concorde_ty::consts::UNSET || a & concorde_ty::consts::CONST_TAG != 0 {
            return false;
        }
        if self.s.tcx.flags(a) & tf::HAS_INFER != 0 {
            return false;
        }
        match self.s.tcx.kind(a) {
            tk::FN_DEF | tk::FN_PTR | tk::ERROR => true,
            tk::TUPLE => self.s.tcx.list(self.s.tcx.ent(a)[1]).is_empty(),
            tk::INT
            | tk::UINT
            | tk::FLOAT
            | tk::BOOL
            | tk::CHAR
            | tk::NEVER
            | tk::REF
            | tk::PTR_CONST
            | tk::PTR_MUT => self.lang.option != u32::MAX,
            _ => false,
        }
    }

    /// Key for `Chk::oblig_ok` over already-concrete resolved trait obligation arguments.
    #[inline]
    pub(crate) fn oblig_ok_key(&self, bi: usize, tr: u32, ra: &[u32], raw_list: u32) -> Option<(u32, u32, u32, u32)> {
        let a0 = *ra.first()?;
        if a0 & concorde_ty::consts::CONST_TAG != 0 {
            return None;
        }
        match ra.len() {
            1 => Some((bi as u32, tr, a0, concorde_ty::consts::UNSET)),
            2 => (ra[1] != concorde_ty::consts::UNSET).then_some((bi as u32, tr, a0, ra[1])),
            n if n > 2 && raw_list != NONE && self.list_ref(raw_list) == ra => {
                Some((bi as u32, tr, raw_list | concorde_ty::consts::CONST_TAG, n as u32))
            }
            _ => None,
        }
    }

    /// `(inputs, output)` of the fn `def` with `args` substituted and projections normalized.
    pub fn inst_sig(&mut self, bi: usize, def: u32, args: &[u32]) -> Option<(SigIns, u32)> {
        let t = self.w.ty_of[def as usize];
        if t == 0 || self.kind(t) != tk::FN_PTR || self.s.tcx.flags(t) & tf::HAS_UNSUPPORTED != 0 {
            self.unsupported(bi, "fn signature not lowered");
            return None;
        }
        let t = if !args.is_empty() && self.s.tcx.flags(t) & tf::HAS_PARAM != 0 {
            self.s.tcx.subst(t, args)
        } else {
            t
        };
        if self.s.tcx.flags(t) & tf::HAS_PROJ == 0 {
            let l = self.s.tcx.list(self.ent(t)[1]);
            let n = l.len();
            return Some((SigIns::from_slice(&l[1..n - 1]), l[n - 1]));
        }
        let lid = self.ent(t)[1];
        let n = self.s.tcx.list(lid).len();
        let n_in = n - 2;
        if n_in <= 8 {
            let mut buf = [0u32; 8];
            let raw_out = {
                let l = self.s.tcx.list(lid);
                buf[..n_in].copy_from_slice(&l[1..n - 1]);
                l[n - 1]
            };
            for x in &mut buf[..n_in] {
                *x = self.norm_aliases(bi, *x);
            }
            let out = self.norm_aliases(bi, raw_out);
            return Some((SigIns::Inline(buf, n_in as u8), out));
        }
        let l = self.list(lid);
        let ins: Vec<u32> = l[1..n - 1].iter().map(|&x| self.norm_aliases(bi, x)).collect();
        let out = self.norm_aliases(bi, l[n - 1]);
        Some((SigIns::Heap(ins), out))
    }

    /// Queues the obligations of `def` (and its parents) with `args`.
    pub fn register_preds(&mut self, bi: usize, def: u32, args: &[u32]) {
        // (The world outlives the checker: its predicate rows are read in place while the checker changes.)
        let w = self.w;
        let mut es_heap: Vec<u32> = Vec::new();
        let mut d = def;
        let mut hops = 0;
        let has_args = !args.is_empty();
        while d != NONE && hops < 4 {
            if w.kind(d) == dk::TRAIT && d != def {
                // The `Self: Trait<..>` of a trait method.
                let ng = w.gen_total[d as usize] as usize;
                if ng <= args.len() && ng > 0 {
                    let sub = &args[..ng];
                    if !self.is_trivial_copy_clone(d, sub) {
                        let concrete = sub.iter().all(|&a| {
                            a != concorde_ty::consts::UNSET
                                && a != NONE
                                && self.s.tcx.arg_flags(a) & tf::HAS_INFER == 0
                        });
                        let skip = concrete
                            && self.oblig_ok_key(bi, d, sub, NONE).is_some_and(|k| self.oblig_ok.contains_key(&k));
                        if !skip {
                            let l = self.s.tcx.intern_list(sub);
                            if !(concrete
                                && sub.len() > 2
                                && self.oblig_ok_key(bi, d, sub, l).is_some_and(|k| self.oblig_ok.contains_key(&k)))
                            {
                                self.push(pk::OBLIG, bi, NONE, d, l, 0);
                            }
                        }
                    }
                }
            }
            for pr in w.preds_of(d) {
                if pr.tags & ppk::TAG_PRED == 0 || pr.neg {
                    continue;
                }
                match pr.kind {
                    ppk::TRAIT if pr.a != 0 => {
                        let lkind = w.lk(pr.b);
                        if lkind == concorde_ty::solve_cpu::consts::lk::SIZED
                            || lkind == concorde_ty::solve_cpu::consts::lk::META_SIZED
                        {
                            continue;
                        }
                        // Every argument substituted, then every one's projections normalized, in order.
                        let n = self.s.tcx.list(pr.a).len();
                        let mut es_stack = [0u32; 8];
                        let mut any_proj = false;
                        if n <= 8 {
                            for j in 0..n {
                                let e = self.s.tcx.list(pr.a)[j];
                                let s = if has_args && self.s.tcx.arg_flags(e) & tf::HAS_PARAM != 0 {
                                    self.s.tcx.subst(e, args)
                                } else {
                                    e
                                };
                                if self.s.tcx.arg_flags(s) & tf::HAS_PROJ != 0 {
                                    any_proj = true;
                                }
                                es_stack[j] = s;
                            }
                            if any_proj {
                                for e in &mut es_stack[..n] {
                                    *e = self.norm_aliases(bi, *e);
                                }
                            }
                        } else {
                            es_heap.clear();
                            for j in 0..n {
                                let e = self.s.tcx.list(pr.a)[j];
                                let s = if has_args && self.s.tcx.arg_flags(e) & tf::HAS_PARAM != 0 {
                                    self.s.tcx.subst(e, args)
                                } else {
                                    e
                                };
                                if self.s.tcx.arg_flags(s) & tf::HAS_PROJ != 0 {
                                    any_proj = true;
                                }
                                es_heap.push(s);
                            }
                            if any_proj {
                                for e in es_heap.iter_mut() {
                                    *e = self.norm_aliases(bi, *e);
                                }
                            }
                        }
                        let es: &[u32] = if n <= 8 { &es_stack[..n] } else { &es_heap };
                        if self.is_trivial_copy_clone(pr.b, es) {
                            continue;
                        }
                        let concrete = es.iter().all(|&a| {
                            a != concorde_ty::consts::UNSET
                                && a != NONE
                                && self.s.tcx.arg_flags(a) & tf::HAS_INFER == 0
                        });
                        if concrete
                            && self.oblig_ok_key(bi, pr.b, es, NONE).is_some_and(|k| self.oblig_ok.contains_key(&k))
                        {
                            continue;
                        }
                        let l = self.s.tcx.intern_list(es);
                        if concrete
                            && es.len() > 2
                            && self.oblig_ok_key(bi, pr.b, es, l).is_some_and(|k| self.oblig_ok.contains_key(&k))
                        {
                            continue;
                        }
                        self.push(pk::OBLIG, bi, NONE, pr.b, l, 0);
                    }
                    ppk::PROJ => {
                        let alias = if has_args && self.s.tcx.arg_flags(pr.a) & tf::HAS_PARAM != 0 {
                            self.s.tcx.subst(pr.a, args)
                        } else {
                            pr.a
                        };
                        let term = if has_args && self.s.tcx.arg_flags(pr.b) & tf::HAS_PARAM != 0 {
                            self.s.tcx.subst(pr.b, args)
                        } else {
                            pr.b
                        };
                        let term = self.norm_aliases(bi, term);
                        self.push_proj(bi, alias, term);
                    }
                    _ => {}
                }
            }
            d = w.generics_parent(d);
            hops += 1;
        }
    }

    /// Registers only `Fn`/`FnMut`/`FnOnce`/`AsyncFn*` trait bounds and their `Output`/`CallOnceFuture` projections of
    /// an ADT constructor (`struct Deferred<F: FnMut()>(F)`), so closures passed to tuple-struct/variant constructors
    /// and struct literals deduce their expected `Fn*` kind and signature without emitting unrelated struct bounds.
    pub fn register_fn_preds(&mut self, bi: usize, def: u32, args: &[u32]) {
        let w = self.w;
        let preds = w.preds_of(def);
        if preds.is_empty() {
            return;
        }
        let [afn, afn_mut, afn_once] = self.lang.async_fns;
        let fn_traits = [self.lang.fn_, self.lang.fn_mut, self.lang.fn_once, afn, afn_mut, afn_once];
        let fn_projs = [self.lang.fn_once_output, self.lang.call_once_future, self.lang.call_ref_future];
        let has_args = !args.is_empty();
        let mut es_heap: Vec<u32> = Vec::new();
        for pr in preds {
            if pr.tags & ppk::TAG_PRED == 0 || pr.neg {
                continue;
            }
            match pr.kind {
                ppk::TRAIT if pr.a != 0 && pr.b != NONE && fn_traits.contains(&pr.b) => {
                    let n = self.s.tcx.list(pr.a).len();
                    let mut es_stack = [0u32; 8];
                    let mut any_proj = false;
                    if n <= 8 {
                        for j in 0..n {
                            let e = self.s.tcx.list(pr.a)[j];
                            let s = if has_args && self.s.tcx.arg_flags(e) & tf::HAS_PARAM != 0 {
                                self.s.tcx.subst(e, args)
                            } else {
                                e
                            };
                            if self.s.tcx.arg_flags(s) & tf::HAS_PROJ != 0 {
                                any_proj = true;
                            }
                            es_stack[j] = s;
                        }
                        if any_proj {
                            for e in &mut es_stack[..n] {
                                *e = self.norm_aliases(bi, *e);
                            }
                        }
                    } else {
                        es_heap.clear();
                        for j in 0..n {
                            let e = self.s.tcx.list(pr.a)[j];
                            let s = if has_args && self.s.tcx.arg_flags(e) & tf::HAS_PARAM != 0 {
                                self.s.tcx.subst(e, args)
                            } else {
                                e
                            };
                            if self.s.tcx.arg_flags(s) & tf::HAS_PROJ != 0 {
                                any_proj = true;
                            }
                            es_heap.push(s);
                        }
                        if any_proj {
                            for e in es_heap.iter_mut() {
                                *e = self.norm_aliases(bi, *e);
                            }
                        }
                    }
                    let es: &[u32] = if n <= 8 { &es_stack[..n] } else { &es_heap };
                    let l = self.s.tcx.intern_list(es);
                    self.push(pk::OBLIG, bi, NONE, pr.b, l, 0);
                }
                ppk::PROJ if pr.a != 0 && self.s.tcx.ent(pr.a)[1] != NONE && fn_projs.contains(&self.s.tcx.ent(pr.a)[1]) => {
                    let alias = if has_args && self.s.tcx.arg_flags(pr.a) & tf::HAS_PARAM != 0 {
                        self.s.tcx.subst(pr.a, args)
                    } else {
                        pr.a
                    };
                    let term = if has_args && self.s.tcx.arg_flags(pr.b) & tf::HAS_PARAM != 0 {
                        self.s.tcx.subst(pr.b, args)
                    } else {
                        pr.b
                    };
                    let term = self.norm_aliases(bi, term);
                    self.push_proj(bi, alias, term);
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::cx::{Chk, Lang};
    use crate::facts::Facts;
    use concorde_resolve::consts::dk;
    use concorde_ty::consts::{NONE, pk as ppk, tf, tk, ty};
    use concorde_ty::interner::TyView;
    use concorde_ty::solve_cpu::consts::{LANG, lk};
    use concorde_ty::solve_cpu::world::{DefInfo, LangDefs, Pred};
    use concorde_ty::solve_cpu::{Solver, Tcx, World};

    fn base_tcx() -> Tcx {
        let mut ents = vec![[0u32; 4]];
        for k_ in [tk::BOOL, tk::CHAR, tk::STR, tk::NEVER] {
            ents.push([k_, 0, 0, 0]);
        }
        for i in 0..6 {
            ents.push([tk::INT, i, 0, 0]);
        }
        for i in 0..6 {
            ents.push([tk::UINT, i, 0, 0]);
        }
        for i in 0..4 {
            ents.push([tk::FLOAT, i, 0, 0]);
        }
        ents.push([tk::ERROR, 0, 0, tf::HAS_ERROR]);
        ents.push([tk::TUPLE, 1, 0, 0]);
        let pool = vec![0u32];
        Tcx::from_view(TyView { ents: &ents, pool: &pool, n_types: ents.len() }, pool.len())
    }

    #[test]
    fn oblig_ok_dedup_and_trivial_copy_clone_fast_path() {
        let mut tcx = base_tcx();
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let copy_pred_args = tcx.intern_list(&[p0]);
        let tr_pred_args = tcx.intern_list(&[p0]);
        let ref_str = tcx.mk(tk::REF, ty::STR, 0);
        let ref_mut_u8 = tcx.mk(tk::REF_MUT, ty::UINT0, 0);
        let ptr_u8 = tcx.mk(tk::PTR_CONST, ty::UINT0, 0);
        let ptr_mut_u8 = tcx.mk(tk::PTR_MUT, ty::UINT0, 0);
        let fn_ptr = {
            let l = tcx.intern_list(&[0, ty::UNIT]);
            tcx.mk(tk::FN_PTR, l, 0)
        };
        let adt_ty = tcx.adt(4, &[]);
        let three_list = tcx.intern_list(&[ty::BOOL, ty::CHAR, ty::UINT0]);
        tcx.freeze();

        // Defs: 0=mod, 1=Copy trait, 2=UserTrait, 3=fn<T: Copy + UserTrait>, 4=struct S
        let n_defs = 5usize;
        let mut w = World {
            defs: vec![DefInfo::default(); n_defs],
            gen_total: vec![0, 1, 1, 1, 0],
            gen_own: vec![0, 1, 1, 1, 0],
            ty_of: vec![0; n_defs],
            lang: vec![0, lk::COPY as u8, 0, 0, 0],
            dflags: vec![0; n_defs],
            pred_first: vec![0, 0, 0, 0, 2],
            pred_count: vec![0, 0, 0, 2, 0],
            preds: vec![
                Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: copy_pred_args, b: 1 },
                Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: tr_pred_args, b: 2 },
            ],
            impl_trait: vec![NONE; n_defs],
            tseg: vec![[0, NONE, 0]; n_defs],
            lang_def: LangDefs([NONE; LANG.len()]),
            ..Default::default()
        };
        w.defs[0] = DefInfo { kind: dk::MOD, parent: NONE, name: 0, node: 0 };
        w.defs[1] = DefInfo { kind: dk::TRAIT, parent: 0, name: 0, node: 0 };
        w.defs[2] = DefInfo { kind: dk::TRAIT, parent: 0, name: 0, node: 0 };
        w.defs[3] = DefInfo { kind: dk::FN, parent: 0, name: 0, node: 0 };
        w.defs[4] = DefInfo { kind: dk::STRUCT, parent: 0, name: 0, node: 0 };

        let f = Facts {
            ctor: vec![2; n_defs],
            has_self: vec![false; n_defs],
            module_of: vec![0; n_defs],
            parents: vec![NONE; n_defs],
            gen_total: w.gen_total.clone(),
            krate: vec![0; n_defs],
            crate_edition: vec![2024],
            crate_features: vec![vec![]],
            ..Default::default()
        };
        let mut lang = Lang::new(&f);
        lang.option = 4; // Simulate loaded `core`.

        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![]);
        let v_inf = chk.fresh();

        // Trivial concrete Copy fast path accepts scalars, `&T`, `*const T`, `*mut T`, `()`, fn ptr; rejects `&mut T`, ADTs, infer vars, non-Copy traits.
        assert!(chk.is_trivial_copy_clone(1, &[ty::INT0 + 2]));
        assert!(chk.is_trivial_copy_clone(1, &[ref_str]));
        assert!(chk.is_trivial_copy_clone(1, &[ptr_u8]));
        assert!(chk.is_trivial_copy_clone(1, &[ptr_mut_u8]));
        assert!(chk.is_trivial_copy_clone(1, &[ty::UNIT]));
        assert!(chk.is_trivial_copy_clone(1, &[fn_ptr]));
        assert!(!chk.is_trivial_copy_clone(1, &[ref_mut_u8]));
        assert!(!chk.is_trivial_copy_clone(1, &[adt_ty]));
        assert!(!chk.is_trivial_copy_clone(1, &[v_inf]));
        assert!(!chk.is_trivial_copy_clone(2, &[ty::INT0 + 2]));

        // `oblig_ok_key` produces disjoint keys across 1/2/3 args and rejects mismatched raw_list on 3-arg.
        let k1 = chk.oblig_ok_key(0, 2, &[ty::BOOL], NONE).unwrap();
        let k2 = chk.oblig_ok_key(0, 2, &[ty::BOOL, ty::CHAR], NONE).unwrap();
        let k3 = chk.oblig_ok_key(0, 2, &[ty::BOOL, ty::CHAR, ty::UINT0], three_list).unwrap();
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);
        assert_ne!(k2, k3);
        assert_eq!(chk.oblig_ok_key(0, 2, &[ty::BOOL, ty::CHAR, ty::UINT0], NONE), None);
        assert_eq!(chk.oblig_ok_key(0, 2, &[ty::BOOL, ty::CHAR, ty::INT0], three_list), None);

        // `register_preds` on `fn<T: Copy + UserTrait>` with `i32`: skips trivial `i32: Copy`, pushes `i32: UserTrait`.
        chk.register_preds(0, 3, &[ty::INT0 + 2]);
        assert_eq!(chk.pend.len(), 1);
        assert_eq!(chk.pend[0].a, 2);

        // Recording `(0, 2, i32)` in `oblig_ok` causes a second `register_preds` for `i32` to push 0 new obligations,
        // while a different body (`bi = 1`) is NOT skipped (strictly per-body isolation!).
        let k_i32 = chk.oblig_ok_key(0, 2, &[ty::INT0 + 2], NONE).unwrap();
        chk.oblig_ok.insert(k_i32, ());
        chk.register_preds(0, 3, &[ty::INT0 + 2]);
        assert_eq!(chk.pend.len(), 1);
        chk.register_preds(1, 3, &[ty::INT0 + 2]);
        assert_eq!(chk.pend.len(), 2);
        assert_eq!(chk.pend[1].body, 1);

        // Non-trivial `S: Copy` still pushes both `Copy` and `UserTrait`.
        chk.register_preds(0, 3, &[adt_ty]);
        assert_eq!(chk.pend.len(), 4);
    }
}
