//! rustc's `CoerceMany` for the arms of an `if` / `match`, the elements of an array and the values of `break`: the
//! coercion sites of one variable (`cm::ARM`) decide its type together, in order, instead of the first one to fire
//! (docs/TYPES.md, rule 259). The merged type starts as the expected type when one is known (an outer coercion of the
//! variable to a known type, `let s: &[_] = loop { break &x }`), else as the first arm's type; each next arm either
//! coerces to it, or every earlier arm coerces to the new one (`&v` then `&v[..]` is `&[T]`), or the arms are fn items
//! and closures without captures (`arm_lub`: a fn pointer). The arms' own coercions then run against that type, so an
//! arm that fits none is a reported mismatch, never a silent choice.

use crate::cx::{Chk, pk};
use concorde_ty::consts::{CONST_TAG, UNSET, tk};

/// What `coerce_many` decided.
pub enum Many {
    /// The merged type.
    Ty(u32),
    /// An arm's type (or the pointee of an arm's reference) is still unknown: decide later.
    Wait,
    /// Nothing to decide here (every arm the same type, or arms of kinds the merge leaves to unification).
    Open,
}

/// How deep `fits` compares types (and how many deref steps a reference coercion takes).
const DEPTH: u32 = 64;

impl Chk<'_> {
    /// The merged type of the `cm::ARM` sites of the variable pending coercion `i` coerces into.
    pub fn coerce_many(&mut self, i: usize) -> Many {
        let srcs: Vec<u32> = self
            .arm_sources(i)
            .into_iter()
            .filter(|&s| self.kind(s) != tk::NEVER && !self.is_diverging_var(s))
            .collect();
        if srcs.is_empty() {
            return Many::Open;
        }
        let open = |c: &mut Self, s: u32| {
            if c.is_unresolved_var(s) {
                return true;
            }
            // A reference whose pointee is still unknown (`&s()` before the call is typed) may deref-coerce.
            matches!(c.kind(s), tk::REF | tk::REF_MUT) && {
                let p = c.ent(s)[1];
                c.is_unresolved_var(p)
            }
        };
        if srcs.iter().any(|&s| open(self, s)) {
            return if self.phase == 0 { Many::Wait } else { Many::Open };
        }
        // Fn items, fn pointers and closures without captures: `arm_lub` (a fn pointer, or nothing when all alike).
        if srcs.iter().all(|&s| matches!(self.kind(s), tk::FN_DEF | tk::FN_PTR | tk::CLOSURE)) {
            return self.arm_lub(i).map_or(Many::Open, Many::Ty);
        }
        let bi = self.pend[i].body as usize;
        if let Some(e) = self.expected_of(i)
            && srcs.iter().all(|&s| self.coerces_to(bi, s, e))
        {
            return Many::Ty(e);
        }
        // References to arrays of different lengths meet only in what the arms are expected to be (rustc's
        // `CoerceMany` towards the expectation; without one, they are a mismatch): they wait through phase 0 and the
        // first half of phase 1 for the expression's consumer to decide it (serde_json's `writer.write_all(if first {
        // b"\n" } else { b",\n" })` against `&[u8]` wrote one byte of `",\n"`; main's rule from `ref_arm_lub`).
        if self.phase == 0 || self.pat_hold {
            let lens: Vec<Option<u64>> = srcs
                .iter()
                .map(|&s| {
                    if !matches!(self.kind(s), tk::REF | tk::REF_MUT) {
                        return None;
                    }
                    let pt = self.shallow(self.ent(s)[1]);
                    self.array_len_of(pt)
                })
                .collect();
            if lens.len() >= 2 && lens.iter().all(|l| l.is_some()) && lens.windows(2).any(|w| w[0] != w[1]) {
                return Many::Wait;
            }
        }
        let mut m = srcs[0];
        for k in 1..srcs.len() {
            let t = srcs[k];
            if self.coerces_to(bi, t, m) {
                continue;
            }
            if srcs[..k].iter().all(|&s| self.coerces_to(bi, s, t)) {
                m = t;
            }
        }
        // Arms that are references all agreeing with the merged type at the top (the same kind, pointees of one head,
        // no array against a slice) unify one by one: rustc's first arm meets the fresh variable by unification, with
        // no adjustment (rule 334). (Array elements and `break` values take the merged type at once: an element's
        // type must be known before a use of the array's later in the round, `["a"].iter()` then `m.entry(w)`.)
        if self.pend[i].c == crate::cx::cm::ARM && matches!(self.kind(m), tk::REF | tk::REF_MUT) {
            let (mk, mp) = (self.kind(m), self.shallow(self.ent(m)[1]));
            let agree = srcs.iter().all(|&s| {
                let sp = self.shallow(self.ent(s)[1]);
                self.kind(s) == mk
                    && self.heads_compatible(sp, mp)
                    && !(self.kind(sp) == tk::ARRAY && self.kind(mp) != tk::ARRAY)
                    && self.fits(sp, mp, 0)
            });
            if agree {
                return Many::Open;
            }
        }
        Many::Ty(m)
    }

    /// Whether global node `g` is an element of an array expression.
    pub fn in_array(&self, g: u32) -> bool {
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let p = b.parent[(g - self.bi[bi].base) as usize];
        p != UNSET && b.kind[p as usize] == crate::ast::k::E_ARRAY
    }

    /// Whether shallow-resolved type `s` is an unresolved diverging type variable (`self.diverging`).
    fn is_diverging_var(&mut self, s: u32) -> bool {
        if !self.is_unresolved_var(s) {
            return false;
        }
        for k in 0..self.diverging.len() {
            let v = self.diverging[k].0;
            if self.shallow(v) == s {
                return true;
            }
        }
        false
    }

    /// The expected type of the variable item `i` coerces into: the known target of a live coercion of that variable
    /// (`let s: &[_] = loop { .. }`, an argument), when it is a pointer or an ADT (where a coercion differs from a
    /// unification). Only an enclosing coercion (an ancestor of `p.node`) counts, not a coercion of a local on a later
    /// statement (`let src = if c { left } else { right }; ptr::copy_nonoverlapping(src, ..)` keeps `src: *mut T`).
    fn expected_of(&mut self, i: usize) -> Option<u32> {
        let p = self.pend[i];
        let bi = p.body as usize;
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let pn = (p.node != UNSET && p.node >= base).then(|| p.node - base)?;
        let to = self.shallow(p.b);
        let mut k = 0;
        while let Some(j) = self.body_item(p.body, k) {
            k += 1;
            let q = self.pend[j];
            if j == i || !q.alive || q.kind != pk::COERCE || q.c == p.c {
                continue;
            }
            if q.node == UNSET || q.node < base {
                continue;
            }
            let qn = q.node - base;
            if qn > pn || pn >= b.end(qn) {
                continue;
            }
            if self.shallow(q.a) != to {
                continue;
            }
            let e = self.shallow(q.b);
            if !self.is_infer(e)
                && matches!(self.kind(e), tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::ADT)
            {
                return Some(e);
            }
        }
        None
    }

    /// Whether a value of type `a` coerces to `b` (both shallow-resolved; no side effects): equal up to unknowns, `!`,
    /// a reference to one whose pointee derefs (or unsizes) to the other's, `&mut` to `&`, a fn item or closure to a
    /// fn pointer, `*mut` to `*const`, a box or other pointer ADT to the same one of an object.
    fn coerces_to(&mut self, bi: usize, a: u32, b: u32) -> bool {
        let (a, b) = (self.shallow(a), self.shallow(b));
        if self.fits(a, b, 0) || self.kind(a) == tk::NEVER {
            return true;
        }
        match (self.kind(a), self.kind(b)) {
            (tk::REF | tk::REF_MUT, tk::REF) | (tk::REF_MUT, tk::REF_MUT) => {
                let (pa, pb) = (self.ent(a)[1], self.ent(b)[1]);
                let pb = self.shallow(pb);
                let mut cur = self.resolve(pa);
                for _ in 0..DEPTH {
                    let sc = self.shallow(cur);
                    if self.fits(sc, pb, 0) {
                        return true;
                    }
                    if self.kind(sc) == tk::ARRAY && self.kind(pb) == tk::SLICE {
                        let (ea, eb) = (self.ent(sc)[1], self.ent(pb)[1]);
                        return self.fits(ea, eb, 0);
                    }
                    if self.kind(pb) == tk::DYN && self.kind(sc) != tk::DYN {
                        return true;
                    }
                    match self.deref_step(bi, sc) {
                        Some((n, _)) => cur = self.resolve(n),
                        None => return false,
                    }
                }
                false
            }
            (tk::FN_DEF | tk::CLOSURE, tk::FN_PTR) => true,
            (tk::PTR_MUT, tk::PTR_CONST) => {
                let (pa, pb) = (self.ent(a)[1], self.ent(b)[1]);
                self.fits(pa, pb, 0)
            }
            (tk::REF, tk::PTR_CONST) | (tk::REF_MUT, tk::PTR_CONST | tk::PTR_MUT) => {
                let (pa, pb) = (self.ent(a)[1], self.ent(b)[1]);
                let (pa, pb) = (self.shallow(pa), self.shallow(pb));
                self.fits(pa, pb, 0)
                    || (self.kind(pa) == tk::ARRAY && self.kind(pb) == tk::SLICE && {
                        let (ea, eb) = (self.ent(pa)[1], self.ent(pb)[1]);
                        self.fits(ea, eb, 0)
                    })
                    || (self.kind(pb) == tk::DYN && self.kind(pa) != tk::DYN)
            }
            (tk::ADT, tk::ADT) if self.ent(a)[1] == self.ent(b)[1] => {
                let (la, lb) = (self.list(self.ent(a)[2]), self.list(self.ent(b)[2]));
                match (la.first(), lb.first()) {
                    (Some(&x), Some(&y)) => {
                        let (x, y) = (self.shallow(x), self.shallow(y));
                        self.kind(y) == tk::DYN && self.kind(x) != tk::DYN
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether `a` and `b` could be the same type: equal, or equal where neither holds an unknown (a variable fits
    /// anything; an integer or float variable fits numbers of its class).
    pub(crate) fn fits(&mut self, a: u32, b: u32, depth: u32) -> bool {
        if a == b {
            return true;
        }
        if depth > DEPTH || a == UNSET || b == UNSET || a == 0 || b == 0 {
            return depth > DEPTH;
        }
        if (a | b) & CONST_TAG != 0 {
            // Consts: equal, or either still a variable or unevaluated.
            let (ca, cb) = (self.s.tcx.list(a & !CONST_TAG).to_vec(), self.s.tcx.list(b & !CONST_TAG).to_vec());
            let loose = |c: &[u32]| {
                c.first().is_none_or(|&k| {
                    matches!(
                        k,
                        concorde_ty::consts::ck::INFER
                            | concorde_ty::consts::ck::UNEVAL
                            | concorde_ty::consts::ck::ERROR
                    )
                })
            };
            return a & CONST_TAG != 0 && b & CONST_TAG != 0 && (ca == cb || loose(&ca) || loose(&cb));
        }
        let (a, b) = (self.shallow(a), self.shallow(b));
        if a == b {
            return true;
        }
        let (ea, eb) = (self.ent(a), self.ent(b));
        let num = |k: u32| matches!(k, tk::INT | tk::UINT | tk::FLOAT);
        match (ea[0] == tk::INFER, eb[0] == tk::INFER) {
            (true, true) => return true,
            (true, false) => return ea[2] == 0 || num(eb[0]),
            (false, true) => return eb[2] == 0 || num(ea[0]),
            _ => {}
        }
        if !self.heads_compatible(a, b) || ea[0] == tk::ALIAS_PROJ || eb[0] == tk::ALIAS_PROJ {
            return ea[0] == tk::ALIAS_PROJ || eb[0] == tk::ALIAS_PROJ || ea[0] == tk::ERROR || eb[0] == tk::ERROR;
        }
        let (mut ka, mut kb) = (vec![], vec![]);
        self.s.tcx.kids(a, &mut ka);
        self.s.tcx.kids(b, &mut kb);
        ka.len() == kb.len() && ka.iter().zip(&kb).all(|(&x, &y)| self.fits(x, y, depth + 1))
    }
}

#[cfg(test)]
mod tests {
    use crate::ast::{Body, NONE, k};
    use crate::cx::{Chk, Lang};
    use crate::exec::Verdict;
    use crate::facts::Facts;
    use concorde_resolve::consts::{dk, res};
    use concorde_ty::consts::{tf, tk, ty};
    use concorde_ty::interner::TyView;
    use concorde_ty::solve_cpu::world::DefInfo;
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

    /// Regression for `rustix::backend::event::syscalls::select`:
    /// `if c { &x } else { null() }` (without outer type annotation) must LUB-coerce `&u32` and `*const ?T`
    /// to `*const u32` so `null()`'s `?T` resolves to `u32` instead of leaking `*const _`.
    #[test]
    fn if_arms_ref_and_null_ptr_coerce_to_const_ptr() {
        let mut tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        let ptr_u32 = tcx.mk(tk::PTR_CONST, u32_ty, 0);
        let param_t = tcx.mk(tk::PARAM, 0, 0);
        let ptr_t = tcx.mk(tk::PTR_CONST, param_t, 0);
        let null_list = tcx.intern_list(&[0, ptr_t]);
        let null_sig = tcx.mk(tk::FN_PTR, null_list, 0);
        let test_list = tcx.intern_list(&[0, ty::BOOL, u32_ty, ty::UNIT]);
        let test_sig = tcx.mk(tk::FN_PTR, test_list, 0);
        tcx.freeze();

        // Defs: 0=mod, 1=fn null<T>() -> *const T, 2=fn test(c: bool, x: u32)
        let n_defs = 3usize;
        let mut w = World {
            defs: vec![DefInfo::default(); n_defs],
            gen_total: vec![0; n_defs],
            gen_own: vec![0; n_defs],
            ty_of: vec![0; n_defs],
            lang: vec![0; n_defs],
            dflags: vec![0; n_defs],
            pred_first: vec![0; n_defs],
            pred_count: vec![0; n_defs],
            impl_trait: vec![NONE; n_defs],
            tseg: vec![[0, NONE, 0]; n_defs],
            lang_def: concorde_ty::solve_cpu::world::LangDefs([NONE; concorde_ty::solve_cpu::consts::LANG.len()]),
            ..Default::default()
        };
        w.defs[0] = DefInfo { kind: dk::MOD, parent: NONE, name: 0, node: 0 };
        w.defs[1] = DefInfo { kind: dk::FN, parent: 0, name: 0, node: 0 };
        w.gen_total[1] = 1;
        w.gen_own[1] = 1;
        w.ty_of[1] = null_sig;
        w.defs[2] = DefInfo { kind: dk::FN, parent: 0, name: 1, node: 0 };
        w.ty_of[2] = test_sig;

        let f = Facts {
            syms: vec!["null".into(), "test".into()],
            ctor: vec![2; n_defs],
            has_self: vec![false; n_defs],
            module_of: vec![0; n_defs],
            parents: vec![NONE; n_defs],
            gen_total: w.gen_total.clone(),
            krate: vec![0; n_defs],
            crate_features: vec![vec![]],
            crate_edition: vec![2024],
            ..Default::default()
        };

        // Build AST for `fn test(c: bool, x: u32) { if c { &x } else { null() }; }`.
        let mut b = Body { def: 2, ..Default::default() };
        let push = |b: &mut Body, kind, flags, payload, parent| b.push(kind, flags, payload, parent, [0, 0]);
        let close = |b: &mut Body, n: u32| b.size[n as usize] = b.len() as u32 - n;

        let fn_n = push(&mut b, k::FN, 0, 1, NONE);
        let params_n = push(&mut b, k::PARAMS, 0, 0, fn_n);
        let p0 = push(&mut b, k::PARAM, 0, 0, params_n);
        let p0_pat = push(&mut b, k::PAT_IDENT, 0, 0, p0);
        close(&mut b, p0_pat);
        close(&mut b, p0);
        let p1 = push(&mut b, k::PARAM, 0, 0, params_n);
        let p1_pat = push(&mut b, k::PAT_IDENT, 0, 0, p1);
        close(&mut b, p1_pat);
        close(&mut b, p1);
        close(&mut b, params_n);

        let blk = push(&mut b, k::E_BLOCK, 0, 0, fn_n);
        let stmt = push(&mut b, k::STMT_SEMI, 0, 0, blk);
        let if_n = push(&mut b, k::E_IF, k::F_HAS_ELSE, 0, stmt);
        let cond_n = push(&mut b, k::E_PATH, 0, 0, if_n);
        b.res[cond_n as usize] = res::make(res::LOCAL, p0_pat);
        close(&mut b, cond_n);
        let then_blk = push(&mut b, k::E_BLOCK, 0, 0, if_n);
        let then_st = push(&mut b, k::STMT_EXPR, 0, 0, then_blk);
        let ref_n = push(&mut b, k::E_REF, 0, 0, then_st);
        let x_n = push(&mut b, k::E_PATH, 0, 0, ref_n);
        b.res[x_n as usize] = res::make(res::LOCAL, p1_pat);
        close(&mut b, x_n);
        close(&mut b, ref_n);
        close(&mut b, then_st);
        close(&mut b, then_blk);
        let else_blk = push(&mut b, k::E_BLOCK, 0, 0, if_n);
        let else_st = push(&mut b, k::STMT_EXPR, 0, 0, else_blk);
        let null_call = push(&mut b, k::E_CALL, 0, 0, else_st);
        let null_path = push(&mut b, k::E_PATH, 0, 0, null_call);
        b.res[null_path as usize] = res::make(res::DEF, 1);
        close(&mut b, null_path);
        close(&mut b, null_call);
        close(&mut b, else_st);
        close(&mut b, else_blk);
        close(&mut b, if_n);
        close(&mut b, stmt);
        close(&mut b, blk);
        close(&mut b, fn_n);

        let lang = Lang::new(&f);
        let solver = Solver::new(&w, tcx);
        let mut chk = Chk::new(&f, &w, solver, &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        assert_eq!(typed[0].ty[if_n as usize], ptr_u32, "`if` must coerce to `*const u32`");
        assert_eq!(typed[0].ty[null_call as usize], ptr_u32, "`null()` must infer `*const u32`");
    }
}
