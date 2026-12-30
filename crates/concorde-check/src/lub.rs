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
        let open_pointee = |c: &mut Self, s: u32| -> Option<u32> {
            if c.is_unresolved_var(s) {
                return Some(s);
            }
            // A reference whose pointee is still unknown (`&s()` before the call is typed) may deref-coerce.
            if matches!(c.kind(s), tk::REF | tk::REF_MUT) {
                let pt = c.shallow(c.ent(s)[1]);
                if c.is_unresolved_var(pt) {
                    return Some(pt);
                }
            }
            // A `CoerceUnsized` smart pointer (`Box<?T>` from `Box::new([])` or `Box::new(x)`) whose pointee is still
            // unknown may unsize to `Box<[U]>` or `Box<dyn Tr>` once its argument is typed.
            if c.kind(s) == tk::ADT {
                let def = c.ent(s)[1];
                if def == c.lang.boxed || c.adt_coerces(def) {
                    let first = c.list_ref(c.ent(s)[2]).first().copied();
                    if let Some(a0) = first {
                        let sa = c.shallow(a0);
                        if c.is_unresolved_var(sa) {
                            return Some(sa);
                        }
                    }
                }
            }
            None
        };
        let body = self.pend[i].body;
        let collect_srcs = |c: &mut Self| -> (Vec<u32>, Vec<u32>) {
            let srcs: Vec<u32> = c
                .arm_sources(i)
                .into_iter()
                .filter(|&s| c.kind(s) != tk::NEVER && !c.is_diverging_var(body, s))
                .collect();
            let mut open = Vec::new();
            for &s in &srcs {
                if let Some(v) = open_pointee(c, s) {
                    open.push(v);
                }
            }
            (srcs, open)
        };
        let (mut srcs, mut open_vars) = collect_srcs(self);
        if srcs.is_empty() {
            return Many::Open;
        }
        // Drain this body's queued equalities before treating an arm as still open (e.g. an earlier
        // `cm::ASSIGN` or inner `match` arm that fired earlier in the same round: `demand.rs:606`, `cmse.rs:22`).
        if !open_vars.is_empty() {
            self.inf.drain_own(&mut self.s.tcx);
            (srcs, open_vars) = collect_srcs(self);
            if srcs.is_empty() {
                return Many::Open;
            }
        }
        if !open_vars.is_empty() {
            if self.phase == 0 || self.pat_hold {
                return Many::Wait;
            }
            // Only wait in phase 1 when a direct producer targets one of this merge's open arm variables
            // (never on unrelated body items, which would deadlock `let x = if c { ... } else { ... }; x.m()`).
            if self.phase == 1 {
                let p = self.pend[i];
                let to = self.shallow(p.b);
                let direct_producer = self.has_live_pend(p.body, |c, j, q| {
                    j != i
                        && ((q.kind == pk::COERCE && {
                            let qb = c.shallow(q.b);
                            qb != to && open_vars.contains(&qb)
                        }) || (matches!(q.kind, pk::FIELD | pk::METHOD | pk::CALL | pk::INDEX)
                            && q.node != crate::ast::NONE
                            && open_vars.contains(&c.shallow(c.ty[q.node as usize])))
                            || (q.kind == pk::PROJ && open_vars.contains(&c.shallow(q.b))))
                });
                if direct_producer {
                    return Many::Wait;
                }
            }
            // Merge the known arms if at least two are resolved so an arbitrary single arm (e.g. `&&T`) does not
            // stamp the merge target ahead of a coercing peer (`&T`).
            srcs.retain(|&s| open_pointee(self, s).is_none());
            if srcs.len() < 2 {
                return Many::Open;
            }
        }
        // Fn items, fn pointers and closures without captures: `arm_lub` (a fn pointer, or nothing when all alike).
        if srcs.iter().all(|&s| matches!(self.kind(s), tk::FN_DEF | tk::FN_PTR | tk::CLOSURE)) {
            return self.arm_lub(i).map_or(Many::Open, Many::Ty);
        }
        let bi = self.pend[i].body as usize;
        if let Some(e) = self.expected_of(i) {
            let mut last_ok = 0u32;
            if srcs.iter().all(|&s| {
                if s == e || s == last_ok {
                    return true;
                }
                let ok = self.coerces_to(bi, s, e);
                if ok {
                    last_ok = s;
                }
                ok
            }) {
                return Many::Ty(e);
            }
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
        let mut checked = [0u32; 8];
        let mut n_checked = 0usize;
        for k in 1..srcs.len() {
            let t = srcs[k];
            if t == m || checked[..n_checked].contains(&t) {
                continue;
            }
            if self.coerces_to(bi, t, m) {
                if n_checked < checked.len() {
                    checked[n_checked] = t;
                    n_checked += 1;
                }
                continue;
            }
            if srcs[..k].iter().all(|&s| s == t || self.coerces_to(bi, s, t)) {
                m = t;
                n_checked = 0;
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

    /// Whether shallow-resolved type `s` is an unresolved diverging type variable (`self.diverging`) with no live
    /// non-diverging coercion still targeting it (an inner `match` with one `return` arm and one pending value arm
    /// like `cmse.rs:22` is not diverging).
    fn is_diverging_var(&mut self, body: u32, s: u32) -> bool {
        if !self.is_unresolved_var(s) {
            return false;
        }
        let in_div = (0..self.diverging.len()).any(|k| {
            let v = self.diverging[k].0;
            self.shallow(v) == s
        });
        if !in_div {
            return false;
        }
        !self.has_live_pend(body, |c, _, q| {
            if q.kind != pk::COERCE || c.shallow(q.b) != s {
                return false;
            }
            let sa = c.shallow(q.a);
            c.kind(sa) != tk::NEVER
        })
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
    pub(crate) fn coerces_to(&mut self, bi: usize, a: u32, b: u32) -> bool {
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
                        (self.kind(y) == tk::DYN && self.kind(x) != tk::DYN)
                            || (self.kind(x) == tk::ARRAY
                                && self.kind(y) == tk::SLICE
                                && self.fits(self.ent(x)[1], self.ent(y)[1], 0))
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
        match ea[0] {
            tk::REF | tk::REF_MUT | tk::SLICE | tk::PTR_CONST | tk::PTR_MUT => self.fits(ea[1], eb[1], depth + 1),
            tk::ARRAY => {
                self.fits(ea[1], eb[1], depth + 1) && self.fits(ea[2] | CONST_TAG, eb[2] | CONST_TAG, depth + 1)
            }
            tk::TUPLE | tk::ADT | tk::FN_DEF | tk::CLOSURE | tk::ALIAS_OPAQUE | tk::ALIAS_INHERENT | tk::ALIAS_FREE => {
                let idx = if ea[0] == tk::TUPLE { 1 } else { 2 };
                let (la, lb) = (ea[idx], eb[idx]);
                let n = self.s.tcx.list(la).len();
                if n != self.s.tcx.list(lb).len() {
                    return false;
                }
                for k in 0..n {
                    let (x, y) = (self.s.tcx.list(la)[k], self.s.tcx.list(lb)[k]);
                    if !self.fits(x, y, depth + 1) {
                        return false;
                    }
                }
                true
            }
            tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::STR | tk::NEVER | tk::PARAM | tk::FOREIGN => {
                true
            }
            _ => {
                let (mut ka, mut kb) = (vec![], vec![]);
                self.s.tcx.kids(a, &mut ka);
                self.s.tcx.kids(b, &mut kb);
                ka.len() == kb.len() && ka.iter().zip(&kb).all(|(&x, &y)| self.fits(x, y, depth + 1))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::ast::{NONE, k};
    use crate::cx::{Chk, Lang};
    use crate::exec::Verdict;
    use crate::test_util::{Ast, base_tcx, def, empty_facts, empty_world, fn_sig};
    use concorde_resolve::consts::dk;
    use concorde_ty::consts::{tk, ty};
    use concorde_ty::solve_cpu::Solver;

    #[test]
    fn if_arms_ref_and_null_ptr_coerce_to_const_ptr() {
        let mut tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        let ptr_u32 = tcx.mk(tk::PTR_CONST, u32_ty, 0);
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let ptr_t = tcx.mk(tk::PTR_CONST, p0, 0);
        let (null_sig, test_sig) = (fn_sig(&mut tcx, &[], ptr_t), fn_sig(&mut tcx, &[ty::BOOL, u32_ty], ty::UNIT));
        tcx.freeze();

        let mut w = empty_world(3);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 0), def(dk::FN, 0, 1)];
        (w.gen_total[1], w.gen_own[1], w.ty_of[1], w.ty_of[2]) = (1, 1, null_sig, test_sig);
        let mut f = empty_facts(&w);
        f.syms = vec!["null".into(), "test".into()];

        let (mut if_n, mut null_call) = (0, 0);
        let b = Ast::fn_body(2, 1, 2, |a, blk, p| {
            a.wrap(k::STMT_SEMI, 0, 0, blk, |a, st| {
                if_n = a.wrap(k::E_IF, k::F_HAS_ELSE, 0, st, |a, ef| {
                    a.local(ef, p[0]);
                    a.wrap(k::E_BLOCK, 0, 0, ef, |a, tb| {
                        a.wrap(k::STMT_EXPR, 0, 0, tb, |a, s| {
                            a.wrap(k::E_REF, 0, 0, s, |a, r| { a.local(r, p[1]); });
                        });
                    });
                    a.wrap(k::E_BLOCK, 0, 0, ef, |a, eb| {
                        a.wrap(k::STMT_EXPR, 0, 0, eb, |a, s| {
                            null_call = a.wrap(k::E_CALL, 0, 0, s, |a, c| { a.def_path(c, 1); c });
                        });
                    });
                    ef
                });
            });
        });

        let lang = Lang::new(&f);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        assert_eq!(typed[0].ty[if_n as usize], ptr_u32);
        assert_eq!(typed[0].ty[null_call as usize], ptr_u32);
    }

    /// Regression for `#[instrument(ret)]` (`variance/mod.rs:101`, `ast_lowering/src/lib.rs:1119,2522`):
    /// a closure with an early `return f` (`&[u32]`) and a tail expression returning `&mut [u32]` must merge both
    /// `cm::EXPECT` return coercions via `coerce_many` to `&[u32]`.
    #[test]
    fn closure_return_and_tail_merge_ref_and_mut_ref() {
        let mut tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        let sl = tcx.mk(tk::SLICE, u32_ty, 0);
        let ref_sl = tcx.mk(tk::REF, sl, 0);
        let mut_sl = tcx.mk(tk::REF_MUT, sl, 0);
        let test_sig = fn_sig(&mut tcx, &[ty::BOOL, ref_sl, mut_sl], ref_sl);
        tcx.freeze();

        let mut w = empty_world(2);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 0)];
        w.ty_of[1] = test_sig;
        let mut f = empty_facts(&w);
        for name in ["m", "m::test"] {
            f.paths.push_child(NONE, name);
        }

        // fn test(c: bool, r: &[u32], m: &mut [u32]) -> &[u32] {
        //     let cl = || { if c { return r; } m };
        //     r
        // }
        let b = Ast::fn_body(1, 0, 3, |a, blk, p| {
            a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, sl| {
                a.node(k::PAT_IDENT, 0, 0, sl);
                a.wrap(k::E_CLOSURE, 0, 0, sl, |a, cl| {
                    a.wrap(k::E_BLOCK, 0, 0, cl, |a, cb| {
                        a.wrap(k::STMT_SEMI, 0, 0, cb, |a, st| {
                            a.wrap(k::E_IF, 0, 0, st, |a, ef| {
                                a.local(ef, p[0]);
                                a.wrap(k::E_BLOCK, 0, 0, ef, |a, tb| {
                                    a.wrap(k::STMT_SEMI, 0, 0, tb, |a, rs| {
                                        a.wrap(k::E_RETURN, 0, 0, rs, |a, rt| {
                                            a.local(rt, p[1]);
                                        });
                                    });
                                });
                            });
                        });
                        a.wrap(k::STMT_EXPR, 0, 0, cb, |a, ts| {
                            a.local(ts, p[2]);
                        });
                    });
                });
            });
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, s| {
                a.local(s, p[1]);
            });
        });

        let lang = Lang::new(&f);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (_, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean], "closure return `&[u32]` + tail `&mut [u32]` must LUB to `&[u32]`");
    }

    /// Regression for `demand.rs:606` & `cmse.rs:22`:
    /// `let p; p = r; let q = if c { rr } else { p };` where `rr: &&u32` and `r: &u32` must drain queued
    /// equalities from `cm::ASSIGN` before `coerce_many` merges arms, picking `&u32` instead of `&&u32`.
    #[test]
    fn if_arms_merge_ref_ref_and_deferred_assign_ref() {
        let mut tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        let ref_u32 = tcx.mk(tk::REF, u32_ty, 0);
        let ref_ref_u32 = tcx.mk(tk::REF, ref_u32, 0);
        let test_sig = fn_sig(&mut tcx, &[ty::BOOL, ref_u32, ref_ref_u32], ref_u32);
        tcx.freeze();

        let mut w = empty_world(2);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 0)];
        w.ty_of[1] = test_sig;
        let mut f = empty_facts(&w);
        for name in ["m", "m::test"] {
            f.paths.push_child(NONE, name);
        }

        let mut if_n = 0u32;
        let b = Ast::fn_body(1, 0, 3, |a, blk, p| {
            let mut pat_p = 0u32;
            a.wrap(k::STMT_LET, 0, 0, blk, |a, sl| {
                pat_p = a.node(k::PAT_IDENT, 0, 0, sl);
            });
            a.wrap(k::STMT_SEMI, 0, 0, blk, |a, st| {
                a.wrap(k::E_ASSIGN, 0, 0, st, |a, asgn| {
                    a.local(asgn, pat_p);
                    a.local(asgn, p[1]);
                });
            });
            a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, sl| {
                let pat_q = a.node(k::PAT_IDENT, 0, 0, sl);
                if_n = a.wrap(k::E_IF, k::F_HAS_ELSE, 0, sl, |a, ef| {
                    a.local(ef, p[0]);
                    a.wrap(k::E_BLOCK, 0, 0, ef, |a, tb| {
                        a.wrap(k::STMT_EXPR, 0, 0, tb, |a, s| {
                            a.local(s, p[2]);
                        });
                    });
                    a.wrap(k::E_BLOCK, 0, 0, ef, |a, eb| {
                        a.wrap(k::STMT_EXPR, 0, 0, eb, |a, s| {
                            a.local(s, pat_p);
                        });
                    });
                    ef
                });
                let _ = pat_q;
            });
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, s| {
                a.local(s, p[1]);
            });
        });

        let lang = Lang::new(&f);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean], "deferred assign `&u32` + arm `&&u32` must merge to `&u32`");
        assert_eq!(typed[0].ty[if_n as usize], ref_u32);
    }

    /// Regression for `rustc_hir_analysis/src/hir_ty_lowering/cmse.rs:22`:
    /// an inner `if`/`match` with one diverging `return` arm and one pending `&u32` arm must not be filtered out as
    /// `is_diverging_var` by an outer `coerce_many` whose other arm is `&&u32`.
    #[test]
    fn outer_if_waits_for_inner_if_with_diverging_and_value_arm() {
        let mut tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        let ref_u32 = tcx.mk(tk::REF, u32_ty, 0);
        let ref_ref_u32 = tcx.mk(tk::REF, ref_u32, 0);
        let test_sig = fn_sig(&mut tcx, &[ty::BOOL, ty::BOOL, ref_u32, ref_ref_u32], ref_u32);
        tcx.freeze();

        let mut w = empty_world(2);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 0)];
        w.ty_of[1] = test_sig;
        let mut f = empty_facts(&w);
        for name in ["m", "m::test"] {
            f.paths.push_child(NONE, name);
        }

        // fn test(c1: bool, c2: bool, r: &u32, rr: &&u32) -> &u32 {
        //     let p; p = r;
        //     let q = if c1 { if c2 { return r; } else { p } } else { rr };
        //     q
        // }
        let mut outer_if = 0u32;
        let b = Ast::fn_body(1, 0, 4, |a, blk, p| {
            let mut pat_p = 0u32;
            a.wrap(k::STMT_LET, 0, 0, blk, |a, sl| {
                pat_p = a.node(k::PAT_IDENT, 0, 0, sl);
            });
            a.wrap(k::STMT_SEMI, 0, 0, blk, |a, st| {
                a.wrap(k::E_ASSIGN, 0, 0, st, |a, asgn| {
                    a.local(asgn, pat_p);
                    a.local(asgn, p[2]);
                });
            });
            let mut pat_q = 0u32;
            a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, sl| {
                pat_q = a.node(k::PAT_IDENT, 0, 0, sl);
                outer_if = a.wrap(k::E_IF, k::F_HAS_ELSE, 0, sl, |a, ef| {
                    a.local(ef, p[0]);
                    a.wrap(k::E_BLOCK, 0, 0, ef, |a, tb| {
                        a.wrap(k::STMT_EXPR, 0, 0, tb, |a, s| {
                            a.wrap(k::E_IF, k::F_HAS_ELSE, 0, s, |a, inner| {
                                a.local(inner, p[1]);
                                a.wrap(k::E_BLOCK, 0, 0, inner, |a, ib1| {
                                    a.wrap(k::STMT_SEMI, 0, 0, ib1, |a, rs| {
                                        a.wrap(k::E_RETURN, 0, 0, rs, |a, rt| {
                                            a.local(rt, p[2]);
                                        });
                                    });
                                });
                                a.wrap(k::E_BLOCK, 0, 0, inner, |a, ib2| {
                                    a.wrap(k::STMT_EXPR, 0, 0, ib2, |a, es| {
                                        a.local(es, pat_p);
                                    });
                                });
                            });
                        });
                    });
                    a.wrap(k::E_BLOCK, 0, 0, ef, |a, eb| {
                        a.wrap(k::STMT_EXPR, 0, 0, eb, |a, s| {
                            a.local(s, p[3]);
                        });
                    });
                    ef
                });
            });
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, s| {
                a.local(s, pat_q);
            });
        });

        let lang = Lang::new(&f);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean], "outer `if` must not drop non-diverging inner `if`: {:?}", verdicts[0]);
        assert_eq!(typed[0].ty[outer_if as usize], ref_u32);
    }

    /// Regression for `async_io::driver::block_on` (`makima` Wave 52I):
    /// `let tmp_a; let tmp_b; let (x, y) = if c { tmp_a = bx; &*tmp_a } else { tmp_b = tup; &tmp_b };` —
    /// `PAT_TUPLE` must wait while the `if`'s `cm::ARM` coercions are still live instead of defaulting `?IF` to a
    /// by-value tuple `(_, _)` before `&*tmp_a` / `&tmp_b` merge to `&(u32, bool)`.
    #[test]
    fn tuple_pat_waits_for_if_arms_ref_of_deferred_assign() {
        let mut tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        let tup = tcx.tuple(&[u32_ty, ty::BOOL]);
        let box_tup = tcx.adt(1, &[tup]);
        let ref_u32 = tcx.mk(tk::REF, u32_ty, 0);
        let ref_bool = tcx.mk(tk::REF, ty::BOOL, 0);
        let test_sig = fn_sig(&mut tcx, &[ty::BOOL, box_tup, tup], ref_u32);
        tcx.freeze();

        // Defs: 0=mod, 1=Box<T>, 2=fn test(c: bool, bx: Box<(u32, bool)>, t: (u32, bool)) -> &u32
        let mut w = empty_world(3);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::STRUCT, 0, 0), def(dk::FN, 0, 0)];
        (w.gen_total[1], w.gen_own[1]) = (1, 1);
        w.ty_of[2] = test_sig;
        let mut f = empty_facts(&w);
        for name in ["m", "m::Box", "m::test"] {
            f.paths.push_child(NONE, name);
        }

        let (mut pat_x, mut pat_y) = (0u32, 0u32);
        let b = Ast::fn_body(2, 0, 3, |a, blk, p| {
            let mut tmp_a = 0u32;
            let mut tmp_b = 0u32;
            a.wrap(k::STMT_LET, 0, 0, blk, |a, sl| {
                tmp_a = a.node(k::PAT_IDENT, 0, 0, sl);
            });
            a.wrap(k::STMT_LET, 0, 0, blk, |a, sl| {
                tmp_b = a.node(k::PAT_IDENT, 0, 0, sl);
            });
            a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, sl| {
                a.wrap(k::PAT_TUPLE, 0, 0, sl, |a, pt| {
                    pat_x = a.node(k::PAT_IDENT, 0, 0, pt);
                    pat_y = a.node(k::PAT_IDENT, 0, 0, pt);
                });
                a.wrap(k::E_IF, k::F_HAS_ELSE, 0, sl, |a, ef| {
                    a.local(ef, p[0]);
                    a.wrap(k::E_BLOCK, 0, 0, ef, |a, tb| {
                        a.wrap(k::STMT_SEMI, 0, 0, tb, |a, st| {
                            a.wrap(k::E_ASSIGN, 0, 0, st, |a, asgn| {
                                a.local(asgn, tmp_a);
                                a.local(asgn, p[1]);
                            });
                        });
                        a.wrap(k::STMT_EXPR, 0, 0, tb, |a, s| {
                            a.wrap(k::E_REF, 0, 0, s, |a, rf| {
                                a.wrap(k::E_UNARY, k::U_DEREF, 0, rf, |a, dr| {
                                    a.local(dr, tmp_a);
                                });
                            });
                        });
                    });
                    a.wrap(k::E_BLOCK, 0, 0, ef, |a, eb| {
                        a.wrap(k::STMT_SEMI, 0, 0, eb, |a, st| {
                            a.wrap(k::E_ASSIGN, 0, 0, st, |a, asgn| {
                                a.local(asgn, tmp_b);
                                a.local(asgn, p[2]);
                            });
                        });
                        a.wrap(k::STMT_EXPR, 0, 0, eb, |a, s| {
                            a.wrap(k::E_REF, 0, 0, s, |a, rf| {
                                a.local(rf, tmp_b);
                            });
                        });
                    });
                });
            });
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, s| {
                a.local(s, pat_x);
            });
        });

        let mut lang = Lang::new(&f);
        lang.boxed = 1;
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean], "tuple pattern must peel `&` after if arms merge: {:?}", verdicts[0]);
        assert_eq!(typed[0].ty[pat_x as usize], ref_u32);
        assert_eq!(typed[0].ty[pat_y as usize], ref_bool);
    }

    #[test]
    fn wave136_giant_128_arm_match_merges_with_deferred_arm_and_dedup() {
        let mut tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        let ref_u32 = tcx.mk(tk::REF, u32_ty, 0);
        let ref_ref_u32 = tcx.mk(tk::REF, ref_u32, 0);
        let test_sig = fn_sig(&mut tcx, &[u32_ty, ref_u32, ref_ref_u32], ref_u32);
        tcx.freeze();

        let mut w = empty_world(2);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 0)];
        w.ty_of[1] = test_sig;
        let mut f = empty_facts(&w);
        for name in ["m", "m::big_match"] {
            f.paths.push_child(NONE, name);
        }

        // fn big_match(tag: u32, r: &u32, rr: &&u32) -> &u32 {
        //     let late; late = r;
        //     let out = match tag { 0..=126 => rr, _ => late };
        //     out
        // }
        let mut match_n = 0u32;
        let b = Ast::fn_body(1, 0, 3, |a, blk, p| {
            let mut pat_late = 0u32;
            a.wrap(k::STMT_LET, 0, 0, blk, |a, sl| {
                pat_late = a.node(k::PAT_IDENT, 0, 0, sl);
            });
            a.wrap(k::STMT_SEMI, 0, 0, blk, |a, st| {
                a.wrap(k::E_ASSIGN, 0, 0, st, |a, asgn| {
                    a.local(asgn, pat_late);
                    a.local(asgn, p[1]);
                });
            });
            let mut pat_out = 0u32;
            a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, sl| {
                pat_out = a.node(k::PAT_IDENT, 0, 0, sl);
                match_n = a.wrap(k::E_MATCH, 0, 0, sl, |a, m| {
                    a.local(m, p[0]);
                    for _ in 0..127 {
                        a.wrap(k::ARM, 0, 0, m, |a, arm| {
                            a.node(k::PAT_WILD, 0, 0, arm);
                            a.local(arm, p[2]);
                        });
                    }
                    a.wrap(k::ARM, 0, 0, m, |a, arm| {
                        a.node(k::PAT_WILD, 0, 0, arm);
                        a.local(arm, pat_late);
                    });
                    m
                });
            });
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, s| {
                a.local(s, pat_out);
            });
        });

        let lang = Lang::new(&f);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean], "128-arm match must merge cleanly: {:?}", verdicts[0]);
        assert_eq!(typed[0].ty[match_n as usize], ref_u32);
    }
}
