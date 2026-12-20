//! Pending trait obligations (`T: Trait<..>` from the where-clauses of instantiated items).

use crate::cx::Chk;
use crate::fire::Fire;
use concorde_ty::consts::{tk, ty};
use concorde_ty::solve_cpu::{Status, Why};

impl Chk<'_> {
    /// Whether `r` (already resolved) holds an integer or float variable still undecided.
    fn has_class_var_resolved(&self, r: u32) -> bool {
        r & concorde_ty::consts::CONST_TAG == 0
            && self
                .s
                .tcx
                .any_node(r, concorde_ty::consts::tf::HAS_INFER, &|tcx, y| matches!(tcx.as_infer(y), Some((_, 1 | 2))))
    }

    /// Whether one of `ra` (already resolved) still holds an inference variable.
    fn has_open_var_resolved(&self, ra: &[u32]) -> bool {
        ra.iter().any(|&r| {
            r & concorde_ty::consts::CONST_TAG == 0 && self.s.tcx.flags(r) & concorde_ty::consts::tf::HAS_INFER != 0
        })
    }

    /// When `ra[pos]` is an integer or float class variable (`{integer}` / `{float}`), tests every concrete primitive
    /// of that class and returns the unique one for which `trait_def` evaluates to `Status::Ok` (if any).
    fn unique_class_arg(&mut self, bi: usize, trait_def: u32, ra: &[u32], pos: usize, class: u32) -> Option<u32> {
        const INTS: [u32; 12] = [
            ty::INT0,
            ty::UINT0,
            ty::INT0 + 1,
            ty::UINT0 + 1,
            ty::INT0 + 2,
            ty::UINT0 + 2,
            ty::INT0 + 3,
            ty::UINT0 + 3,
            ty::INT0 + 4,
            ty::UINT0 + 4,
            ty::INT0 + 5,
            ty::UINT0 + 5,
        ];
        const FLOATS: [u32; 4] = [ty::FLOAT0, ty::FLOAT0 + 1, ty::FLOAT0 + 2, ty::FLOAT0 + 3];
        let tys: &[u32] = if class == 1 { &INTS } else { &FLOATS };
        let mut ok_ty = 0u32;
        let mut ok_cnt = 0u32;
        let mut a2 = ra.to_vec();
        for &t in tys {
            a2[pos] = t;
            self.use_eval = true;
            let st = self.solve_trait_resolved_ans(bi, trait_def, &a2, false).status;
            self.use_eval = false;
            if st == Status::Ok {
                ok_ty = t;
                ok_cnt += 1;
                if ok_cnt > 1 {
                    return None;
                }
            }
        }
        (ok_cnt == 1).then_some(ok_ty)
    }

    pub fn fire_oblig(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        // A trait alias (`Thin = Pointee<Metadata = ()>`): the solver has no rules for one; not checked.
        if self.w.kind(p.a) == concorde_resolve::consts::dk::TRAIT_ALIAS {
            return Fire::Done;
        }
        let n_args = self.list_ref(p.b).len();
        let arg0 = self.list_ref(p.b)[0];
        // A class variable (`{integer}`) is a good enough self type: only the integer impls can match.
        if self.is_unresolved_var(arg0) {
            return Fire::Wait;
        }
        let mut ra_stack = [0u32; 8];
        let ra_heap: Vec<u32>;
        let mut concrete = true;
        let ra: &[u32] = if n_args <= 8 {
            for j in 0..n_args {
                let t = self.list_ref(p.b)[j];
                let r = if t == concorde_ty::consts::UNSET || t == crate::ast::NONE {
                    concrete = false;
                    t
                } else if self.s.tcx.arg_flags(t) & concorde_ty::consts::tf::HAS_INFER == 0 {
                    t
                } else {
                    let r = self.resolve(t);
                    if self.s.tcx.arg_flags(r) & concorde_ty::consts::tf::HAS_INFER != 0 {
                        concrete = false;
                    }
                    r
                };
                ra_stack[j] = r;
            }
            &ra_stack[..n_args]
        } else {
            let args = self.list(p.b);
            ra_heap = self.resolved(&args);
            concrete = ra_heap.iter().all(|&r| {
                r != concorde_ty::consts::UNSET
                    && r != crate::ast::NONE
                    && self.s.tcx.arg_flags(r) & concorde_ty::consts::tf::HAS_INFER == 0
            });
            &ra_heap
        };
        let is_auto = self.w.flags(p.a) & concorde_ty::solve_cpu::consts::dyf::AUTO != 0;
        let is_fmt = p.c == 1 || self.lang.fmt_traits.contains(&p.a);
        let auto_closure_cand = !self.skip_concrete_obligs
            && is_auto
            && ra.len() == 1
            && ra[0] != 0
            && ra[0] != concorde_ty::consts::UNSET
            && ra[0] & concorde_ty::consts::CONST_TAG == 0
            && ra[0] >= self.ents0;
        let ok_key = if concrete {
            if self.skip_concrete_obligs
                && (ra.is_empty()
                    || !(ra[0] != 0
                        && ra[0] & concorde_ty::consts::CONST_TAG == 0
                        && self.kind(ra[0]) == tk::CLOSURE))
            {
                return Fire::Done;
            }
            if self.is_trivial_copy_clone(p.a, ra) {
                return Fire::Done;
            }
            let k = self.oblig_ok_key(bi, p.a, ra, p.b);
            if !auto_closure_cand && k.is_some_and(|k| self.oblig_ok.contains_key(&k)) {
                return Fire::Done;
            }
            k
        } else {
            None
        };
        if auto_closure_cand {
            let entry = (bi as u32, self.pend_node(i), p.a, ra[0]);
            if !self.auto_obligs.contains(&entry) {
                self.auto_obligs.push(entry);
            }
        }
        let fp = Self::hash_resolved(ra);
        if self.pend[i].seen == fp {
            return Fire::Wait;
        }
        // `{integer}: SliceIndex<..>`: when exactly one integer (float) type satisfies the bound, the variable is that type.
        if !concrete {
            let hs = self.shallow(arg0);
            if self.is_infer(hs)
                && matches!(self.ent(hs)[2], 1 | 2)
                && p.a != self.lang.sized
                && let Some(ok_ty) = self.unique_class_arg(bi, p.a, ra, 0, self.ent(hs)[2])
            {
                self.unify(arg0, ok_ty);
            }
        }
        // A closure meeting an `Fn*` bound: the nested equality of the argument tuple binds the parameter variables.
        let sh = if concrete { ra[0] } else { self.shallow(arg0) };
        // So does a coroutine meeting `Coroutine<R>`: its resume type is `R`.
        let coro_tr = self.w.lang_def[concorde_ty::solve_cpu::consts::lk::COROUTINE as usize - 1];
        let fn_like = [self.lang.fn_, self.lang.fn_mut, self.lang.fn_once, coro_tr].contains(&p.a)
            || self.lang.async_fns.contains(&p.a);
        self.use_eval =
            (fn_like && matches!(self.kind(sh), tk::CLOSURE | tk::FN_DEF)) || is_auto || (concrete && is_fmt);
        self.register_nested = true;
        let ans = self.solve_trait_resolved_ans(bi, p.a, ra, true);
        self.register_nested = false;
        let st = ans.status;
        // A selected impl whose nested obligations decide an integer or float literal's type: rustc registers them
        // (`Result<i64, E>: Product<Result<{integer}, E>>` needs `i64: Product<{integer}>`, which only `i64`
        // satisfies); the evaluation reports what they bound.
        if !concrete && st == Status::Ok && !self.use_eval && ra.iter().any(|&a| self.has_class_var_resolved(a)) {
            self.use_eval = true;
            let _ = self.solve_trait_resolved_ans(bi, p.a, ra, true);
        }
        self.use_eval = false;
        if st == Status::Ok
            && let Some(k) = ok_key
            && !auto_closure_cand
            && !(fn_like && matches!(self.kind(sh), tk::CLOSURE | tk::FN_DEF))
        {
            self.oblig_ok.insert(k, ());
        }
        match st {
            Status::Ambig => {
                // `RangedI8<5, 10>: TryFrom<{integer}>` (deranged): blanket `impl<T, U: Into<T>> TryFrom<U> for T`
                // leaves `{integer}: Into<..>` ambiguous in `CANDEVAL`, preventing `TryFrom<i8>` from deciding
                // `{integer}` before `int_fallback` defaults it to `i32`. When a non-self argument is the sole open
                // integer/float class variable and exactly one concrete primitive satisfies the bound, unify it.
                if !concrete && ra.len() > 1 {
                    for pos in 1..ra.len() {
                        let a = ra[pos];
                        if a == concorde_ty::consts::UNSET || a == crate::ast::NONE || a & concorde_ty::consts::CONST_TAG != 0 {
                            continue;
                        }
                        if self.is_infer(a)
                            && matches!(self.ent(a)[2], 1 | 2)
                            && (0..ra.len()).all(|k| {
                                k == pos
                                    || (ra[k] != concorde_ty::consts::UNSET
                                        && ra[k] != crate::ast::NONE
                                        && self.s.tcx.arg_flags(ra[k]) & concorde_ty::consts::tf::HAS_INFER == 0)
                            })
                            && let Some(ok_ty) = self.unique_class_arg(bi, p.a, ra, pos, self.ent(a)[2])
                        {
                            let raw_arg = self.list_ref(p.b)[pos];
                            self.unify(raw_arg, ok_ty);
                            return Fire::Wait;
                        }
                    }
                }
                self.pend[i].seen = fp;
                Fire::Wait
            }
            // One impl whose parameters only the goal's variables can determine (`&?X: PartialEq<[{integer}; 2]>`
            // selecting `impl PartialEq<[U; N]> for &[T]` while `?X` is an index output still to normalize), or a child
            // normalization/obligation that stalled on an open inference variable: keep the obligation pending until
            // those variables resolve (`collect_errs` still reports `ek::SOLVER` if it remains `Err` at the end).
            Status::Err if matches!(ans.why, Why::Unbound | Why::Child) && self.has_open_var_resolved(ra) => {
                self.pend[i].seen = fp;
                Fire::Wait
            }
            // The solver cannot answer (a gap of its own: the body is not known to be well typed either).
            Status::Err => {
                let node = self.pend_node(i);
                self.type_err(bi, crate::errors::ek::SOLVER, node, p.a, p.b);
                Fire::Done
            }
            // The bound does not hold (rustc: E0277), except for `<Res as Residual<O>>::TryType: FromResidual<Res>`
            // implied by `Residual`'s item bound `type TryType: Try<Output = O, Residual = Self>` + `Try: FromResidual<Self::Residual>`.
            Status::No => {
                if p.a == self.lang.from_residual
                    && self.lang.residual_try_type != crate::ast::NONE
                    && ra.len() == 2
                    && ra[0] != 0
                    && ra[0] & concorde_ty::consts::CONST_TAG == 0
                    && self.kind(ra[0]) == tk::ALIAS_PROJ
                    && self.ent(ra[0])[1] == self.lang.residual_try_type
                    && self.list_ref(self.ent(ra[0])[2]).first().copied() == Some(ra[1])
                {
                    return Fire::Done;
                }
                let node = self.pend_node(i);
                self.type_err(bi, crate::errors::ek::OBLIG, node, p.a, p.b);
                Fire::Done
            }
            _ => Fire::Done,
        }
    }
}
