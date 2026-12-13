//! Pending trait obligations (`T: Trait<..>` from the where-clauses of instantiated items).

use crate::cx::Chk;
use crate::fire::Fire;
use concorde_ty::consts::{tk, ty};
use concorde_ty::print::Printer;
use concorde_ty::solve_cpu::{Status, Why};

impl Chk<'_> {
    /// Whether `t` (resolved) holds an integer or float variable still undecided.
    fn has_class_var(&mut self, t: u32) -> bool {
        let r = self.resolve(t);
        r & concorde_ty::consts::CONST_TAG == 0
            && self
                .s
                .tcx
                .any_node(r, concorde_ty::consts::tf::HAS_INFER, &|tcx, y| matches!(tcx.as_infer(y), Some((_, 1 | 2))))
    }

    /// Whether one of `args` (resolved) still holds an inference variable.
    fn has_open_var(&mut self, args: &[u32]) -> bool {
        args.iter().any(|&a| {
            let r = self.resolve(a);
            r & concorde_ty::consts::CONST_TAG == 0 && self.s.tcx.flags(r) & concorde_ty::consts::tf::HAS_INFER != 0
        })
    }

    pub fn fire_oblig(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let args = self.list(p.b);
        // A trait alias (`Thin = Pointee<Metadata = ()>`): the solver has no rules for one; not checked.
        if self.w.kind(p.a) == concorde_resolve::consts::dk::TRAIT_ALIAS {
            return Fire::Done;
        }
        // A class variable (`{integer}`) is a good enough self type: only the integer impls can match.
        if self.is_unresolved_var(args[0]) {
            return Fire::Wait;
        }
        // The resolved arguments are those the solver gets below (nothing in between binds a variable).
        let ra = self.resolved(&args);
        let fp = Self::hash_resolved(&ra);
        if self.pend[i].seen == fp {
            return Fire::Wait;
        }
        if crate::dbg::on(crate::dbg::OBL) {
            let rs: Vec<u32> = args.iter().map(|&a| self.resolve(a)).collect();
            let pr = Printer::new(self.s.tcx.view(), self.f);
            let t: Vec<String> = rs.iter().map(|&a| pr.ty(a)).collect();
            let owner = &self.f.paths[self.bi[bi].def as usize];
            eprintln!("oblig {} {:?} phase {} :: {owner}", self.f.paths[p.a as usize], t, self.phase);
        }
        // `{integer}: SliceIndex<..>`: when exactly one integer (float) type satisfies the bound, the variable is that type.
        let hs = self.shallow(args[0]);
        if self.is_infer(hs) && matches!(self.ent(hs)[2], 1 | 2) && p.a != self.lang.sized {
            let tys: Vec<u32> = if self.ent(hs)[2] == 1 {
                (0..6).flat_map(|k| [ty::INT0 + k, ty::UINT0 + k]).collect()
            } else {
                (0..4).map(|k| ty::FLOAT0 + k).collect()
            };
            let mut ok = vec![];
            for t in tys {
                let mut a2 = args.clone();
                a2[0] = t;
                self.use_eval = true;
                let st = self.solve_trait(bi, p.a, &a2, false);
                self.use_eval = false;
                if st == Status::Ok {
                    ok.push(t);
                }
            }
            if ok.len() == 1 {
                self.unify(args[0], ok[0]);
            }
        }
        // A closure meeting an `Fn*` bound: the nested equality of the argument tuple binds the parameter variables.
        let sh = self.shallow(args[0]);
        // So does a coroutine meeting `Coroutine<R>`: its resume type is `R`.
        let coro_tr = self.w.lang_def[concorde_ty::solve_cpu::consts::lk::COROUTINE as usize - 1];
        let fn_like = [self.lang.fn_, self.lang.fn_mut, self.lang.fn_once, coro_tr].contains(&p.a)
            || self.lang.async_fns.contains(&p.a);
        self.use_eval = fn_like && matches!(self.kind(sh), tk::CLOSURE | tk::FN_DEF);
        self.register_nested = true;
        let ans = self.solve_trait_ans(bi, p.a, &args, true);
        self.register_nested = false;
        let st = ans.status;
        // A selected impl whose nested obligations decide an integer or float literal's type: rustc registers them
        // (`Result<i64, E>: Product<Result<{integer}, E>>` needs `i64: Product<{integer}>`, which only `i64`
        // satisfies); the evaluation reports what they bound.
        if st == Status::Ok && !self.use_eval && args.iter().any(|&a| self.has_class_var(a)) {
            self.use_eval = true;
            let _ = self.solve_trait(bi, p.a, &args, true);
        }
        self.use_eval = false;
        if crate::dbg::on(crate::dbg::OBL) {
            eprintln!("  -> {st:?} ({:?})", ans.why);
        }
        match st {
            Status::Ambig => {
                self.pend[i].seen = fp;
                Fire::Wait
            }
            // One impl whose parameters only the goal's variables can determine (`&?X: PartialEq<[{integer}; 2]>`
            // selecting `impl PartialEq<[U; N]> for &[T]` while `?X` is an index output still to normalize): rustc
            // keeps the obligation pending, and its nested `T: PartialEq<U>` decides the literal once `?X` is known.
            // It used to be dropped, and the literal fell back to `i32`.
            Status::Err if ans.why == Why::Unbound && self.has_open_var(&args) => {
                self.pend[i].seen = fp;
                Fire::Wait
            }
            // The solver cannot answer (a gap of its own: the body is not known to be well typed either).
            Status::Err => {
                let node = self.pend_node(i);
                self.type_err(bi, crate::errors::ek::SOLVER, node, p.a, p.b);
                Fire::Done
            }
            // The bound does not hold (rustc: E0277). Off by default (`CONCORDE_STRICT_ALL=1`): the solver also says
            // `No` for bounds that hold (`i32: MetaSized`, `String: Default`, `Chars: DoubleEndedIterator` in m4
            // programs that run right; docs/TYPES.md, rule 254).
            Status::No => {
                let node = self.pend_node(i);
                self.type_err_off(bi, crate::errors::ek::OBLIG, node, p.a, p.b);
                Fire::Done
            }
            _ => Fire::Done,
        }
    }
}
