//! Instantiating items: fresh arguments, signatures, alias normalization into pending projections, obligations.

use crate::cx::{Chk, Pending, pk};
use crate::gpu::prof::{self, sp};
use crate::infer::CLASS_ANY;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{NONE, pk as ppk, tf, tk};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::fold::{Fold, Folder};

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

    /// Fresh arguments for `def`'s generics. Const parameters get the error type (const generics are not inferred
    /// by this prototype; a body that needs one is reported through `const_seen`).
    /// The error const (a tagged list `[ERROR, 0, 0, 0]`), what const parameters are instantiated with.
    /// A const inference variable: `[ck::INFER, v]` over a slot of the variable table that holds the bound const.
    pub fn fresh_const(&mut self) -> u32 {
        let t = self.fresh();
        let v = self.s.tcx.as_infer(t).map_or(0, |x| x.0);
        self.const_vars.push(v);
        concorde_ty::consts::CONST_TAG | self.s.tcx.intern_list(&[concorde_ty::consts::ck::INFER, v, 0, 0])
    }

    pub fn error_const(&mut self) -> u32 {
        concorde_ty::consts::CONST_TAG | self.s.tcx.intern_list(&[concorde_ty::consts::ck::ERROR, 0, 0, 0])
    }

    pub fn fresh_args(&mut self, def: u32) -> Vec<u32> {
        let n = self.w.gen_total[def as usize] as usize;
        (0..n)
            .map(|i| {
                if self.is_const_arg(def, i) {
                    self.const_seen = true;
                    self.fresh_const()
                } else {
                    self.fresh()
                }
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
        let _p = prof::span(sp::NORM_ALIASES);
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
        let args: Vec<u32> = self.list(e[2]);
        let args: Vec<u32> = args.into_iter().map(|a| self.norm_aliases(bi, a)).collect();
        let alias = self.s.tcx.alias(e[1], &args);
        self.push(Pending {
            kind: pk::PROJ,
            body: bi as u32,
            node: NONE,
            a: alias,
            b: term,
            c: 0,
            seen: 0,
            alive: true,
        });
        self.stats.created[pk::PROJ as usize] += 1;
    }

    /// `(inputs, output)` of the fn `def` with `args` substituted and projections normalized.
    pub fn inst_sig(&mut self, bi: usize, def: u32, args: &[u32]) -> Option<(Vec<u32>, u32)> {
        let _p = prof::span(sp::INST_SIG);
        let t = self.w.ty_of[def as usize];
        if t == 0 || self.kind(t) != tk::FN_PTR || self.s.tcx.flags(t) & tf::HAS_UNSUPPORTED != 0 {
            self.unsupported(bi, "fn signature not lowered");
            return None;
        }
        let t = self.s.tcx.subst(t, args);
        let l = self.list(self.ent(t)[1]);
        let n = l.len();
        let ins: Vec<u32> = l[1..n - 1].to_vec().into_iter().map(|x| self.norm_aliases(bi, x)).collect();
        let out = self.norm_aliases(bi, l[n - 1]);
        Some((ins, out))
    }

    /// Queues the obligations of `def` (and its parents) with `args`.
    pub fn register_preds(&mut self, bi: usize, def: u32, args: &[u32]) {
        let _p = prof::span(sp::REG_PREDS);
        let mut d = def;
        let mut hops = 0;
        while d != NONE && hops < 4 {
            let own_args: Vec<u32> = args.to_vec();
            if self.w.kind(d) == dk::TRAIT && d != def {
                // The `Self: Trait<..>` of a trait method.
                let ng = self.w.gen_total[d as usize] as usize;
                if ng <= args.len() && ng > 0 {
                    let l = self.s.tcx.intern_list(&args[..ng]);
                    self.push(Pending {
                        kind: pk::OBLIG,
                        body: bi as u32,
                        node: NONE,
                        a: d,
                        b: l,
                        c: 0,
                        seen: 0,
                        alive: true,
                    });
                    self.stats.created[pk::OBLIG as usize] += 1;
                }
            }
            for pr in self.w.preds_of(d).to_vec() {
                if pr.tags & ppk::TAG_PRED == 0 || pr.neg {
                    continue;
                }
                match pr.kind {
                    ppk::TRAIT if pr.a != 0 => {
                        if self.w.lk(pr.b) == concorde_ty::solve_cpu::consts::lk::SIZED
                            || self.w.lk(pr.b) == concorde_ty::solve_cpu::consts::lk::META_SIZED
                        {
                            continue;
                        }
                        let es = self.list(pr.a);
                        let es: Vec<u32> = es.iter().map(|&e| self.s.tcx.subst(e, &own_args)).collect();
                        let es: Vec<u32> = es.into_iter().map(|e| self.norm_aliases(bi, e)).collect();
                        let l = self.s.tcx.intern_list(&es);
                        self.push(Pending {
                            kind: pk::OBLIG,
                            body: bi as u32,
                            node: NONE,
                            a: pr.b,
                            b: l,
                            c: 0,
                            seen: 0,
                            alive: true,
                        });
                        self.stats.created[pk::OBLIG as usize] += 1;
                    }
                    ppk::PROJ => {
                        let alias = self.s.tcx.subst(pr.a, &own_args);
                        let term = self.s.tcx.subst(pr.b, &own_args);
                        let term = self.norm_aliases(bi, term);
                        self.push_proj(bi, alias, term);
                    }
                    _ => {}
                }
            }
            d = self.w.generics_parent(d);
            hops += 1;
        }
    }
}
