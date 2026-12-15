//! Fields, indexing, dereference, operators.

use crate::ast::k;
use crate::cx::{Adj, Chk, pk};
use crate::fire::Fire;
use concorde_ty::consts::{NONE, tk, ty};
use concorde_ty::solve_cpu::Status;

impl Chk<'_> {
    fn scalar_kind(&mut self, t: u32) -> Option<u8> {
        // 1 integral, 2 floating, 3 bool, 4 char, 5 pointer
        let s = self.shallow(t);
        let e = self.ent(s);
        match e[0] {
            tk::INT | tk::UINT => Some(1),
            tk::FLOAT => Some(2),
            tk::BOOL => Some(3),
            tk::CHAR => Some(4),
            tk::PTR_CONST | tk::PTR_MUT => Some(5),
            tk::INFER => match e[2] {
                1 => Some(1),
                2 => Some(2),
                _ => None,
            },
            _ => None,
        }
    }

    pub fn fire_field(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let n = p.node - base;
        let bse = b.first_kid(n).unwrap();
        let bt = self.ty[(base + bse) as usize];
        let h = self.shallow(bt);
        if self.is_infer(h) {
            if self.phase < 2 {
                return Fire::Wait;
            }
            self.unsupported(bi, "field of unknown type");
            return Fire::Done;
        }
        let rr = self.resolve(bt);
        let tuple = p.kind == pk::TUPLE_FIELD;
        let idx = b.litval[n as usize] as usize;
        let name = b.payload[n as usize];
        // Walk autoderef lazily step-by-step (matching `autoderef`'s 11-step bound) so a field found at step 0 or
        // after a builtin `&T`/`&mut T` deref never allocates a `Vec` or probes `Deref::Target` on the owning struct.
        let mut cur = rr;
        let mut ov_mask = 0u16;
        for si in 0..=10usize {
            let s = self.shallow(cur);
            let e = self.ent(s);
            let ft = match e[0] {
                tk::TUPLE if tuple => self.list_ref(e[1]).get(idx).copied(),
                tk::ADT => {
                    let fields: &[u32] = self.f.fields.get(&e[1]).map_or(&[], Vec::as_slice);
                    // `.0` names a field of a tuple struct only; a field not visible here is skipped, and the
                    // autoderef goes on (`boxed.0` on a `Box<Tuple>` is the tuple's, not the box's private field).
                    let fd = if tuple {
                        if self.f.ctor.get(e[1] as usize) == Some(&1) { fields.get(idx).copied() } else { None }
                    } else {
                        fields.iter().copied().find(|&f| self.w.defs[f as usize].name == name)
                    };
                    let fd = fd.filter(|&f| self.field_visible(bi, f));
                    fd.map(|f| {
                        let raw = self.w.ty_of[f as usize];
                        let t = if self.s.tcx.arg_flags(raw) & concorde_ty::consts::tf::HAS_PARAM == 0 {
                            raw
                        } else {
                            let mut a_stack = [0u32; 8];
                            let a_heap: Vec<u32>;
                            let args: &[u32] = {
                                let s = self.list_ref(e[2]);
                                if s.len() <= 8 {
                                    a_stack[..s.len()].copy_from_slice(s);
                                    &a_stack[..s.len()]
                                } else {
                                    a_heap = s.to_vec();
                                    &a_heap
                                }
                            };
                            self.s.tcx.subst(raw, args)
                        };
                        // A field type without inference variables is normalized now: a projection that stays rigid
                        // (`ArrayVec<S::Stack>` with `S: UnwindContextStorage<T>`, gimli's `UnwindContext`) is the
                        // field's type itself, not a variable bound to it a round later, after an index or a method
                        // on it had typed `<?X as ArrayLike>::Item` and kept it unnormalized.
                        if self.s.tcx.arg_flags(t) & concorde_ty::consts::tf::HAS_INFER == 0 {
                            self.norm_now(bi, t)
                        } else {
                            self.norm_aliases(bi, t)
                        }
                    })
                }
                _ => None,
            };
            if let Some(ft) = ft {
                for k in 1..=si {
                    self.record_adj(base + bse, Adj::Deref { overloaded: (ov_mask & (1u16 << k)) != 0 });
                }
                let t = self.ty[p.node as usize];
                self.unify(t, ft);
                return Fire::Done;
            }
            if si == 10 || self.is_infer(s) {
                break;
            }
            match self.deref_step(bi, s) {
                Some((next, ov)) => {
                    if ov {
                        ov_mask |= 1u16 << (si + 1);
                    }
                    cur = self.resolve(next);
                }
                None => break,
            }
        }
        if self.phase >= 2 {
            self.unsupported(bi, "field not found");
            return Fire::Done;
        }
        Fire::Wait
    }

    /// Is the field def `f` visible in body `bi` (its module restriction is an ancestor of the body's def)?
    pub fn field_visible(&self, bi: usize, f: u32) -> bool {
        let Some(&m) = self.f.field_vis.get(&f) else { return true };
        let mut d = self.bi[bi].def;
        for _ in 0..256 {
            if d == m {
                return true;
            }
            match self.f.parents.get(d as usize) {
                Some(&p) if p != NONE => d = p,
                _ => return false,
            }
        }
        false
    }

    pub fn fire_index(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let n = p.node - base;
        let kids = b.kid_list(n);
        let (bt, it) = (self.ty[(base + kids[0]) as usize], self.ty[(base + kids[1]) as usize]);
        let h = self.shallow(bt);
        if self.is_infer(h) && self.phase < 2 {
            return Fire::Wait;
        }
        let rr = self.resolve(bt);
        let is = self.shallow(it);
        let idx_class_int = self.is_infer(is) && self.ent(is)[2] == 1;
        let (steps, stuck) = self.autoderef(bi, rr);
        // `&_`: the autoderef chain ends in an unknown type (a projection still to normalize): decide later, as
        // rustc's `structurally_resolve_type` on the base would have resolved it by now.
        if stuck && self.phase == 0 {
            return Fire::Wait;
        }
        let t = self.ty[p.node as usize];
        for (si, &(s, _)) in steps.iter().enumerate() {
            let s = self.shallow(s);
            let ek = self.kind(s);
            let iskind = self.kind(is);
            let usize_like = matches!(iskind, tk::UINT) || idx_class_int;
            if matches!(ek, tk::ARRAY | tk::SLICE) && usize_like {
                self.unify(it, Self::usize_ty());
                let e = self.ent(s)[1];
                self.unify(t, e);
                for &(_, ov) in steps.iter().take(si + 1).skip(1) {
                    self.record_adj(base + kids[0], Adj::Deref { overloaded: ov });
                }
                return Fire::Done;
            }
            if self.is_infer(is) && !idx_class_int && self.phase < 1 {
                return Fire::Wait;
            }
            let mut idx_ty = if idx_class_int && self.kind(s) == tk::ADT { Self::usize_ty() } else { it };
            self.use_eval = true;
            let mut st = self.solve_trait(bi, self.lang.index, &[s, idx_ty], true);
            // rustc selects `Index<?I>` with a fresh `?I` and coerces the index to it: `Foo[1]` with only `impl
            // Index<isize> for Foo`, `S[bar]` (a fn item) with `impl Index<fn()> for S`.
            if !matches!(st, Status::Ok | Status::Ambig) && self.kind(s) == tk::ADT {
                let v = self.fresh();
                if self.solve_trait(bi, self.lang.index, &[s, v], true) == Status::Ok {
                    // (rustc checks the index without an expectation, then coerces it.)
                    let had = self.expect_at.contains_key(&(base + kids[1]));
                    self.coerce_site(bi, base + kids[1], it, v);
                    if !had {
                        self.expect_at.remove(&(base + kids[1]));
                    }
                    (idx_ty, st) = (v, Status::Ok);
                }
            }
            self.use_eval = false;
            match st {
                Status::Ok | Status::Ambig => {
                    if idx_class_int && idx_ty == Self::usize_ty() {
                        self.unify(it, idx_ty);
                    }
                    let out = self.fresh();
                    let idx_out = if self.lang.index_output != 0 {
                        self.lang.index_output
                    } else {
                        self.f.lookup("core::ops::index::Index::Output")
                    };
                    let alias = self.mk_alias(idx_out, &[s, idx_ty]);
                    self.push_proj(bi, alias, out);
                    self.unify(t, out);
                    for &(_, ov) in steps.iter().take(si + 1).skip(1) {
                        self.record_adj(base + kids[0], Adj::Deref { overloaded: ov });
                    }
                    return Fire::Done;
                }
                _ => {}
            }
        }
        if self.phase >= 2 {
            self.unsupported(bi, "index not found");
            return Fire::Done;
        }
        Fire::Wait
    }

    pub fn fire_deref(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let base = self.bi[bi].base;
        let op = self.bodies[bi].first_kid(p.node - base).unwrap();
        let ot = self.ty[(base + op) as usize];
        let Some(h) = self.head(ot) else { return Fire::Wait };
        let t = self.ty[p.node as usize];
        let e = self.ent(h);
        match e[0] {
            tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT => self.unify(t, e[1]),
            _ => {
                let r = self.resolve(h);
                match self.deref_step(bi, r) {
                    Some((x, ov)) => {
                        // An overloaded `*x` on a type with unknowns registers `T: Deref` (rustc's obligation for the
                        // adjustment), kept until it is selected: the impl's where-clauses then decide them
                        // (`once_cell`'s `Lazy<?T, ?F>` derefs through `impl<T, F: FnOnce() -> T> Deref`, so once `?F`
                        // is the closure its output is `?T`; rule 461).
                        if ov && self.s.tcx.arg_flags(r) & concorde_ty::consts::tf::HAS_INFER != 0 {
                            let l = self.s.tcx.intern_list(&[r]);
                            self.push(pk::OBLIG, bi, NONE, self.lang.deref, l, 0);
                        }
                        self.unify(t, x)
                    }
                    None => {
                        if self.phase >= 1 {
                            self.stats.mismatches += 1;
                            self.type_err(bi, crate::errors::ek::DEREF, p.node, h, 0);
                        } else {
                            return Fire::Wait;
                        }
                    }
                }
            }
        }
        Fire::Done
    }

    pub fn fire_unop(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let base = self.bi[bi].base;
        let n = p.node - base;
        let op = self.bodies[bi].first_kid(n).unwrap();
        let ot = self.ty[(base + op) as usize];
        let t = self.ty[p.node as usize];
        let sk = self.scalar_kind(ot);
        let is_neg = self.bodies[bi].fl(n) & 3 == k::U_NEG;
        if matches!(sk, Some(1..=4)) {
            self.unify(t, ot);
            return Fire::Done;
        }
        let Some(h) = self.head(ot) else { return Fire::Wait };
        let (tr, item) = if is_neg {
            let out = if self.lang.neg_output != 0 {
                self.lang.neg_output
            } else {
                self.f.lookup("core::ops::arith::Neg::Output")
            };
            (self.lang.neg, out)
        } else {
            let out = if self.lang.not_output != 0 {
                self.lang.not_output
            } else {
                self.f.lookup("core::ops::bit::Not::Output")
            };
            (self.lang.not, out)
        };
        let _ = self.solve_trait(bi, tr, &[h], true);
        let out = self.fresh();
        let alias = self.mk_alias(item, &[h]);
        self.push_proj(bi, alias, out);
        self.unify(t, out);
        Fire::Done
    }

    pub fn fire_binop(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let base = self.bi[bi].base;
        let n = p.node - base;
        let b = self.bodies[bi];
        let kids = b.kid_list(n);
        let (l, r) = (self.ty[(base + kids[0]) as usize], self.ty[(base + kids[1]) as usize]);
        let t = self.ty[p.node as usize];
        let op = b.fl(n) & k::F_OP_MASK;
        let assign = p.kind == pk::ASSIGN_OP;
        let (sl, sr) = (self.scalar_kind(l), self.scalar_kind(r));
        let cmp = (k::B_EQ..=k::B_GE).contains(&op);
        let shift = matches!(op, k::B_SHL | k::B_SHR);
        let builtin = match (sl, sr) {
            (Some(a), Some(c)) => {
                if cmp {
                    true
                } else if shift {
                    a == 1 && c == 1
                } else if matches!(op, k::B_BITAND | k::B_BITOR | k::B_BITXOR) {
                    a == c && matches!(a, 1 | 3)
                } else {
                    a == c && matches!(a, 1 | 2)
                }
            }
            _ => false,
        };
        if builtin {
            let (lk, rk) = (self.shallow(l), self.shallow(r));
            if cmp && sl == Some(5) && sr == Some(5) && self.kind(lk) != self.kind(rk) {
                // Raw pointers of different mutability: the right operand coerces to the left's type (rustc checks
                // it coercible to the `PartialEq` impl's `Rhs`, the left type): `c_p == m_p` with `*const i32` and
                // `*mut i32`.
                self.push(pk::COERCE, bi, base + kids[1], r, l, crate::cx::cm::PLAIN);
            } else if !shift {
                self.unify(l, r);
            }
            if !assign {
                self.unify(t, if cmp { ty::BOOL } else { l });
            }
            return Fire::Done;
        }
        // An unresolved general variable on either side: its owner has not been decided yet, wait (rustc would have
        // checked both operands before deciding between the builtin and the trait path).
        if self.phase < 1 && (self.is_unresolved_var(l) || self.is_unresolved_var(r)) {
            return Fire::Wait;
        }
        let Some(hl) = self.head(l) else {
            // A class variable on the left with a reference on the right is the `i32 + &i32` case: wait for fallback.
            // A general variable on the left (another operator's output, its projection still pending) waits for the
            // last phase: rustc has its type by now (`(A ^ (B >> 1)) >> 1` on `F::Int`, where unifying took the
            // literal's `i32` for the `^`).
            // A literal's variable against a reference to a number (`s += &x` with `x: u8`): the only impls are
            // `u8: AddAssign<&u8>` and the like, so the literal is that type. Against a reference to an unknown
            // (`sum += &i`, `i` of a `Vec::new()` nothing else types) it waits for the fallback: then `i32:
            // AddAssign<&?T>` has one impl, which decides `?T`.
            let sr_ = self.shallow(r);
            let r_ref = matches!(self.kind(sr_), tk::REF | tk::REF_MUT);
            if r_ref && self.is_lit_var(l) {
                let inner = self.shallow(self.ent(sr_)[1]);
                let sl_ = self.shallow(l);
                let class = self.ent(sl_)[2];
                if shift {
                    // `{integer} << &u8` (`impl Shl<&U> for T { type Output = T; }` for every integer `T`, `U`):
                    // the shift count does NOT constrain `l`'s integer type, and the result has `l`'s type
                    // (`{integer}`), so outer context (`&u32 & (1 << &u8)`) decides `l` before integer fallback.
                    let int_rhs = matches!(self.kind(inner), tk::INT | tk::UINT)
                        || (self.is_infer(inner) && self.ent(inner)[2] == 1);
                    if self.kind(sr_) == tk::REF && class == 1 && int_rhs {
                        if !assign {
                            self.unify(t, l);
                        }
                        return Fire::Done;
                    }
                } else {
                    let fits = match self.kind(inner) {
                        tk::INT | tk::UINT => class == 1,
                        tk::FLOAT => class == 2,
                        _ => false,
                    };
                    if fits {
                        self.unify_now(l, inner);
                        if self.head(l).is_some() {
                            return self.fire_binop(i);
                        }
                    }
                }
            }
            // A literal's variable on the left with a concrete non-scalar right operand (`2.0 * vec3`, `2 * duration`
            // — `impl Mul<Vec3> for f32`, `impl Mul<Duration> for u32`): when exactly one integer/float type satisfies
            // the operator trait for `r`, unify `l` with it and re-run through the trait path below.
            if sr.is_none() && self.is_lit_var(l) && !self.is_infer(sr_) {
                let rr = self.resolve(r);
                let tr = if assign { self.lang.ops_assign[op as usize] } else { self.lang.ops[op as usize] };
                if tr != NONE && self.s.tcx.arg_flags(rr) & concorde_ty::consts::tf::HAS_INFER == 0 {
                    let sl_ = self.shallow(l);
                    let class = self.ent(sl_)[2];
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
                    for &cand in tys {
                        self.use_eval = true;
                        let st = self.solve_trait(bi, tr, &[cand, rr], false);
                        self.use_eval = false;
                        if st == Status::Ok {
                            ok_ty = cand;
                            ok_cnt += 1;
                            if ok_cnt > 1 {
                                break;
                            }
                        }
                    }
                    if ok_cnt == 1 {
                        self.unify_now(l, ok_ty);
                        if self.head(l).is_some() {
                            return self.fire_binop(i);
                        }
                    }
                }
            }
            if self.phase < 1
                || (self.phase < 2 && (self.is_unresolved_var(l) || (self.is_lit_var(l) && (r_ref || sr.is_none()))))
            {
                return Fire::Wait;
            }
            self.unify(l, r);
            if !assign {
                self.unify(t, if cmp { ty::BOOL } else { l });
            }
            return Fire::Done;
        };
        // `&i64 >> 1` (`impl Shl/Shr<U | &U> for &T { type Output = T; }` for every integer `T`, `U`):
        // the output is always `T` regardless of `r`'s integer width, so method calls like `(l >> 1).wrapping_shr(..)`
        // see `i64` immediately instead of waiting on an ambiguous `Shr<{integer}>::Output` projection.
        if shift && !assign && self.kind(hl) == tk::REF {
            let inner = self.shallow(self.ent(hl)[1]);
            let sr_ = self.shallow(r);
            let r_inner = if self.kind(sr_) == tk::REF { self.shallow(self.ent(sr_)[1]) } else { sr_ };
            let int_rhs = matches!(self.kind(r_inner), tk::INT | tk::UINT)
                || (self.is_infer(r_inner) && self.ent(r_inner)[2] == 1);
            if matches!(self.kind(inner), tk::INT | tk::UINT) && int_rhs {
                self.unify(t, inner);
                return Fire::Done;
            }
        }
        let tr = if assign { self.lang.ops_assign[op as usize] } else { self.lang.ops[op as usize] };
        if tr == NONE {
            self.unsupported(bi, "operator trait");
            return Fire::Done;
        }
        // A concrete scalar right operand (`u32`, `i32`, `f32`, ...) cannot coerce to any other type: pass it directly
        // to trait selection so overloaded bounds (`Int: Shl<i32> + Shl<u32>`, compiler_builtins `float_to_int_inner`)
        // select the matching impl instead of picking the first bound on a fresh variable and mismatching `u32` vs `i32`.
        let sr_ = self.shallow(r);
        let rv = if matches!(self.kind(sr_), tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR) {
            sr_
        } else {
            self.fresh()
        };
        let st = self.solve_trait(bi, tr, &[hl, rv], true);
        if st != Status::Ok {
            // Several impls (`&u32: Mul<u32>` and `Mul<&u32>`): the right operand's type is the argument, and the
            // obligation stays registered, as in rustc, so `&u32 * {integer}` selects `Mul<u32>` and binds the
            // integer variable.
            self.unify(rv, r);
            let l = self.s.tcx.intern_list(&[hl, rv]);
            self.push(pk::OBLIG, bi, NONE, tr, l, 0);
        }
        if cmp || assign {
            self.unify(t, if cmp { ty::BOOL } else { ty::UNIT });
        } else {
            let out_item = self.output_item(op);
            let out = self.fresh();
            let alias = self.mk_alias(out_item, &[hl, rv]);
            self.push_proj(bi, alias, out);
            self.unify(t, out);
        }
        if st == Status::Ok {
            self.push(pk::COERCE, bi, base + kids[1], r, rv, crate::cx::cm::PLAIN);
        }
        Fire::Done
    }

    pub fn is_unresolved_var(&mut self, t: u32) -> bool {
        let s = self.shallow(t);
        self.is_infer(s) && self.ent(s)[2] == 0
    }

    /// Is `t` a literal's class variable (`{integer}`, `{float}`), which can only become a number type?
    pub fn is_lit_var(&mut self, t: u32) -> bool {
        let s = self.shallow(t);
        self.is_infer(s) && self.ent(s)[2] != 0
    }

    fn output_item(&self, op: u32) -> u32 {
        self.lang.ops_output[op as usize]
    }
}

#[cfg(test)]
mod tests {
    use crate::ast::{Body, NONE, k, lit};
    use crate::cx::{Chk, Lang};
    use crate::exec::Verdict;
    use crate::facts::Facts;
    use concorde_resolve::consts::{dk, res};
    use concorde_ty::consts::{tf, tk, ty};
    use concorde_ty::interner::TyView;
    use concorde_ty::solve_cpu::world::{DefInfo, ImplRec, NS_TYPE};
    use concorde_ty::solve_cpu::{Solver, Tcx, World, simp_of};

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

    /// Regression for `bevy_camera::visibility::range::entity_is_in_range_of_view`:
    /// `(&u32 & (1 << &u8)) != 0` must keep `1 << &u8` as `{integer}` (NOT `u8`) so
    /// `impl BitAnd<u32> for &u32` resolves `1` and `1 << &u8` to `u32`.
    #[test]
    fn ref_bitand_with_ref_shift_preserves_int_infer() {
        let mut tcx = base_tcx();
        let u8_ty = ty::UINT0;
        let u32_ty = ty::UINT0 + 2;
        let ref_u8 = tcx.mk(tk::REF, u8_ty, 0);
        let ref_u32 = tcx.mk(tk::REF, u32_ty, 0);
        let fn_list = tcx.intern_list(&[0, ref_u32, ref_u8, ty::BOOL]);
        let fn_ty = tcx.mk(tk::FN_PTR, fn_list, 0);
        let tref_val = tcx.intern_list(&[ref_u32, u32_ty]);
        let tref_ref = tcx.intern_list(&[ref_u32, ref_u32]);
        tcx.freeze();

        // Defs: 0=mod, 1=BitAnd, 2=BitAnd::Output, 3=impl BitAnd<u32> for &u32, 4=Output0,
        //       5=impl BitAnd<&u32> for &u32, 6=Output1, 7=fn test(&u32, &u8) -> bool
        let n_defs = 8usize;
        let sym_output = 0u32;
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
            spec_parent: vec![NONE; 2],
            lang_def: concorde_ty::solve_cpu::world::LangDefs([NONE; concorde_ty::solve_cpu::consts::LANG.len()]),
            ..Default::default()
        };
        w.defs[0] = DefInfo { kind: dk::MOD, parent: NONE, name: 0, node: 0 };
        w.defs[1] = DefInfo { kind: dk::TRAIT, parent: 0, name: 1, node: 0 };
        w.gen_total[1] = 2;
        w.defs[2] = DefInfo { kind: dk::ASSOC_TY, parent: 1, name: sym_output, node: 0 };
        w.defs[3] = DefInfo { kind: dk::IMPL, parent: 0, name: 0, node: 0 };
        w.impl_trait[3] = 1;
        w.ty_of[3] = ref_u32;
        w.defs[4] = DefInfo { kind: dk::ASSOC_TY, parent: 3, name: sym_output, node: 0 };
        w.ty_of[4] = u32_ty;
        w.defs[5] = DefInfo { kind: dk::IMPL, parent: 0, name: 0, node: 0 };
        w.impl_trait[5] = 1;
        w.ty_of[5] = ref_u32;
        w.defs[6] = DefInfo { kind: dk::ASSOC_TY, parent: 5, name: sym_output, node: 0 };
        w.ty_of[6] = u32_ty;
        w.defs[7] = DefInfo { kind: dk::FN, parent: 0, name: 2, node: 0 };
        w.ty_of[7] = fn_ty;

        let simp = simp_of(&tcx, ref_u32);
        w.impls.push(ImplRec {
            def: 3,
            trait_def: 1,
            self_ty: ref_u32,
            flags: 0,
            simp,
            tref: tref_val,
            node: 0,
            reservation: false,
        });
        w.impls.push(ImplRec {
            def: 5,
            trait_def: 1,
            self_ty: ref_u32,
            flags: 0,
            simp,
            tref: tref_ref,
            node: 0,
            reservation: false,
        });
        w.tent = vec![[1, simp, 0], [1, simp, 1]];
        w.tseg[1] = [0, NONE, 2];
        let key = NS_TYPE | (sym_output & 0x7FFF_FFFF);
        w.assoc.insert((1, key), 2);
        w.assoc.insert((3, key), 4);
        w.assoc.insert((5, key), 6);

        let mut f = Facts {
            syms: vec!["Output".into(), "BitAnd".into(), "test".into()],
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
        f.parents[7] = 0;

        // Build AST for `fn test(mask: &u32, idx: &u8) -> bool { (mask & (1 << idx)) != 0 }`.
        let mut b = Body { def: 7, ..Default::default() };
        let push = |b: &mut Body, kind, flags, payload, parent| b.push(kind, flags, payload, parent, [0, 0]);
        let close = |b: &mut Body, n: u32| b.size[n as usize] = b.len() as u32 - n;

        let fn_n = push(&mut b, k::FN, 0, 2, NONE);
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
        let stmt = push(&mut b, k::STMT_EXPR, 0, 0, blk);
        let ne_n = push(&mut b, k::E_BINARY, k::B_NE, 0, stmt);
        let and_n = push(&mut b, k::E_BINARY, k::B_BITAND, 0, ne_n);
        let mask_n = push(&mut b, k::E_PATH, 0, 0, and_n);
        b.res[mask_n as usize] = res::make(res::LOCAL, p0_pat);
        close(&mut b, mask_n);
        let shl_n = push(&mut b, k::E_BINARY, k::B_SHL, 0, and_n);
        let one_n = push(&mut b, k::E_LIT, 0, 0, shl_n);
        b.lit[one_n as usize] = lit::INT;
        b.litval[one_n as usize] = 1;
        close(&mut b, one_n);
        let idx_n = push(&mut b, k::E_PATH, 0, 0, shl_n);
        b.res[idx_n as usize] = res::make(res::LOCAL, p1_pat);
        close(&mut b, idx_n);
        close(&mut b, shl_n);
        close(&mut b, and_n);
        let zero_n = push(&mut b, k::E_LIT, 0, 0, ne_n);
        b.lit[zero_n as usize] = lit::INT;
        b.litval[zero_n as usize] = 0;
        close(&mut b, zero_n);
        close(&mut b, ne_n);
        close(&mut b, stmt);
        close(&mut b, blk);
        close(&mut b, fn_n);

        let mut lang = Lang::new(&f);
        lang.ops[k::B_BITAND as usize] = 1;
        lang.ops_output[k::B_BITAND as usize] = 2;

        let solver = Solver::new(&w, tcx);
        let mut chk = Chk::new(&f, &w, solver, &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        assert_eq!(typed[0].ty[one_n as usize], u32_ty, "`1` must resolve to u32, not u8 or i32");
        assert_eq!(typed[0].ty[shl_n as usize], u32_ty, "`1 << &u8` must resolve to u32");
        assert_eq!(typed[0].ty[and_n as usize], u32_ty, "`&u32 & (1 << &u8)` must resolve to u32");
        assert_eq!(typed[0].ty[zero_n as usize], u32_ty, "`0` must resolve to u32");
        assert_eq!(typed[0].ty[ne_n as usize], ty::BOOL);
    }

    /// Regression for `wgsl_types::builtin::ops::{impl#12}::op_shr`:
    /// `(&i64 >> 1).wrapping_shr(r - 1)` must immediately type `&i64 >> {integer}` as `i64` (before integer
    /// fallback) so `.wrapping_shr(..)` finds inherent `i64::wrapping_shr` instead of failing on `_`.
    #[test]
    fn ref_int_shift_by_int_literal_yields_int_before_fallback() {
        let mut tcx = base_tcx();
        let i32_ty = ty::INT0 + 2;
        let i64_ty = ty::INT0 + 3;
        let u32_ty = ty::UINT0 + 2;
        let ref_i64 = tcx.mk(tk::REF, i64_ty, 0);
        let wrap_list = tcx.intern_list(&[0, i64_ty, u32_ty, i64_ty]);
        let wrap_sig = tcx.mk(tk::FN_PTR, wrap_list, 0);
        let fn_list = tcx.intern_list(&[0, ref_i64, u32_ty, i64_ty]);
        let fn_ty = tcx.mk(tk::FN_PTR, fn_list, 0);
        tcx.freeze();

        // Defs: 0=mod, 1=impl i64, 2=fn i64::wrapping_shr(self, u32) -> i64, 3=fn f(&i64, u32) -> i64
        let n_defs = 4usize;
        let sym_wrap = 0u32;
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
            spec_parent: vec![NONE; 1],
            lang_def: concorde_ty::solve_cpu::world::LangDefs([NONE; concorde_ty::solve_cpu::consts::LANG.len()]),
            ..Default::default()
        };
        w.defs[0] = DefInfo { kind: dk::MOD, parent: NONE, name: 0, node: 0 };
        w.defs[1] = DefInfo { kind: dk::IMPL, parent: 0, name: 0, node: 0 };
        w.ty_of[1] = i64_ty;
        w.defs[2] = DefInfo { kind: dk::ASSOC_FN, parent: 1, name: sym_wrap, node: 0 };
        w.ty_of[2] = wrap_sig;
        w.defs[3] = DefInfo { kind: dk::FN, parent: 0, name: 1, node: 0 };
        w.ty_of[3] = fn_ty;

        let simp_i64 = simp_of(&tcx, i64_ty);
        w.impls.push(ImplRec {
            def: 1,
            trait_def: NONE,
            self_ty: i64_ty,
            flags: 0,
            simp: simp_i64,
            tref: 0,
            node: 0,
            reservation: false,
        });

        let mut f = Facts {
            syms: vec!["wrapping_shr".into(), "f".into()],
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
        f.has_self[2] = true;
        f.inherent_methods.insert((simp_i64, sym_wrap), vec![(1, 2)]);
        f.parents[2] = 1;
        f.parents[3] = 0;

        // Build AST for `fn f(l: &i64, r: u32) -> i64 { (l >> 1).wrapping_shr(r - 1) }`.
        let mut b = Body { def: 3, ..Default::default() };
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
        let stmt = push(&mut b, k::STMT_EXPR, 0, 0, blk);
        let meth = push(&mut b, k::E_METHOD, 0, 0, stmt);
        let paren = push(&mut b, k::E_PAREN, 0, 0, meth);
        let shr = push(&mut b, k::E_BINARY, k::B_SHR, 0, paren);
        let l_n = push(&mut b, k::E_PATH, 0, 0, shr);
        b.res[l_n as usize] = res::make(res::LOCAL, p0_pat);
        close(&mut b, l_n);
        let one_shift = push(&mut b, k::E_LIT, 0, 0, shr);
        b.lit[one_shift as usize] = lit::INT;
        b.litval[one_shift as usize] = 1;
        close(&mut b, one_shift);
        close(&mut b, shr);
        close(&mut b, paren);
        let seg = push(&mut b, k::PATH_SEG, 0, sym_wrap, meth);
        close(&mut b, seg);
        let sub = push(&mut b, k::E_BINARY, k::B_SUB, 0, meth);
        let r_n = push(&mut b, k::E_PATH, 0, 0, sub);
        b.res[r_n as usize] = res::make(res::LOCAL, p1_pat);
        close(&mut b, r_n);
        let one_sub = push(&mut b, k::E_LIT, 0, 0, sub);
        b.lit[one_sub as usize] = lit::INT;
        b.litval[one_sub as usize] = 1;
        close(&mut b, one_sub);
        close(&mut b, sub);
        close(&mut b, meth);
        close(&mut b, stmt);
        close(&mut b, blk);
        close(&mut b, fn_n);

        let lang = Lang::new(&f);
        let solver = Solver::new(&w, tcx);
        let mut chk = Chk::new(&f, &w, solver, &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        assert_eq!(typed[0].ty[shr as usize], i64_ty, "`l >> 1` must resolve to i64");
        assert_eq!(typed[0].ty[one_shift as usize], i32_ty, "shift count `1` must fall back to i32");
        assert_eq!(typed[0].ty[sub as usize], u32_ty, "`r - 1` must resolve to u32");
        assert_eq!(typed[0].ty[meth as usize], i64_ty, "`.wrapping_shr(..)` must resolve to i64");
    }
}
