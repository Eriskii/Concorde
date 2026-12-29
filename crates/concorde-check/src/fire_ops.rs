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
                            let (mut a_stack, mut a_heap) = ([0u32; 8], Vec::new());
                            let args = crate::fire_call::copy_list(self.list_ref(e[2]), &mut a_stack, &mut a_heap);
                            self.s.tcx.subst(raw, args)
                        };
                        // A field type without inference variables is normalized now: a projection that stays rigid
                        // (`ArrayVec<S::Stack>` with `S: UnwindContextStorage<T>`, gimli's `UnwindContext`) is the
                        // field's type itself, not a variable bound to it a round later, after an index or a method
                        // on it had typed `<?X as ArrayLike>::Item` and kept it unnormalized.
                        if self.s.tcx.arg_flags(t) & concorde_ty::consts::tf::HAS_PROJ == 0 {
                            t
                        } else if self.s.tcx.arg_flags(t) & concorde_ty::consts::tf::HAS_INFER == 0 {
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
            let out_ty = self.ty[p.node as usize];
            self.unify(out_ty, concorde_ty::consts::ty::ERROR);
            if self.kind(rr) != tk::ERROR {
                let names = concorde_ty::print::Printer::new(self.s.tcx.view(), self.f);
                let fname = if tuple {
                    idx.to_string()
                } else {
                    self.f.syms.get(name as usize).cloned().unwrap_or_default()
                };
                let msg = format!("no field `{fname}` on type `{}`", names.ty(rr));
                self.user_err(bi, crate::errors::ek::NO_FIELD, p.node, msg);
            }
            return Fire::Done;
        }
        Fire::Wait
    }

    /// Is the field def `f` visible in body `bi` (its module restriction is an ancestor of the body's def)?
    #[inline]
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
        let is = self.shallow(it);
        let iskind = self.kind(is);
        let idx_class_int = iskind == tk::INFER && self.ent(is)[2] == 1;
        let idx_ref_unresolved = matches!(iskind, tk::REF | tk::REF_MUT) && self.is_unresolved_var(self.ent(is)[1]);
        if self.phase == 0 && ((iskind == tk::INFER && !idx_class_int) || idx_ref_unresolved) {
            return Fire::Wait;
        }
        let rr = self.resolve(bt);
        let (steps, stuck) = self.autoderef(bi, rr);
        // `&_`: the autoderef chain ends in an unknown type (a projection still to normalize): decide later, as
        // rustc's `structurally_resolve_type` on the base would have resolved it by now.
        if stuck && self.phase == 0 {
            return Fire::Wait;
        }
        let t = self.ty[p.node as usize];
        let usize_like = matches!(iskind, tk::UINT) || idx_class_int;
        for (si, &(s, _)) in steps.iter().enumerate() {
            let s = self.shallow(s);
            // Wait when an autoderef chain reaches an unresolved inference variable (`Box<?T>[0]` while an earlier
            // call's `&mut Box<?T>` deref-coercion waits through `pat_hold` to bind `?T` to an array type).
            if self.is_infer(s) && self.phase < 2 {
                return Fire::Wait;
            }
            let ek = self.kind(s);
            if matches!(ek, tk::ARRAY | tk::SLICE) && usize_like {
                self.unify(it, Self::usize_ty());
                let e = self.ent(s)[1];
                self.unify(t, e);
                for &(_, ov) in steps.iter().take(si + 1).skip(1) {
                    self.record_adj(base + kids[0], Adj::Deref { overloaded: ov });
                }
                return Fire::Done;
            }
            // Wait in Phase 0 when the index is an unresolved general var (`?I`) or a reference to one (`&?I`, e.g.
            // `map[&key]` while `for key in slice.iter()` hasn't typed `key: &K` yet): selecting `Index<&?Q>` early
            // would bind `?I = K` via `K: Borrow<?Q>` instead of letting `&&K` deref-coerce to `&K`.
            if ((iskind == tk::INFER && !idx_class_int) || idx_ref_unresolved) && self.phase < 1 {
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
                    self.push(pk::COERCE, bi, base + kids[1], it, v, crate::cx::cm::PLAIN);
                    (idx_ty, st) = (v, Status::Ok);
                }
            }
            self.use_eval = false;
            match st {
                Status::Ok | Status::Ambig => {
                    if idx_class_int && idx_ty == Self::usize_ty() {
                        self.unify(it, idx_ty);
                    }
                    if st == Status::Ambig {
                        let l = self.s.tcx.intern_list(&[s, idx_ty]);
                        self.push(pk::OBLIG, bi, NONE, self.lang.index, l, 0);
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
        let (tr, item, path) = if is_neg {
            (self.lang.neg, self.lang.neg_output, "core::ops::arith::Neg::Output")
        } else {
            (self.lang.not, self.lang.not_output, "core::ops::bit::Not::Output")
        };
        let item = if item != 0 { item } else { self.f.lookup(path) };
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
        // An unresolved general variable on either side (including behind `&` / `&mut`, e.g. `&?f1 < &&V` in
        // `datafrog::treefrog::ExtendAnti::intersect`): its owner has not been decided yet, wait (rustc would have
        // checked both operands before deciding between the builtin and the trait path).
        let ref_unresolved = |s: &mut Self, mut x: u32| {
            for _ in 0..4 {
                x = s.shallow(x);
                if matches!(s.kind(x), tk::REF | tk::REF_MUT) {
                    x = s.ent(x)[1];
                } else {
                    break;
                }
            }
            s.is_unresolved_var(x)
        };
        if self.phase < 1 && (ref_unresolved(self, l) || ref_unresolved(self, r)) {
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
                        ty::INT0, ty::UINT0, ty::INT0 + 1, ty::UINT0 + 1, ty::INT0 + 2, ty::UINT0 + 2,
                        ty::INT0 + 3, ty::UINT0 + 3, ty::INT0 + 4, ty::UINT0 + 4, ty::INT0 + 5, ty::UINT0 + 5,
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
            if self.phase >= 2 && self.is_unresolved_var(l) {
                // Flush any queued same-round equalities (e.g. an upstream `let t = (s << 1) + q` binop that just
                // fired and unified `t` with its fresh `PROJ` output var or resolved `t` to `BigUint`) before
                // checking `decided_upstream` or falling back to `unify(l, r)` (`num-bigint-0.4.8`).
                self.inf.drain_own(&mut self.s.tcx);
                if self.head(l).is_some() {
                    return self.fire_binop(i);
                }
            }
            let sl_ = self.shallow(l);
            let decided_upstream = self.is_unresolved_var(sl_)
                && self.has_live_pend(p.body, |s, j, q| {
                    j != i
                        && ((q.kind == pk::PROJ && s.shallow(q.b) == sl_)
                            || (q.kind == pk::COERCE && s.shallow(q.b) == sl_ && s.shallow(q.a) != sl_)
                            || (matches!(q.kind, pk::BINOP | pk::UNOP | pk::INDEX | pk::CALL | pk::METHOD | pk::PAT)
                                && q.node != NONE
                                && s.shallow(s.ty[q.node as usize]) == sl_))
                });
            if self.phase < 1
                || (self.phase < 2 && (self.is_unresolved_var(l) || (self.is_lit_var(l) && (r_ref || sr.is_none()))))
                || decided_upstream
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
        self.register_nested = true;
        let st = self.solve_trait(bi, tr, &[hl, rv], true);
        self.register_nested = false;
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
            self.coerce_site(bi, base + kids[1], r, rv);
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
    use crate::ast::{NONE, k, lit};
    use crate::cx::{Chk, Lang};
    use crate::exec::Verdict;
    use crate::test_util::{Ast, base_tcx, def, empty_facts, empty_world, fn_sig, impl_rec};
    use concorde_resolve::consts::dk;
    use concorde_ty::consts::{tk, ty};
    use concorde_ty::solve_cpu::world::NS_TYPE;
    use concorde_ty::solve_cpu::{Solver, simp_of};

    #[test]
    fn ref_bitand_with_ref_shift_preserves_int_infer() {
        let mut tcx = base_tcx();
        let (u8_ty, u32_ty) = (ty::UINT0, ty::UINT0 + 2);
        let (ref_u8, ref_u32) = (tcx.mk(tk::REF, u8_ty, 0), tcx.mk(tk::REF, u32_ty, 0));
        let fn_ty = fn_sig(&mut tcx, &[ref_u32, ref_u8], ty::BOOL);
        let (tref_val, tref_ref) = (tcx.intern_list(&[ref_u32, u32_ty]), tcx.intern_list(&[ref_u32, ref_u32]));
        tcx.freeze();

        let sym_output = 0u32;
        let mut w = empty_world(8);
        w.spec_parent = vec![NONE; 2];
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::TRAIT, 0, 1),
            def(dk::ASSOC_TY, 1, sym_output),
            def(dk::IMPL, 0, 0),
            def(dk::ASSOC_TY, 3, sym_output),
            def(dk::IMPL, 0, 0),
            def(dk::ASSOC_TY, 5, sym_output),
            def(dk::FN, 0, 2),
        ];
        (w.gen_total[1], w.impl_trait[3], w.ty_of[3], w.ty_of[4], w.impl_trait[5], w.ty_of[5], w.ty_of[6], w.ty_of[7]) =
            (2, 1, ref_u32, u32_ty, 1, ref_u32, u32_ty, fn_ty);
        let simp = simp_of(&tcx, ref_u32);
        w.impls = vec![impl_rec(3, 1, ref_u32, simp, tref_val), impl_rec(5, 1, ref_u32, simp, tref_ref)];
        w.tent = vec![[1, simp, 0], [1, simp, 1]];
        w.tseg[1] = [0, NONE, 2];
        let key = NS_TYPE | (sym_output & 0x7FFF_FFFF);
        for (p, it) in [(1, 2), (3, 4), (5, 6)] {
            w.assoc.insert((p, key), it);
        }

        let mut f = empty_facts(&w);
        f.syms = vec!["Output".into(), "BitAnd".into(), "test".into()];

        let (mut ne_n, mut and_n, mut shl_n, mut one_n, mut zero_n) = (0, 0, 0, 0, 0);
        let b = Ast::fn_body(7, 2, 2, |a, blk, p| {
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, st| {
                ne_n = a.wrap(k::E_BINARY, k::B_NE, 0, st, |a, ne| {
                    and_n = a.wrap(k::E_BINARY, k::B_BITAND, 0, ne, |a, ba| {
                        a.local(ba, p[0]);
                        shl_n = a.wrap(k::E_BINARY, k::B_SHL, 0, ba, |a, sh| {
                            one_n = a.lit(sh, lit::INT, 1);
                            a.local(sh, p[1]);
                            sh
                        });
                        ba
                    });
                    zero_n = a.lit(ne, lit::INT, 0);
                    ne
                });
            });
        });

        let mut lang = Lang::new(&f);
        (lang.ops[k::B_BITAND as usize], lang.ops_output[k::B_BITAND as usize]) = (1, 2);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        assert_eq!(typed[0].ty[one_n as usize], u32_ty);
        assert_eq!(typed[0].ty[shl_n as usize], u32_ty);
        assert_eq!(typed[0].ty[and_n as usize], u32_ty);
        assert_eq!(typed[0].ty[zero_n as usize], u32_ty);
        assert_eq!(typed[0].ty[ne_n as usize], ty::BOOL);
    }

    #[test]
    fn ref_int_shift_by_int_literal_yields_int_before_fallback() {
        let mut tcx = base_tcx();
        let (i32_ty, i64_ty, u32_ty) = (ty::INT0 + 2, ty::INT0 + 3, ty::UINT0 + 2);
        let ref_i64 = tcx.mk(tk::REF, i64_ty, 0);
        let (wrap_sig, fn_ty) = (fn_sig(&mut tcx, &[i64_ty, u32_ty], i64_ty), fn_sig(&mut tcx, &[ref_i64, u32_ty], i64_ty));
        tcx.freeze();

        let sym_wrap = 0u32;
        let mut w = empty_world(4);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::IMPL, 0, 0), def(dk::ASSOC_FN, 1, sym_wrap), def(dk::FN, 0, 1)];
        (w.ty_of[1], w.ty_of[2], w.ty_of[3]) = (i64_ty, wrap_sig, fn_ty);
        let simp_i64 = simp_of(&tcx, i64_ty);
        w.impls.push(impl_rec(1, NONE, i64_ty, simp_i64, 0));

        let mut f = empty_facts(&w);
        f.syms = vec!["wrapping_shr".into(), "f".into()];
        f.has_self[2] = true;
        f.inherent_methods.insert((simp_i64, sym_wrap), vec![(1, 2)]);

        let (mut meth, mut shr, mut one_shift, mut sub) = (0, 0, 0, 0);
        let b = Ast::fn_body(3, 1, 2, |a, blk, p| {
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, st| {
                meth = a.wrap(k::E_METHOD, 0, 0, st, |a, m| {
                    a.wrap(k::E_PAREN, 0, 0, m, |a, par| {
                        shr = a.wrap(k::E_BINARY, k::B_SHR, 0, par, |a, s| {
                            a.local(s, p[0]);
                            one_shift = a.lit(s, lit::INT, 1);
                            s
                        });
                    });
                    a.node(k::PATH_SEG, 0, sym_wrap, m);
                    sub = a.wrap(k::E_BINARY, k::B_SUB, 0, m, |a, s| {
                        a.local(s, p[1]);
                        a.lit(s, lit::INT, 1);
                        s
                    });
                    m
                });
            });
        });

        let lang = Lang::new(&f);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        assert_eq!(typed[0].ty[shr as usize], i64_ty);
        assert_eq!(typed[0].ty[one_shift as usize], i32_ty);
        assert_eq!(typed[0].ty[sub as usize], u32_ty);
        assert_eq!(typed[0].ty[meth as usize], i64_ty);
    }

    /// Regression for `quantette::quantize::dedup::dedup_colors_u8_3_counts_bounded`:
    /// `let mut red_prefix = zeroed_box(); chunked(&mut red_prefix); let red_prefix = &mut red_prefix[0];
    /// prefix_sum(red_prefix); red_prefix[0]` — `red_prefix[0]` (`Box<?T>[0]`) must wait in Phase 1 `pat_hold`
    /// rather than committing `Status::Ambig` `<?T as Index<usize>>::Output` before `chunked(&mut red_prefix)`
    /// binds `?T = [[u32; 257]; 4]`, which previously left `prefix_sum`'s `N` unbound (`[u32; {const-error}]`).
    #[test]
    fn box_infer_index_waits_for_deref_coercion_before_const_generic_call() {
        use concorde_resolve::consts::res;
        use concorde_ty::consts::{CONST_TAG, ck};

        let mut tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        let usize_ty = ty::UINT0 + 5;
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let c0 = tcx.intern_list(&[ck::PARAM, 0, 0, 0]);
        let c257 = tcx.intern_list(&[ck::VALUE, usize_ty, 257, 0]);
        let c4 = tcx.intern_list(&[ck::VALUE, usize_ty, 4, 0]);
        // Defs:
        //   0=mod, 1=trait Deref, 2=Deref::Target, 3=trait Index, 4=Index::Output,
        //   5=struct Box<T>, 6=impl<T> Deref for Box<T>, 7=Target=T,
        //   8=fn zeroed_box<T>() -> Box<T>,
        //   9=fn chunked(&mut [[u32; 257]; 4]),
        //   10=fn prefix_sum<const N: usize>(&mut [u32; N]), 11=CONST_PARAM N,
        //   12=fn caller() -> u32
        let box_p0 = tcx.adt(5, &[p0]);
        let deref_tref = tcx.intern_list(&[box_p0]);
        let arr_257 = tcx.mk(tk::ARRAY, u32_ty, c257);
        let arr_4_257 = tcx.mk(tk::ARRAY, arr_257, c4);
        let mut_arr_4_257 = tcx.mk(tk::REF_MUT, arr_4_257, 0);
        let arr_n = tcx.mk(tk::ARRAY, u32_ty, c0);
        let mut_arr_n = tcx.mk(tk::REF_MUT, arr_n, 0);

        let sig_zeroed = fn_sig(&mut tcx, &[], box_p0);
        let sig_chunked = fn_sig(&mut tcx, &[mut_arr_4_257], ty::UNIT);
        let sig_prefix = fn_sig(&mut tcx, &[mut_arr_n], ty::UNIT);
        let sig_caller = fn_sig(&mut tcx, &[], u32_ty);
        tcx.freeze();

        let mut w = empty_world(13);
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::TRAIT, 0, 0),
            def(dk::ASSOC_TY, 1, 0),
            def(dk::TRAIT, 0, 0),
            def(dk::ASSOC_TY, 3, 1),
            def(dk::STRUCT, 0, 0),
            def(dk::IMPL, 0, 0),
            def(dk::ASSOC_TY, 6, 0),
            def(dk::FN, 0, 0),
            def(dk::FN, 0, 0),
            def(dk::FN, 0, 0),
            def(dk::CONST_PARAM, 10, 0),
            def(dk::FN, 0, 0),
        ];
        w.gen_total[1] = 1;
        w.gen_total[2] = 1;
        w.gen_total[3] = 2;
        w.gen_total[4] = 2;
        (w.gen_total[5], w.gen_own[5]) = (1, 1);
        (w.gen_total[6], w.gen_own[6], w.impl_trait[6], w.ty_of[6]) = (1, 1, 1, box_p0);
        (w.gen_total[7], w.ty_of[7]) = (1, p0);
        (w.gen_total[8], w.gen_own[8], w.ty_of[8]) = (1, 1, sig_zeroed);
        w.ty_of[9] = sig_chunked;
        (w.gen_total[10], w.gen_own[10], w.ty_of[10]) = (1, 1, sig_prefix);
        w.ty_of[12] = sig_caller;

        let simp_box = simp_of(&tcx, box_p0);
        w.impls.push(impl_rec(6, 1, box_p0, simp_box, deref_tref));
        w.tent = vec![[1, simp_box, 0]];
        w.tseg[1] = [0, NONE, 1];
        w.assoc.insert((1, NS_TYPE | 0), 2);
        w.assoc.insert((6, NS_TYPE | 0), 7);
        w.assoc.insert((3, NS_TYPE | 1), 4);

        let mut f = empty_facts(&w);
        f.syms = vec!["Target".into(), "Output".into()];
        f.const_params.insert(10, vec![0]);
        f.param_index.insert(11, 0);
        f.param_defs.insert(10, vec![11]);

        let mut lang = Lang::new(&f);
        (lang.deref, lang.deref_target, lang.index, lang.index_output) = (1, 2, 3, 4);

        let (mut idx0_node, mut prefix_call_path) = (0, 0);
        let b = Ast::fn_body(12, 0, 0, |a, blk, _| {
            // let mut red_prefix = zeroed_box();
            let rp0 = a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, st| {
                let pat = a.node(k::PAT_IDENT, k::F_PAT_MUT, 0, st);
                a.wrap(k::E_CALL, 0, 0, st, |a, c| {
                    let p = a.node(k::E_PATH, 0, 0, c);
                    a.0.res[p as usize] = res::def(8);
                });
                pat
            });
            // chunked(&mut red_prefix);
            a.wrap(k::STMT_SEMI, 0, 0, blk, |a, st| {
                a.wrap(k::E_CALL, 0, 0, st, |a, c| {
                    let p = a.node(k::E_PATH, 0, 0, c);
                    a.0.res[p as usize] = res::def(9);
                    a.wrap(k::E_REF, k::F_REF_MUT, 0, c, |a, rf| {
                        a.local(rf, rp0);
                    });
                });
            });
            // let red_prefix = &mut red_prefix[0];
            let rp1 = a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, st| {
                let pat = a.node(k::PAT_IDENT, 0, 0, st);
                a.wrap(k::E_REF, k::F_REF_MUT, 0, st, |a, rf| {
                    idx0_node = a.wrap(k::E_INDEX, 0, 0, rf, |a, ix| {
                        a.local(ix, rp0);
                        a.lit(ix, lit::INT, 0);
                        ix
                    });
                });
                pat
            });
            // prefix_sum(red_prefix);
            a.wrap(k::STMT_SEMI, 0, 0, blk, |a, st| {
                a.wrap(k::E_CALL, 0, 0, st, |a, c| {
                    prefix_call_path = a.node(k::E_PATH, 0, 0, c);
                    a.0.res[prefix_call_path as usize] = res::def(10);
                    a.local(c, rp1);
                });
            });
            // red_prefix[0]
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, st| {
                a.wrap(k::E_INDEX, 0, 0, st, |a, ix| {
                    a.local(ix, rp1);
                    a.lit(ix, lit::INT, 0);
                });
            });
        });

        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        assert_eq!(typed[0].ty[idx0_node as usize], arr_257, "red_prefix[0] must resolve to [u32; 257]");
        let (_, args) = typed[0].callee.get(&prefix_call_path).expect("prefix_sum callee");
        assert_eq!(args, &[CONST_TAG | c257], "prefix_sum::<N> must infer N = 257, not {{const-error}}");
    }

    /// Regression for `datafrog::treefrog::ExtendAnti::intersect` (`#1542` / `#1543`):
    /// `&kv.1 < v` where `kv.1` is still `?f1` on round 0 and `v: &&Val` must wait in Phase 0 until `?f1` resolves
    /// to `Val`, then select `&Val: PartialOrd<&Val>` and deref-coerce `v: &&Val -> &Val` rather than prematurely
    /// committing `Status::Ambig` `&Val: PartialOrd<&&Val>`.
    #[test]
    fn ref_unresolved_binop_waits_for_lhs_before_partial_ord_coerce() {
        let mut tcx = base_tcx();
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let p1 = tcx.mk(tk::PARAM, 1, 0);
        // Defs:
        //   0=mod, 1=trait PartialOrd<Rhs>, 2=struct Val,
        //   3=impl PartialOrd<Val> for Val, 4=impl<A, B> PartialOrd<&B> for &A where A: PartialOrd<B>,
        //   5=fn caller(kv: &(u32, Val), v: &&Val) -> bool
        let val_ty = tcx.adt(2, &[]);
        let ref_val = tcx.mk(tk::REF, val_ty, 0);
        let ref_ref_val = tcx.mk(tk::REF, ref_val, 0);
        let tup_ty = tcx.tuple(&[ty::UINT0 + 2, val_ty]);
        let ref_tup = tcx.mk(tk::REF, tup_ty, 0);
        let ref_p0 = tcx.mk(tk::REF, p0, 0);
        let ref_p1 = tcx.mk(tk::REF, p1, 0);
        let tref_val = tcx.intern_list(&[val_ty, val_ty]);
        let tref_ref = tcx.intern_list(&[ref_p0, ref_p1]);
        let pred_ab = tcx.intern_list(&[p0, p1]);
        let caller_sig = fn_sig(&mut tcx, &[ref_tup, ref_ref_val], ty::BOOL);
        tcx.freeze();

        let mut w = empty_world(6);
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::TRAIT, 0, 0),
            def(dk::STRUCT, 0, 0),
            def(dk::IMPL, 0, 0),
            def(dk::IMPL, 0, 0),
            def(dk::FN, 0, 0),
        ];
        w.gen_total[1] = 2;
        (w.impl_trait[3], w.ty_of[3]) = (1, val_ty);
        (w.gen_total[4], w.gen_own[4], w.impl_trait[4], w.ty_of[4]) = (2, 2, 1, ref_p0);
        w.ty_of[5] = caller_sig;
        w.preds = vec![concorde_ty::solve_cpu::world::Pred {
            kind: concorde_ty::consts::pk::TRAIT,
            tags: concorde_ty::consts::pk::TAG_PRED,
            neg: false,
            a: pred_ab,
            b: 1,
        }];
        (w.pred_first[4], w.pred_count[4]) = (0, 1);

        let simp_val = simp_of(&tcx, val_ty);
        let simp_ref = simp_of(&tcx, ref_p0);
        w.impls = vec![
            impl_rec(3, 1, val_ty, simp_val, tref_val),
            impl_rec(4, 1, ref_p0, simp_ref, tref_ref),
        ];
        w.tent = vec![[1, simp_val, 0], [1, simp_ref, 1]];
        w.tent.sort_by_key(|e| e[1]);
        w.tseg[1] = [0, NONE, 2];

        let f = empty_facts(&w);
        let mut lang = Lang::new(&f);
        lang.ops[k::B_LT as usize] = 1;

        let mut rhs_node = 0u32;
        let b = Ast::fn_body(5, 0, 2, |a, blk, p| {
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, st| {
                a.wrap(k::E_BINARY, k::B_LT, 0, st, |a, lt| {
                    a.wrap(k::E_REF, 0, 0, lt, |a, rf| {
                        a.wrap(k::E_TUPLE_FIELD, 0, 0, rf, |a, tf_| {
                            a.0.litval[tf_ as usize] = 1;
                            a.local(tf_, p[0]);
                        });
                    });
                    rhs_node = a.local(lt, p[1]);
                });
            });
        });

        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        assert_eq!(
            typed[0].adj.get(&rhs_node).map(Vec::as_slice),
            Some(
                &[
                    crate::cx::Adj::Deref { overloaded: false },
                    crate::cx::Adj::Deref { overloaded: false },
                    crate::cx::Adj::Borrow { mutable: false },
                ][..]
            ),
            "rhs `v: &&Val` must deref-coerce to `&Val` once `&kv.1` resolves"
        );
    }
}
