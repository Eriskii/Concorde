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
        let bse = b.kid_list(n)[0];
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
        let (steps, _) = self.autoderef(bi, rr);
        for (si, &(s, _)) in steps.iter().enumerate() {
            let s = self.shallow(s);
            let e = self.ent(s);
            let ft = match e[0] {
                tk::TUPLE if tuple => self.list(e[1]).get(idx).copied(),
                tk::ADT => {
                    let fields = self.f.fields.get(&e[1]).cloned().unwrap_or_default();
                    // `.0` names a field of a tuple struct only; a field not visible here is skipped, and the
                    // autoderef goes on (`boxed.0` on a `Box<Tuple>` is the tuple's, not the box's private field).
                    let fd = if tuple {
                        if self.f.ctor.get(e[1] as usize) == Some(&1) { fields.get(idx).copied() } else { None }
                    } else {
                        fields.iter().copied().find(|&f| self.w.defs[f as usize].name == name)
                    };
                    let fd = fd.filter(|&f| self.field_visible(bi, f));
                    fd.map(|f| {
                        let args = self.list(e[2]);
                        let t = self.s.tcx.subst(self.w.ty_of[f as usize], &args);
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
                for &(_, ov) in steps.iter().take(si + 1).skip(1) {
                    self.record_adj(base + bse, Adj::Deref { overloaded: ov });
                }
                let t = self.ty[p.node as usize];
                self.unify(t, ft);
                return Fire::Done;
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
                    let alias = self.mk_alias(self.f.lookup("core::ops::index::Index::Output"), &[s, idx_ty]);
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
        let op = self.bodies[bi].kid_list(p.node - base)[0];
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
        let op = self.bodies[bi].kid_list(n)[0];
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
            (self.lang.neg, self.f.lookup("core::ops::arith::Neg::Output"))
        } else {
            (self.lang.not, self.f.lookup("core::ops::bit::Not::Output"))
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
            // A literal's variable on the left with a concrete non-scalar right operand (`2.0 * vec3`, `2 * duration`
            // — `impl Mul<Vec3> for f32`, `impl Mul<Duration> for u32`): when exactly one integer/float type satisfies
            // the operator trait for `r`, unify `l` with it and re-run through the trait path below.
            if sr.is_none() && self.is_lit_var(l) && !self.is_infer(sr_) {
                let rr = self.resolve(r);
                let tr = if assign { self.lang.ops_assign[op as usize] } else { self.lang.ops[op as usize] };
                if tr != NONE && self.s.tcx.arg_flags(rr) & concorde_ty::consts::tf::HAS_INFER == 0 {
                    let sl_ = self.shallow(l);
                    let class = self.ent(sl_)[2];
                    let tys: Vec<u32> = if class == 1 {
                        (0..6).flat_map(|k| [ty::INT0 + k, ty::UINT0 + k]).collect()
                    } else {
                        (0..4).map(|k| ty::FLOAT0 + k).collect()
                    };
                    let mut ok = vec![];
                    for cand in tys {
                        self.use_eval = true;
                        let st = self.solve_trait(bi, tr, &[cand, rr], false);
                        self.use_eval = false;
                        if st == Status::Ok {
                            ok.push(cand);
                        }
                    }
                    if ok.len() == 1 {
                        self.unify_now(l, ok[0]);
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
        let tr = if assign { self.lang.ops_assign[op as usize] } else { self.lang.ops[op as usize] };
        if tr == NONE {
            self.unsupported(bi, "operator trait");
            return Fire::Done;
        }
        let rv = self.fresh();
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
        let names = [
            "arith::Add",
            "arith::Sub",
            "arith::Mul",
            "arith::Div",
            "arith::Rem",
            "bit::Shl",
            "bit::Shr",
            "bit::BitAnd",
            "bit::BitXor",
            "bit::BitOr",
        ];
        self.f.lookup(&format!("core::ops::{}::Output", names[op as usize]))
    }
}
