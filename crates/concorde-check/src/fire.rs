//! Firing pending items: dispatch, the shared solver wrappers.

use crate::ast::NONE;
use crate::cx::{Chk, pk};
use crate::gpu::prof::{self, sp};
use concorde_ty::consts::{CONST_TAG, UNSET, ck, tf, tk};
use concorde_ty::solve_cpu::{Answer, Status};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fire {
    Done,
    Wait,
}

impl Chk<'_> {
    /// Tries pending item `i` against the current (snapshot) state.
    pub fn fire(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let _p = prof::span(sp::FIRE + p.kind as usize);
        self.inf.set_body(p.body);
        self.inf.cur_node = p.node;
        if crate::dbg::body_filter().is_some() {
            let def = self.bi[p.body as usize].def;
            crate::dbg::set_body(self.f.paths.get(def as usize).map(String::as_str));
        }
        let r = self.fire_kind(i);
        self.inf.set_body(NONE);
        prof::attempt(p.kind, self.phase, r == Fire::Done);
        r
    }

    fn fire_kind(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        match p.kind {
            pk::COERCE => self.fire_coerce(i),
            pk::BLOCK => self.fire_block(i),
            pk::PROJ => self.fire_proj(i),
            pk::OBLIG => self.fire_oblig(i),
            pk::CAST => self.fire_cast(i),
            pk::TRY => self.fire_try(i),
            pk::PAT => self.fire_pat(i),
            pk::CALL => self.fire_call(i),
            pk::PATHREL => self.fire_pathrel(i),
            pk::METHOD => self.fire_method(i),
            pk::FIELD | pk::TUPLE_FIELD => self.fire_field(i),
            pk::INDEX => self.fire_index(i),
            pk::DEREF => self.fire_deref(i),
            pk::UNOP => self.fire_unop(i),
            pk::BINOP | pk::ASSIGN_OP => self.fire_binop(i),
            _ => {
                self.unsupported(bi, "pending kind");
                Fire::Done
            }
        }
    }

    /// The head of `t` if it is known (not an unbound variable); int/float variables count as unknown unless `numeric`.
    pub fn head(&mut self, t: u32) -> Option<u32> {
        let s = self.shallow(t);
        (!self.is_infer(s)).then_some(s)
    }

    /// Hash of the resolved types: an attempt whose inputs did not change since the last failure is skipped.
    pub fn fingerprint(&mut self, tys: &[u32]) -> u64 {
        let r = self.resolved(tys);
        Self::hash_resolved(&r)
    }

    /// The types resolved (`resolve` of each).
    pub fn resolved(&mut self, tys: &[u32]) -> Vec<u32> {
        tys.iter().map(|&t| if t == UNSET || t == NONE { t } else { self.resolve(t) }).collect()
    }

    /// `fingerprint` of types already resolved.
    pub fn hash_resolved(r: &[u32]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for &t in r {
            h = (h ^ t as u64).wrapping_mul(0x100000001b3);
        }
        h
    }

    /// Normalizes `<args[0] as Trait<..>>::item` with resolved args: the term (in the caller's variables) or `None`.
    pub fn solve_proj(&mut self, bi: usize, item: u32, args: &[u32]) -> Result<u32, Status> {
        let r = self.resolved(args);
        self.solve_proj_resolved(bi, item, &r)
    }

    /// `solve_proj` with `r` resolved already (`resolved`).
    pub fn solve_proj_resolved(&mut self, bi: usize, item: u32, r: &[u32]) -> Result<u32, Status> {
        let env = self.bi[bi].env;
        self.stats.solver_calls += 1;
        let sol = {
            let _p = prof::span(sp::SOLVE_PROJ);
            prof::goal(sp::SOLVE_PROJ, item);
            self.s.project(item, r, env)
        };
        match sol.ans.status {
            Status::Ok | Status::Rigid => {
                let t = self.s.term(&sol);
                if t == UNSET || t == 0 { Err(Status::Err) } else { Ok(t) }
            }
            // The selected impl's parameters are not determined yet (`<&mut Drain<?T, ?F> as FnOnce<(usize,)>>::Output`
            // through `impl FnOnce<(usize,)> for &mut Drain<T, F> where F: FnMut(T) -> U`): undecided while the
            // arguments hold variables, as rule 67's obligations (the projection was dropped as a mismatch).
            Status::Err
                if sol.ans.why == concorde_ty::solve_cpu::Why::Unbound
                    && r.iter().any(|&a| a & CONST_TAG == 0 && self.s.tcx.flags(a) & tf::HAS_INFER != 0) =>
            {
                Err(Status::Ambig)
            }
            st => Err(st),
        }
    }

    /// `args[0]: trait_def<args[1..]>`: the status and the variables the selection binds (already applied as equalities).
    pub fn solve_trait(&mut self, bi: usize, trait_def: u32, args: &[u32], apply: bool) -> Status {
        self.solve_trait_ans(bi, trait_def, args, apply).status
    }

    /// `solve_trait` with the whole answer (why an `Err` is one).
    pub fn solve_trait_ans(&mut self, bi: usize, trait_def: u32, args: &[u32], apply: bool) -> Answer {
        let r = self.resolved(args);
        self.solve_trait_resolved_ans(bi, trait_def, &r, apply)
    }

    /// `solve_trait` with `r` resolved already (`resolved`).
    pub fn solve_trait_resolved(&mut self, bi: usize, trait_def: u32, r: &[u32], apply: bool) -> Status {
        self.solve_trait_resolved_ans(bi, trait_def, r, apply).status
    }

    /// `solve_trait_ans` with `r` resolved already.
    fn solve_trait_resolved_ans(&mut self, bi: usize, trait_def: u32, r: &[u32], apply: bool) -> Answer {
        let env = self.bi[bi].env;
        self.stats.solver_calls += 1;
        let sol = {
            let _p = prof::span(if self.use_eval { sp::SOLVE_EVAL } else { sp::SOLVE_SELECT });
            prof::goal(if self.use_eval { sp::SOLVE_EVAL } else { sp::SOLVE_SELECT }, trait_def);
            if self.use_eval { self.s.eval(trait_def, r, env) } else { self.s.select(trait_def, r, env) }
        };
        // An ambiguous evaluation still reports what its one selected candidate determined (the header, and nested
        // obligations that held): rustc's fulfillment makes that progress too.
        if matches!(sol.ans.status, Status::Ok | Status::Ambig) && apply {
            for (v, t) in self.s.bindings(&sol) {
                let vt = self.inf.vty(&mut self.s.tcx, v);
                let t = self.norm_open_aliases(bi, t);
                self.unify(vt, t);
            }
        }
        if sol.ans.status == Status::Ok && apply && r.iter().any(|&a| self.open_const(a)) {
            self.bind_consts(&sol, trait_def, r, env);
        }
        if sol.ans.status == Status::Ok && apply && self.register_nested {
            self.nested_obligations(bi, &sol);
        }
        sol.ans
    }

    /// rustc's nested obligations: the where-clauses of the impl a selection chose, with the impl's arguments, become
    /// obligations of the body when they still hold inference variables. `Vec<?T>: PartialEq<&[usize]>` selects `impl
    /// PartialEq<&[U]> for Vec<T, A> where T: PartialEq<U>`, so `?T: PartialEq<usize>` waits until `?T` is known, and
    /// a literal's variable (`{integer}: PartialEq<usize>`) is decided by it instead of falling back to `i32`.
    fn nested_obligations(&mut self, bi: usize, sol: &concorde_ty::solve_cpu::Solution) {
        use concorde_ty::solve_cpu::CandKind;
        if sol.ans.cand != CandKind::Impl || sol.ans.args == 0 || sol.ans.args == UNSET {
            return;
        }
        let Some(rec) = self.s.w.impls.get(sol.ans.rec as usize) else { return };
        let def = rec.def;
        let ia = self.s.tcx.list(sol.ans.args).to_vec();
        if ia.contains(&UNSET) {
            return;
        }
        let ia: Vec<u32> = ia.into_iter().map(|a| self.s.tcx.uncanon(a, &sol.vars)).collect();
        // Projection where-clauses too (`F: FnOnce() -> T` is `<F as FnOnce<()>>::Output == T`): once `F` is known
        // its output decides `T` (rule 461).
        let projs: Vec<(u32, u32)> = self
            .s
            .w
            .preds_of(def)
            .iter()
            .filter(|p| p.kind == concorde_ty::consts::pk::PROJ && !p.neg)
            .map(|p| (p.a, p.b))
            .collect();
        for (a, b) in projs {
            let (alias, term) = (self.s.tcx.subst(a, &ia), self.s.tcx.subst(b, &ia));
            let open = [alias, term].iter().any(|&x| {
                let r = self.resolve(x);
                self.s.tcx.arg_flags(r) & tf::HAS_INFER != 0
            });
            if open {
                let term = self.norm_aliases(bi, term);
                self.push_proj(bi, alias, term);
            }
        }
        let preds: Vec<(u32, u32)> = self
            .s
            .w
            .preds_of(def)
            .iter()
            .filter(|p| p.kind == concorde_ty::consts::pk::TRAIT && !p.neg && p.b != self.lang.sized)
            .map(|p| (p.b, p.a))
            .collect();
        for (tr, a) in preds {
            let l = self.s.tcx.list(a).to_vec();
            let args: Vec<u32> = l.iter().map(|&x| self.s.tcx.subst(x, &ia)).collect();
            let open = args.iter().any(|&x| {
                let r = self.resolve(x);
                self.s.tcx.arg_flags(r) & tf::HAS_INFER != 0
            });
            if !open {
                continue;
            }
            let li = self.s.tcx.intern_list(&args);
            self.push(crate::cx::Pending {
                kind: crate::cx::pk::OBLIG,
                body: bi as u32,
                node: NONE,
                a: tr,
                b: li,
                c: 0,
                seen: 0,
                alive: true,
            });
            self.stats.created[crate::cx::pk::OBLIG as usize] += 1;
        }
    }

    /// Whether `a` is or holds a const inference variable (`a` resolved: `resolve` follows the bound ones). The walk
    /// is bounded (a type sharing subterms is a DAG): past 1024 nodes the answer is no.
    fn open_const(&self, a: u32) -> bool {
        let tcx = &self.s.tcx;
        if tcx.arg_flags(a) & tf::HAS_INFER == 0 {
            return false;
        }
        let (mut stack, mut kids, mut n) = (vec![a], Vec::new(), 0);
        while let Some(x) = stack.pop() {
            n += 1;
            if n > 1024 {
                return false;
            }
            if x & CONST_TAG != 0 {
                if tcx.list(x & !CONST_TAG).first() == Some(&ck::INFER) {
                    return true;
                }
                continue;
            }
            if x == UNSET || x == 0 || tcx.flags(x) & tf::HAS_INFER == 0 {
                continue;
            }
            kids.clear();
            tcx.kids(x, &mut kids);
            stack.extend_from_slice(&kids);
        }
        false
    }

    /// The solver matches const variables without binding them: the selected candidate's trait ref binds the goal's
    /// (`R: Sw<?N>` selecting `impl Sw<3> for R` makes `?N` 3; the where-clause `Self: Sw<N>`, `N`;
    /// `Simd<i16, N>: Shr<Simd<i16, ?M>>` selecting `impl Shr<Simd<i16, N>> for Simd<i16, N>`, `?M` N). rustc unifies
    /// the goal with the candidate's header the same way.
    fn bind_consts(&mut self, sol: &concorde_ty::solve_cpu::Solution, trait_def: u32, goal: &[u32], env: u32) {
        use concorde_ty::solve_cpu::CandKind;
        let tref: Vec<u32> = match sol.ans.cand {
            CandKind::Impl => {
                let Some(rec) = self.s.w.impls.get(sol.ans.rec as usize) else { return };
                let tl = rec.tref;
                if sol.ans.args == 0 || sol.ans.args == UNSET {
                    return;
                }
                let ia = self.s.tcx.list(sol.ans.args).to_vec();
                let ia: Vec<u32> = ia.into_iter().map(|a| self.s.tcx.uncanon(a, &sol.vars)).collect();
                let tl = self.s.tcx.list(tl).to_vec();
                tl.into_iter().map(|e| self.s.tcx.subst(e, &ia)).collect()
            }
            CandKind::Env => match self.s.env_list(env).get(sol.ans.rec as usize) {
                Some(&concorde_ty::solve_cpu::goal::Clause::Trait { args, .. }) => self.s.tcx.list(args).to_vec(),
                _ => return,
            },
            // The object's trait ref (its principal's, or a supertrait's): a method called on `dyn Foo<N>` gets `N` for
            // the trait's const parameter (`v.test()` in `fn use_dyn<const N: usize>(v: &dyn Foo<N>)`).
            CandKind::Object => match self.object_trait_ref(goal.first().copied().unwrap_or(UNSET), trait_def) {
                Some(r) => r,
                None => return,
            },
            _ => return,
        };
        // An impl parameter the selection left unbound stays a parameter in `tref`: then only a header free of
        // parameters is used (otherwise its parameters are the body's own).
        let unbound = sol.ans.cand == CandKind::Impl && self.s.tcx.list(sol.ans.args).contains(&UNSET);
        let bad = if unbound { tf::HAS_PARAM | tf::HAS_INFER } else { tf::HAS_INFER };
        for (j, &a) in goal.iter().enumerate() {
            let Some(&c) = tref.get(j) else { continue };
            if !self.open_const(a) {
                continue;
            }
            if self.s.tcx.arg_flags(c) & bad == 0 {
                self.unify(a, c);
            } else {
                // The candidate's side still holds type variables (`[?int; ?N]: PartialEq<[u8; 3]>` selects the
                // impl with `[?int; 3]`): only its consts at the positions of the goal's const variables are taken.
                self.bind_const_positions(a, c, bad);
            }
        }
    }

    /// The trait ref `[dyn, args..]` of trait `tr` among the principal of object type `d` and its supertraits.
    fn object_trait_ref(&mut self, d: u32, tr: u32) -> Option<Vec<u32>> {
        if self.kind(d) != tk::DYN {
            return None;
        }
        let l = self.list(self.ent(d)[1]);
        let parts = concorde_ty::solve_cpu::tcx::dyn_parts(&l);
        if parts.principal == NONE || parts.principal == 0 {
            return None;
        }
        let mut refs = vec![(parts.principal, std::iter::once(d).chain(l[parts.args].iter().copied()).collect())];
        let mut i = 0;
        while i < refs.len() && i < 64 {
            if refs[i].0 == tr {
                return Some(refs.swap_remove(i).1);
            }
            let (t, a): (u32, Vec<u32>) = refs[i].clone();
            for s in self.s.super_refs_norm(t, &a) {
                if !refs.contains(&s) {
                    refs.push(s);
                }
            }
            i += 1;
        }
        None
    }

    /// Unifies each const variable of `a` with the const at the same position of `c` when that one is free of
    /// `bad` flags (types are walked in step, as far as their shapes agree; bounded: at most 1024 nodes).
    fn bind_const_positions(&mut self, a: u32, c: u32, bad: u32) {
        let (mut stack, mut ka, mut kc, mut n) = (vec![(a, c)], Vec::new(), Vec::new(), 0);
        let mut found = vec![];
        while let Some((x, y)) = stack.pop() {
            n += 1;
            if n > 1024 {
                return;
            }
            let tcx = &self.s.tcx;
            if x & CONST_TAG != 0 || y & CONST_TAG != 0 {
                let open = x & CONST_TAG != 0 && tcx.list(x & !CONST_TAG).first() == Some(&ck::INFER);
                if open
                    && y & CONST_TAG != 0
                    && tcx.list(y & !CONST_TAG).first().is_some_and(|&k| k != ck::INFER && k != ck::ERROR)
                    && tcx.arg_flags(y) & bad == 0
                {
                    found.push((x, y));
                }
                continue;
            }
            if x == UNSET || y == UNSET || x == 0 || y == 0 || tcx.arg_flags(x) & tf::HAS_INFER == 0 {
                continue;
            }
            let (ex, ey) = (tcx.ent(x), tcx.ent(y));
            if ex[0] != ey[0] || ex[0] == tk::INFER {
                continue;
            }
            ka.clear();
            kc.clear();
            tcx.kids(x, &mut ka);
            tcx.kids(y, &mut kc);
            if ka.len() == kc.len() {
                stack.extend(ka.iter().copied().zip(kc.iter().copied()));
            }
        }
        for (x, y) in found {
            self.unify(x, y);
        }
    }

    /// Whether expression `e` evaluates an operand of type `!` unconditionally (a tuple, array, call, struct literal
    /// or operator with a `return` among its operands): rustc's divergence of the expression.
    fn operand_diverges(&mut self, bi: usize, e: u32, depth: u32) -> bool {
        use crate::ast::k;
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let strict = match b.kind[e as usize] {
            k::E_TUPLE | k::E_ARRAY | k::E_CALL | k::E_METHOD | k::E_PAREN | k::E_STRUCT | k::E_FIELD_INIT => true,
            k::E_UNARY | k::E_REF | k::E_CAST | k::E_FIELD | k::E_TUPLE_FIELD | k::E_INDEX | k::E_REPEAT => true,
            k::E_BINARY => !matches!(b.fl(e) & k::F_OP_MASK, k::B_AND | k::B_OR),
            _ => false,
        };
        // An `if` / `while` whose (first) condition, a `match` whose scrutinee, a `let` condition whose scrutinee
        // diverges (`if let _ = return x {}`): what runs first diverges.
        let first = match b.kind[e as usize] {
            k::E_IF | k::E_MATCH => b.kid_list(e).first().copied(),
            k::E_LET => b.kid_list(e).last().copied(),
            _ => None,
        };
        if let Some(c) = first
            && depth <= 8
        {
            let t = self.ty[(base + c) as usize];
            if t == concorde_ty::consts::UNSET || t == 0 {
                return false;
            }
            let sh = self.shallow(t);
            return self.kind(sh) == tk::NEVER || self.operand_diverges(bi, c, depth + 1);
        }
        if !strict || depth > 8 {
            return false;
        }
        b.kid_list(e).into_iter().any(|c| {
            let t = self.ty[(base + c) as usize];
            if t == concorde_ty::consts::UNSET || t == 0 {
                return false;
            }
            let sh = self.shallow(t);
            self.kind(sh) == tk::NEVER || self.operand_diverges(bi, c, depth + 1)
        })
    }

    pub fn fire_block(&mut self, i: usize) -> Fire {
        // A block without tail: `()`, or `!` when one of its statements diverges.
        let p = self.pend[i];
        let bi = p.body as usize;
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let n = p.node - base;
        let mut unknown = false;
        let mut diverges = false;
        for s in b.kid_list(n) {
            // An expression statement, or a `let` whose initializer diverges (`let _x: (String, !) = (.., return
            // v);`: rustc's divergence of the block).
            let e = match b.kind[s as usize] {
                crate::ast::k::STMT_SEMI | crate::ast::k::STMT_EXPR => Some(b.kid_list(s)[0]),
                crate::ast::k::STMT_LET if b.fl(s) & crate::ast::k::F_LET_INIT != 0 => {
                    let kids = b.kid_list(s);
                    let pi = kids.iter().position(|&c| crate::cx::is_pat_kind(b.kind[c as usize]));
                    pi.map(|i| i + 1 + (b.fl(s) & crate::ast::k::F_HAS_TY != 0) as usize)
                        .and_then(|i| kids.get(i).copied())
                }
                _ => None,
            };
            let Some(e) = e else { continue };
            let et = self.ty[(base + e) as usize];
            let sh = self.shallow(et);
            if self.kind(sh) == tk::NEVER || self.operand_diverges(bi, e, 0) {
                diverges = true;
            } else if self.is_infer(sh) && b.kind[s as usize] != crate::ast::k::STMT_LET {
                unknown = true;
            }
        }
        if unknown && !diverges && self.phase == 0 {
            return Fire::Wait;
        }
        // A coroutine block's value is its return type (`a`), not the node's.
        let t = if p.a != crate::ast::NONE { p.a } else { self.ty[p.node as usize] };
        // A diverging block whose type the expected type decided already (an arm unified with a known target, a
        // nested tail): its `!` coerces to that type (never-to-any), as rustc gives the block the expected type.
        let st = self.shallow(t);
        if diverges && !self.is_infer(st) {
            return Fire::Done;
        }
        self.unify(t, if diverges { concorde_ty::consts::ty::NEVER } else { concorde_ty::consts::ty::UNIT });
        Fire::Done
    }
}
