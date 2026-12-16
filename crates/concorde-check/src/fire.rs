//! Firing pending items: dispatch, the shared solver wrappers.

use crate::ast::NONE;
use crate::cx::{Chk, pk};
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
        self.inf.set_body(p.body);
        self.inf.cur_node = p.node;
        let r = self.fire_kind(i);
        self.inf.set_body(NONE);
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
        let mut h = 0xcbf29ce484222325u64;
        for &t in tys {
            let r = if t == UNSET || t == NONE { t } else { self.resolve(t) };
            h = (h ^ r as u64).wrapping_mul(0x100000001b3);
        }
        h
    }

    /// The types resolved (`resolve` of each).
    pub fn resolved(&mut self, tys: &[u32]) -> Vec<u32> {
        tys.iter().map(|&t| if t == UNSET || t == NONE { t } else { self.resolve(t) }).collect()
    }

    /// `fingerprint` of types already resolved.
    #[inline]
    pub fn hash_resolved(r: &[u32]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for &t in r {
            h = (h ^ t as u64).wrapping_mul(0x100000001b3);
        }
        h
    }

    fn with_resolved<R>(&mut self, args: &[u32], f: impl FnOnce(&mut Self, &[u32]) -> R) -> R {
        if args.len() <= 8 {
            let mut buf = [0u32; 8];
            for (i, &t) in args.iter().enumerate() {
                buf[i] = if t == UNSET || t == NONE { t } else { self.resolve(t) };
            }
            return f(self, &buf[..args.len()]);
        }
        let r = self.resolved(args);
        f(self, &r)
    }

    /// Normalizes `<args[0] as Trait<..>>::item` with resolved args: the term (in the caller's variables) or `None`.
    pub fn solve_proj(&mut self, bi: usize, item: u32, args: &[u32]) -> Result<u32, Status> {
        self.with_resolved(args, |s, r| s.solve_proj_resolved(bi, item, r))
    }

    /// `solve_proj` with `r` resolved already (`resolved`).
    pub fn solve_proj_resolved(&mut self, bi: usize, item: u32, r: &[u32]) -> Result<u32, Status> {
        self.set_body_krate(bi);
        let env = self.bi[bi].env;
        self.stats.solver_calls += 1;
        let sol = self.s.project(item, r, env);
        match sol.ans.status {
            Status::Ok | Status::Rigid => {
                let t = self.s.term(&sol);
                if t == UNSET || t == 0 { Err(Status::Err) } else { Ok(t) }
            }
            // The selected impl's parameters are not determined yet (`<&mut Drain<?T, ?F> as FnOnce<(usize,)>>::Output`
            // through `impl FnOnce<(usize,)> for &mut Drain<T, F> where F: FnMut(T) -> U`), or a child
            // normalization/obligation stalled on an open inference variable (e.g. `fallible_iterator::test::flatten`'s
            // `<Flatten<Convert<Map<..., Ok<?T, ()>>>> as FallibleIterator>::Item` before `?T` resolves): keep pending
            // while arguments hold variables, matching `fire_oblig.rs`.
            Status::Err
                if matches!(sol.ans.why, concorde_ty::solve_cpu::Why::Unbound | concorde_ty::solve_cpu::Why::Child)
                    && r.iter().any(|&a| {
                        a != UNSET && a != NONE && self.s.tcx.arg_flags(a) & tf::HAS_INFER != 0
                    }) =>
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
        self.with_resolved(args, |s, r| s.solve_trait_resolved_ans(bi, trait_def, r, apply))
    }

    /// `solve_trait_ans` with `r` resolved already.
    pub(crate) fn solve_trait_resolved_ans(&mut self, bi: usize, trait_def: u32, r: &[u32], apply: bool) -> Answer {
        self.set_body_krate(bi);
        let env = self.bi[bi].env;
        self.stats.solver_calls += 1;
        let sol = if self.use_eval { self.s.eval(trait_def, r, env) } else { self.s.select(trait_def, r, env) };
        // An ambiguous evaluation still reports what its one selected candidate determined (the header, and nested
        // obligations that held): rustc's fulfillment makes that progress too.
        if matches!(sol.ans.status, Status::Ok | Status::Ambig)
            && apply
            && !sol.vars.is_empty()
            && sol.ans.binds != 0
            && sol.ans.binds != UNSET
        {
            let inf = &mut self.inf;
            for (v, t) in self.s.bindings_with(&sol, |class| inf.fresh_var(class as u8)) {
                let vt = self.inf.vty(&mut self.s.tcx, v);
                let t = self.norm_open_aliases(bi, t);
                self.unify(vt, t);
            }
        }
        if sol.ans.status == Status::Ok
            && apply
            && sol.ans.cand == concorde_ty::solve_cpu::CandKind::Env
            && r.iter().any(|&a| a != UNSET && a != NONE && self.s.tcx.arg_flags(a) & tf::HAS_INFER != 0)
        {
            self.bind_env_proj_args(bi, trait_def, sol.ans.rec, r, env);
        }
        if sol.ans.status == Status::Ok && apply && r.iter().any(|&a| self.open_const(a)) {
            self.bind_consts(&sol, trait_def, r, env);
        }
        if sol.ans.status == Status::Ok && apply && self.register_nested {
            self.nested_obligations(bi, &sol);
        }
        sol.ans
    }

    /// When a `CandKind::Env` clause matched a goal with open inference variables via deferred unnormalized
    /// projections (e.g. `G: FnMut<(Acc, Either<L::Item, ?R>)>` matching `G: FnMut<(Acc, Self::Item)>` in
    /// `either::IterEither::{fold,for_each,collect,partition,all,any,find_map,position,rfold}`), normalize the
    /// clause's projected arguments and unify them with the goal's open arguments so `?R` is determined.
    fn bind_env_proj_args(&mut self, bi: usize, trait_def: u32, rec: u32, r: &[u32], env: u32) {
        let Some(&concorde_ty::solve_cpu::goal::Clause::Trait { trait_def: td, args }) =
            self.s.env_list(env).get(rec as usize)
        else {
            return;
        };
        if td != trait_def {
            return;
        }
        let n = self.s.tcx.list(args).len();
        if n != r.len() {
            return;
        }
        let any_proj = (0..n).any(|j| {
            let ca = self.s.tcx.list(args)[j];
            let ra = r[j];
            ra != UNSET
                && ra != NONE
                && self.s.tcx.arg_flags(ra) & tf::HAS_INFER != 0
                && ca != UNSET
                && ca != NONE
                && self.s.tcx.arg_flags(ca) & tf::HAS_PROJ != 0
        });
        if !any_proj {
            return;
        }
        let cargs = self.s.tcx.list(args).to_vec();
        for (j, &ca) in cargs.iter().enumerate() {
            let ra = r[j];
            if ra == UNSET
                || ra == NONE
                || self.s.tcx.arg_flags(ra) & tf::HAS_INFER == 0
                || ca == UNSET
                || ca == NONE
                || self.s.tcx.arg_flags(ca) & tf::HAS_PROJ == 0
            {
                continue;
            }
            let na = self.norm_now(bi, ca);
            if na != ca {
                self.unify(ra, na);
            }
        }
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
        let w = self.w;
        let w_preds = w.preds_of(def);
        if w_preds.is_empty() {
            return;
        }
        // When every impl argument is concrete (no `HAS_INFER`), substituting into `w_preds` can never introduce
        // inference variables, so zero nested projections or obligations can be open.
        let mut any_infer = false;
        for &a in self.s.tcx.list(sol.ans.args) {
            if a == UNSET {
                return;
            }
            if self.s.tcx.arg_flags(a) & tf::HAS_INFER != 0 {
                any_infer = true;
            }
        }
        if !any_infer {
            return;
        }
        let mut ia = self.s.tcx.list(sol.ans.args).to_vec();
        for a in &mut ia {
            *a = self.s.tcx.uncanon(*a, &sol.vars);
        }
        // Projection where-clauses too (`F: FnOnce() -> T` is `<F as FnOnce<()>>::Output == T`): once `F` is known
        // its output decides `T` (rule 461).
        for pr in w_preds {
            if pr.kind != concorde_ty::consts::pk::PROJ || pr.neg {
                continue;
            }
            let (alias, term) = (self.s.tcx.subst(pr.a, &ia), self.s.tcx.subst(pr.b, &ia));
            let open = [alias, term].iter().any(|&x| {
                let r = self.resolve(x);
                self.s.tcx.arg_flags(r) & tf::HAS_INFER != 0
            });
            if open {
                let term = self.norm_aliases(bi, term);
                self.push_proj(bi, alias, term);
            }
        }
        let mut args = Vec::new();
        for pr in w_preds {
            if pr.kind != concorde_ty::consts::pk::TRAIT || pr.neg || pr.b == self.lang.sized {
                continue;
            }
            args.clear();
            let n = self.s.tcx.list(pr.a).len();
            let mut any_proj = false;
            for j in 0..n {
                let x = self.s.tcx.list(pr.a)[j];
                let s = self.s.tcx.subst(x, &ia);
                if self.s.tcx.arg_flags(s) & tf::HAS_PROJ != 0 {
                    any_proj = true;
                }
                args.push(s);
            }
            if any_proj {
                for a in &mut args {
                    *a = self.norm_aliases(bi, *a);
                }
            }
            let open = args.iter().any(|&x| {
                let r = self.resolve(x);
                self.s.tcx.arg_flags(r) & tf::HAS_INFER != 0
            });
            if !open {
                continue;
            }
            let li = self.s.tcx.intern_list(&args);
            self.push(pk::OBLIG, bi, NONE, pr.b, li, 0);
        }
    }

    /// Whether `a` is or holds a const inference variable (`a` resolved: `resolve` follows the bound ones). The walk
    /// is bounded (a type sharing subterms is a DAG): past 1024 nodes the answer is no.
    fn open_const(&self, a: u32) -> bool {
        if self.const_vars.is_empty() {
            return false;
        }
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
            // Builtin `Fn` / `FnMut` / `FnOnce` / `AsyncFn*` impls (`FN_DEF`, `FN_PTR`, `CLOSURE`): bind const
            // variables in the argument tuple from the callable's inputs (e.g. `self.read_array().map(u32::from_be_bytes)`
            // binds `?N` from `u32::from_be_bytes: fn([u8; 4]) -> u32`).
            CandKind::Builtin => match self.builtin_fn_trait_ref(goal.first().copied().unwrap_or(UNSET), trait_def) {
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
            if self.open_const(a) {
                if self.s.tcx.arg_flags(c) & bad == 0 {
                    self.unify(a, c);
                } else {
                    // The candidate's side still holds type variables (`[?int; ?N]: PartialEq<[u8; 3]>` selects the
                    // impl with `[?int; 3]`): only its consts at the positions of the goal's const variables are taken.
                    self.bind_const_positions(a, c, bad);
                }
            }
            // For builtin `Fn*` impls, const variables can also live on the callable's input tuple (`tref[1]`, e.g.
            // `ConcreteInt::U32<?N>: FnOnce(([?T; 1],))` where `tref[1] = ([u32; ?N],)`): bind them from `goal[j]`.
            if sol.ans.cand == CandKind::Builtin && self.open_const(c) {
                self.bind_const_positions(c, a, bad);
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

    /// The builtin trait ref `[me, (inputs..)]` for a callable `me` implementing `Fn` / `FnMut` / `FnOnce` / `AsyncFn*`.
    fn builtin_fn_trait_ref(&mut self, me: u32, trait_def: u32) -> Option<Vec<u32>> {
        use concorde_ty::solve_cpu::consts::lk;
        if !matches!(
            self.s.w.lk(trait_def),
            lk::FN | lk::FN_MUT | lk::FN_ONCE | lk::ASYNC_FN | lk::ASYNC_FN_MUT | lk::ASYNC_FN_ONCE
        ) {
            return None;
        }
        let (inputs, _) = self.s.fn_sig_io(me)?;
        let tup = self.s.tcx.tuple(&inputs);
        Some(vec![me, tup])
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

    /// Whether expression `e` diverges unconditionally: a strict composite with a `!` operand, a `match` whose
    /// scrutinee or all arms diverge, an `if` whose condition or both `then`/`else` branches diverge, or a plain
    /// unlabeled block containing a diverging statement (`yasna`'s `match contents { .. => return .. };`).
    fn operand_diverges(&mut self, bi: usize, e: u32, depth: u32) -> bool {
        use crate::ast::k;
        if depth > 8 {
            return false;
        }
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let child_diverges = |s: &mut Self, c: u32| {
            let t = s.ty[(base + c) as usize];
            if t == UNSET || t == 0 {
                return false;
            }
            let sh = s.shallow(t);
            s.kind(sh) == tk::NEVER || s.operand_diverges(bi, c, depth + 1)
        };
        match b.kind[e as usize] {
            k::E_MATCH => {
                let mut scrut = None;
                let mut arms_div = true;
                for c in b.children(e) {
                    let ck = b.kind[c as usize];
                    if ck == k::ATTR {
                        continue;
                    }
                    if scrut.is_none() && ck != k::ARM {
                        scrut = Some(c);
                        if child_diverges(self, c) {
                            return true;
                        }
                    } else if ck == k::ARM && arms_div {
                        arms_div = b.last_kid(c).is_some_and(|body| child_diverges(self, body));
                    }
                }
                arms_div
            }
            k::E_IF => {
                let mut parts = [NONE; 3];
                let mut np = 0usize;
                for c in b.children(e) {
                    if b.kind[c as usize] != k::ATTR && np < 3 {
                        parts[np] = c;
                        np += 1;
                    }
                }
                if np == 0 {
                    return false;
                }
                if child_diverges(self, parts[0]) {
                    return true;
                }
                np == 3 && child_diverges(self, parts[1]) && child_diverges(self, parts[2])
            }
            k::E_BLOCK => {
                if self.has_break[(base + e) as usize]
                    || b.fl(e) & k::F_TRY != 0
                    || crate::coroutine::is_closure_like(b, e)
                {
                    return false;
                }
                for s in b.children(e) {
                    let sk = b.kind[s as usize];
                    let se = match sk {
                        k::STMT_SEMI | k::STMT_EXPR => b.first_kid(s),
                        k::STMT_LET if b.fl(s) & k::F_LET_INIT != 0 => {
                            let kids = b.kid_list(s);
                            let pi = kids.iter().position(|&c| crate::cx::is_pat_kind(b.kind[c as usize]));
                            pi.map(|i| i + 1 + (b.fl(s) & k::F_HAS_TY != 0) as usize)
                                .and_then(|i| kids.get(i).copied())
                        }
                        _ => None,
                    };
                    if let Some(se) = se
                        && child_diverges(self, se)
                    {
                        return true;
                    }
                }
                false
            }
            k::E_LET => b.last_kid(e).is_some_and(|c| child_diverges(self, c)),
            kd => {
                let strict = matches!(
                    kd,
                    k::E_TUPLE
                        | k::E_ARRAY
                        | k::E_CALL
                        | k::E_METHOD
                        | k::E_PAREN
                        | k::E_STRUCT
                        | k::E_FIELD_INIT
                        | k::E_UNARY
                        | k::E_REF
                        | k::E_CAST
                        | k::E_FIELD
                        | k::E_TUPLE_FIELD
                        | k::E_INDEX
                        | k::E_REPEAT
                ) || (kd == k::E_BINARY && !matches!(b.fl(e) & k::F_OP_MASK, k::B_AND | k::B_OR));
                strict && b.children(e).any(|c| b.kind[c as usize] != k::ATTR && child_diverges(self, c))
            }
        }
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
        for s in b.children(n) {
            let sk = b.kind[s as usize];
            if sk == crate::ast::k::ATTR {
                continue;
            }
            // An expression statement, or a `let` whose initializer diverges (`let _x: (String, !) = (.., return
            // v);`: rustc's divergence of the block).
            let e = match sk {
                crate::ast::k::STMT_SEMI | crate::ast::k::STMT_EXPR => b.first_kid(s),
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
            } else if self.is_infer(sh) && sk != crate::ast::k::STMT_LET {
                unknown = true;
            }
        }
        if unknown && !diverges && self.phase == 0 {
            return Fire::Wait;
        }
        // A coroutine block's value is its return type (`a`), not the node's.
        let t = if p.a != crate::ast::NONE { p.a } else { self.ty[p.node as usize] };
        // A diverging block whose type the expected type decided already (an arm unified with a known target, a
        // nested tail), or a labeled block with a `break 'label` whose fallthrough diverges: its `!` coerces to
        // that type (never-to-any), leaving the `break`s to decide the labeled block's type like `loop`.
        let st = self.shallow(t);
        if diverges && (self.has_break[p.node as usize] || !self.is_infer(st)) {
            return Fire::Done;
        }
        self.unify(t, if diverges { concorde_ty::consts::ty::NEVER } else { concorde_ty::consts::ty::UNIT });
        Fire::Done
    }
}

#[cfg(test)]
mod tests {
    use crate::ast::{Body, NONE, k};
    use crate::cx::{Chk, Lang};
    use crate::exec::Verdict;
    use crate::test_util::{base_tcx, close, def, empty_facts, empty_world, fn_sig, push};
    use concorde_resolve::consts::{dk, res};
    use concorde_ty::consts::{CONST_TAG, ck, tk, ty};
    use concorde_ty::solve_cpu::consts::lk;
    use concorde_ty::solve_cpu::{Solver, Status};

    /// Regression for `wgpu_core::pipeline_cache::read_u32` (`self.read_array().map(u32::from_be_bytes)`):
    /// solving `FN_DEF(u32::from_be_bytes): FnOnce(([u8; ?N],))` via `CandKind::Builtin` must bind `?N = 4`
    /// inside `bind_consts` instead of leaving `?N` unbound (which fell back to `{const-error}`).
    #[test]
    fn builtin_fn_once_binds_const_array_len() {
        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        let (u8_ty, u32_ty, usize_ty) = (ty::UINT0, ty::UINT0 + 2, ty::UINT0 + 5);
        let c4_raw = tcx.intern_list(&[ck::VALUE, usize_ty, 4, 0]);
        let arr4 = tcx.mk(tk::ARRAY, u8_ty, c4_raw);
        let from_be_sig = fn_sig(&mut tcx, &[arr4], u32_ty);
        let fn_def_ty = tcx.mk(tk::FN_DEF, 2, empty);
        let test_sig = fn_sig(&mut tcx, &[], ty::UNIT);
        tcx.freeze();

        // Defs: 0=mod, 1=trait FnOnce<Args>, 2=fn from_be_bytes([u8; 4]) -> u32, 3=fn test()
        let mut w = empty_world(4);
        w.defs[0] = def(dk::MOD, NONE, 0);
        w.defs[1] = def(dk::TRAIT, 0, 0);
        (w.gen_total[1], w.lang[1]) = (2, lk::FN_ONCE as u8);
        w.lang_def[lk::FN_ONCE as usize - 1] = 1;
        w.defs[2] = def(dk::FN, 0, 0);
        w.ty_of[2] = from_be_sig;
        w.defs[3] = def(dk::FN, 0, 0);
        w.ty_of[3] = test_sig;

        let f = empty_facts(&w);
        let b = Body { def: 3, ..Default::default() };
        let lang = Lang::new(&f);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);

        let cn = chk.fresh_const();
        let arr_n = chk.mk(tk::ARRAY, u8_ty, cn & !CONST_TAG);
        let arg_tup = chk.tuple(&[arr_n]);
        assert_eq!(chk.solve_trait(0, 1, &[fn_def_ty, arg_tup], true), Status::Ok);
        chk.inf.drain(&mut chk.s.tcx);
        assert_eq!(chk.resolve(cn), CONST_TAG | c4_raw, "builtin FnOnce must bind const array length `?N = 4`");
    }

    /// Regression for `naga::proc::constant_evaluator::math` (`Result::map(res, ConcreteInt::U32)`):
    /// solving `FN_DEF(ConcreteInt::U32, [?N]): FnOnce(([?T; 1],))` via `CandKind::Builtin` must bind BOTH
    /// `?T = u32` (from `fn_sig`) and `?N = 1` (const var on `tref[1]` bound from concrete `goal[1]`).
    #[test]
    fn builtin_fn_once_tuple_variant_binds_ctor_const_and_arg_ty() {
        let mut tcx = base_tcx();
        let (u32_ty, usize_ty) = (ty::UINT0 + 2, ty::UINT0 + 5);
        let c1_raw = tcx.intern_list(&[ck::VALUE, usize_ty, 1, 0]);
        let cp0_raw = tcx.intern_list(&[ck::PARAM, 0, 0, 0]);
        let field_ty = tcx.mk(tk::ARRAY, u32_ty, cp0_raw);
        let test_sig = fn_sig(&mut tcx, &[], ty::UNIT);
        tcx.freeze();

        // Defs: 0=mod, 1=trait FnOnce<Args>, 2=enum ConcreteInt<const N: usize>,
        //       3=variant ConcreteInt::U32, 4=field U32.0 ([u32; N]), 5=fn test()
        let mut w = empty_world(6);
        w.defs[0] = def(dk::MOD, NONE, 0);
        w.defs[1] = def(dk::TRAIT, 0, 0);
        (w.gen_total[1], w.lang[1]) = (2, lk::FN_ONCE as u8);
        w.lang_def[lk::FN_ONCE as usize - 1] = 1;
        w.defs[2] = def(dk::ENUM, 0, 0);
        (w.gen_total[2], w.gen_own[2]) = (1, 1);
        w.defs[3] = def(dk::VARIANT, 2, 0);
        w.gen_total[3] = 1;
        w.defs[4] = def(dk::FIELD, 3, 0);
        w.ty_of[4] = field_ty;
        w.fields.insert(3, vec![4]);
        w.defs[5] = def(dk::FN, 0, 0);
        w.ty_of[5] = test_sig;

        let f = empty_facts(&w);
        let b = Body { def: 5, ..Default::default() };
        let lang = Lang::new(&f);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);

        let cn = chk.fresh_const();
        let ctor_args = chk.s.tcx.intern_list(&[cn]);
        let ctor_ty = chk.mk(tk::FN_DEF, 3, ctor_args);
        let elem_v = chk.fresh();
        let arr_1 = chk.mk(tk::ARRAY, elem_v, c1_raw);
        let arg_tup = chk.tuple(&[arr_1]);

        chk.use_eval = true;
        assert_eq!(chk.solve_trait(0, 1, &[ctor_ty, arg_tup], true), Status::Ok);
        chk.inf.drain(&mut chk.s.tcx);
        assert_eq!(chk.resolve(elem_v), u32_ty, "tuple variant FnOnce must bind element type `?T = u32`");
        assert_eq!(chk.resolve(cn), CONST_TAG | c1_raw, "tuple variant FnOnce must bind ctor const `?N = 1`");
    }

    /// Regression for `wgpu_core::device::resource::{impl#4}::create_render_pipeline_inner`:
    /// a labeled block ending in a diverging `break 'error None;` statement (`tail = None`, `has_break = true`)
    /// must NOT unify the block's type with `!` in `fire_block`, so the `break 'error` values (`Some(x)` and `None`)
    /// merge to `Option<u32>` instead of leaving `None` as `Option<_>`.
    #[test]
    fn labeled_block_with_trailing_break_stmt_infers_from_breaks() {
        let mut tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        let param_t = tcx.mk(tk::PARAM, 0, 0);
        let opt_u32 = tcx.adt(1, &[u32_ty]);
        let test_sig = fn_sig(&mut tcx, &[ty::BOOL, u32_ty], ty::UNIT);
        tcx.freeze();

        // Defs: 0=mod, 1=enum Option<T>, 2=variant Some(T), 3=field Some.0, 4=variant None, 5=fn test(c: bool, x: u32)
        let mut w = empty_world(6);
        w.defs[0] = def(dk::MOD, NONE, 0);
        w.defs[1] = def(dk::ENUM, 0, 0);
        (w.gen_total[1], w.gen_own[1]) = (1, 1);
        w.defs[2] = def(dk::VARIANT, 1, 0);
        w.gen_total[2] = 1;
        w.defs[3] = def(dk::FIELD, 2, 0);
        w.ty_of[3] = param_t;
        w.fields.insert(2, vec![3]);
        w.defs[4] = def(dk::VARIANT, 1, 0);
        w.gen_total[4] = 1;
        w.defs[5] = def(dk::FN, 0, 0);
        w.ty_of[5] = test_sig;

        let mut f = empty_facts(&w);
        f.syms = vec!["'error".into()];
        (f.ctor[2], f.ctor[4]) = (1, 0);
        f.fields.insert(2, vec![3]);

        // `fn test(c: bool, x: u32) { let _error = 'error: { if c { break 'error Some(x); } break 'error None; }; }`
        let mut b = Body { def: 5, ..Default::default() };
        let fn_n = push(&mut b, k::FN, 0, 0, NONE);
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

        let fn_blk = push(&mut b, k::E_BLOCK, 0, 0, fn_n);
        let let_st = push(&mut b, k::STMT_LET, k::F_LET_INIT, 0, fn_blk);
        let err_pat = push(&mut b, k::PAT_IDENT, 0, 0, let_st);
        close(&mut b, err_pat);

        let label_blk = push(&mut b, k::E_BLOCK, k::F_BLOCK_LABEL, 0, let_st);
        let blk_lt = push(&mut b, k::LIFETIME, 0, 0, label_blk);
        close(&mut b, blk_lt);

        let if_st = push(&mut b, k::STMT_EXPR, 0, 0, label_blk);
        let if_n = push(&mut b, k::E_IF, 0, 0, if_st);
        let cond_n = push(&mut b, k::E_PATH, 0, 0, if_n);
        b.res[cond_n as usize] = res::make(res::LOCAL, p0_pat);
        close(&mut b, cond_n);
        let then_blk = push(&mut b, k::E_BLOCK, 0, 0, if_n);
        let then_st = push(&mut b, k::STMT_SEMI, 0, 0, then_blk);
        let brk1 = push(&mut b, k::E_BREAK, 0, 0, then_st);
        let brk1_lt = push(&mut b, k::LIFETIME, 0, 0, brk1);
        close(&mut b, brk1_lt);
        let some_call = push(&mut b, k::E_CALL, 0, 0, brk1);
        let some_path = push(&mut b, k::E_PATH, 0, 0, some_call);
        b.res[some_path as usize] = res::make(res::DEF, 2);
        close(&mut b, some_path);
        let x_path = push(&mut b, k::E_PATH, 0, 0, some_call);
        b.res[x_path as usize] = res::make(res::LOCAL, p1_pat);
        for n in [x_path, some_call, brk1, then_st, then_blk, if_n, if_st] {
            close(&mut b, n);
        }

        let brk2_st = push(&mut b, k::STMT_SEMI, 0, 0, label_blk);
        let brk2 = push(&mut b, k::E_BREAK, 0, 0, brk2_st);
        let brk2_lt = push(&mut b, k::LIFETIME, 0, 0, brk2);
        close(&mut b, brk2_lt);
        let none_path = push(&mut b, k::E_PATH, 0, 0, brk2);
        b.res[none_path as usize] = res::make(res::DEF, 4);
        for n in [none_path, brk2, brk2_st, label_blk, let_st, fn_blk, fn_n] {
            close(&mut b, n);
        }

        let lang = Lang::new(&f);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        assert_eq!(typed[0].ty[label_blk as usize], opt_u32, "labeled block must infer `Option<u32>`, not `!`");
        assert_eq!(typed[0].ty[none_path as usize], opt_u32, "`break 'error None;` must infer `Option<u32>`");
        assert_eq!(typed[0].ty[err_pat as usize], opt_u32, "`let _error = 'error: {{ .. }}` must be `Option<u32>`");
    }

    /// Regression for `yasna`'s `read_bitvec_impl` / `read_bytes_impl`: a `match` whose every arm diverges
    /// (`return ..`) followed by a trailing `;` (`STMT_SEMI`) must make the enclosing block diverge (`!`) instead
    /// of unifying with `()`.
    #[test]
    fn match_with_all_diverging_arms_and_trailing_semi_diverges_block() {
        let mut tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        let test_sig = fn_sig(&mut tcx, &[u32_ty], u32_ty);
        tcx.freeze();

        let mut w = empty_world(2);
        w.defs[0] = def(dk::MOD, NONE, 0);
        w.defs[1] = def(dk::FN, 0, 0);
        w.ty_of[1] = test_sig;

        let f = empty_facts(&w);

        // `fn test(x: u32) -> u32 { match x { _ => { return x }, _ => { return x } }; }`
        let mut b = Body { def: 1, ..Default::default() };
        let fn_n = push(&mut b, k::FN, 0, 0, NONE);
        let params_n = push(&mut b, k::PARAMS, 0, 0, fn_n);
        let p0 = push(&mut b, k::PARAM, 0, 0, params_n);
        let p0_pat = push(&mut b, k::PAT_IDENT, 0, 0, p0);
        close(&mut b, p0_pat);
        close(&mut b, p0);
        close(&mut b, params_n);

        let fn_blk = push(&mut b, k::E_BLOCK, 0, 0, fn_n);
        let match_semi = push(&mut b, k::STMT_SEMI, 0, 0, fn_blk);
        let match_n = push(&mut b, k::E_MATCH, 0, 0, match_semi);
        let scrut = push(&mut b, k::E_PATH, 0, 0, match_n);
        b.res[scrut as usize] = res::make(res::LOCAL, p0_pat);
        close(&mut b, scrut);

        for _ in 0..2 {
            let arm = push(&mut b, k::ARM, 0, 0, match_n);
            let pat = push(&mut b, k::PAT_WILD, 0, 0, arm);
            close(&mut b, pat);
            let blk = push(&mut b, k::E_BLOCK, 0, 0, arm);
            let st = push(&mut b, k::STMT_EXPR, 0, 0, blk);
            let ret = push(&mut b, k::E_RETURN, 0, 0, st);
            let x_use = push(&mut b, k::E_PATH, 0, 0, ret);
            b.res[x_use as usize] = res::make(res::LOCAL, p0_pat);
            for n in [x_use, ret, st, blk, arm] {
                close(&mut b, n);
            }
        }
        for n in [match_n, match_semi, fn_blk, fn_n] {
            close(&mut b, n);
        }

        let lang = Lang::new(&f);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (_, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean], "block ending in diverging `match ...;` must diverge cleanly");
    }
}
