//! Coercion sites, projections, obligations, casts, `?`.

use crate::ast::{NONE, k, lit};
use crate::cx::{Adj, Chk, pk};
use crate::errors::ek;
use crate::fire::Fire;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{tk, ty};
use concorde_ty::print::Printer;
use concorde_ty::solve_cpu::Status;

impl Chk<'_> {
    /// Does the block node `g` end in a tail expression (rustc then types it by the coercion of the tail)?
    /// Whether node `g` is a borrow (through parentheses) whose operand waits for the borrow's expected referent
    /// (`Chk::ref_expect`, rule 780).
    fn borrow_of_ref_operand(&self, g: u32) -> bool {
        if g == NONE {
            return false;
        }
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let mut n = g - base;
        while b.kind[n as usize] == k::E_PAREN {
            n = b.kid_list(n)[0];
        }
        if b.kind[n as usize] != k::E_REF || b.fl(n) & k::F_REF_RAW != 0 {
            return false;
        }
        let mut o = b.kid_list(n)[0];
        while b.kind[o as usize] == k::E_PAREN {
            o = b.kid_list(o)[0];
        }
        self.ref_expect.contains_key(&(base + o))
    }

    /// A call (through parentheses) whose arguments waited for its expected output (rule 782) meets an unsizing site
    /// that decides nothing of them: they decide.
    fn release_expected_call(&mut self, g: u32) {
        if g == NONE || self.ref_expect.is_empty() {
            return;
        }
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let mut n = g - base;
        while b.kind[n as usize] == k::E_PAREN {
            n = b.kid_list(n)[0];
        }
        if matches!(b.kind[n as usize], k::E_CALL | k::E_METHOD) {
            self.ref_expect.remove(&(base + n));
        }
    }

    /// Whether node `g` is an argument of a call whose arguments wait for its expected output (rule 782).
    fn arg_of_expected_call(&self, g: u32) -> bool {
        if g == NONE || self.ref_expect.is_empty() {
            return false;
        }
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let p = b.parent[(g - base) as usize];
        p != NONE && matches!(b.kind[p as usize], k::E_CALL | k::E_METHOD) && self.ref_expect.contains_key(&(base + p))
    }

    /// Whether the pointer `t` (a reference, raw pointer or pointer-like ADT) points at a `dyn`, a slice or a `str`
    /// (its first type argument for an ADT).
    fn points_to_unsized(&mut self, t: u32) -> bool {
        let p = match self.kind(t) {
            tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT => self.ent(t)[1],
            tk::ADT => match self.list(self.ent(t)[2]).first() {
                Some(&a) => a,
                None => return false,
            },
            _ => return false,
        };
        let p = self.shallow(p);
        matches!(self.kind(p), tk::DYN | tk::SLICE | tk::STR)
    }

    /// Whether node `g` (through parentheses) is a block, `if` or `match` in an expected position (rule 781), or a
    /// call whose arguments wait for its expected output (rule 782).
    fn expected_node(&self, g: u32) -> bool {
        if g == NONE || self.ref_expect.is_empty() {
            return false;
        }
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let mut n = g - base;
        while b.kind[n as usize] == k::E_PAREN {
            n = b.kid_list(n)[0];
        }
        self.ref_expect.contains_key(&(base + n))
    }

    /// Whether node `g` is an arm of an `if` / `match` that waits for its expected type (rules 780, 781).
    fn arm_of_ref_operand(&self, g: u32) -> bool {
        if g == NONE || self.ref_expect.is_empty() {
            return false;
        }
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let mut p = b.parent[(g - base) as usize];
        if p != NONE && b.kind[p as usize] == k::ARM {
            p = b.parent[p as usize];
        }
        // (A `break` value of a labeled block in an expected position: its arms are the `break`s and the tail.)
        if p != NONE && b.kind[p as usize] == k::E_BREAK {
            let tg = self.target[(base + p) as usize];
            return tg != NONE && self.ref_expect.contains_key(&tg);
        }
        p != NONE && matches!(b.kind[p as usize], k::E_IF | k::E_MATCH) && self.ref_expect.contains_key(&(base + p))
    }

    pub fn block_has_tail(&self, g: u32) -> bool {
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let n = g - self.bi[bi].base;
        b.kid_list(n).last().is_some_and(|&c| b.kind[c as usize] == k::STMT_EXPR)
    }

    pub fn record_adj(&mut self, node: u32, a: Adj) {
        if node != NONE {
            self.adj.entry(node).or_default().push(a);
        }
    }

    /// Whether global node `g` of body `bi` is a path to a local binding whose pattern has not given it its type yet:
    /// its binding mode is still unknown, or it is nested in a pattern and its type is still unknown (the pattern's
    /// equalities go in at the end of the round). Also as the tail of blocks and in parentheses (`Err(y) => { ..; y
    /// }`).
    fn local_pending(&mut self, bi: usize, g: u32) -> bool {
        if g == NONE || self.body_of(g) != bi {
            return false;
        }
        let b = self.bodies[bi];
        let mut n = g - self.bi[bi].base;
        for _ in 0..16 {
            match b.kind[n as usize] {
                k::E_PAREN => n = b.kid_list(n)[0],
                k::E_BLOCK => match b.kid_list(n).last() {
                    Some(&s) if b.kind[s as usize] == k::STMT_EXPR && b.fl(n) == 0 => n = b.kid_list(s)[0],
                    _ => return false,
                },
                k::E_PATH => {
                    let r = b.res[n as usize];
                    if r == 0 || res::class(r) != res::LOCAL {
                        return false;
                    }
                    let l = res::payload(r);
                    let gl = self.g(bi, l);
                    if self.bm[gl as usize] == 255 {
                        return true;
                    }
                    let par = b.parent[l as usize];
                    return par != NONE
                        && (k::PAT_WILD..=k::PAT_CONST).contains(&b.kind[par as usize])
                        && self.is_unresolved_var(self.ty[gl as usize]);
                }
                _ => return false,
            }
        }
        false
    }

    /// Whether a live projection item of body `body` normalizes into the variable `v` (shallow-resolved).
    fn proj_decides(&mut self, body: u32, v: u32) -> bool {
        let mut k = 0;
        while let Some(j) = self.body_item(body, k) {
            k += 1;
            let q = self.pend[j];
            if q.alive && q.kind == pk::PROJ && self.shallow(q.b) == v {
                return true;
            }
        }
        false
    }

    /// The other arms of the `if` / `match` whose arm `i` is (coercions of the same kind, `c`, of the same body into the
    /// same type: arms, `break` values, array elements).
    pub(crate) fn arm_sources(&mut self, i: usize) -> Vec<u32> {
        let p = self.pend[i];
        let to = self.shallow(p.b);
        let mut v = vec![];
        let mut k = 0;
        while let Some(j) = self.body_item(p.body, k) {
            k += 1;
            let q = self.pend[j];
            if q.kind == pk::COERCE && q.c == p.c && self.shallow(q.b) == to {
                v.push(self.shallow(q.a));
            }
        }
        v
    }

    /// The fn pointer type the arms of arm `i`'s `if` / `match` coerce to: when every arm is known, none is a
    /// non-fn type, and they are not all the same fn item (fn items of different defs or arguments, fn pointers;
    /// `!` arms coerce to anything). The first fn item's or fn pointer's signature, as rustc's least upper bound.
    /// Closures that mention no variable of an enclosing scope count too (rustc's `upvars_mentioned`: std's
    /// `thread_local!` const initializer is `if needs_drop::<T>() { |_| .. } else { |_| .. }`); the fn pointer then
    /// has the first closure's signature.
    pub(crate) fn arm_lub(&mut self, i: usize) -> Option<u32> {
        let bi = self.pend[i].body as usize;
        let srcs: Vec<u32> = self.arm_sources(i).into_iter().filter(|&s| self.kind(s) != tk::NEVER).collect();
        if srcs.iter().any(|&s| !matches!(self.kind(s), tk::FN_DEF | tk::FN_PTR | tk::CLOSURE)) {
            return None;
        }
        // Coroutines (`async` blocks..) never become fn pointers.
        if srcs.iter().any(|&s| {
            self.kind(s) == tk::CLOSURE
                && (self.cl_upvars.get(&self.ent(s)[1]) != Some(&false) || self.s.tcx.coro_of(s).is_some())
        }) {
            return None;
        }
        let first = *srcs.first()?;
        let first_r = self.resolve(first);
        if srcs.iter().all(|&s| self.resolve(s) == first_r) {
            return None;
        }
        if let Some(&fp) = srcs.iter().find(|&&s| self.kind(s) == tk::FN_PTR) {
            return Some(fp);
        }
        if self.kind(first) == tk::CLOSURE {
            // The closure's signature, `[0, inputs.., output]` as a safe Rust fn pointer.
            let a = self.list(self.ent(first)[2]);
            return Some(a[a.len() - 2]);
        }
        let e = self.ent(first);
        let args = self.list(e[2]);
        let ctor = matches!(self.w.kind(e[1]), dk::STRUCT | dk::VARIANT);
        let (ins, out) = if ctor { self.ctor_sig(bi, e[1], &args) } else { self.inst_sig(bi, e[1], &args) }?;
        // The header word (safety, ABI) is the def's own: a constructor's is a safe Rust fn's.
        let sig = self.w.ty_of[e[1] as usize];
        let head = if !ctor && sig != 0 && self.s.tcx.kind(sig) == tk::FN_PTR {
            self.s.tcx.list(self.s.tcx.ent(sig)[1])[0]
        } else {
            0
        };
        let mut l = vec![head];
        l.extend(ins);
        l.push(out);
        let lid = self.s.tcx.intern_list(&l);
        Some(self.mk(tk::FN_PTR, lid, 0))
    }

    /// Can `x` and `y` (shallow-resolved heads) possibly unify at the top?
    pub fn heads_compatible(&self, x: u32, y: u32) -> bool {
        let (ex, ey) = (self.ent(x), self.ent(y));
        if ex[0] == tk::INFER || ey[0] == tk::INFER || ex[0] == tk::ERROR || ey[0] == tk::ERROR {
            return true;
        }
        if ex[0] != ey[0] {
            return false;
        }
        match ex[0] {
            tk::ADT | tk::FN_DEF | tk::CLOSURE | tk::FOREIGN | tk::PARAM => ex[1] == ey[1],
            tk::INT | tk::UINT | tk::FLOAT => ex[1] == ey[1],
            tk::TUPLE => self.s.tcx.list(ex[1]).len() == self.s.tcx.list(ey[1]).len(),
            _ => true,
        }
    }

    /// The type a `let` annotation gives the call whose argument is node `arg` (`let b: Big = take(&mut x)`), through
    /// parentheses; `None` for any other call.
    fn let_expectation(&mut self, arg: u32) -> Option<u32> {
        let bi = self.body_of(arg);
        let base = self.bi[bi].base;
        let b = &self.bodies[bi];
        let call = b.parent[(arg - base) as usize];
        if call == NONE || b.kind[call as usize] != k::E_CALL {
            return None;
        }
        let mut c = call;
        let mut p = b.parent[c as usize];
        while p != NONE && b.kind[p as usize] == k::E_PAREN {
            c = p;
            p = b.parent[c as usize];
        }
        if p == NONE || b.kind[p as usize] != k::STMT_LET || b.fl(p) & k::F_HAS_TY == 0 {
            return None;
        }
        let kids = b.kid_list(p);
        if kids.get(2) != Some(&c) {
            return None;
        }
        Some(self.ty[(base + kids[0]) as usize])
    }

    /// Whether some deref steps of `t` (builtin or overloaded) reach a type of `target`'s head (a literal's
    /// variable fits a number); `None` while a step is a type variable.
    fn derefs_to_head(&mut self, bi: usize, t: u32, target: u32) -> Option<bool> {
        let mut cur = self.resolve(t);
        for _ in 0..8 {
            let Some((n, _)) = self.deref_step(bi, cur) else { return Some(false) };
            let n = self.resolve(n);
            let sn = self.shallow(n);
            if self.is_unresolved_var(sn) {
                return None;
            }
            if self.heads_compatible(sn, target) {
                return Some(true);
            }
            cur = sn;
        }
        Some(false)
    }

    /// One builtin or overloaded deref step of a resolved type (`&T`, `Box<T>`, `Deref::Target`).
    pub fn deref_step(&mut self, bi: usize, t: u32) -> Option<(u32, bool)> {
        let e = self.ent(t);
        match e[0] {
            tk::REF | tk::REF_MUT => Some((e[1], false)),
            tk::ADT => {
                if e[1] == self.lang.boxed {
                    let a = self.list(e[2]);
                    return a.first().map(|&x| (x, false));
                }
                self.solve_proj(bi, self.lang.deref_target, &[t]).ok().map(|x| (x, true))
            }
            // A type parameter, a rigid projection or an opaque type whose where-clauses (bounds) make it `Deref`:
            // `<P as Deref>::Target` (`fn f<P: Deref<Target = u32>>(p: P) { *p }`, `Pin::as_ref`'s `&*self.pointer`;
            // PinHelper's `&mut self.pointer` as `&mut Ptr::Target` derefs `Ptr`: it was unified with the target, and
            // `Pin::deref_mut` returned the address of the pointer; zerocopy's `b.len()` on `b: &impl ByteSlice`,
            // `trait ByteSlice: Deref<Target = [u8]>`).
            tk::PARAM | tk::ALIAS_PROJ | tk::ALIAS_OPAQUE
                if self.solve_trait(bi, self.lang.deref, &[t], false) == Status::Ok =>
            {
                self.solve_proj(bi, self.lang.deref_target, &[t]).ok().map(|x| (x, true))
            }
            _ => None,
        }
    }

    pub fn fire_coerce(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let from = self.shallow(p.a);
        if crate::dbg::on(crate::dbg::COERCE) {
            let (a, b) = (self.resolve(p.a), self.resolve(p.b));
            let pr = Printer::new(self.s.tcx.view(), self.f);
            let owner = &self.f.paths[self.bi[bi].def as usize];
            eprintln!("coerce node {} phase {} from {} to {} :: {owner}", p.node, self.phase, pr.ty(a), pr.ty(b));
        }
        if self.is_infer(from) {
            // An `if` / `match` / block in an expected position (rule 781) whose type is not decided yet: the site's
            // target is its expected type, which its arms or tail coerce to (rustc checks it with that expectation).
            let to0 = self.shallow(p.b);
            if !self.is_infer(to0) && self.expected_node(p.node) {
                self.unify_now(p.a, p.b);
                return self.fire_coerce(i);
            }
            // Both sides unknown, or only the target known: the source decides when it is known.
            if self.phase >= 1 {
                // A call or method call not resolved yet: rustc has its type before it coerces, so the target does
                // not flow into its signature (`let b: Box<dyn Baz> = v.clone()` with `v: Box<{integer}>` made
                // `clone`'s `Self` the object box). It waits for the call's own item (a phase 1 pick decides it).
                let to = self.shallow(p.b);
                if self.phase == 1
                    && !self.is_infer(to)
                    && matches!(self.kind(to), tk::ADT | tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT)
                    && matches!(self.node_kind(p.node), k::E_METHOD | k::E_CALL)
                    && self.pend.iter().any(|q| q.alive && q.node == p.node && matches!(q.kind, pk::METHOD | pk::CALL))
                {
                    return Fire::Wait;
                }
                self.unify(p.a, p.b);
                return Fire::Done;
            }
            // A class variable meeting a concrete numeric type is just a unification.
            let to = self.shallow(p.b);
            if matches!(self.ent(from)[2], 1 | 2) && self.kind(to) == tk::NEVER {
                // A literal where `!` is expected (`fn f() -> ! { 5 }`): the drain does not report `!` mismatches.
                self.type_err_off(bi, ek::MISMATCH, p.node, to, from);
            }
            // A literal's class variable meeting a still unknown target: nothing but unification can happen.
            if matches!(self.ent(from)[2], 1 | 2) && self.is_unresolved_var(to) {
                self.unify(p.a, p.b);
                return Fire::Done;
            }
            if !self.is_infer(to)
                && matches!(self.ent(from)[2], 1 | 2)
                && !matches!(self.kind(to), tk::REF | tk::REF_MUT | tk::ADT)
            {
                self.unify(p.a, p.b);
                return Fire::Done;
            }
            // A block without a tail is `!` or `()` by its own item, which decides it this round: a `!` coerces to
            // anything (never-to-any), so the block must not take the target's type first.
            if self.node_kind(p.node) == k::E_BLOCK && !self.block_has_tail(p.node) {
                return Fire::Wait;
            }
            // A local whose pattern has not been typed yet (`Err(y)` before the scrutinee is known, where `y` may be
            // `!` and coerce to every type it meets): rustc has typed the pattern before any use of the binding.
            if self.local_pending(bi, p.node) {
                return Fire::Wait;
            }
            // Target known and not a pointer-like type: nothing but unification can happen.
            if !self.is_infer(to)
                && matches!(
                    self.kind(to),
                    tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::TUPLE | tk::ARRAY | tk::SLICE | tk::STR
                )
            {
                self.unify(p.a, p.b);
                return Fire::Done;
            }
            return Fire::Wait;
        }
        self.coerce_to.insert(p.node, p.b);
        let to = self.shallow(p.b);
        let (fk, tk_) = (self.kind(from), self.kind(to));
        // (Off by default: `label_break_value.rs` meets it with a block whose `!` was decided early.)
        if tk_ == tk::NEVER && fk != tk::NEVER {
            // A value where `!` is expected (`fn f() -> ! { 5u8 }`): the drain does not report `!` mismatches, which
            // are coercions the other way (`Infer::fail`).
            self.type_err_off(bi, ek::MISMATCH, p.node, to, from);
        }
        if fk == tk::NEVER {
            if self.node_kind(p.node) == k::E_BLOCK && !self.is_infer(to) && self.block_has_tail(p.node) {
                self.never_to.insert(p.node, p.b);
            }
            if self.is_unresolved_var(to) {
                self.diverging.push((p.b, p.body));
            }
            self.record_adj(p.node, Adj::NeverToAny);
            return Fire::Done;
        }
        // An arm of an `if` / `match` in an expected position (a borrow's operand, an argument, a field's value, an
        // array element: rules 780, 781) waits in phase 0 for the type the position gives it, when it could unsize
        // (`&mut if c { Box::new(a) } else { Box::new(b) }` against `&mut Box<dyn Tr>`; `f(if c { Box::new(D) } else {
        // Box::new(S) })` against `Box<dyn Debug>`: the first arm decided the `if`'s type and the second was stored as
        // that type). A block's tail does the same (`c = 7`). Fn items and closures meet by their own rule (`coerce_many`).
        // (A pointer to something unsized already, `Box<dyn Tr>`, `&[T]`, `&str`, has nothing left to unsize to: it
        // decides at once. Waiting let a later statement decide the type: `let mut v = vec![if c { b as Box<dyn Tr> }
        // else { .. }].pop().unwrap(); .. v = Box::new(String::new());` made it a `Box<String>`.)
        let unsizes = (matches!(fk, tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT)
            || (fk == tk::ADT && (self.ent(from)[1] == self.lang.boxed || self.adt_coerces(self.ent(from)[1]))))
            && !self.points_to_unsized(from);
        if tk_ == tk::INFER && self.phase == 0 && unsizes && (p.c == 7 || (p.c == 4 && self.arm_of_ref_operand(p.node)))
        {
            return Fire::Wait;
        }
        // An argument of a call in an expected position whose input is in the output (rule 782, `c = 8`): it waits for
        // the expected output to decide the input, through phase 0 and the first half of phase 1, unless the site
        // the call meets released it (an unsizing to `Box<dyn ..>` decides nothing of `?T`).
        if tk_ == tk::INFER
            && (self.phase == 0 || self.pat_hold)
            && unsizes
            && p.c == 8
            && self.arg_of_expected_call(p.node)
        {
            return Fire::Wait;
        }
        // An arm, a `break` value or (from phase 1, when no expected element type came) an array element whose source
        // could coerce, the arms' type still unknown: the arms decide it together (`lub.rs`, rustc's `CoerceMany`; a
        // fn pointer for different fn items, `&[T]` for `&v` then `&v[..]`, the expected type when there is one).
        // Unifying with the first arm to fire made the others coerce to it, or not at all (`if c { &s() } else { "" }`
        // typed the call `str`).
        let pointer_like =
            matches!(fk, tk::REF | tk::REF_MUT | tk::FN_DEF | tk::FN_PTR | tk::CLOSURE | tk::PTR_MUT | tk::PTR_CONST);
        if tk_ == tk::INFER && pointer_like && (p.c == 4 || (p.c == 1 && self.phase >= 1 && self.in_array(p.node))) {
            match self.coerce_many(i) {
                crate::lub::Many::Ty(m) => {
                    self.unify_now(to, m);
                    let now = self.shallow(p.b);
                    if !self.is_infer(now) {
                        return self.fire_coerce(i);
                    }
                }
                crate::lub::Many::Wait => return Fire::Wait,
                crate::lub::Many::Open => {}
            }
        }
        if tk_ == tk::INFER {
            // A site that waits for its target (a closure body, a borrowed tuple element) waits only when the source
            // could coerce to something else: a pointer, a fn item or closure (to a fn pointer), a box.
            // A pinned pointer coerces as its pointer does (`mem::replace(elems, Box::pin([]))` into a
            // `Pin<Box<[T]>>`: futures' `JoinAll::poll`).
            let may_coerce =
                matches!(fk, tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::FN_DEF | tk::CLOSURE)
                    || (fk == tk::ADT && (self.ent(from)[1] == self.lang.boxed || self.ent(from)[1] == self.lang.pin));
            // `c = 3`: an argument whose target an earlier argument decides (`mem::replace(dest, src)`), or an
            // obligation of the method selects (`fn join<S>(&self, sep: S) where Self: Join<S>`): it also waits through
            // the first half of phase 1, where what phase 1 decides of the expressions before it comes first
            // (`vec!["p", "q"].join(&dash)`: the array's element type is decided there, then `Join<&str>`).
            // `c = 9`: an assignment's value (rule 783) waits like `c = 1`, and through the first half of phase 1 too:
            // rustc checked the statements before it first, so a place whose type an earlier expression decides only
            // in phase 1 (an array element that waited for an expectation: `let mut v = vec![if c { b as Box<dyn Tr> }
            // else { .. }].pop().unwrap(); .. v = Box::new(String::new());`) is not decided by the assigned value.
            if (p.c == 1 || p.c == 3 || p.c == 9)
                && (self.phase == 0 || ((p.c == 3 || p.c == 9) && self.pat_hold))
                && may_coerce
            {
                return Fire::Wait;
            }
            // A target a pending projection decides (an input `<<T::A as Tr2>::B as Tr3>::C` that normalizes to `fn()
            // -> u8`): rustc has normalized the signature before it coerces, so a closure source reifies.
            if self.phase == 0 && may_coerce && self.proj_decides(p.body, to) {
                return Fire::Wait;
            }
            // About to take the source's type for an unknown target: rustc has unified everything checked before
            // this site, so this body's queued equalities go in first, and the target may be known after all (the
            // expected type of `Ok(&[])`, `Some(&self)` into a field, `LazyCell::new(T::default)`). Only this body's:
            // a chunk-mate's queue must not change the outcome.
            if self.phase == 0 {
                let n = self.inf.own_drains;
                self.inf.drain_own(&mut self.s.tcx);
                if self.inf.own_drains != n {
                    let to = self.shallow(p.b);
                    if !self.is_infer(to) {
                        return self.fire_coerce(i);
                    }
                }
            }
            self.unify(from, to);
            return Fire::Done;
        }
        // pin_ergonomics: `&mut T` / `&T` to `Pin<&mut T>` / `Pin<&T>` and back, `Pin<&mut T>` to `Pin<&T>` (the same
        // pointer: no adjustment).
        if let Some((a, b)) = self.pin_coerce(from, to) {
            self.unify(a, b);
            return Fire::Done;
        }
        match (fk, tk_) {
            (tk::REF | tk::REF_MUT, tk::REF | tk::REF_MUT) => {
                // rustc reborrows: `deref(builtin)` of the reference, then the autoref (`borrow`) of the target's mutability.
                let (a, b) = (self.ent(from)[1], self.ent(to)[1]);
                let m = tk_ == tk::REF_MUT;
                let (sa, sb) = (self.shallow(a), self.shallow(b));
                // The operand of the borrow has the target's referent as its expected type when that is sized (rule
                // 780, rustc's `check_expr_addr_of`): a block's tail or an `if`'s / `match`'s arms coerce to it
                // (they waited for it, `ref_expect`).
                if self.is_infer(sa)
                    && !self.is_infer(sb)
                    && !matches!(self.kind(sb), tk::SLICE | tk::STR | tk::DYN | tk::PARAM)
                    && self.borrow_of_ref_operand(p.node)
                {
                    self.unify_now(a, b);
                    return self.fire_coerce(i);
                }
                // `&?X` to `&dyn Trait` / `&[T]` / `&CStr`: an unsize or a deref coercion needs the source type (a
                // projection still to normalize, `&metadata(ptr)`, a binding of a match arm whose scrutinee is not
                // known yet, `f(&s)` with `s: CString`); unifying now would make the source the target. rustc has
                // checked the source before it coerces. Also through the first half of phase 1 (rule 704), where the
                // closure bodies that waited for their return types decide them first: `let joined = lits.map(|lit|
                // ..).collect::<Option<Vec<_>>>()..join(" ")` over `v.iter().map(|x| x)` (displaydoc's `display`)
                // knows `joined` only after the inner closure's body met its return type; `&joined` to `&str` made it
                // a `str`.
                if self.is_infer(sa) && !self.is_infer(sb) && (self.phase == 0 || self.pat_hold) {
                    return Fire::Wait;
                }
                // rustc's expected inputs for the expected output: a call whose output is this input's pointee `?T`,
                // its value typed by a `let` annotation, has `?T` from the annotation when the source only derefs to
                // it (`let b: Big = mem::take(&mut n.left)` with `left: Box<Big>`, `let v: Big = Clone::clone(&boxed)`).
                // Unifying with the source made `?T` the box, and the call's box was read as a `Big`.
                // The same for a call in an expected position (rule 782): its output meets the expected type first
                // (`Err(Clone::clone(&*b))` with `b: Box<Box<String>>` against a `String` clones the `String`).
                // (Not when the pointee is a pointer to something unsized: `mem::replace(&mut self.0, Box::new(()))`
                // with `self.0: Box<dyn Any + Send>` in std's `RewrapBox::take_box`; its `?T` is the box.)
                if matches!(p.c, 5 | 6)
                    && self.is_infer(sb)
                    && self.phase == 0
                    && self.arg_of_expected_call(p.node)
                    && (self.is_unresolved_var(sa)
                        || (self.deref_step(bi, sa).is_some() && !self.points_to_unsized(sa)))
                {
                    return Fire::Wait;
                }
                if matches!(p.c, 5 | 6)
                    && self.is_infer(sb)
                    && let Some(e) = self.let_expectation(p.node)
                {
                    let se = self.shallow(e);
                    if !self.is_infer(se) {
                        if self.is_unresolved_var(sa) && self.phase == 0 {
                            return Fire::Wait;
                        }
                        if !self.is_infer(sa) && !self.heads_compatible(sa, se) {
                            match self.derefs_to_head(bi, sa, se) {
                                Some(true) => {
                                    self.unify_now(b, e);
                                    return self.fire_coerce(i);
                                }
                                None if self.phase == 0 => return Fire::Wait,
                                _ => {}
                            }
                        }
                    }
                }
                // `&Guard` to `&?T` with a source that derefs, `?T` in another input too: the other argument may
                // decide `?T` (`mem::swap(this, &mut guard)`, `mem::replace(&mut self.borrow_mut(), t)`), and then
                // this is a deref coercion; unifying now would make `?T` the guard. A source pointee not known yet waits
                // too, for it may deref: in `mem::replace(&mut x.ast, Ast::Empty(..))` (regex-syntax's `Ast` drop) the
                // field is typed after the call fires, and unifying made `?T` the field's `Box<Ast>`, so `replace`
                // wrote a 16-byte `Ast` over the 8-byte box.
                if matches!(p.c, 2 | 6)
                    && self.is_infer(sb)
                    && self.phase == 0
                    && (self.is_unresolved_var(sa) || self.deref_step(bi, sa).is_some())
                {
                    return Fire::Wait;
                }
                // A struct unsizing (`&S<A16>` to `&S<dyn Tr>`): it waits for the source's tail (a struct literal's
                // fields are typed after the borrow meets its target), then only the parts outside the tail unify.
                if self.phase == 0 && self.struct_unsize_waits(sa, sb) {
                    return Fire::Wait;
                }
                if self.is_struct_unsize(sa, sb) {
                    self.struct_unsize_unify(bi, sa, sb);
                    self.record_adj(p.node, Adj::Deref { overloaded: false });
                    self.record_adj(p.node, Adj::Borrow { mutable: m });
                    self.record_adj(p.node, Adj::Unsize);
                    return Fire::Done;
                }
                // About to decide the target pointee from the source's: what this body's obligations bound before
                // this argument goes in first (`T: Borrow<?Q>` selected `?Q = T`, so `&&T` derefs to `&T` in
                // `set.contains(&small_next)`), as rule 32 drains before taking the source's type.
                if self.is_infer(sb) && self.phase == 0 {
                    let n = self.inf.own_drains;
                    self.inf.drain_own(&mut self.s.tcx);
                    let nb = self.shallow(b);
                    if self.inf.own_drains != n && !self.is_infer(nb) {
                        return self.fire_coerce(i);
                    }
                    // A pointee a pending projection decides (`x = &[S(3)]` where `x` is `&arr[..]`, the `Index`
                    // output not normalized yet): rustc knows it is `[S]` and unsizes.
                    if self.is_infer(nb) && self.proj_decides(p.body, nb) {
                        return Fire::Wait;
                    }
                }
                if self.is_upcast(sa, sb) {
                    self.record_adj(p.node, Adj::Deref { overloaded: false });
                    self.record_adj(p.node, Adj::Borrow { mutable: m });
                    self.record_adj(p.node, Adj::Unsize);
                    return Fire::Done;
                }
                // `&(dyn Tr + Send)` to `&dyn Tr` (`&S<dyn Tr + Send>` to `&S<dyn Tr>`): the same pointer and vtable,
                // a reborrow.
                if self.drops_autos(sa, sb) || (self.kind(sa) == tk::ADT && self.adt_drops_autos(sa, sb)) {
                    self.record_adj(p.node, Adj::Deref { overloaded: false });
                    self.record_adj(p.node, Adj::Borrow { mutable: m });
                    return Fire::Done;
                }
                let arr_slice = self.kind(sa) == tk::ARRAY && self.kind(sb) == tk::SLICE;
                // A literal's class variable (`&22` as `&dyn Foo`) is never an object type: it unsizes (below), and
                // the object's trait decides it (`unsize_hint`) or the fallback does.
                let lit_to_dyn = self.kind(sb) == tk::DYN && self.is_lit_var(sa);
                if self.heads_compatible(sa, sb) && !arr_slice && !lit_to_dyn {
                    if self.is_infer(sb) || self.is_infer(sa) {
                        // The target pointee (or, from phase 1 on, the source's) is decided here: the next sites of
                        // this round see it, as rustc checks arguments in order (the drain takes the last pair first:
                        // `let mut g = Default::default(); m.fill(&mut g); m.take(&g)` made `g` the `[Id]` of `take`'s
                        // `&[Id]`, not `fill`'s `Vec<Id>`; clap's `_do_parse`).
                        self.unify_now(a, b);
                    } else {
                        self.unify(a, b);
                    }
                    self.record_adj(p.node, Adj::Deref { overloaded: false });
                    self.record_adj(p.node, Adj::Borrow { mutable: m });
                    return Fire::Done;
                }
                // Unsize: `&[T; N]` to `&[T]`, `&T` to `&dyn Trait`.
                if arr_slice {
                    let (ea, eb) = (self.ent(sa)[1], self.ent(sb)[1]);
                    self.unify(ea, eb);
                    self.record_adj(p.node, Adj::Deref { overloaded: false });
                    self.record_adj(p.node, Adj::Borrow { mutable: m });
                    self.record_adj(p.node, Adj::Unsize);
                    return Fire::Done;
                }
                if self.kind(sb) == tk::DYN {
                    self.unsize_hint(bi, sa, sb);
                    self.record_adj(p.node, Adj::Deref { overloaded: false });
                    self.record_adj(p.node, Adj::Borrow { mutable: m });
                    self.record_adj(p.node, Adj::Unsize);
                    return Fire::Done;
                }
                // Deref coercion: step through `a` until a head matches `b`.
                let mut cur = self.resolve(sa);
                let mut steps = vec![Adj::Deref { overloaded: false }];
                // (Up to rustc's recursion limit's order: `&&&&&&&&&&&&str` to `&str` in `spec_to_string`.)
                for _ in 0..64 {
                    let Some((n, ov)) = self.deref_step(bi, cur) else { break };
                    let n = self.resolve(n);
                    let sn = self.shallow(n);
                    steps.push(Adj::Deref { overloaded: ov });
                    if self.heads_compatible(sn, sb) {
                        self.unify(n, b);
                        steps.push(Adj::Borrow { mutable: m });
                        for s in steps {
                            self.record_adj(p.node, s);
                        }
                        return Fire::Done;
                    }
                    if self.kind(sn) == tk::ARRAY && self.kind(sb) == tk::SLICE {
                        let (ea, eb) = (self.ent(sn)[1], self.ent(sb)[1]);
                        self.unify(ea, eb);
                        steps.push(Adj::Borrow { mutable: m });
                        steps.push(Adj::Unsize);
                        for s in steps {
                            self.record_adj(p.node, s);
                        }
                        return Fire::Done;
                    }
                    cur = sn;
                }
                self.unify(from, to);
                Fire::Done
            }
            (tk::REF | tk::REF_MUT, tk::PTR_CONST | tk::PTR_MUT) => {
                let (a, b) = (self.ent(from)[1], self.ent(to)[1]);
                let (sa, sb) = (self.shallow(a), self.shallow(b));
                // `&x` to `*const dyn Tr`, `&S { .. }` to `*const S<dyn Tr>`, `&*p` to `*const [T]`: the source decides
                // first (an unsizing, not a unification: unifying made `&*p` of a `*const [u8; 2]` a `&[u8]`, whose
                // length the lowering then had no source for).
                if self.phase == 0
                    && ((matches!(self.kind(sb), tk::DYN | tk::SLICE) && self.is_unresolved_var(sa))
                        || self.struct_unsize_waits(sa, sb))
                {
                    return Fire::Wait;
                }
                // `&mut []` to `*mut [T]`: the reborrow unsized from array to slice (as `&[T; N]` to `&[T]`), then the
                // reference to raw pointer.
                if self.kind(sa) == tk::ARRAY && self.kind(sb) == tk::SLICE {
                    let (ea, eb) = (self.ent(sa)[1], self.ent(sb)[1]);
                    self.unify(ea, eb);
                    self.record_adj(p.node, Adj::Deref { overloaded: false });
                    self.record_adj(p.node, Adj::Borrow { mutable: fk == tk::REF_MUT });
                    self.record_adj(p.node, Adj::Unsize);
                } else if self.kind(sb) == tk::DYN
                    && ((self.kind(sa) != tk::DYN && (!self.is_infer(sa) || self.is_lit_var(sa)))
                        || self.is_upcast(sa, sb))
                {
                    // `&T` to `*const dyn Tr` (and `&dyn Sub` to `*const dyn Super`): the reference unsizes, then
                    // becomes the raw pointer.
                    if self.kind(sa) != tk::DYN {
                        self.unsize_hint(bi, sa, sb);
                    }
                    self.record_adj(p.node, Adj::Deref { overloaded: false });
                    self.record_adj(p.node, Adj::Borrow { mutable: fk == tk::REF_MUT });
                    self.record_adj(p.node, Adj::Unsize);
                } else if self.is_struct_unsize(sa, sb) {
                    // `&S<A>` to `*const S<dyn Tr>`.
                    self.struct_unsize_unify(bi, sa, sb);
                    self.record_adj(p.node, Adj::Deref { overloaded: false });
                    self.record_adj(p.node, Adj::Borrow { mutable: fk == tk::REF_MUT });
                    self.record_adj(p.node, Adj::Unsize);
                } else {
                    self.unify(a, b);
                }
                self.record_adj(p.node, Adj::MutToConst);
                Fire::Done
            }
            // Raw pointers: `*mut T` to `*mut dyn Tr` and `*const [T; N]` to `*const [T]` unsize (the source decides
            // first: `Box::into_raw(Box::new(s))` returned as `*mut dyn Any` is `*mut String`, then unsized), `*mut`
            // to `*const` drops the mutability.
            (tk::PTR_MUT | tk::PTR_CONST, tk::PTR_MUT | tk::PTR_CONST)
                if !(fk == tk::PTR_CONST && tk_ == tk::PTR_MUT) =>
            {
                let (a, b) = (self.ent(from)[1], self.ent(to)[1]);
                let (sa, sb) = (self.shallow(a), self.shallow(b));
                let unsizing = matches!(self.kind(sb), tk::DYN | tk::SLICE);
                if unsizing && self.is_unresolved_var(sa) && self.phase == 0 {
                    return Fire::Wait;
                }
                // Both pointees unknown: rustc has the source's before it coerces, and the target may turn out to be an
                // object type the source unsizes to. anyhow's `object_ref` passes `addr_of!((*p)._object).cast_mut()`
                // (a field typed after a projection normalizes) to `NonNull::new_unchecked`, whose output is unsized
                // to `NonNull<dyn Error>`: unifying the pointees here made the field's type the object type (a thin
                // pointer read as a fat one, a SIGSEGV when the error was printed).
                if self.phase == 0 && self.is_unresolved_var(sa) && self.is_unresolved_var(sb) {
                    return Fire::Wait;
                }
                if self.kind(sb) == tk::DYN && self.kind(sa) != tk::DYN && (!self.is_infer(sa) || self.is_lit_var(sa)) {
                    self.unsize_hint(bi, sa, sb);
                    self.record_adj(p.node, Adj::Unsize);
                } else if self.is_upcast(sa, sb) {
                    self.record_adj(p.node, Adj::Unsize);
                } else if self.kind(sa) == tk::ARRAY && self.kind(sb) == tk::SLICE {
                    let (ea, eb) = (self.ent(sa)[1], self.ent(sb)[1]);
                    self.unify(ea, eb);
                    self.record_adj(p.node, Adj::Unsize);
                } else {
                    self.unify(a, b);
                }
                if fk != tk_ {
                    self.record_adj(p.node, Adj::MutToConst);
                }
                Fire::Done
            }
            // A raw pointer unsizing (`*mut String` to `*mut dyn Any`, `*const [T; N]` to `*const [T]`). It needs the
            // source, which rustc has checked before it coerces: `Box::into_raw(Box::new(s))` against `*mut dyn Any`
            // would otherwise make `Box::new`'s `T` the object type.
            (tk::PTR_MUT, tk::PTR_MUT) | (tk::PTR_CONST, tk::PTR_CONST) => {
                let (a, b) = (self.ent(from)[1], self.ent(to)[1]);
                let (sa, sb) = (self.shallow(a), self.shallow(b));
                let unsized_target = !self.is_infer(sb) && matches!(self.kind(sb), tk::DYN | tk::SLICE);
                if self.is_infer(sa) && unsized_target && self.phase == 0 {
                    return Fire::Wait;
                }
                if (!self.is_infer(sa) || self.is_lit_var(sa)) && self.kind(sa) != tk::DYN && self.kind(sb) == tk::DYN {
                    self.unsize_hint(bi, sa, sb);
                    self.record_adj(p.node, Adj::Unsize);
                    return Fire::Done;
                }
                if self.is_upcast(sa, sb) {
                    self.record_adj(p.node, Adj::Unsize);
                    return Fire::Done;
                }
                if self.kind(sa) == tk::ARRAY && self.kind(sb) == tk::SLICE {
                    let (ea, eb) = (self.ent(sa)[1], self.ent(sb)[1]);
                    self.unify(ea, eb);
                    self.record_adj(p.node, Adj::Unsize);
                    return Fire::Done;
                }
                self.unify(from, to);
                Fire::Done
            }
            (tk::FN_DEF, tk::FN_PTR) => {
                let e = self.ent(from);
                let args = self.list(e[2]);
                let ctor = matches!(self.w.kind(e[1]), dk::STRUCT | dk::VARIANT);
                let sig = if ctor { self.ctor_sig(bi, e[1], &args) } else { self.inst_sig(bi, e[1], &args) };
                if let Some((ins, out)) = sig {
                    let mut l = vec![self.s.tcx.list(self.ent(to)[1])[0]];
                    l.extend(ins);
                    l.push(out);
                    let lid = self.s.tcx.intern_list(&l);
                    let fp = self.mk(tk::FN_PTR, lid, 0);
                    self.unify(fp, to);
                }
                self.record_adj(p.node, Adj::Reify);
                Fire::Done
            }
            (tk::CLOSURE, tk::FN_PTR) => {
                self.record_adj(p.node, Adj::ClosureFnPtr);
                self.closure_to_fn_ptr(i, from, to);
                Fire::Done
            }
            // `Pin<Box<?T>>` to `Pin<Box<dyn Future>>` (`Pin`'s `CoerceUnsized`): `Box::pin(fut)` into a pinned
            // object; decided once `?T` is known.
            (tk::ADT, tk::ADT) if self.pin_unsize(from, to).is_some() => {
                let (sx, sy) = self.pin_unsize(from, to).unwrap();
                if self.is_infer(sx) {
                    return if self.phase == 0 { Fire::Wait } else { self.unify_coerce(from, to) };
                }
                if self.kind(sy) == tk::SLICE {
                    let (ex, ey) = (self.ent(sx)[1], self.ent(sy)[1]);
                    self.unify(ex, ey);
                } else {
                    self.unsize_hint(bi, sx, sy);
                }
                self.record_adj(p.node, Adj::Unsize);
                Fire::Done
            }
            // `Box<dyn Tr + Send>` to `Box<dyn Tr>`, `Arc<..>` likewise: the same pointer and vtable (no adjustment);
            // the objects' arguments and the pointers' other arguments unify.
            (tk::ADT, tk::ADT) if self.adt_drops_autos(from, to) => Fire::Done,
            // `Box<?T>` to `Box<[U]>`: decided once `?T` is known (`Box::new([a, b])` is `Box<[U; 2]>`, then unsized).
            // (A call whose arguments waited for this, rule 782, lets them decide it.)
            (tk::ADT, tk::ADT) if self.phase == 0 && self.waits_for_unsize_source(from, to) => {
                self.release_expected_call(p.node);
                Fire::Wait
            }
            (tk::ADT, tk::ADT) if self.is_array_unsize_adt(from, to) => {
                let (x, y) = (self.list(self.ent(from)[2])[0], self.list(self.ent(to)[2])[0]);
                let (sx, sy) = (self.shallow(x), self.shallow(y));
                let (ex, ey) = (self.ent(sx)[1], self.ent(sy)[1]);
                self.unify(ex, ey);
                let (ax, ay) = (self.list(self.ent(from)[2]), self.list(self.ent(to)[2]));
                for (&a, &b) in ax.iter().zip(ay.iter()).skip(1) {
                    self.unify(a, b);
                }
                self.record_adj(p.node, Adj::Unsize);
                Fire::Done
            }
            (_, tk::DYN) | (tk::ADT, tk::ADT) if self.is_unsize_adt(from, to) => {
                let (x, y) = (self.list(self.ent(from)[2])[0], self.list(self.ent(to)[2])[0]);
                let (sx, sy) = (self.shallow(x), self.shallow(y));
                // `Box<?T>` to `Box<dyn Fn(A) -> R>`: once `?T` is known (a closure gets its signature from the object).
                // Still unknown after phase 0, the pointee is the target's (rustc's `coerce_unsized` fails on an
                // unresolved `?T: Unsize<dyn ..>` unless `?T` must be sized, and then unifies: `PtrWrapper<?Trait>`, the
                // result of `fn f<T, Trait: ?Sized>(..) -> PtrWrapper<Trait>`, against `PtrWrapper<dyn Fn(u32) -> u32>`).
                // A literal's `{integer}` is sized and stays an unsizing (`Box<{integer}>` to `Box<dyn Bar>`).
                if self.is_infer(sx) && self.phase == 0 {
                    // (A call whose arguments waited for this, rule 782, lets them decide `?T`: an unsized target
                    // pointee is no expected input in rustc.)
                    self.release_expected_call(p.node);
                    return Fire::Wait;
                }
                if self.is_infer(sx) && !self.is_lit_var(sx) {
                    return self.unify_coerce(from, to);
                }
                if self.kind(sy) == tk::DYN {
                    // (An upcast `Box<dyn Sub>` to `Box<dyn Super>` has nothing to decide; one that drops auto traits,
                    // `Box<dyn Tr + Send>` to `Box<dyn Tr>`, its arguments.)
                    if !self.is_upcast(sx, sy) && !self.drops_autos(sx, sy) {
                        self.unsize_hint(bi, sx, sy);
                    }
                } else {
                    // `Box<S<A16>>` to `Box<S<dyn Tr>>`: a struct unsizing behind the pointer.
                    self.struct_unsize_unify(bi, sx, sy);
                }
                self.record_adj(p.node, Adj::Unsize);
                Fire::Done
            }
            // `PtrWrapper<T>` to `PtrWrapper<Trait>` in a fn with `where PtrWrapper<T>: CoerceUnsized<PtrWrapper<Trait>>`:
            // an unsizing the where-clause (or an impl) proves; the instance does it with its arguments.
            (tk::ADT, tk::ADT) if self.coerce_unsized_holds(bi, from, to) => {
                self.record_adj(p.node, Adj::Unsize);
                Fire::Done
            }
            // A safe fn pointer to an unsafe one of the same ABI (rustc's `UnsafeFnPointer`; the pointer is the same):
            // the arms' fn pointer of two closures passed as `LocalKey::new`'s `unsafe fn(..)`.
            (tk::FN_PTR, tk::FN_PTR) => {
                let (lf, lt) = (self.list(self.ent(from)[1]), self.list(self.ent(to)[1]));
                if lf.len() == lt.len() && lf[0] & 1 == 0 && lf[0] | 1 == lt[0] {
                    for (&x, &y) in lf[1..].iter().zip(lt[1..].iter()) {
                        self.unify(x, y);
                    }
                } else {
                    self.unify(from, to);
                }
                Fire::Done
            }
            // `CustomMut<T>` to `CustomRef<T>` by `impl CoerceShared<CustomRef<T>> for CustomMut<T>` (the unstable
            // `reborrow`: a bitwise copy into the shared type).
            (tk::ADT, tk::ADT) if self.ent(from)[1] != self.ent(to)[1] && self.coerces_shared(bi, from, to) => {
                Fire::Done
            }
            _ => {
                self.unify(from, to);
                Fire::Done
            }
        }
    }

    /// A pin coercion (pin_ergonomics) from `from` to `to`, each a reference or a `Pin` of one, at least one a `Pin`,
    /// not both of the same form: the pointees `(T, U)` to unify.
    fn pin_coerce(&mut self, from: u32, to: u32) -> Option<(u32, u32)> {
        let pin = self.lang.pin;
        if pin == crate::ast::NONE || !matches!(self.kind(from), tk::REF | tk::REF_MUT | tk::ADT) {
            return None;
        }
        // (pointee, pinned, mutable) of a reference or a `Pin` of a reference.
        let parts = |s: &mut Self, t: u32| -> Option<(u32, bool, bool)> {
            let e = s.ent(t);
            let (r, pinned) = if e[0] == tk::ADT && e[1] == pin {
                let r = *s.list(e[2]).first()?;
                (s.shallow(r), true)
            } else {
                (t, false)
            };
            let k = s.kind(r);
            matches!(k, tk::REF | tk::REF_MUT).then(|| (s.ent(r)[1], pinned, k == tk::REF_MUT))
        };
        let (a, pa, ma) = parts(self, from)?;
        let (b, pb, mb) = parts(self, to)?;
        ((pa || pb) && (pa, ma) != (pb, mb)).then_some((a, b))
    }

    /// `Pin<P<X>>` to `Pin<P<dyn ..>>` with the same pointer ADT `P` (a box): the pointees `(X, dyn ..)`.
    fn pin_unsize(&mut self, from: u32, to: u32) -> Option<(u32, u32)> {
        let (ef, et) = (self.ent(from), self.ent(to));
        let pin = self.lang.pin;
        if ef[1] != et[1] || ef[1] != pin || pin == crate::ast::NONE {
            return None;
        }
        let (x, y) = (*self.list(ef[2]).first()?, *self.list(et[2]).first()?);
        let (x, y) = (self.shallow(x), self.shallow(y));
        let (ex, ey) = (self.ent(x), self.ent(y));
        if ex[0] != tk::ADT || ey[0] != tk::ADT || ex[1] != ey[1] {
            return None;
        }
        let (px, py) = (*self.list(ex[2]).first()?, *self.list(ey[2]).first()?);
        let (px, py) = (self.shallow(px), self.shallow(py));
        let to_dyn = self.kind(py) == tk::DYN && self.kind(px) != tk::DYN;
        // `Pin<Box<[T; N]>>` to `Pin<Box<[T]>>` (futures' `Box::pin([])` into a pinned boxed slice).
        let to_slice = self.kind(py) == tk::SLICE && (self.kind(px) == tk::ARRAY || self.is_infer(px));
        (to_dyn || to_slice).then_some((px, py))
    }

    /// Two different instances of one `CoerceUnsized` ADT without unknowns, `from: CoerceUnsized<to>` proven (by a
    /// where-clause of the body's fn, or an impl).
    fn coerce_unsized_holds(&mut self, bi: usize, from: u32, to: u32) -> bool {
        let (ef, et) = (self.ent(from), self.ent(to));
        if ef[1] != et[1] || !self.adt_coerces(ef[1]) {
            return false;
        }
        let (rf, rt) = (self.resolve(from), self.resolve(to));
        let infer = concorde_ty::consts::tf::HAS_INFER;
        if rf == rt || (self.s.tcx.arg_flags(rf) | self.s.tcx.arg_flags(rt)) & infer != 0 {
            return false;
        }
        let tr = self.w.lang_def[concorde_ty::solve_cpu::consts::lk::COERCE_UNSIZED as usize - 1];
        tr != 0 && tr != concorde_ty::consts::NONE && self.solve_trait(bi, tr, &[rf, rt], false) == Status::Ok
    }

    fn unify_coerce(&mut self, from: u32, to: u32) -> Fire {
        self.unify(from, to);
        Fire::Done
    }

    /// `P<dyn Tr + Send, ..>` to `P<dyn Tr, ..>` for the same ADT `P` (`drops_autos` on the first arguments, the others
    /// unified).
    pub fn adt_drops_autos(&mut self, from: u32, to: u32) -> bool {
        let (ef, et) = (self.ent(from), self.ent(to));
        if ef[1] != et[1] {
            return false;
        }
        let (af, at) = (self.list(ef[2]), self.list(et[2]));
        if af.is_empty() || af.len() != at.len() || !self.drops_autos(af[0], at[0]) {
            return false;
        }
        for (&x, &y) in af.iter().zip(&at).skip(1) {
            self.unify(x, y);
        }
        true
    }

    /// Whether the ADT `def` has a `CoerceUnsized` impl (`Box`, `Rc`, `Pin`, a program's own smart pointer): only such
    /// an ADT coerces by unsizing what it points at. For any other (`ThinBox<?D>` to `ThinBox<dyn Error>`) the
    /// coercion is a unification, which decides the variable.
    fn adt_coerces(&self, def: u32) -> bool {
        let tr = self.w.lang_def[concorde_ty::solve_cpu::consts::lk::COERCE_UNSIZED as usize - 1];
        let Some(&[a, _, e]) = self.w.tseg.get(tr as usize) else { return true };
        (a..e).any(|i| {
            let st = self.w.impls[self.w.tent[i as usize][2] as usize].self_ty;
            self.s.tcx.kind(st) == tk::ADT && self.s.tcx.ent(st)[1] == def
        })
    }

    /// `Box<T>` to `Box<dyn Trait>` and friends: same ADT, last argument a `dyn`: record an unsize, no unification.
    /// Whether `from: CoerceShared<to>` holds (the unstable `reborrow`).
    fn coerces_shared(&mut self, bi: usize, from: u32, to: u32) -> bool {
        let tr = self.f.lookup("core::marker::CoerceShared");
        tr != u32::MAX && self.solve_trait(bi, tr, &[from, to], false) == Status::Ok
    }

    fn is_unsize_adt(&mut self, from: u32, to: u32) -> bool {
        let (ef, et) = (self.ent(from), self.ent(to));
        if ef[0] != tk::ADT || et[0] != tk::ADT || ef[1] != et[1] || !self.adt_coerces(ef[1]) {
            return false;
        }
        let (af, at) = (self.list(ef[2]), self.list(et[2]));
        match (af.first(), at.first()) {
            (Some(&x), Some(&y)) => {
                let (sx, sy) = (self.shallow(x), self.shallow(y));
                (self.kind(sy) == tk::DYN && self.kind(sx) != tk::DYN)
                    || self.is_struct_unsize(sx, sy)
                    || self.is_upcast(sx, sy)
            }
            _ => false,
        }
    }

    /// The same ADT whose first argument's tail is still a variable on the source side and unsized (a slice, `str`,
    /// `dyn`, a struct ending in one) on the target side: the coercion may be an unsizing (`Box<[T; N]>` to
    /// `Box<[T]>`, `Box<S<A16>>` to `Box<S<dyn Tr>>`), so it waits for the source.
    fn waits_for_unsize_source(&mut self, from: u32, to: u32) -> bool {
        let (ef, et) = (self.ent(from), self.ent(to));
        if ef[1] != et[1] || !self.adt_coerces(ef[1]) {
            return false;
        }
        let (af, at) = (self.list(ef[2]), self.list(et[2]));
        match (af.first(), at.first()) {
            (Some(&x), Some(&y)) => {
                let tail = self.struct_tail(x);
                self.is_unresolved_var(tail) && self.unsized_tail(y)
            }
            _ => false,
        }
    }

    /// `Box<[T; N]>` to `Box<[T]>` (a smart pointer of an array to the same of a slice).
    fn is_array_unsize_adt(&mut self, from: u32, to: u32) -> bool {
        let (ef, et) = (self.ent(from), self.ent(to));
        if ef[1] != et[1] || !self.adt_coerces(ef[1]) {
            return false;
        }
        let (af, at) = (self.list(ef[2]), self.list(et[2]));
        match (af.first(), at.first()) {
            (Some(&x), Some(&y)) => {
                let (sx, sy) = (self.shallow(x), self.shallow(y));
                self.kind(sx) == tk::ARRAY && self.kind(sy) == tk::SLICE
            }
            _ => false,
        }
    }

    /// Input types and output of a tuple-struct / tuple-variant constructor with `args` (the ADT's arguments).
    pub fn ctor_sig(&mut self, bi: usize, d: u32, args: &[u32]) -> Option<(Vec<u32>, u32)> {
        let adt = self.adt_of(d);
        let fields = self.f.fields.get(&d).cloned().unwrap_or_default();
        let mut ins = vec![];
        for f in fields {
            let t = self.s.tcx.subst(self.w.ty_of[f as usize], args);
            ins.push(self.norm_aliases(bi, t));
        }
        let out = self.adt(adt, args);
        Some((ins, out))
    }

    pub fn fire_proj(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let e = self.ent(p.a);
        let args = self.list(e[2]);
        if self.head(args[0]).is_none() {
            return Fire::Wait;
        }
        let ra = self.resolved(&args);
        let fp = Self::hash_resolved(&ra);
        if self.pend[i].seen == fp {
            return Fire::Wait;
        }
        let res = self.solve_proj_resolved(bi, e[1], &ra);
        if crate::dbg::on(crate::dbg::OBL) {
            let pr = concorde_ty::print::Printer::new(self.s.tcx.view(), self.f);
            let t: Vec<String> = ra.iter().map(|&a| pr.ty(a)).collect();
            let got = res.map(|t| pr.ty(t));
            eprintln!("proj {} {:?} phase {} -> {got:?}", self.f.paths[e[1] as usize], t, self.phase);
        }
        match res {
            Ok(term) => {
                // Projections inside the term are normalized in turn (`Zip<A, B>::Item` is `(A::Item, B::Item)`); a
                // rigid one (the alias itself) is the answer.
                // The same item on other arguments is no answer yet (`<Filter<I, P> as Iterator>::Item` is `<I as
                // Iterator>::Item`, which an item bound may normalize: gimli's `RegisterRuleMap::from_iter`).
                let rigid = self.kind(term) == tk::ALIAS_PROJ && self.ent(term)[1] == e[1] && {
                    let targs = self.list(self.ent(term)[2]);
                    self.resolved(&targs) == ra
                };
                let term = if rigid { term } else { self.norm_aliases(bi, term) };
                self.unify(p.b, term);
                Fire::Done
            }
            Err(Status::Ambig) => {
                self.pend[i].seen = fp;
                Fire::Wait
            }
            Err(_) => {
                self.stats.mismatches += 1;
                let node = self.pend_node(i);
                self.type_err(bi, ek::PROJ, node, p.a, 0);
                Fire::Done
            }
        }
    }

    pub fn fire_cast(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let n = p.node - base;
        let mut x = b.kid_list(n)[0];
        loop {
            match b.kind[x as usize] {
                k::E_PAREN => x = b.kid_list(x)[0],
                k::E_UNARY if b.fl(x) & 3 == k::U_NEG => x = b.kid_list(x)[0],
                _ => break,
            }
        }
        let target = self.shallow(p.a);
        // `ptr.as_ptr() as _` in a tail: the target is the expectation's (rustc checks casts after everything else;
        // the tail's coercion to the return type unifies it in phase 1).
        if self.is_unresolved_var(target) && self.phase < 2 {
            return Fire::Wait;
        }
        // `&x as *const _`, `&mut data as *mut _`, `p as *const _`: a cast that is a coercion (reference to raw
        // pointer, `*mut` to `*const`) gives the target's pointee the source's, as rustc's cast check coerces first;
        // and the source's an unknown pointee the target's (`NonNull::dangling().as_ptr() as _` into `*const T`).
        if matches!(self.kind(target), tk::PTR_CONST | tk::PTR_MUT) {
            let tp = self.shallow(self.ent(target)[1]);
            let from = self.shallow(self.ty[(base + b.kid_list(n)[0]) as usize]);
            // (Also when the target's pointee is unknown only in part: `v as *const R<_>` before `v`'s binding is
            // typed would be done without relating the pointees.)
            if self.is_unresolved_var(from) && self.phase == 0 && self.has_vars(tp) {
                return Fire::Wait;
            }
            let coerces = matches!(
                (self.kind(from), self.kind(target)),
                (tk::REF_MUT | tk::PTR_MUT, _) | (tk::REF | tk::PTR_CONST, tk::PTR_CONST)
            );
            if coerces {
                let fp = self.shallow(self.ent(from)[1]);
                // An inner cast is checked first (rustc's deferred cast checks run in order): its target's pointee is
                // this source's.
                if self.is_unresolved_var(fp)
                    && b.kind[x as usize] == k::E_CAST
                    && self.pend.iter().any(|q| q.alive && q.node == base + x && q.kind == pk::CAST)
                {
                    return Fire::Wait;
                }
                if self.is_unresolved_var(tp) {
                    // rustc checks casts after the fallback, inner casts first: the context decides the target's
                    // pointee before the cast coerces (`&mut p as *mut _ as *mut _` passed as a `*mut Byte`: the outer
                    // target is `Byte`, the inner the type of `p`; unifying the two casts' variables made `p` a `Byte`).
                    if self.phase < 2 {
                        return Fire::Wait;
                    }
                    self.unify(tp, fp);
                } else if self.is_unresolved_var(fp) {
                    // Something else may still decide the source's pointee; the cast coerces last.
                    if self.phase == 0 {
                        return Fire::Wait;
                    }
                    self.unify(tp, fp);
                } else if self.kind(fp) == tk::ARRAY
                    && matches!(self.kind(from), tk::REF | tk::REF_MUT)
                    && !matches!(self.kind(tp), tk::ARRAY | tk::SLICE)
                {
                    // `&[T; N] as *const T` (rustc's array-pointer cast): the element type is the pointee.
                    let fe = self.ent(fp)[1];
                    self.unify(fe, tp);
                } else if !self.is_infer(fp) && self.has_vars(tp) && self.heads_compatible(fp, tp) {
                    // A target pointee unknown only in part (`$var as *const Receiver<_> as *const u8` in crossbeam's
                    // `select!`): it takes the source's where they fit, as the coercion rustc tries first unifies them;
                    // last, as rustc checks casts after the rest (else it is a pointer cast, the pointees apart).
                    // The `_` was left undecided (docs/TYPES.md rule 667).
                    if self.phase < 2 {
                        return Fire::Wait;
                    }
                    if self.fits(fp, tp, 0) {
                        self.unify(tp, fp);
                    }
                }
            }
        }
        // `(|_| {}) as for<'a> fn(&'a ())`: a closure cast to a fn pointer is a coercion (the operand's adjustment
        // makes the pointer, and the closure's inputs come from the pointer's).
        if self.kind(target) == tk::FN_PTR {
            let op = base + b.kid_list(n)[0];
            let from = self.shallow(self.ty[op as usize]);
            if self.kind(from) == tk::CLOSURE && !self.coerce_to.contains_key(&op) {
                self.coerce_site(bi, op, from, target);
                return Fire::Done;
            }
        }
        // `test as fn(i32)` with `fn test<T>(t: T)`: the cast reifies, so the item's signature is the pointer's; and
        // the pointer's holes are the item's (`field_i as fn(_) -> _`, serde_derive's `deserialize_seq`).
        if self.kind(target) == tk::FN_PTR {
            let from = self.shallow(self.ty[(base + b.kid_list(n)[0]) as usize]);
            let infer = concorde_ty::consts::tf::HAS_INFER;
            if self.kind(from) == tk::FN_DEF
                && (self.s.tcx.arg_flags(from) & infer != 0 || self.s.tcx.flags(target) & infer != 0)
            {
                let e = self.ent(from);
                let args = self.list(e[2]);
                let ctor = matches!(self.w.kind(e[1]), dk::STRUCT | dk::VARIANT);
                let sig = if ctor { self.ctor_sig(bi, e[1], &args) } else { self.inst_sig(bi, e[1], &args) };
                let lt = self.list(self.ent(target)[1]);
                if let Some((ins, out)) = sig
                    && ins.len() + 2 == lt.len()
                {
                    for (&x, &y) in ins.iter().chain([out].iter()).zip(lt[1..].iter()) {
                        self.unify(x, y);
                    }
                }
            }
        }
        // `&small as &[_]`, `p as *const [_]`: an unsizing cast of an array pointer gives the slice's element type
        // the array's (rustc coerces first: tests/ui `into-iter-on-arrays-lint` left `Iter<_>`).
        if matches!(self.kind(target), tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT) {
            let tp = self.shallow(self.ent(target)[1]);
            let from = self.shallow(self.ty[(base + b.kid_list(n)[0]) as usize]);
            if self.kind(tp) == tk::SLICE
                && matches!(self.kind(from), tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT)
            {
                let (te, fp) = (self.ent(tp)[1], self.shallow(self.ent(from)[1]));
                // (Either way: `&mut [] as *mut _` into a `*mut [isize]` gives the empty array its element type.)
                if self.kind(fp) == tk::ARRAY {
                    let fe = self.ent(fp)[1];
                    self.unify(te, fe);
                } else if self.is_unresolved_var(te) && self.is_unresolved_var(fp) && self.phase == 0 {
                    return Fire::Wait;
                } else if self.is_unresolved_var(te) && matches!(self.kind(from), tk::REF | tk::REF_MUT) {
                    // `&boxed as &[_]` with `boxed: Box<[T]>` (or a `Vec<T>`): the coercion dereferences the pointee
                    // to the slice or array it reaches (`iterators/into-iter-on-boxed-slices-lint` left `Iter<_>`).
                    let (steps, _) = self.autoderef(bi, fp);
                    for (st, _) in steps.into_iter().skip(1) {
                        let st = self.shallow(st);
                        if matches!(self.kind(st), tk::ARRAY | tk::SLICE) {
                            let fe = self.ent(st)[1];
                            self.unify(te, fe);
                            break;
                        }
                    }
                }
            }
        }
        // `ptr as SmartPtr<_>`, `w as PtrWrapper<[u8]>`: a cast between values of one ADT is a coercion cast (no
        // other cast takes an ADT target), so it unifies, or with a `CoerceUnsized` ADT gives a slice argument the
        // array argument's element type, as rustc's cast check coerces first.
        if self.kind(target) == tk::ADT {
            let from = self.shallow(self.ty[(base + b.kid_list(n)[0]) as usize]);
            if self.is_infer(from) && self.phase == 0 {
                return Fire::Wait;
            }
            let (ef, et) = (self.ent(from), self.ent(target));
            if ef[0] == tk::ADT && ef[1] == et[1] {
                if !self.adt_coerces(et[1]) {
                    self.unify(from, target);
                } else if let (Some(&fa), Some(&ta)) = (self.list(ef[2]).first(), self.list(et[2]).first()) {
                    let (sf, st) = (self.shallow(fa), self.shallow(ta));
                    if self.kind(sf) == tk::ARRAY && self.kind(st) == tk::SLICE {
                        let (fe, te) = (self.ent(sf)[1], self.ent(st)[1]);
                        self.unify(fe, te);
                    }
                }
            }
        }
        if b.kind[x as usize] == k::E_LIT {
            let from = self.ty[(base + x) as usize];
            let sf = self.shallow(from);
            if self.is_infer(sf) {
                let class = self.ent(sf)[2];
                match (b.lit[x as usize], self.kind(target)) {
                    (lit::INT, tk::INT | tk::UINT) if class == 1 => self.unify(sf, target),
                    (lit::FLOAT, tk::FLOAT) if class == 2 => self.unify(sf, target),
                    (lit::INT, tk::CHAR) if class == 1 => self.unify(sf, ty::UINT0),
                    _ => {}
                }
            }
        }
        Fire::Done
    }

    pub fn fire_try(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let base = self.bi[bi].base;
        let n = p.node - base;
        let op = self.bodies[bi].kid_list(n)[0];
        let ot = self.ty[(base + op) as usize];
        let Some(h) = self.head(ot) else { return Fire::Wait };
        let e = self.ent(h);
        if e[0] != tk::ADT || (e[1] != self.lang.option && e[1] != self.lang.result) {
            // Any other `Try` type: the output is `<T as Try>::Output`.
            let out = self.fresh();
            let alias = self.mk_alias(self.f.lookup("core::ops::try_trait::Try::Output"), &[h]);
            self.push_proj(bi, alias, out);
            let t = self.ty[p.node as usize];
            self.unify(t, out);
            self.diverging.push((out, bi as u32));
            return Fire::Done;
        }
        let args = self.list(e[2]);
        let t = self.ty[p.node as usize];
        self.unify(t, args[0]);
        // The target (a closure's return type) not known yet: its error type meets the operand's once it is, as
        // rustc's `FromResidual` obligation waits for it (winnow's `dispatch!` closure: `peek(any).parse_next(i)?`
        // with the closure's `Result<_, ErrMode<ContextError>>` from its match arms; rule 701).
        if e[1] == self.lang.result && self.phase == 0 && self.is_unresolved_var(args[1]) {
            let ret = self.try_target_of(bi, n);
            if self.is_unresolved_var(ret) {
                return Fire::Wait;
            }
        }
        // rustc's `?` is a `match` whose `Break` arm returns: its type is a diverging variable, so an output nothing
        // else decides (`Err(())?;`) falls back to `()`.
        if self.is_unresolved_var(args[0]) {
            self.diverging.push((args[0], bi as u32));
        }
        if e[1] == self.lang.result {
            let ret = self.try_target_of(bi, n);
            let r = self.shallow(ret);
            let re = self.ent(r);
            if re[0] == tk::ADT && re[1] == self.lang.result {
                let ra = self.list(re[2]);
                let ev = self.shallow(ra[1]);
                if self.is_infer(ev) {
                    self.unify(ev, args[1]);
                } else if self.is_unresolved_var(args[1]) {
                    // The operand's error type unknown, the function's known: `?` converts through `F: From<E>`
                    // (rustc's `FromResidual` impl for `Result`), whose selection decides `E` when one impl applies
                    // (serde's `missing_field(..)?` in a derived `visit_map`: `E` is `__A::Error` through `impl<T>
                    // From<T> for T`).
                    let from = self.f.lookup("core::convert::From");
                    if from != u32::MAX {
                        let l = self.s.tcx.intern_list(&[ev, args[1]]);
                        self.push(crate::cx::Pending {
                            kind: pk::OBLIG,
                            body: bi as u32,
                            node: NONE,
                            a: from,
                            b: l,
                            c: 0,
                            seen: 0,
                            alive: true,
                        });
                        self.stats.created[pk::OBLIG as usize] += 1;
                    }
                }
            }
        }
        Fire::Done
    }

    /// The length of an array type whose length is a known value.
    pub(crate) fn array_len_of(&self, t: u32) -> Option<u64> {
        if self.kind(t) != tk::ARRAY {
            return None;
        }
        let c = self.s.tcx.list(self.ent(t)[2] & !concorde_ty::consts::CONST_TAG);
        (c.len() == 4 && c[0] == concorde_ty::consts::ck::VALUE).then(|| c[2] as u64 | (c[3] as u64) << 32)
    }
}
