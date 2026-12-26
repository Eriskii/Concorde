//! Coercion sites, projections, obligations, casts, `?`.

mod cast;
mod coerce;
#[cfg(test)]
mod tests;

use crate::ast::{NONE, k};
use crate::cx::{Adj, Chk, pk};
use crate::errors::ek;
use crate::fire::Fire;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::Status;

impl Chk<'_> {
    /// Whether the pointer `t` (a reference, raw pointer or pointer-like ADT) points at a `dyn`, a slice or a `str`
    /// (its first type argument for an ADT).
    pub(super) fn points_to_unsized(&mut self, t: u32) -> bool {
        let p = match self.kind(t) {
            tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT => self.ent(t)[1],
            tk::ADT => match self.list_ref(self.ent(t)[2]).first() {
                Some(&a) => a,
                None => return false,
            },
            _ => return false,
        };
        let p = self.shallow(p);
        matches!(self.kind(p), tk::DYN | tk::SLICE | tk::STR)
    }

    /// Whether the block node `g` ends in a tail expression (rustc then types it by the coercion of the tail).
    pub fn block_has_tail(&self, g: u32) -> bool {
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let n = g - self.bi[bi].base;
        b.last_kid(n).is_some_and(|c| b.kind[c as usize] == k::STMT_EXPR)
    }

    /// Global node of a block's tail expression (`None` if the block has no tail expression).
    pub(super) fn block_tail_expr(&self, g: u32) -> Option<u32> {
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let n = g - base;
        let last = b
            .children(n)
            .filter(|&c| matches!(b.kind[c as usize], k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI))
            .last()?;
        (b.kind[last as usize] == k::STMT_EXPR).then(|| base + b.first_kid(last).unwrap())
    }

    pub fn record_adj(&mut self, node: u32, a: Adj) {
        if node != NONE {
            self.adj.entry(node).or_default().push(a);
        }
    }

    /// rustc's reborrow of a reference: a builtin deref, then a borrow of the target's mutability.
    pub(super) fn record_reborrow(&mut self, node: u32, mutable: bool) {
        self.record_adj(node, Adj::Deref { overloaded: false });
        self.record_adj(node, Adj::Borrow { mutable });
    }

    pub(super) fn record_reborrow_unsize(&mut self, node: u32, mutable: bool) {
        self.record_reborrow(node, mutable);
        self.record_adj(node, Adj::Unsize);
    }

    #[inline]
    pub(super) fn mark_coerce_if_adj(&mut self, node: u32, target: u32) {
        if !self.adj.is_empty() && self.adj.contains_key(&node) {
            self.coerce_to.insert(node, target);
        }
    }

    #[inline]
    pub(super) fn unify_array_slice(&mut self, arr: u32, slice: u32) {
        let (ea, eb) = (self.ent(arr)[1], self.ent(slice)[1]);
        self.unify(ea, eb);
    }

    pub(super) fn unify_list_range(&mut self, lf: u32, lt: u32, start: usize, end: usize) {
        for k in start..end {
            let (x, y) = (self.list_ref(lf)[k], self.list_ref(lt)[k]);
            self.unify(x, y);
        }
    }

    pub(crate) fn has_live_pend(&mut self, body: u32, mut pred: impl FnMut(&mut Self, usize, crate::cx::Pending) -> bool) -> bool {
        let mut k = 0;
        while let Some(j) = self.body_item(body, k) {
            k += 1;
            let q = self.pend[j];
            if q.alive && pred(self, j, q) {
                return true;
            }
        }
        false
    }

    /// Drains this body's own equality queue; returns true if the drain progressed and resolved `t` to a non-infer type.
    pub(crate) fn drain_own_resolves(&mut self, t: u32) -> bool {
        let n = self.inf.own_drains;
        self.inf.drain_own(&mut self.s.tcx);
        if self.inf.own_drains == n {
            return false;
        }
        let s = self.shallow(t);
        !self.is_infer(s)
    }

    #[inline]
    pub(super) fn resolve_if_infer(&mut self, t: u32) -> u32 {
        if t == concorde_ty::consts::UNSET
            || t == NONE
            || self.s.tcx.arg_flags(t) & concorde_ty::consts::tf::HAS_INFER == 0
        {
            t
        } else {
            self.resolve(t)
        }
    }

    pub(super) fn intern_fn_ptr(&mut self, head: u32, ins: &[u32], out: u32) -> u32 {
        let lid = if ins.len() <= 8 {
            let mut l = [0u32; 10];
            l[0] = head;
            l[1..1 + ins.len()].copy_from_slice(ins);
            l[1 + ins.len()] = out;
            self.s.tcx.intern_list(&l[..ins.len() + 2])
        } else {
            let mut l = Vec::with_capacity(ins.len() + 2);
            l.push(head);
            l.extend_from_slice(ins);
            l.push(out);
            self.s.tcx.intern_list(&l)
        };
        self.mk(tk::FN_PTR, lid, 0)
    }

    pub(super) fn fn_def_sig(&mut self, bi: usize, fn_def: u32) -> Option<(crate::sig::SigIns, u32)> {
        let e = self.ent(fn_def);
        let (mut args_stack, mut args_heap) = ([0u32; 8], Vec::new());
        let args = crate::fire_call::copy_list(self.list_ref(e[2]), &mut args_stack, &mut args_heap);
        if matches!(self.w.kind(e[1]), dk::STRUCT | dk::VARIANT) {
            self.ctor_sig(bi, e[1], args)
        } else {
            self.inst_sig(bi, e[1], args)
        }
    }

    /// Unwraps parens and plain single-tail blocks from `g` to a local binding `(local_node, global_node)`.
    fn resolve_local_binding(&self, bi: usize, g: u32) -> Option<(u32, u32)> {
        if g == NONE || self.body_of(g) != bi {
            return None;
        }
        let b = self.bodies[bi];
        let mut n = g - self.bi[bi].base;
        for _ in 0..16 {
            match b.kind[n as usize] {
                k::E_PAREN => n = b.first_kid(n).unwrap(),
                k::E_BLOCK => match b.last_kid(n) {
                    Some(s) if b.kind[s as usize] == k::STMT_EXPR && b.fl(n) == 0 => n = b.first_kid(s).unwrap(),
                    _ => return None,
                },
                k::E_PATH => {
                    let r = b.res[n as usize];
                    if r == 0 || res::class(r) != res::LOCAL {
                        return None;
                    }
                    let l = res::payload(r);
                    return Some((l, self.g(bi, l)));
                }
                _ => return None,
            }
        }
        None
    }

    /// Whether global node `g` of body `bi` is a path to a local binding whose pattern has not given it its type yet:
    /// its binding mode is still unknown, or it is nested in a pattern and its type is still unknown (the pattern's
    /// equalities go in at the end of the round). Also as the tail of blocks and in parentheses (`Err(y) => { ..; y
    /// }`).
    pub(super) fn local_pending(&mut self, bi: usize, g: u32) -> bool {
        let Some((l, gl)) = self.resolve_local_binding(bi, g) else { return false };
        if self.bm[gl as usize] == 255 {
            return true;
        }
        let b = self.bodies[bi];
        let par = b.parent[l as usize];
        par != NONE
            && (k::PAT_WILD..=k::PAT_CONST).contains(&b.kind[par as usize])
            && self.is_unresolved_var(self.ty[gl as usize])
    }

    /// Whether a live projection item of body `body` normalizes into the variable `v` (shallow-resolved).
    pub(super) fn proj_decides(&mut self, body: u32, v: u32) -> bool {
        self.has_live_pend(body, |s, _, q| q.kind == pk::PROJ && s.shallow(q.b) == v)
    }

    /// Like `proj_decides`, ignoring a closure's own `FnOnce::Output == v` projection (whose RHS is the closure's
    /// uninferred return variable and should be decided by earlier arguments like `opt.map_or(ptr::null(), |c| c)`).
    pub(super) fn non_closure_proj_decides(&mut self, body: u32, v: u32) -> bool {
        let fn_out = self.lang.fn_once_output;
        self.has_live_pend(body, |s, _, q| {
            if q.kind != pk::PROJ || s.shallow(q.b) != v {
                return false;
            }
            if fn_out != NONE && s.ent(q.a)[1] == fn_out {
                let st = s.list_ref(s.ent(q.a)[2]).first().copied();
                if st.is_some_and(|x| {
                    let sx = s.shallow(x);
                    matches!(s.kind(sx), tk::CLOSURE | tk::INFER)
                }) {
                    return false;
                }
            }
            true
        })
    }

    /// Whether `g` names a local whose pattern binding still has a live `pk::PAT` (e.g. `for obj in ...` waiting on
    /// `into_flat_iter`) or whose binding mode is still unknown.
    pub(super) fn local_pat_live(&mut self, bi: usize, g: u32) -> bool {
        let Some((_, gl)) = self.resolve_local_binding(bi, g) else { return false };
        self.bm[gl as usize] == 255
            || self.has_live_pend(bi as u32, |_, _, q| q.kind == pk::PAT && q.node == gl)
    }

    /// Whether `g` names an untyped parameter of a closure (`|field| ...`), whose type may still come from an outer
    /// higher-order call like `.filter(|field| ...)` (allowing `&&T -> &T` deref coercion once bound).
    pub(super) fn is_untyped_closure_param(&self, bi: usize, g: u32) -> bool {
        if g == NONE || self.body_of(g) != bi {
            return false;
        }
        let b = self.bodies[bi];
        let n = b.unparen(g - self.bi[bi].base);
        if b.kind[n as usize] != k::E_PATH {
            return false;
        }
        let r = b.res[n as usize];
        if r == 0 || res::class(r) != res::LOCAL {
            return false;
        }
        let l = res::payload(r);
        let par = b.parent[l as usize];
        if par == NONE || b.kind[par as usize] != k::PARAM || b.fl(par) & k::F_HAS_TY != 0 {
            return false;
        }
        let cl = b.parent[par as usize];
        cl != NONE && b.kind[cl as usize] == k::E_CLOSURE && Self::closure_is_arg(b, cl)
    }

    fn any_other_arm(&mut self, i: usize, mut pred: impl FnMut(&mut Self, crate::cx::Pending) -> bool) -> bool {
        let p = self.pend[i];
        let to = self.shallow(p.b);
        let mut k = 0;
        while let Some(j) = self.body_item(p.body, k) {
            k += 1;
            if j == i {
                continue;
            }
            let q = self.pend[j];
            if q.kind == pk::COERCE && q.c == p.c && self.shallow(q.b) == to && pred(self, q) {
                return true;
            }
        }
        false
    }

    /// Whether another live, non-diverging coercion of the same kind into the same target already has a known
    /// (non-infer) source that can still resolve the target via `coerce_many`.
    pub(super) fn has_known_other_arm_source(&mut self, i: usize) -> bool {
        self.any_other_arm(i, |s, q| {
            if !q.alive {
                return false;
            }
            let sa = s.shallow(q.a);
            !s.is_infer(sa) && s.kind(sa) != tk::NEVER
        })
    }

    /// The other arms of the `if` / `match` whose arm `i` is (coercions of the same kind, `c`, of the same body into the
    /// same type: arms, `break` values, array elements).
    pub(crate) fn has_other_arm_source(&mut self, i: usize) -> bool {
        self.any_other_arm(i, |_, _| true)
    }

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
        // Least upper bound of fn-pointer safety across arms: if any arm is `unsafe fn` (e.g. an x86_64
        // `#[target_feature(enable = "avx2")] unsafe fn` paired with a safe fallback `fn`), the LUB is `unsafe fn`.
        let any_unsafe = srcs.iter().any(|&s| match self.kind(s) {
            tk::FN_PTR => self.s.tcx.list(self.ent(s)[1])[0] & concorde_ty::consts::fnh::UNSAFE != 0,
            tk::FN_DEF => {
                let d = self.ent(s)[1];
                let sig = self.w.ty_of[d as usize];
                sig != 0
                    && self.s.tcx.kind(sig) == tk::FN_PTR
                    && self.s.tcx.list(self.s.tcx.ent(sig)[1])[0] & concorde_ty::consts::fnh::UNSAFE != 0
            }
            _ => false,
        });
        let ensure_unsafe = |s: &mut Self, fp: u32| -> u32 {
            if !any_unsafe {
                return fp;
            }
            let mut l = s.s.tcx.list(s.ent(fp)[1]).to_vec();
            if l[0] & concorde_ty::consts::fnh::UNSAFE != 0 {
                return fp;
            }
            l[0] |= concorde_ty::consts::fnh::UNSAFE;
            let lid = s.s.tcx.intern_list(&l);
            s.mk(tk::FN_PTR, lid, 0)
        };
        if let Some(&fp) = srcs.iter().find(|&&s| self.kind(s) == tk::FN_PTR) {
            return Some(ensure_unsafe(self, fp));
        }
        if self.kind(first) == tk::CLOSURE {
            // The closure's signature, `[0, inputs.., output]` as a Rust fn pointer (promoted to `unsafe` if any arm
            // is `unsafe fn`).
            let a = self.list(self.ent(first)[2]);
            return Some(ensure_unsafe(self, a[a.len() - 2]));
        }
        let e = self.ent(first);
        let ctor = matches!(self.w.kind(e[1]), dk::STRUCT | dk::VARIANT);
        let (ins, out) = self.fn_def_sig(bi, first)?;
        let sig = self.w.ty_of[e[1] as usize];
        let mut head = if !ctor && sig != 0 && self.s.tcx.kind(sig) == tk::FN_PTR {
            self.s.tcx.list(self.s.tcx.ent(sig)[1])[0]
        } else {
            0
        };
        if any_unsafe {
            head |= concorde_ty::consts::fnh::UNSAFE;
        }
        Some(self.intern_fn_ptr(head, &ins, out))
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
            tk::ADT | tk::FN_DEF | tk::CLOSURE | tk::FOREIGN | tk::PARAM | tk::INT | tk::UINT | tk::FLOAT => {
                ex[1] == ey[1]
            }
            tk::TUPLE => self.s.tcx.list(ex[1]).len() == self.s.tcx.list(ey[1]).len(),
            _ => true,
        }
    }

    /// One builtin or overloaded deref step of a resolved type (`&T`, `Box<T>`, `Deref::Target`).
    pub fn deref_step(&mut self, bi: usize, t: u32) -> Option<(u32, bool)> {
        let e = self.ent(t);
        let check_trait = match e[0] {
            tk::REF | tk::REF_MUT => return Some((e[1], false)),
            tk::ADT => {
                if e[1] == self.lang.boxed {
                    return self.list_ref(e[2]).first().map(|&x| (x, false));
                }
                if self.lang.deref_target == NONE {
                    return None;
                }
                if !self.bi[bi].has_deref_pred
                    && let Some(defs) = self.lang.deref_adts.get().and_then(|o| o.as_deref())
                    && defs.binary_search(&e[1]).is_err()
                {
                    return None;
                }
                false
            }
            tk::PARAM | tk::ALIAS_PROJ | tk::ALIAS_OPAQUE | tk::DYN => {
                if self.lang.deref == NONE || self.lang.deref_target == NONE {
                    return None;
                }
                true
            }
            _ => return None,
        };
        let concrete = t != 0
            && t != NONE
            && t & concorde_ty::consts::CONST_TAG == 0
            && self.s.tcx.flags(t) & (concorde_ty::consts::tf::HAS_INFER | concorde_ty::consts::tf::HAS_OPAQUE) == 0;
        let scope = self.cache_scope(bi);
        if concrete && let Some(&cached) = self.deref_cache.get(&(scope, t)) {
            return (cached != NONE).then_some((cached, true));
        }
        let mut res = if !check_trait || self.solve_trait(bi, self.lang.deref, &[t], false) == Status::Ok {
            self.solve_proj(bi, self.lang.deref_target, &[t]).ok()
        } else {
            None
        };
        // A conditional `impl<L: Deref, R: Deref<Target = L::Target>> Deref for Either<L, R>` projects to
        // `<Range<{integer}> as Deref>::Target` (`ALIAS_PROJ`) even when `Range` does not implement `Deref`;
        // drop the bogus step when `t: Deref` evaluates to `Status::No` so `deref_tail_open` does not stall
        // method lookup past `int_fallback` (`either-1.19.0` `assert_eq!(iter.count(), 9)`).
        if let Some(target) = res
            && !check_trait
            && self.lang.deref != NONE
            && target != 0
            && target != NONE
            && target & concorde_ty::consts::CONST_TAG == 0
            && self.kind(target) == tk::ALIAS_PROJ
        {
            let prev = self.use_eval;
            self.use_eval = true;
            let st = self.solve_trait(bi, self.lang.deref, &[t], false);
            self.use_eval = prev;
            if st == Status::No {
                res = None;
            }
        }
        if concrete {
            self.deref_cache.insert((scope, t), res.unwrap_or(NONE));
        }
        res.map(|x| (x, true))
    }


    /// Input types and output of a tuple-struct / tuple-variant constructor with `args` (the ADT's arguments).
    pub fn ctor_sig(&mut self, bi: usize, d: u32, args: &[u32]) -> Option<(crate::sig::SigIns, u32)> {
        let adt = self.adt_of(d);
        let facts = self.f;
        let fields: &[u32] = facts.fields.get(&d).map_or(&[], Vec::as_slice);
        let mut norm_field = |f: u32| {
            let raw = self.w.ty_of[f as usize];
            let t = if args.is_empty() || self.s.tcx.arg_flags(raw) & concorde_ty::consts::tf::HAS_PARAM == 0 {
                raw
            } else {
                self.s.tcx.subst(raw, args)
            };
            self.norm_aliases(bi, t)
        };
        let ins = if fields.len() <= 8 {
            let mut buf = [0u32; 8];
            for (j, &f) in fields.iter().enumerate() {
                buf[j] = norm_field(f);
            }
            crate::sig::SigIns::Inline(buf, fields.len() as u8)
        } else {
            crate::sig::SigIns::Heap(fields.iter().map(|&f| norm_field(f)).collect())
        };
        let out = self.adt(adt, args);
        Some((ins, out))
    }

    pub fn fire_proj(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let e = self.ent(p.a);
        let n_args = self.list_ref(e[2]).len();
        let arg0 = self.list_ref(e[2])[0];
        if self.head(arg0).is_none() {
            return Fire::Wait;
        }
        let mut ra_stack = [0u32; 8];
        let ra_heap: Vec<u32>;
        let ra: &[u32] = if n_args <= 8 {
            for j in 0..n_args {
                let t = self.list_ref(e[2])[j];
                ra_stack[j] = self.resolve_if_infer(t);
            }
            &ra_stack[..n_args]
        } else {
            let args = self.list(e[2]);
            ra_heap = self.resolved(&args);
            &ra_heap
        };
        let concrete = ra.iter().all(|&r| {
            r != concorde_ty::consts::UNSET
                && r != NONE
                && self.s.tcx.arg_flags(r) & concorde_ty::consts::tf::HAS_INFER == 0
        });
        let pkey = if concrete {
            let k = self.oblig_ok_key(bi, e[1], ra, e[2]);
            if let Some(k) = k
                && let Some(&(term, rigid)) = self.proj_cache.get(&k)
            {
                let term = if rigid { term } else { self.norm_aliases(bi, term) };
                self.unify(p.b, term);
                return Fire::Done;
            }
            k
        } else {
            None
        };
        let fp = Self::hash_resolved(ra);
        if self.pend[i].seen == fp && !(self.phase >= 2 && concrete) {
            return Fire::Wait;
        }
        let res = self.solve_proj_resolved(bi, e[1], ra);
        match res {
            Ok(term) => {
                let rigid = self.kind(term) == tk::ALIAS_PROJ && self.ent(term)[1] == e[1] && {
                    let tl = self.ent(term)[2];
                    let tn = self.list_ref(tl).len();
                    tn == ra.len() && (0..tn).all(|j| {
                        let a = self.list_ref(tl)[j];
                        self.resolve_if_infer(a) == ra[j]
                    })
                };
                if let Some(k) = pkey {
                    self.proj_cache.insert(k, (term, rigid));
                }
                let term = if rigid { term } else { self.norm_aliases(bi, term) };
                self.unify(p.b, term);
                Fire::Done
            }
            Err(Status::Ambig) if self.phase >= 2 && concrete => {
                // Concrete projection arguments with no remaining inference variables (e.g. `TryInto::Error` where
                // `ParamEnv` holds `B: TryFrom<A>` alongside an ambiguous blanket `TryFrom`): settle as the rigid
                // projection rather than leaving `p.b` as an unbound inference variable (`E0282`).
                let rigid = self.mk_alias(e[1], ra);
                self.unify(p.b, rigid);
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


    pub fn fire_try(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let base = self.bi[bi].base;
        let n = p.node - base;
        let op = self.bodies[bi].first_kid(n).unwrap();
        let ot = self.ty[(base + op) as usize];
        let Some(h) = self.head(ot) else { return Fire::Wait };
        let e = self.ent(h);
        let is_opt = e[0] == tk::ADT && e[1] == self.lang.option;
        let is_res = e[0] == tk::ADT && e[1] == self.lang.result;
        if p.a == NONE {
            if is_opt || is_res {
                let arg0 = self.list_ref(e[2])[0];
                let t = self.ty[p.node as usize];
                self.unify(t, arg0);
                if self.is_unresolved_var(arg0) {
                    self.diverging.push((arg0, bi as u32));
                }
            } else {
                // Any other `Try` type: the output is `<T as Try>::Output`.
                let out = self.fresh();
                let try_out = if self.lang.try_output != 0 {
                    self.lang.try_output
                } else {
                    self.f.lookup("core::ops::try_trait::Try::Output")
                };
                let alias = self.mk_alias(try_out, &[h]);
                self.push_proj(bi, alias, out);
                let t = self.ty[p.node as usize];
                self.unify(t, out);
                self.diverging.push((out, bi as u32));
            }
            self.pend[i].a = 1;
        }
        let (ret, in_try_block) = self.try_target_is_try_block(bi, n);
        // Wait while `ret` is still unresolved so closure return statements (`automerge` `chunk.rs:251`) and outer
        // `.collect::<Result<_, E>>()` consumers (`kiem` `bulk.rs:167`) decide `ret` before `fire_try` checks `From`.
        // Only infer `Option`/`Result`/`ControlFlow` for an unannotated `try { ... }` block (at `phase >= 1`,
        // including `pat_hold`, so outer coercions like `Box::new(..)` see the concrete `Option`/`Result`).
        if self.is_unresolved_var(ret) {
            if self.phase == 0 || (!in_try_block && self.pat_hold) {
                return Fire::Wait;
            }
            if in_try_block {
                if is_opt {
                    let ov = self.fresh();
                    let opt_ty = self.adt(self.lang.option, &[ov]);
                    self.unify_now(ret, opt_ty);
                } else if is_res {
                    let rv = self.fresh();
                    let re = self.fresh();
                    let res_ty = self.adt(self.lang.result, &[rv, re]);
                    self.unify_now(ret, res_ty);
                } else if e[0] == tk::ADT {
                    let cf = self.f.lookup("core::ops::control_flow::ControlFlow");
                    if cf != NONE && e[1] == cf {
                        let b_ty = self.list_ref(e[2])[0];
                        let cv = self.fresh();
                        let cf_ty = self.adt(cf, &[b_ty, cv]);
                        self.unify_now(ret, cf_ty);
                    }
                }
            }
        }
        let r = self.shallow(ret);
        let re = self.ent(r);
        if is_res {
            let arg1 = self.list_ref(e[2]).get(1).copied().unwrap_or(0);
            if re[0] == tk::ADT && re[1] == self.lang.result {
                let ev = self.shallow(self.list_ref(re[2])[1]);
                if self.is_infer(ev) || self.has_vars(arg1) {
                    if self.phase == 0 || (!in_try_block && self.pat_hold) {
                        return Fire::Wait;
                    }
                    if self.is_infer(ev) {
                        self.unify(ev, arg1);
                    } else if self.lang.from != u32::MAX {
                        let l = self.s.tcx.intern_list(&[ev, arg1]);
                        self.push(pk::OBLIG, bi, p.node, self.lang.from, l, 0);
                    }
                } else if ev != arg1
                    && !matches!(self.kind(ev), tk::ERROR | tk::NEVER)
                    && !matches!(self.kind(arg1), tk::ERROR | tk::NEVER)
                    && self.lang.from != u32::MAX
                {
                    let l = self.s.tcx.intern_list(&[ev, arg1]);
                    self.push(pk::OBLIG, bi, p.node, self.lang.from, l, 0);
                }
            } else if !self.is_infer(r)
                && !matches!(re[0], tk::ERROR | tk::NEVER)
                && self.lang.from_residual != NONE
                && self.lang.infallible != NONE
            {
                let inf = self.adt(self.lang.infallible, &[]);
                let resid = self.adt(self.lang.result, &[inf, arg1]);
                let l = self.s.tcx.intern_list(&[r, resid]);
                self.push(pk::OBLIG, bi, p.node, self.lang.from_residual, l, 0);
            }
        } else if is_opt
            && !(re[0] == tk::ADT && re[1] == self.lang.option)
            && !self.is_infer(r)
            && !matches!(re[0], tk::ERROR | tk::NEVER)
            && self.lang.from_residual != NONE
            && self.lang.infallible != NONE
        {
            let inf = self.adt(self.lang.infallible, &[]);
            let resid = self.adt(self.lang.option, &[inf]);
            let l = self.s.tcx.intern_list(&[r, resid]);
            self.push(pk::OBLIG, bi, p.node, self.lang.from_residual, l, 0);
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

