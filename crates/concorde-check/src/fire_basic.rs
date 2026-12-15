//! Coercion sites, projections, obligations, casts, `?`.

use crate::ast::{NONE, k, lit};
use crate::cx::{Adj, Chk, cm, pk};
use crate::errors::ek;
use crate::fire::Fire;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{tk, ty};
use concorde_ty::solve_cpu::Status;

impl Chk<'_> {
    /// Whether the pointer `t` (a reference, raw pointer or pointer-like ADT) points at a `dyn`, a slice or a `str`
    /// (its first type argument for an ADT).
    fn points_to_unsized(&mut self, t: u32) -> bool {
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
    fn block_tail_expr(&self, g: u32) -> Option<u32> {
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
    fn record_reborrow(&mut self, node: u32, mutable: bool) {
        self.record_adj(node, Adj::Deref { overloaded: false });
        self.record_adj(node, Adj::Borrow { mutable });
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
                k::E_PAREN => n = b.first_kid(n).unwrap(),
                k::E_BLOCK => match b.last_kid(n) {
                    Some(s) if b.kind[s as usize] == k::STMT_EXPR && b.fl(n) == 0 => n = b.first_kid(s).unwrap(),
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
        let lid = if ins.len() <= 8 {
            let mut l = [0u32; 10];
            l[0] = head;
            l[1..1 + ins.len()].copy_from_slice(&ins);
            l[1 + ins.len()] = out;
            self.s.tcx.intern_list(&l[..ins.len() + 2])
        } else {
            let mut l = Vec::with_capacity(ins.len() + 2);
            l.push(head);
            l.extend_from_slice(&ins);
            l.push(out);
            self.s.tcx.intern_list(&l)
        };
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

    /// One builtin or overloaded deref step of a resolved type (`&T`, `Box<T>`, `Deref::Target`).
    pub fn deref_step(&mut self, bi: usize, t: u32) -> Option<(u32, bool)> {
        let e = self.ent(t);
        match e[0] {
            tk::REF | tk::REF_MUT => Some((e[1], false)),
            tk::ADT => {
                if e[1] == self.lang.boxed {
                    return self.list_ref(e[2]).first().map(|&x| (x, false));
                }
                let concrete = t != 0
                    && t != NONE
                    && t & concorde_ty::consts::CONST_TAG == 0
                    && self.s.tcx.flags(t) & concorde_ty::consts::tf::HAS_INFER == 0;
                if concrete && let Some(&cached) = self.deref_cache.get(&(bi as u32, t)) {
                    return (cached != NONE).then_some((cached, true));
                }
                let res = self.solve_proj(bi, self.lang.deref_target, &[t]).ok();
                if concrete {
                    self.deref_cache.insert((bi as u32, t), res.unwrap_or(NONE));
                }
                res.map(|x| (x, true))
            }
            // A type parameter, a rigid projection or an opaque type whose where-clauses (bounds) make it `Deref`:
            // `<P as Deref>::Target` (`fn f<P: Deref<Target = u32>>(p: P) { *p }`, `Pin::as_ref`'s `&*self.pointer`;
            // PinHelper's `&mut self.pointer` as `&mut Ptr::Target` derefs `Ptr`: it was unified with the target, and
            // `Pin::deref_mut` returned the address of the pointer; zerocopy's `b.len()` on `b: &impl ByteSlice`,
            // `trait ByteSlice: Deref<Target = [u8]>`).
            tk::PARAM | tk::ALIAS_PROJ | tk::ALIAS_OPAQUE => {
                let concrete = t != 0
                    && t != NONE
                    && t & concorde_ty::consts::CONST_TAG == 0
                    && self.s.tcx.flags(t) & concorde_ty::consts::tf::HAS_INFER == 0;
                if concrete && let Some(&cached) = self.deref_cache.get(&(bi as u32, t)) {
                    return (cached != NONE).then_some((cached, true));
                }
                let res = if self.solve_trait(bi, self.lang.deref, &[t], false) == Status::Ok {
                    self.solve_proj(bi, self.lang.deref_target, &[t]).ok()
                } else {
                    None
                };
                if concrete {
                    self.deref_cache.insert((bi as u32, t), res.unwrap_or(NONE));
                }
                res.map(|x| (x, true))
            }
            _ => None,
        }
    }

    pub fn fire_coerce(&mut self, i: usize) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let from = self.shallow(p.a);
        if self.is_infer(from) {
            return self.coerce_unknown_source(i, from);
        }
        let to = self.shallow(p.b);
        let (fk, tk_) = (self.kind(from), self.kind(to));
        // Fast path: identical non-coercing types (primitives, tuples, arrays, params, ADTs, fn ptrs) need no
        // adjustment and no unification.
        if from == to
            && matches!(
                fk,
                tk::INT
                    | tk::UINT
                    | tk::FLOAT
                    | tk::BOOL
                    | tk::CHAR
                    | tk::TUPLE
                    | tk::ARRAY
                    | tk::PARAM
                    | tk::FOREIGN
                    | tk::ADT
                    | tk::FN_PTR
            )
        {
            if self.adj.contains_key(&p.node) {
                self.coerce_to.insert(p.node, p.b);
            }
            return Fire::Done;
        }
        // Fast path: two scalar/tuple/array/param/foreign types always unify directly with no adjustment.
        if matches!(
            fk,
            tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::TUPLE | tk::ARRAY | tk::PARAM | tk::FOREIGN
        ) && matches!(
            tk_,
            tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::TUPLE | tk::ARRAY | tk::PARAM | tk::FOREIGN
        ) {
            if self.adj.contains_key(&p.node) {
                self.coerce_to.insert(p.node, p.b);
            }
            self.unify(from, to);
            return Fire::Done;
        }
        // Fast path: same non-`Pin`, non-`CoerceUnsized` ADT (`Option`, `Result`, `Vec`, `String`, structs, enums).
        if fk == tk::ADT && tk_ == tk::ADT {
            let (ef, et) = (self.ent(from), self.ent(to));
            if ef[1] == et[1] && ef[1] != self.lang.pin && !self.adt_coerces(ef[1]) {
                if self.adj.contains_key(&p.node) {
                    self.coerce_to.insert(p.node, p.b);
                }
                if !self.adt_drops_autos(from, to) {
                    self.unify(from, to);
                }
                return Fire::Done;
            }
        }
        // Fast path: `&T -> &T`, `&mut T -> &mut T`, or `&mut T -> &T` with identical concrete pointee (no infer vars):
        // pure reborrow (`Deref + Borrow`), skipping `coerce_ref_ref`'s checks and redundant `unify(a, a)`.
        if matches!((fk, tk_), (tk::REF, tk::REF) | (tk::REF_MUT, tk::REF | tk::REF_MUT)) {
            let (a, b) = (self.ent(from)[1], self.ent(to)[1]);
            if a == b && self.s.tcx.arg_flags(a) & concorde_ty::consts::tf::HAS_INFER == 0 {
                self.coerce_to.insert(p.node, p.b);
                self.record_reborrow(p.node, tk_ == tk::REF_MUT);
                return Fire::Done;
            }
        }
        self.coerce_to.insert(p.node, p.b);
        // (Off by default: `label_break_value.rs` meets it with a block whose `!` was decided early.)
        if tk_ == tk::NEVER && fk != tk::NEVER {
            // A value where `!` is expected (`fn f() -> ! { 5u8 }`): the drain does not report `!` mismatches, which
            // are coercions the other way (`Infer::fail`).
            self.type_err_off(bi, ek::MISMATCH, p.node, to, from);
        }
        if fk == tk::NEVER {
            let mut cur = p.node;
            for depth in 0..16 {
                if cur == NONE || self.node_kind(cur) != k::E_BLOCK {
                    break;
                }
                if depth > 0 {
                    let bi_c = self.body_of(cur);
                    let b_c = self.bodies[bi_c];
                    let n_c = cur - self.bi[bi_c].base;
                    if b_c.fl(n_c) & (k::F_TRY | k::F_CONST) != 0 || Self::coro_block_flavor(b_c, n_c).is_some() {
                        break;
                    }
                }
                let Some(tail) = self.block_tail_expr(cur) else { break };
                self.never_to.insert(cur, p.b);
                cur = tail;
            }
            if self.is_unresolved_var(to) {
                self.diverging.push((p.b, p.body));
            }
            self.record_adj(p.node, Adj::NeverToAny);
            return Fire::Done;
        }
        if tk_ == tk::INFER {
            return self.coerce_to_unknown(i, from, to);
        }
        // pin_ergonomics: `&mut T` / `&T` to `Pin<&mut T>` / `Pin<&T>` and back, `Pin<&mut T>` to `Pin<&T>` (the same
        // pointer: no adjustment).
        if (fk == tk::ADT || tk_ == tk::ADT)
            && self.lang.pin != NONE
            && self.lang.pin != 0
            && let Some((a, b)) = self.pin_coerce(from, to)
        {
            self.unify(a, b);
            return Fire::Done;
        }
        match (fk, tk_) {
            (tk::REF | tk::REF_MUT, tk::REF | tk::REF_MUT) => self.coerce_ref_ref(i, from, to),
            (tk::REF | tk::REF_MUT, tk::PTR_CONST | tk::PTR_MUT) => self.coerce_ref_ptr(i, from, to),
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
            (tk::FN_DEF, tk::FN_PTR) => {
                let e = self.ent(from);
                let args = self.list(e[2]);
                let ctor = matches!(self.w.kind(e[1]), dk::STRUCT | dk::VARIANT);
                let sig = if ctor { self.ctor_sig(bi, e[1], &args) } else { self.inst_sig(bi, e[1], &args) };
                if let Some((ins, out)) = sig {
                    let head = self.s.tcx.list(self.ent(to)[1])[0];
                    let lid = if ins.len() <= 8 {
                        let mut l = [0u32; 10];
                        l[0] = head;
                        l[1..1 + ins.len()].copy_from_slice(&ins);
                        l[1 + ins.len()] = out;
                        self.s.tcx.intern_list(&l[..ins.len() + 2])
                    } else {
                        let mut l = Vec::with_capacity(ins.len() + 2);
                        l.push(head);
                        l.extend_from_slice(&ins);
                        l.push(out);
                        self.s.tcx.intern_list(&l)
                    };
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

    /// `fire_coerce` with the source still a variable: the source decides when it is known, so the site mostly waits.
    fn coerce_unknown_source(&mut self, i: usize, from: u32) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        // An `if` / `match` / block in an expected position (rule 781) whose type is not decided yet: the site's
        // target is its expected type, which its arms or tail coerce to (rustc checks it with that expectation).
        let to0 = self.shallow(p.b);
        if !self.is_infer(to0) && self.expected_node(p.node) {
            // A call of rule 782 meets the target by this coercion once its own item has given it its type (an
            // unsizing to `Box<dyn Tr>` decides nothing of `Box::new`'s `?T`: `show(Box::new('r'))`); a type that is
            // still the output variable then (`gid(x)`) takes the target, as rustc's expected input (rule 1048).
            let g = self.unparen_g(p.node);
            if matches!(self.node_kind(g), k::E_CALL | k::E_METHOD) {
                let mut k = 0;
                while let Some(j) = self.body_item(p.body, k) {
                    k += 1;
                    let q = self.pend[j];
                    if q.alive && q.node == g && matches!(q.kind, pk::CALL | pk::METHOD) {
                        return Fire::Wait;
                    }
                }
                self.inf.drain_own(&mut self.s.tcx);
                let from = self.shallow(p.a);
                if !self.is_infer(from) {
                    return self.fire_coerce(i);
                }
            }
            self.unify_now(p.a, p.b);
            return self.fire_coerce(i);
        }
        // An argument whose input is a variable no earlier argument and no expected output decides (`c = 0`): rustc
        // checks it against that variable, which its tail or arms then decide (rule 1045). `gapply({ let t =
        // Box::new(x); t }, |v| v)` waited for a type only it gives.
        if p.c == cm::PLAIN && self.is_unresolved_var(to0) && self.expected_node(p.node) && self.is_call_arg(p.node) {
            let n = p.node - self.bi[bi].base;
            self.release_expected(bi, n);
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
                && self.by_body[bi].iter().any(|&j| {
                    let q = &self.pend[j as usize];
                    q.alive && q.node == p.node && matches!(q.kind, pk::METHOD | pk::CALL)
                })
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
        // Target known and not a pointer-like type (or an expected block coercing its tail to a `fn(...)` pointer):
        // nothing but unification can happen on the block node itself.
        if !self.is_infer(to)
            && (matches!(
                self.kind(to),
                tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::TUPLE | tk::ARRAY | tk::SLICE | tk::STR
            ) || (self.kind(to) == tk::FN_PTR
                && p.node != NONE
                && self.tail_coerce.get(p.node as usize).copied().unwrap_or(false)))
        {
            self.unify(p.a, p.b);
            return Fire::Done;
        }
        Fire::Wait
    }

    /// `fire_coerce` with the source known and the target still a variable.
    fn coerce_to_unknown(&mut self, i: usize, from: u32, to: u32) -> Fire {
        let p = self.pend[i];
        let fk = self.kind(from);
        // An arm of an `if` / `match` in an expected position (a borrow's operand, an argument, a field's value, an
        // array element: rules 780, 781) waits in phase 0 for the type the position gives it, when it could unsize
        // (`&mut if c { Box::new(a) } else { Box::new(b) }` against `&mut Box<dyn Tr>`; `f(if c { Box::new(D) } else {
        // Box::new(S) })` against `Box<dyn Debug>`: the first arm decided the `if`'s type and the second was stored as
        // that type). A block's tail does the same (`cm::TAIL`, also for fn items / closures that may reify to an
        // expected `fn(...)` pointer). Fn items and closures meet by their own rule (`coerce_many`).
        // (A pointer to something unsized already, `Box<dyn Tr>`, `&[T]`, `&str`, has nothing left to unsize to: it
        // decides at once. Waiting let a later statement decide the type: `let mut v = vec![if c { b as Box<dyn Tr> }
        // else { .. }].pop().unwrap(); .. v = Box::new(String::new());` made it a `Box<String>`.)
        let unsizes = (matches!(fk, tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT)
            || (fk == tk::ADT && (self.ent(from)[1] == self.lang.boxed || self.adt_coerces(self.ent(from)[1]))))
            && !self.points_to_unsized(from);
        if self.phase == 0
            && (((unsizes || matches!(fk, tk::FN_DEF | tk::CLOSURE))
                && p.c == cm::TAIL
                && self.tail_of_expected_block(p.node))
                || (unsizes && p.c == cm::ARM && self.arm_of_ref_operand(p.node)))
        {
            return Fire::Wait;
        }
        // An argument of a call in an expected position whose input is in the output (rule 782, `cm::ARG_EXPECTED`): it waits for
        // the expected output to decide the input, through phase 0 and the first half of phase 1, unless the site
        // the call meets released it (an unsizing to `Box<dyn ..>` decides nothing of `?T`).
        if (self.phase == 0 || self.pat_hold) && unsizes && p.c == cm::ARG_EXPECTED && self.arg_of_expected_call(p.node)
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
        if pointer_like && (p.c == cm::ARM || (p.c == cm::EXPECT && self.phase >= 1 && self.in_array(p.node))) {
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
        // A site that waits for its target (a closure body, a borrowed tuple element) waits only when the source
        // could coerce to something else: a pointer, a fn item or closure (to a fn pointer), a box.
        // A pinned pointer coerces as its pointer does (`mem::replace(elems, Box::pin([]))` into a
        // `Pin<Box<[T]>>`: futures' `JoinAll::poll`).
        let may_coerce = matches!(fk, tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::FN_DEF | tk::CLOSURE)
            || (fk == tk::ADT && (self.ent(from)[1] == self.lang.boxed || self.ent(from)[1] == self.lang.pin));
        // `cm::DECIDED_EARLIER`: an argument whose target an earlier argument decides (`mem::replace(dest, src)`), or an
        // obligation of the method selects (`fn join<S>(&self, sep: S) where Self: Join<S>`): it also waits through
        // the first half of phase 1, where what phase 1 decides of the expressions before it comes first
        // (`vec!["p", "q"].join(&dash)`: the array's element type is decided there, then `Join<&str>`).
        // `cm::ASSIGN`: an assignment's value (rule 783) waits like `cm::EXPECT`, and through the first half of phase 1 too:
        // rustc checked the statements before it first, so a place whose type an earlier expression decides only
        // in phase 1 (an array element that waited for an expectation: `let mut v = vec![if c { b as Box<dyn Tr> }
        // else { .. }].pop().unwrap(); .. v = Box::new(String::new());`) is not decided by the assigned value.
        if matches!(p.c, cm::EXPECT | cm::DECIDED_EARLIER | cm::ASSIGN)
            && (self.phase == 0 || (matches!(p.c, cm::DECIDED_EARLIER | cm::ASSIGN) && self.pat_hold))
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
        Fire::Done
    }

    /// `fire_coerce` from a reference to a reference.
    fn coerce_ref_ref(&mut self, i: usize, from: u32, to: u32) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        // rustc reborrows: `deref(builtin)` of the reference, then the autoref (`borrow`) of the target's mutability.
        let (a, b) = (self.ent(from)[1], self.ent(to)[1]);
        let m = self.kind(to) == tk::REF_MUT;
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
        // Both pointees unknown (`&mut e.left` coerced to `attr_target: &mut ?E` before `e` and `e.left` are typed, as
        // in `syn::stmt::parsing::stmt_expr`): wait for the pointees so deref/unsize coercion runs instead of unifying
        // `?F = ?E` (`Box<Expr>` with `Expr`) without dereferencing `Box`.
        if self.phase == 0 && sa != sb && self.is_unresolved_var(sa) && self.is_unresolved_var(sb) {
            return Fire::Wait;
        }
        // A constructor argument `&[T; N]` coerced to `&?B` (`Cow::Borrowed(&[])`) waits in phase 0 for an expected
        // pointee (e.g. `[FontVariation]` from an enclosing `Self::List(...)`) so array-to-slice unsizing runs before
        // `?B` locks onto `[?T; 0]`. `release_first_waits` releases it if no expectation arrives.
        if p.c == cm::EXPECT && self.is_infer(sb) && self.phase == 0 && self.kind(sa) == tk::ARRAY {
            return Fire::Wait;
        }
        // A call whose output holds this input's pointee `?T`, in an expected position whose type comes later (rule
        // 782): its output meets the expected type first (`Err(Clone::clone(&*b))` with `b: Box<Box<String>>`
        // against a `String` clones the `String`), so the argument waits while its source only derefs or unsizes to
        // it. (An expected type known when the call fires decided `?T` there, rule 720: `let b: Big = mem::take(&mut
        // n.left)` with `left: Box<Big>`.) Not when the pointee is a pointer to something unsized:
        // `mem::replace(&mut self.0, Box::new(()))` with `self.0: Box<dyn Any + Send>` in std's
        // `RewrapBox::take_box`; its `?T` is the box.
        if matches!(p.c, cm::POINTEE_OUT | cm::POINTEE_SHARED_OUT)
            && self.is_infer(sb)
            && self.phase == 0
            && self.arg_of_expected_call(p.node)
            && (self.is_unresolved_var(sa)
                || self.kind(sa) == tk::ARRAY
                || (self.deref_step(bi, sa).is_some() && !self.points_to_unsized(sa)))
        {
            return Fire::Wait;
        }
        // `&Guard` to `&?T` with a source that derefs, `?T` in another input too: the other argument may
        // decide `?T` (`mem::swap(this, &mut guard)`, `mem::replace(&mut self.borrow_mut(), t)`), and then
        // this is a deref coercion; unifying now would make `?T` the guard. A source pointee not known yet waits
        // too, for it may deref: in `mem::replace(&mut x.ast, Ast::Empty(..))` (regex-syntax's `Ast` drop) the
        // field is typed after the call fires, and unifying made `?T` the field's `Box<Ast>`, so `replace`
        // wrote a 16-byte `Ast` over the 8-byte box.
        if matches!(p.c, cm::SHARED_POINTEE | cm::POINTEE_SHARED_OUT)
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
            self.record_reborrow(p.node, m);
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
            self.record_reborrow(p.node, m);
            self.record_adj(p.node, Adj::Unsize);
            return Fire::Done;
        }
        // `&(dyn Tr + Send)` to `&dyn Tr` (`&S<dyn Tr + Send>` to `&S<dyn Tr>`): the same pointer and vtable,
        // a reborrow.
        if self.drops_autos(sa, sb) || (self.kind(sa) == tk::ADT && self.adt_drops_autos(sa, sb)) {
            self.record_reborrow(p.node, m);
            return Fire::Done;
        }
        let arr_slice = self.kind(sa) == tk::ARRAY && self.kind(sb) == tk::SLICE;
        // A literal's class variable (`&22` as `&dyn Foo`) is never an object type: it unsizes (below), and
        // the object's trait decides it (`unsize_hint`) or the fallback does.
        let lit_to_dyn = self.kind(sb) == tk::DYN && self.is_lit_var(sa);
        // rustc's `coerce_borrowed_pointer` unifies the whole referent at each autoderef step, not its head: `&mut
        // v` with `v: Box<Box<D>>` as `&mut Box<D>` derefs once (rule 1041). A head that matches but a referent that
        // does not fit derefs when a later step fits.
        let top = self.heads_compatible(sa, sb) && (self.fits(sa, sb, 0) || !self.deref_fits(bi, sa, sb));
        if top && !arr_slice && !lit_to_dyn {
            if self.is_infer(sb) || self.is_infer(sa) {
                // The target pointee (or, from phase 1 on, the source's) is decided here: the next sites of
                // this round see it, as rustc checks arguments in order (the drain takes the last pair first:
                // `let mut g = Default::default(); m.fill(&mut g); m.take(&g)` made `g` the `[Id]` of `take`'s
                // `&[Id]`, not `fill`'s `Vec<Id>`; clap's `_do_parse`).
                self.unify_now(a, b);
            } else {
                self.unify(a, b);
            }
            self.record_reborrow(p.node, m);
            return Fire::Done;
        }
        // Unsize: `&[T; N]` to `&[T]`, `&T` to `&dyn Trait`.
        if arr_slice {
            let (ea, eb) = (self.ent(sa)[1], self.ent(sb)[1]);
            self.unify(ea, eb);
            self.record_reborrow(p.node, m);
            self.record_adj(p.node, Adj::Unsize);
            return Fire::Done;
        }
        if self.kind(sb) == tk::DYN {
            self.unsize_hint(bi, sa, sb);
            self.record_reborrow(p.node, m);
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
            // A step that reaches a type not known yet (`&mut g` with `g: ScopeGuard<?T, F>`, its `Target` `?T`): rustc
            // has checked the statement that made the source first, so the coercion waits for it (rule 1049); unifying
            // made `?T` the target's pointee (`[u8]` where `guard(dst.as_bytes_mut(), ..)` gives `&mut [u8]`).
            if self.is_unresolved_var(sn) && (self.phase == 0 || self.pat_hold) {
                return Fire::Wait;
            }
            steps.push(Adj::Deref { overloaded: ov });
            if self.heads_compatible(sn, sb) && (self.fits(sn, sb, 0) || !self.deref_fits(bi, sn, sb)) {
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

    /// Whether a deref step of `t` (one or more, as `coerce_ref_ref` takes them) fits the target pointee `to`, or
    /// reaches an array of `to`'s slice.
    fn deref_fits(&mut self, bi: usize, t: u32, to: u32) -> bool {
        let mut cur = t;
        for _ in 0..64 {
            let Some((n, _)) = self.deref_step(bi, cur) else { return false };
            let sn = self.shallow(n);
            if self.heads_compatible(sn, to) && self.fits(sn, to, 0) {
                return true;
            }
            if self.kind(sn) == tk::ARRAY && self.kind(to) == tk::SLICE {
                return true;
            }
            cur = sn;
        }
        false
    }

    /// `fire_coerce` from a reference to a raw pointer.
    fn coerce_ref_ptr(&mut self, i: usize, from: u32, to: u32) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let fk = self.kind(from);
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
            self.record_reborrow(p.node, fk == tk::REF_MUT);
            self.record_adj(p.node, Adj::Unsize);
        } else if self.kind(sb) == tk::DYN
            && ((self.kind(sa) != tk::DYN && (!self.is_infer(sa) || self.is_lit_var(sa))) || self.is_upcast(sa, sb))
        {
            // `&T` to `*const dyn Tr` (and `&dyn Sub` to `*const dyn Super`): the reference unsizes, then
            // becomes the raw pointer.
            if self.kind(sa) != tk::DYN {
                self.unsize_hint(bi, sa, sb);
            }
            self.record_reborrow(p.node, fk == tk::REF_MUT);
            self.record_adj(p.node, Adj::Unsize);
        } else if self.is_struct_unsize(sa, sb) {
            // `&S<A>` to `*const S<dyn Tr>`.
            self.struct_unsize_unify(bi, sa, sb);
            self.record_reborrow(p.node, fk == tk::REF_MUT);
            self.record_adj(p.node, Adj::Unsize);
        } else {
            self.unify(a, b);
        }
        self.record_adj(p.node, Adj::MutToConst);
        Fire::Done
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
        let (x, y) = (*self.list_ref(ef[2]).first()?, *self.list_ref(et[2]).first()?);
        let (x, y) = (self.shallow(x), self.shallow(y));
        let (ex, ey) = (self.ent(x), self.ent(y));
        if ex[0] != tk::ADT || ey[0] != tk::ADT || ex[1] != ey[1] {
            return None;
        }
        let (px, py) = (*self.list_ref(ex[2]).first()?, *self.list_ref(ey[2]).first()?);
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
        if ef[1] != et[1] || ef[2] == et[2] {
            return false;
        }
        let (a0, b0, n) = {
            let (af, at) = (self.list_ref(ef[2]), self.list_ref(et[2]));
            if af.is_empty() || af.len() != at.len() {
                return false;
            }
            (af[0], at[0], af.len())
        };
        if !self.drops_autos(a0, b0) {
            return false;
        }
        for k in 1..n {
            let (x, y) = (self.list_ref(ef[2])[k], self.list_ref(et[2])[k]);
            self.unify(x, y);
        }
        true
    }

    /// Whether the ADT `def` has a `CoerceUnsized` impl (`Box`, `Rc`, `Pin`, a program's own smart pointer): only such
    /// an ADT coerces by unsizing what it points at. For any other (`ThinBox<?D>` to `ThinBox<dyn Error>`) the
    /// coercion is a unification, which decides the variable.
    fn adt_coerces(&self, def: u32) -> bool {
        match self.lang.coerce_adts.get().and_then(|o| o.as_deref()) {
            Some(defs) => defs.binary_search(&def).is_ok(),
            None => true,
        }
    }

    /// The ADT defs with a `CoerceUnsized` impl (`adt_coerces`), `None` when the trait has no impl table.
    pub(crate) fn coerce_unsized_adts(
        w: &concorde_ty::solve_cpu::World,
        tcx: &concorde_ty::solve_cpu::Tcx,
    ) -> Option<Vec<u32>> {
        let tr = w.lang_def[concorde_ty::solve_cpu::consts::lk::COERCE_UNSIZED as usize - 1];
        let &[a, _, e] = w.tseg.get(tr as usize)?;
        let mut defs: Vec<u32> = (a..e)
            .map(|i| w.impls[w.tent[i as usize][2] as usize].self_ty)
            .filter(|&st| tcx.kind(st) == tk::ADT)
            .map(|st| tcx.ent(st)[1])
            .collect();
        defs.sort_unstable();
        defs.dedup();
        Some(defs)
    }

    /// `Box<T>` to `Box<dyn Trait>` and friends: same ADT, last argument a `dyn`: record an unsize, no unification.
    /// Whether `from: CoerceShared<to>` holds (the unstable `reborrow`).
    fn coerces_shared(&mut self, bi: usize, from: u32, to: u32) -> bool {
        let tr = if self.lang.coerce_shared != 0 {
            self.lang.coerce_shared
        } else {
            self.f.lookup("core::marker::CoerceShared")
        };
        tr != u32::MAX && self.solve_trait(bi, tr, &[from, to], false) == Status::Ok
    }

    fn is_unsize_adt(&mut self, from: u32, to: u32) -> bool {
        let (ef, et) = (self.ent(from), self.ent(to));
        if ef[0] != tk::ADT || et[0] != tk::ADT || ef[1] != et[1] || !self.adt_coerces(ef[1]) {
            return false;
        }
        match (self.list_ref(ef[2]).first().copied(), self.list_ref(et[2]).first().copied()) {
            (Some(x), Some(y)) => {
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
        match (self.list_ref(ef[2]).first().copied(), self.list_ref(et[2]).first().copied()) {
            (Some(x), Some(y)) => {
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
        match (self.list_ref(ef[2]).first().copied(), self.list_ref(et[2]).first().copied()) {
            (Some(x), Some(y)) => {
                let (sx, sy) = (self.shallow(x), self.shallow(y));
                self.kind(sx) == tk::ARRAY && self.kind(sy) == tk::SLICE
            }
            _ => false,
        }
    }

    /// Input types and output of a tuple-struct / tuple-variant constructor with `args` (the ADT's arguments).
    pub fn ctor_sig(&mut self, bi: usize, d: u32, args: &[u32]) -> Option<(crate::sig::SigIns, u32)> {
        let adt = self.adt_of(d);
        let facts = self.f;
        let fields: &[u32] = facts.fields.get(&d).map_or(&[], Vec::as_slice);
        let ins = if fields.len() <= 8 {
            let mut buf = [0u32; 8];
            for (j, &f) in fields.iter().enumerate() {
                let raw = self.w.ty_of[f as usize];
                let t = if args.is_empty() || self.s.tcx.arg_flags(raw) & concorde_ty::consts::tf::HAS_PARAM == 0 {
                    raw
                } else {
                    self.s.tcx.subst(raw, args)
                };
                buf[j] = self.norm_aliases(bi, t);
            }
            crate::sig::SigIns::Inline(buf, fields.len() as u8)
        } else {
            let mut v = Vec::with_capacity(fields.len());
            for &f in fields {
                let raw = self.w.ty_of[f as usize];
                let t = if args.is_empty() || self.s.tcx.arg_flags(raw) & concorde_ty::consts::tf::HAS_PARAM == 0 {
                    raw
                } else {
                    self.s.tcx.subst(raw, args)
                };
                v.push(self.norm_aliases(bi, t));
            }
            crate::sig::SigIns::Heap(v)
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
        let mut concrete = true;
        let ra: &[u32] = if n_args <= 8 {
            for j in 0..n_args {
                let t = self.list_ref(e[2])[j];
                let r = if t == concorde_ty::consts::UNSET || t == NONE {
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
            let args = self.list(e[2]);
            ra_heap = self.resolved(&args);
            concrete = ra_heap.iter().all(|&r| {
                r != concorde_ty::consts::UNSET
                    && r != NONE
                    && self.s.tcx.arg_flags(r) & concorde_ty::consts::tf::HAS_INFER == 0
            });
            &ra_heap
        };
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
        if self.pend[i].seen == fp {
            return Fire::Wait;
        }
        let res = self.solve_proj_resolved(bi, e[1], ra);
        match res {
            Ok(term) => {
                // Projections inside the term are normalized in turn (`Zip<A, B>::Item` is `(A::Item, B::Item)`); a
                // rigid one (the alias itself) is the answer.
                // The same item on other arguments is no answer yet (`<Filter<I, P> as Iterator>::Item` is `<I as
                // Iterator>::Item`, which an item bound may normalize: gimli's `RegisterRuleMap::from_iter`).
                let rigid = self.kind(term) == tk::ALIAS_PROJ && self.ent(term)[1] == e[1] && {
                    let tl = self.ent(term)[2];
                    let tn = self.list_ref(tl).len();
                    tn == ra.len() && (0..tn).all(|j| {
                        let a = self.list_ref(tl)[j];
                        let ar = if a == concorde_ty::consts::UNSET
                            || a == NONE
                            || self.s.tcx.arg_flags(a) & concorde_ty::consts::tf::HAS_INFER == 0
                        {
                            a
                        } else {
                            self.resolve(a)
                        };
                        ar == ra[j]
                    })
                };
                if let Some(k) = pkey {
                    self.proj_cache.insert(k, (term, rigid));
                }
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
        let first_op = b.first_kid(n).unwrap();
        let mut x = first_op;
        loop {
            match b.kind[x as usize] {
                k::E_PAREN => x = b.first_kid(x).unwrap(),
                k::E_UNARY if matches!(b.fl(x) & 3, k::U_NEG | k::U_NOT) => x = b.first_kid(x).unwrap(),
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
            let from = self.shallow(self.ty[(base + first_op) as usize]);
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
                    && self.by_body[bi].iter().any(|&j| {
                        let q = &self.pend[j as usize];
                        q.alive && q.node == base + x && q.kind == pk::CAST
                    })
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
        // `test as fn(i32)` with `fn test<T>(t: T)`: the cast reifies, so the item's signature is the pointer's; and
        // the pointer's holes are the item's (`field_i as fn(_) -> _`, `Self::method as extern "C" fn(_, _, _) -> _`).
        if self.kind(target) == tk::FN_PTR {
            let op = base + first_op;
            let from = self.shallow(self.ty[op as usize]);
            // Wait when the operand's type is still unresolved (e.g. type-relative `Self::method` pending
            // `pk::PATHREL`) so reification / closure coercion runs once it resolves instead of leaving `_` holes.
            if self.is_unresolved_var(from) && self.phase < 2 {
                return Fire::Wait;
            }
            if self.kind(from) == tk::CLOSURE && !self.coerce_to.contains_key(&op) {
                self.coerce_site(bi, op, from, target);
                return Fire::Done;
            }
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
            let from = self.shallow(self.ty[(base + first_op) as usize]);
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
            let from = self.shallow(self.ty[(base + first_op) as usize]);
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
        let op = self.bodies[bi].first_kid(n).unwrap();
        let ot = self.ty[(base + op) as usize];
        let Some(h) = self.head(ot) else { return Fire::Wait };
        let e = self.ent(h);
        if e[0] != tk::ADT || (e[1] != self.lang.option && e[1] != self.lang.result) {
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
            return Fire::Done;
        }
        let (arg0, arg1) = {
            let args = self.list_ref(e[2]);
            (args[0], args.get(1).copied().unwrap_or(0))
        };
        let t = self.ty[p.node as usize];
        self.unify(t, arg0);
        // The target (a closure's return type) not known yet: its error type meets the operand's once it is, as
        // rustc's `FromResidual` obligation waits for it (winnow's `dispatch!` closure: `peek(any).parse_next(i)?`
        // with the closure's `Result<_, ErrMode<ContextError>>` from its match arms; rule 701).
        if e[1] == self.lang.result && self.phase == 0 && self.has_vars(arg1) {
            let ret = self.try_target_of(bi, n);
            if self.is_unresolved_var(ret) {
                return Fire::Wait;
            }
        }
        // rustc's `?` is a `match` whose `Break` arm returns: its type is a diverging variable, so an output nothing
        // else decides (`Err(())?;`) falls back to `()`.
        if self.is_unresolved_var(arg0) {
            self.diverging.push((arg0, bi as u32));
        }
        if e[1] == self.lang.result {
            let ret = self.try_target_of(bi, n);
            let r = self.shallow(ret);
            let re = self.ent(r);
            if re[0] == tk::ADT && re[1] == self.lang.result {
                let ra1 = self.list_ref(re[2])[1];
                let ev = self.shallow(ra1);
                if self.is_infer(ev) {
                    self.unify(ev, arg1);
                } else if self.has_vars(arg1) {
                    // Wait through phase 0 before emitting `F: From<?E>`: if an operand's own bounds (e.g.
                    // `F: FnMut(..) -> Result<T, E>` in gimli's `DwarfPackage::load`) bind `?E = E`, emitting
                    // `E: From<?E>` prematurely hits a `where E: From<Error>` param-env clause and binds `?E = Error`.
                    if self.phase == 0 {
                        return Fire::Wait;
                    }
                    // The operand's error type (or a wrapper like `WithSpan<?E2>` in naga's `validate_call`) still
                    // holds inference variables while the function's is known: `?` converts through `F: From<E>`
                    // (rustc's `FromResidual` impl for `Result`), whose selection decides `E` when one impl applies
                    // (serde's `missing_field(..)?` in a derived `visit_map`: `E` is `__A::Error` through `impl<T>
                    // From<T> for T`).
                    let from = self.lang.from;
                    if from != u32::MAX {
                        let l = self.s.tcx.intern_list(&[ev, arg1]);
                        self.push(pk::OBLIG, bi, NONE, from, l, 0);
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

#[cfg(test)]
mod tests {
    use crate::ast::{Body, NONE, k};
    use crate::cx::{Chk, Lang};
    use crate::exec::Verdict;
    use crate::facts::Facts;
    use concorde_resolve::consts::{dk, res};
    use concorde_ty::consts::{fnh, tf, tk, ty};
    use concorde_ty::interner::TyView;
    use concorde_ty::solve_cpu::world::{DefInfo, ImplRec, NS_VALUE};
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

    /// Regression for `objc2::declare_class!` (`winit::platform_impl::macos::app_state::ApplicationDelegate`):
    /// `Self::method as extern "C" fn(_, _, _) -> _` must wait in `fire_cast` while `Self::method` is still pending
    /// `pk::PATHREL` (`tk::INFER`), then unify all 4 `_` holes once `Self::method` resolves to `tk::FN_DEF`.
    #[test]
    fn pathrel_method_cast_to_fn_ptr_with_infer_holes() {
        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        let u8_ty = ty::UINT0;
        let u16_ty = ty::UINT0 + 1;
        let u32_ty = ty::UINT0 + 2;
        let app_ty = tcx.mk(tk::ADT, 1, empty);
        let c_hdr = 1 << fnh::ABI_SHIFT;
        let method_list = tcx.intern_list(&[c_hdr, u8_ty, u16_ty, u32_ty, ty::BOOL]);
        let method_ty = tcx.mk(tk::FN_PTR, method_list, 0);
        let reg_list = tcx.intern_list(&[0, ty::UNIT]);
        let reg_ty = tcx.mk(tk::FN_PTR, reg_list, 0);
        tcx.freeze();

        // Defs: 0=mod, 1=struct App, 2=impl App, 3=fn App::handler(u8, u16, u32) -> bool, 4=fn App::register()
        let n_defs = 5usize;
        let sym_handler = 0u32;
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
        w.defs[1] = DefInfo { kind: dk::STRUCT, parent: 0, name: 0, node: 0 };
        w.defs[2] = DefInfo { kind: dk::IMPL, parent: 0, name: 0, node: 0 };
        w.ty_of[2] = app_ty;
        w.defs[3] = DefInfo { kind: dk::ASSOC_FN, parent: 2, name: sym_handler, node: 0 };
        w.ty_of[3] = method_ty;
        w.defs[4] = DefInfo { kind: dk::ASSOC_FN, parent: 2, name: 1, node: 0 };
        w.ty_of[4] = reg_ty;

        let simp = simp_of(&tcx, app_ty);
        w.impls.push(ImplRec {
            def: 2,
            trait_def: NONE,
            self_ty: app_ty,
            flags: 0,
            simp,
            tref: 0,
            node: 0,
            reservation: false,
        });
        w.assoc.insert((2, NS_VALUE | sym_handler), 3);

        let mut f = Facts {
            syms: vec!["handler".into(), "register".into()],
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
        f.inherent.insert(simp, vec![0]);
        f.parents[2] = 0;
        f.parents[3] = 2;
        f.parents[4] = 2;

        // Build AST for `fn register() { Self::handler as extern "C" fn(_, _, _) -> _; }`.
        let mut b = Body { def: 4, ..Default::default() };
        let push = |b: &mut Body, kind, flags, payload, parent| b.push(kind, flags, payload, parent, [0, 0]);
        let close = |b: &mut Body, n: u32| b.size[n as usize] = b.len() as u32 - n;

        let fn_n = push(&mut b, k::FN, 0, 1, NONE);
        let params_n = push(&mut b, k::PARAMS, 0, 0, fn_n);
        close(&mut b, params_n);
        let blk = push(&mut b, k::E_BLOCK, 0, 0, fn_n);
        let stmt = push(&mut b, k::STMT_SEMI, 0, 0, blk);
        let cast_n = push(&mut b, k::E_CAST, 0, 0, stmt);
        let self_handler = push(&mut b, k::E_PATH, 0, 0, cast_n);
        b.res[self_handler as usize] = res::make(res::SELF_TY_ALIAS, 2);
        b.rest[self_handler as usize] = 1;
        let seg_handler = push(&mut b, k::PATH_SEG, 0, sym_handler, self_handler);
        close(&mut b, seg_handler);
        close(&mut b, self_handler);
        let fn_ptr_ty = push(&mut b, k::TY_FN, k::F_EXTERN | k::F_HAS_RET, NONE, cast_n);
        for _ in 0..4 {
            let hole = push(&mut b, k::TY_INFER, 0, 0, fn_ptr_ty);
            close(&mut b, hole);
        }
        close(&mut b, fn_ptr_ty);
        close(&mut b, cast_n);
        close(&mut b, stmt);
        close(&mut b, blk);
        close(&mut b, fn_n);

        let lang = Lang::new(&f);
        let solver = Solver::new(&w, tcx);
        let mut chk = Chk::new(&f, &w, solver, &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        let cast_ty = typed[0].ty[cast_n as usize];
        assert_eq!(cast_ty, method_ty, "cast must resolve all 4 `_` holes to extern \"C\" fn(u8, u16, u32) -> bool");
        assert_eq!(chk.s.tcx.flags(cast_ty) & tf::HAS_INFER, 0);
    }

    /// Regression for `naga::valid::function::validate_call`:
    /// `Result<i32, Wrap<?E>>?` inside `fn() -> Result<i32, Wrap<u32>>` must emit `Wrap<u32>: From<Wrap<?E>>`
    /// even though `Wrap<?E>` is an ADT containing an inference variable rather than a bare `tk::INFER`.
    #[test]
    fn try_result_with_wrapped_infer_err_emits_from_oblig() {
        let mut tcx = base_tcx();
        let i32_ty = ty::INT0 + 2;
        let u32_ty = ty::UINT0 + 2;
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let wrap_p0_args = tcx.intern_list(&[p0]);
        let wrap_p0 = tcx.mk(tk::ADT, 2, wrap_p0_args);
        let wrap_u32_args = tcx.intern_list(&[u32_ty]);
        let wrap_u32 = tcx.mk(tk::ADT, 2, wrap_u32_args);
        let res_p0_args = tcx.intern_list(&[i32_ty, wrap_p0]);
        let res_p0 = tcx.mk(tk::ADT, 1, res_p0_args);
        let res_u32_args = tcx.intern_list(&[i32_ty, wrap_u32]);
        let res_u32 = tcx.mk(tk::ADT, 1, res_u32_args);
        let from_tref = tcx.intern_list(&[p0, p0]);
        let make_list = tcx.intern_list(&[0, res_p0]);
        let make_sig = tcx.mk(tk::FN_PTR, make_list, 0);
        let test_list = tcx.intern_list(&[0, res_u32]);
        let test_sig = tcx.mk(tk::FN_PTR, test_list, 0);
        tcx.freeze();

        // Defs: 0=mod, 1=enum Result<T, E>, 2=struct Wrap<E>, 3=trait From<T>, 4=impl<T> From<T> for T,
        //       5=fn make<E>() -> Result<i32, Wrap<E>>, 6=fn test() -> Result<i32, Wrap<u32>>,
        //       7=variant Result::Ok, 8=field Ok.0 (Param(0))
        let n_defs = 9usize;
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
        w.defs[1] = DefInfo { kind: dk::ENUM, parent: 0, name: 0, node: 0 };
        w.gen_total[1] = 2;
        w.gen_own[1] = 2;
        w.defs[2] = DefInfo { kind: dk::STRUCT, parent: 0, name: 0, node: 0 };
        w.gen_total[2] = 1;
        w.gen_own[2] = 1;
        w.defs[3] = DefInfo { kind: dk::TRAIT, parent: 0, name: 0, node: 0 };
        w.gen_total[3] = 2;
        w.defs[4] = DefInfo { kind: dk::IMPL, parent: 0, name: 0, node: 0 };
        w.gen_total[4] = 1;
        w.gen_own[4] = 1;
        w.impl_trait[4] = 3;
        w.ty_of[4] = p0;
        w.defs[5] = DefInfo { kind: dk::FN, parent: 0, name: 0, node: 0 };
        w.gen_total[5] = 1;
        w.gen_own[5] = 1;
        w.ty_of[5] = make_sig;
        w.defs[6] = DefInfo { kind: dk::FN, parent: 0, name: 0, node: 0 };
        w.ty_of[6] = test_sig;
        w.defs[7] = DefInfo { kind: dk::VARIANT, parent: 1, name: 0, node: 0 };
        w.gen_total[7] = 2;
        w.defs[8] = DefInfo { kind: dk::FIELD, parent: 7, name: 0, node: 0 };
        w.ty_of[8] = p0;

        let simp_blanket = simp_of(&tcx, p0);
        w.impls.push(ImplRec {
            def: 4,
            trait_def: 3,
            self_ty: p0,
            flags: 0,
            simp: simp_blanket,
            tref: from_tref,
            node: 0,
            reservation: false,
        });
        w.tent = vec![[3, simp_blanket, 0]];
        w.tseg[3] = [0, 0, 1];

        let mut f = Facts {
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
        f.ctor[7] = 1;
        f.fields.insert(7, vec![8]);

        // Build AST for `fn test() -> Result<i32, Wrap<u32>> { Ok(make()?) }`.
        let mut b = Body { def: 6, ..Default::default() };
        let push = |b: &mut Body, kind, flags, payload, parent| b.push(kind, flags, payload, parent, [0, 0]);
        let close = |b: &mut Body, n: u32| b.size[n as usize] = b.len() as u32 - n;

        let fn_n = push(&mut b, k::FN, 0, 0, NONE);
        let params_n = push(&mut b, k::PARAMS, 0, 0, fn_n);
        close(&mut b, params_n);
        let blk = push(&mut b, k::E_BLOCK, 0, 0, fn_n);
        let stmt = push(&mut b, k::STMT_EXPR, 0, 0, blk);
        let ok_call = push(&mut b, k::E_CALL, 0, 0, stmt);
        let ok_path = push(&mut b, k::E_PATH, 0, 0, ok_call);
        b.res[ok_path as usize] = res::make(res::DEF, 7);
        close(&mut b, ok_path);
        let try_n = push(&mut b, k::E_TRY, 0, 0, ok_call);
        let make_call = push(&mut b, k::E_CALL, 0, 0, try_n);
        let make_path = push(&mut b, k::E_PATH, 0, 0, make_call);
        b.res[make_path as usize] = res::make(res::DEF, 5);
        close(&mut b, make_path);
        close(&mut b, make_call);
        close(&mut b, try_n);
        close(&mut b, ok_call);
        close(&mut b, stmt);
        close(&mut b, blk);
        close(&mut b, fn_n);

        let mut lang = Lang::new(&f);
        lang.result = 1;
        lang.from = 3;
        let solver = Solver::new(&w, tcx);
        let mut chk = Chk::new(&f, &w, solver, &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        assert_eq!(
            typed[0].ty[make_call as usize], res_u32,
            "`make()?` must bind `?E = u32` inside `Wrap<?E>` via `From`"
        );
    }

    /// Regressions for `alloc::vec::in_place_collect::{impl#1}::from_iter` (fn-item reification through `const { if .. }`)
    /// and `core::char::methods::encode_utf16_raw` (nested diverging tail `E_BLOCK` propagating `never_to`).
    #[test]
    fn const_block_if_reifies_fn_items_and_nested_never_block_propagates() {
        use crate::ast::lit;
        use crate::cx::Adj;

        let mut tcx = base_tcx();
        let fn_list = tcx.intern_list(&[0, ty::UNIT]);
        let fn_ptr = tcx.mk(tk::FN_PTR, fn_list, 0);
        let div_list = tcx.intern_list(&[0, ty::NEVER]);
        let div_sig = tcx.mk(tk::FN_PTR, div_list, 0);
        let test_list = tcx.intern_list(&[0, fn_ptr]);
        let test_sig = tcx.mk(tk::FN_PTR, test_list, 0);
        tcx.freeze();

        // Defs: 0=mod, 1=fn f1(), 2=fn f2(), 3=fn diverge() -> !, 4=fn test() -> fn()
        let n_defs = 5usize;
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
            ..Default::default()
        };
        w.defs[0] = DefInfo { kind: dk::MOD, parent: NONE, name: 0, node: 0 };
        for d in 1..=4 {
            w.defs[d] = DefInfo { kind: dk::FN, parent: 0, name: 0, node: 0 };
        }
        w.ty_of[1] = fn_ptr;
        w.ty_of[2] = fn_ptr;
        w.ty_of[3] = div_sig;
        w.ty_of[4] = test_sig;

        let f = Facts {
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

        // `fn test() -> fn() { if true {} else { { diverge() } }; const { if true { f1 } else { f2 } } }`
        let mut b = Body { def: 4, ..Default::default() };
        let push = |b: &mut Body, kind, flags, payload, parent| b.push(kind, flags, payload, parent, [0, 0]);
        let close = |b: &mut Body, n: u32| b.size[n as usize] = b.len() as u32 - n;

        let fn_n = push(&mut b, k::FN, 0, 0, NONE);
        let params_n = push(&mut b, k::PARAMS, 0, 0, fn_n);
        close(&mut b, params_n);
        let body_blk = push(&mut b, k::E_BLOCK, 0, 0, fn_n);

        // Statement 1: `if true {} else { { diverge() } };`
        let s1 = push(&mut b, k::STMT_SEMI, 0, 0, body_blk);
        let if_div = push(&mut b, k::E_IF, k::F_HAS_ELSE, 0, s1);
        let c1 = push(&mut b, k::E_LIT, 0, 0, if_div);
        b.lit[c1 as usize] = lit::BOOL;
        close(&mut b, c1);
        let unit_arm = push(&mut b, k::E_BLOCK, 0, 0, if_div);
        close(&mut b, unit_arm);
        let outer_div = push(&mut b, k::E_BLOCK, 0, 0, if_div);
        let outer_div_st = push(&mut b, k::STMT_EXPR, 0, 0, outer_div);
        let inner_div = push(&mut b, k::E_BLOCK, 0, 0, outer_div_st);
        let inner_div_st = push(&mut b, k::STMT_EXPR, 0, 0, inner_div);
        let div_call = push(&mut b, k::E_CALL, 0, 0, inner_div_st);
        let div_path = push(&mut b, k::E_PATH, 0, 0, div_call);
        b.res[div_path as usize] = res::make(res::DEF, 3);
        close(&mut b, div_path);
        close(&mut b, div_call);
        close(&mut b, inner_div_st);
        close(&mut b, inner_div);
        close(&mut b, outer_div_st);
        close(&mut b, outer_div);
        close(&mut b, if_div);
        close(&mut b, s1);

        // Tail: `const { if true { f1 } else { f2 } }`
        let tail_st = push(&mut b, k::STMT_EXPR, 0, 0, body_blk);
        let const_blk = push(&mut b, k::E_BLOCK, k::F_CONST, 0, tail_st);
        let const_st = push(&mut b, k::STMT_EXPR, 0, 0, const_blk);
        let if_fn = push(&mut b, k::E_IF, k::F_HAS_ELSE, 0, const_st);
        let c2 = push(&mut b, k::E_LIT, 0, 0, if_fn);
        b.lit[c2 as usize] = lit::BOOL;
        close(&mut b, c2);
        let arm1 = push(&mut b, k::E_BLOCK, 0, 0, if_fn);
        let arm1_st = push(&mut b, k::STMT_EXPR, 0, 0, arm1);
        let f1_path = push(&mut b, k::E_PATH, 0, 0, arm1_st);
        b.res[f1_path as usize] = res::make(res::DEF, 1);
        close(&mut b, f1_path);
        close(&mut b, arm1_st);
        close(&mut b, arm1);
        let arm2 = push(&mut b, k::E_BLOCK, 0, 0, if_fn);
        let arm2_st = push(&mut b, k::STMT_EXPR, 0, 0, arm2);
        let f2_path = push(&mut b, k::E_PATH, 0, 0, arm2_st);
        b.res[f2_path as usize] = res::make(res::DEF, 2);
        close(&mut b, f2_path);
        close(&mut b, arm2_st);
        close(&mut b, arm2);
        close(&mut b, if_fn);
        close(&mut b, const_st);
        close(&mut b, const_blk);
        close(&mut b, tail_st);
        close(&mut b, body_blk);
        close(&mut b, fn_n);

        let lang = Lang::new(&f);
        let solver = Solver::new(&w, tcx);
        let mut chk = Chk::new(&f, &w, solver, &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        assert_eq!(typed[0].ty[arm1 as usize], fn_ptr, "arm1 block must have fn() type");
        assert_eq!(typed[0].ty[arm2 as usize], fn_ptr, "arm2 block must have fn() type");
        assert_eq!(typed[0].adj.get(&f1_path), Some(&vec![Adj::Reify]));
        assert_eq!(typed[0].adj.get(&f2_path), Some(&vec![Adj::Reify]));
        assert_eq!(typed[0].ty[outer_div as usize], ty::UNIT, "outer diverging arm block must coerce to ()");
        assert_eq!(typed[0].ty[inner_div as usize], ty::UNIT, "nested diverging tail block must coerce to ()");
        assert_eq!(typed[0].ty[div_call as usize], ty::NEVER, "leaf diverging call must remain !");
    }

    /// Regression for `std::sys::platform_version::darwin::{parse_version_from_plist, string_version_key}`:
    /// passing a non-mutating closure to `struct Deferred<F: FnMut()>(F)` must register `F: FnMut()` so
    /// closure kind inference produces `FnMut` (1), matching rustc.
    #[test]
    fn tuple_struct_ctor_fn_mut_bound_infers_closure_kind_fn_mut() {
        use concorde_ty::consts::pk as ppk;
        use concorde_ty::solve_cpu::consts::{LANG, lk};
        use concorde_ty::solve_cpu::world::{LangDefs, Pred};

        let mut tcx = base_tcx();
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let fn_mut_args = tcx.intern_list(&[p0, ty::UNIT]);
        let test_list = tcx.intern_list(&[0, ty::UNIT]);
        let test_sig = tcx.mk(tk::FN_PTR, test_list, 0);
        tcx.freeze();

        // Defs: 0=mod, 1=struct Deferred<F: FnMut()>(F), 2=field 0: F, 3=trait FnMut<Args>, 4=fn test()
        let n_defs = 5usize;
        let mut w = World {
            defs: vec![DefInfo::default(); n_defs],
            gen_total: vec![0; n_defs],
            gen_own: vec![0; n_defs],
            ty_of: vec![0; n_defs],
            lang: vec![0; n_defs],
            dflags: vec![0; n_defs],
            pred_first: vec![0; n_defs],
            pred_count: vec![0; n_defs],
            preds: vec![Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: fn_mut_args, b: 3 }],
            impl_trait: vec![NONE; n_defs],
            tseg: vec![[0, NONE, 0]; n_defs],
            lang_def: LangDefs([NONE; LANG.len()]),
            ..Default::default()
        };
        w.defs[0] = DefInfo { kind: dk::MOD, parent: NONE, name: 0, node: 0 };
        w.defs[1] = DefInfo { kind: dk::STRUCT, parent: 0, name: 0, node: 0 };
        w.gen_total[1] = 1;
        w.gen_own[1] = 1;
        w.pred_first[1] = 0;
        w.pred_count[1] = 1;
        w.defs[2] = DefInfo { kind: dk::FIELD, parent: 1, name: 0, node: 0 };
        w.ty_of[2] = p0;
        w.defs[3] = DefInfo { kind: dk::TRAIT, parent: 0, name: 0, node: 0 };
        w.gen_total[3] = 2;
        w.lang[3] = lk::FN_MUT as u8;
        w.lang_def[lk::FN_MUT as usize - 1] = 3;
        w.defs[4] = DefInfo { kind: dk::FN, parent: 0, name: 0, node: 0 };
        w.ty_of[4] = test_sig;

        let mut f = Facts {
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
        for name in ["m", "Deferred", "0", "FnMut", "test"] {
            f.paths.push_child(NONE, name);
        }
        f.ctor[1] = 1;
        f.fields.insert(1, vec![2]);

        let mut b = Body { def: 4, ..Default::default() };
        let push = |b: &mut Body, kind, flags, payload, parent| b.push(kind, flags, payload, parent, [0, 0]);
        let close = |b: &mut Body, n: u32| b.size[n as usize] = b.len() as u32 - n;

        let fn_n = push(&mut b, k::FN, 0, 0, NONE);
        let params_n = push(&mut b, k::PARAMS, 0, 0, fn_n);
        close(&mut b, params_n);
        let blk = push(&mut b, k::E_BLOCK, 0, 0, fn_n);
        let stmt = push(&mut b, k::STMT_SEMI, 0, 0, blk);
        let call = push(&mut b, k::E_CALL, 0, 0, stmt);
        let path = push(&mut b, k::E_PATH, 0, 0, call);
        b.res[path as usize] = res::make(res::DEF, 1);
        close(&mut b, path);
        let cl = push(&mut b, k::E_CLOSURE, 0, 0, call);
        let cl_body = push(&mut b, k::E_TUPLE, 0, 0, cl);
        close(&mut b, cl_body);
        close(&mut b, cl);
        close(&mut b, call);
        close(&mut b, stmt);
        close(&mut b, blk);
        close(&mut b, fn_n);

        let mut lang = Lang::new(&f);
        lang.fn_mut = 3;
        let solver = Solver::new(&w, tcx);
        let mut chk = Chk::new(&f, &w, solver, &lang, vec![&b]);
        chk.run();
        assert_eq!(chk.cl_info.get(&cl).map(|i| i.kind), Some(1), "Deferred<F: FnMut()>(|| ()) must infer FnMut");
        let (_, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
    }

    #[test]
    fn reborrow_fast_path_and_per_body_deref_proj_caches() {
        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        let u32_ty = ty::UINT0 + 2;
        let ref_str = tcx.mk(tk::REF, ty::STR, 0);
        let ref_mut_u32 = tcx.mk(tk::REF_MUT, u32_ty, 0);
        let ref_u32 = tcx.mk(tk::REF, u32_ty, 0);
        let s_adt = tcx.mk(tk::ADT, 1, empty);
        let fn_sig = {
            let l = tcx.intern_list(&[0, ty::UNIT]);
            tcx.mk(tk::FN_PTR, l, 0)
        };
        tcx.freeze();

        // Defs: 0=mod, 1=struct S, 2=fn f0(), 3=fn f1(), 4=assoc type Target
        let n_defs = 5usize;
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
            lang_def: concorde_ty::solve_cpu::world::LangDefs([NONE; concorde_ty::solve_cpu::consts::LANG.len()]),
            ..Default::default()
        };
        w.defs[0] = DefInfo { kind: dk::MOD, parent: NONE, name: 0, node: 0 };
        w.defs[1] = DefInfo { kind: dk::STRUCT, parent: 0, name: 0, node: 0 };
        w.defs[2] = DefInfo { kind: dk::FN, parent: 0, name: 0, node: 0 };
        w.defs[3] = DefInfo { kind: dk::FN, parent: 0, name: 0, node: 0 };
        w.defs[4] = DefInfo { kind: dk::ASSOC_TY, parent: 0, name: 0, node: 0 };
        w.ty_of[2] = fn_sig;
        w.ty_of[3] = fn_sig;

        let f = Facts {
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
        let mut lang = Lang::new(&f);
        lang.deref_target = 4;

        let make_body = |def: u32| {
            let mut b = Body { def, ..Default::default() };
            let n0 = b.push(k::E_TUPLE, 0, 0, NONE, [0, 0]);
            b.size[n0 as usize] = 1;
            let n1 = b.push(k::E_TUPLE, 0, 0, NONE, [0, 0]);
            b.size[n1 as usize] = 1;
            let n2 = b.push(k::E_TUPLE, 0, 0, NONE, [0, 0]);
            b.size[n2 as usize] = 1;
            b
        };
        let b0 = make_body(2);
        let b1 = make_body(3);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b0, &b1]);

        // Concrete same-pointee `&T -> &T`, `&mut T -> &mut T`, `&mut T -> &T` fast path records reborrow + coerce_to.
        chk.push(crate::cx::pk::COERCE, 0, 0, ref_str, ref_str, crate::cx::cm::PLAIN);
        chk.push(crate::cx::pk::COERCE, 0, 1, ref_mut_u32, ref_mut_u32, crate::cx::cm::PLAIN);
        chk.push(crate::cx::pk::COERCE, 0, 2, ref_mut_u32, ref_u32, crate::cx::cm::PLAIN);
        assert_eq!(chk.fire_coerce(0), crate::fire::Fire::Done);
        assert_eq!(chk.fire_coerce(1), crate::fire::Fire::Done);
        assert_eq!(chk.fire_coerce(2), crate::fire::Fire::Done);
        assert_eq!(
            chk.adj.get(&0).map(Vec::as_slice),
            Some(&[crate::cx::Adj::Deref { overloaded: false }, crate::cx::Adj::Borrow { mutable: false }][..])
        );
        assert_eq!(
            chk.adj.get(&1).map(Vec::as_slice),
            Some(&[crate::cx::Adj::Deref { overloaded: false }, crate::cx::Adj::Borrow { mutable: true }][..])
        );
        assert_eq!(
            chk.adj.get(&2).map(Vec::as_slice),
            Some(&[crate::cx::Adj::Deref { overloaded: false }, crate::cx::Adj::Borrow { mutable: false }][..])
        );
        assert_eq!(chk.coerce_to.get(&0).copied(), Some(ref_str));
        assert_eq!(chk.coerce_to.get(&1).copied(), Some(ref_mut_u32));
        assert_eq!(chk.coerce_to.get(&2).copied(), Some(ref_u32));

        // Per-body `deref_cache`: first call invokes solver, second call in body 0 hits cache (0 solver calls),
        // while body 1 misses (strictly per-body isolation!).
        let c0 = chk.stats.solver_calls;
        assert_eq!(chk.deref_step(0, s_adt), None);
        let c1 = chk.stats.solver_calls;
        assert!(c1 > c0);
        assert_eq!(chk.deref_step(0, s_adt), None);
        assert_eq!(chk.stats.solver_calls, c1);
        assert_eq!(chk.deref_step(1, s_adt), None);
        assert!(chk.stats.solver_calls > c1);

        // Per-body `proj_cache`: cached concrete projection serves `fire_proj` with 0 solver calls.
        let alias = chk.s.tcx.alias(4, &[s_adt]);
        let v_out = chk.fresh();
        let pk = chk.oblig_ok_key(0, 4, &[s_adt], chk.ent(alias)[2]).unwrap();
        chk.proj_cache.insert(pk, (u32_ty, false));
        let idx = chk.pend.len();
        chk.push(crate::cx::pk::PROJ, 0, NONE, alias, v_out, 0);
        let calls_before = chk.stats.solver_calls;
        assert_eq!(chk.fire_proj(idx), crate::fire::Fire::Done);
        assert_eq!(chk.stats.solver_calls, calls_before);
        chk.inf.drain(&mut chk.s.tcx);
        assert_eq!(chk.resolve(v_out), u32_ty);
    }
}
