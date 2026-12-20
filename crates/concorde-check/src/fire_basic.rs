//! Coercion sites, projections, obligations, casts, `?`.

use crate::ast::{NONE, k, lit};
use crate::cx::{Adj, Chk, cm, pk};
use crate::errors::ek;
use crate::fire::Fire;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{tk, ty};
use concorde_ty::solve_cpu::Status;

/// Whether a fn item of header `src` reifies to a fn pointer of header `dst`: the same ABI and variadicity, and safe
/// to `unsafe` at most (rustc's `ReifyFnPointer` + `UnsafeFnPointer`).
fn fn_hdr_coerces(src: u32, dst: u32) -> bool {
    use concorde_ty::consts::fnh;
    src >> fnh::ABI_SHIFT == dst >> fnh::ABI_SHIFT
        && (src & fnh::VARIADIC) == (dst & fnh::VARIADIC)
        && (src & fnh::UNSAFE == 0 || dst & fnh::UNSAFE != 0)
}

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

    fn record_reborrow_unsize(&mut self, node: u32, mutable: bool) {
        self.record_reborrow(node, mutable);
        self.record_adj(node, Adj::Unsize);
    }

    #[inline]
    fn mark_coerce_if_adj(&mut self, node: u32, target: u32) {
        if !self.adj.is_empty() && self.adj.contains_key(&node) {
            self.coerce_to.insert(node, target);
        }
    }

    #[inline]
    fn unify_array_slice(&mut self, arr: u32, slice: u32) {
        let (ea, eb) = (self.ent(arr)[1], self.ent(slice)[1]);
        self.unify(ea, eb);
    }

    fn unify_list_range(&mut self, lf: u32, lt: u32, start: usize, end: usize) {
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
    fn drain_own_resolves(&mut self, t: u32) -> bool {
        let n = self.inf.own_drains;
        self.inf.drain_own(&mut self.s.tcx);
        if self.inf.own_drains == n {
            return false;
        }
        let s = self.shallow(t);
        !self.is_infer(s)
    }

    #[inline]
    fn resolve_if_infer(&mut self, t: u32) -> u32 {
        if t == concorde_ty::consts::UNSET
            || t == NONE
            || self.s.tcx.arg_flags(t) & concorde_ty::consts::tf::HAS_INFER == 0
        {
            t
        } else {
            self.resolve(t)
        }
    }

    fn intern_fn_ptr(&mut self, head: u32, ins: &[u32], out: u32) -> u32 {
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

    fn fn_def_sig(&mut self, bi: usize, fn_def: u32) -> Option<(crate::sig::SigIns, u32)> {
        let e = self.ent(fn_def);
        let (mut args_stack, mut args_heap) = ([0u32; 8], Vec::new());
        let args = crate::fire_call::copy_list(self.list_ref(e[2]), &mut args_stack, &mut args_heap);
        if matches!(self.w.kind(e[1]), dk::STRUCT | dk::VARIANT) {
            self.ctor_sig(bi, e[1], args)
        } else {
            self.inst_sig(bi, e[1], args)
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
        self.has_live_pend(body, |s, _, q| q.kind == pk::PROJ && s.shallow(q.b) == v)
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
            tk::PARAM | tk::ALIAS_PROJ | tk::ALIAS_OPAQUE => {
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
        let res = if !check_trait || self.solve_trait(bi, self.lang.deref, &[t], false) == Status::Ok {
            self.solve_proj(bi, self.lang.deref_target, &[t]).ok()
        } else {
            None
        };
        if concrete {
            self.deref_cache.insert((scope, t), res.unwrap_or(NONE));
        }
        res.map(|x| (x, true))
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
        let is_plain = |k: u32| {
            matches!(k, tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::TUPLE | tk::ARRAY | tk::PARAM | tk::FOREIGN)
        };
        // Fast paths: identical non-coercing types, two plain types, same non-Pin/non-CoerceUnsized ADT, or concrete ref reborrow.
        if from == to && (is_plain(fk) || matches!(fk, tk::ADT | tk::FN_PTR)) {
            self.mark_coerce_if_adj(p.node, p.b);
            return Fire::Done;
        }
        if is_plain(fk) && is_plain(tk_) {
            self.mark_coerce_if_adj(p.node, p.b);
            self.unify(from, to);
            return Fire::Done;
        }
        if fk == tk::ADT && tk_ == tk::ADT {
            let (ef, et) = (self.ent(from), self.ent(to));
            if ef[1] == et[1] && ef[1] != self.lang.pin && !self.adt_coerces(ef[1]) {
                self.mark_coerce_if_adj(p.node, p.b);
                if !self.adt_drops_autos(from, to) {
                    self.unify(from, to);
                }
                return Fire::Done;
            }
        }
        if matches!((fk, tk_), (tk::REF, tk::REF) | (tk::REF_MUT, tk::REF | tk::REF_MUT)) {
            let (a, b) = (self.ent(from)[1], self.ent(to)[1]);
            if a == b && self.s.tcx.arg_flags(a) & concorde_ty::consts::tf::HAS_INFER == 0 {
                self.coerce_to.insert(p.node, p.b);
                self.record_reborrow(p.node, tk_ == tk::REF_MUT);
                return Fire::Done;
            }
        }
        if tk_ == tk::NEVER && fk != tk::NEVER {
            // A value where `!` is expected (`fn f() -> ! { 5u8 }`): the drain does not report `!` mismatches, which
            // are coercions the other way (`Infer::fail`).
            self.type_err(bi, ek::MISMATCH, p.node, to, from);
            return Fire::Done;
        }
        if fk == tk::NEVER {
            self.coerce_to.insert(p.node, p.b);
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
        self.coerce_to.insert(p.node, p.b);
        // pin_ergonomics: `Pin<&mut T>` to `Pin<&T>`, or `&[mut] T` <-> `Pin<&[mut] T>` when `T: Unpin` (never
        // upgrading `&` to `&mut`).
        if self.bi[bi].pin_ergonomics
            && (fk == tk::ADT || tk_ == tk::ADT)
            && self.lang.pin != NONE
            && self.lang.pin != 0
            && let Some((a, b, need_unpin)) = self.pin_coerce(from, to)
        {
            if need_unpin {
                // `LANG[20] == "unpin"` (`concorde_ty::solve_cpu::consts::LANG`).
                const LK_UNPIN_IDX: usize = 20;
                debug_assert_eq!(concorde_ty::solve_cpu::consts::LANG[LK_UNPIN_IDX], "unpin");
                let unpin_tr = self.w.lang_def[LK_UNPIN_IDX];
                if unpin_tr == 0 || unpin_tr == NONE {
                    return self.unify_coerce(from, to);
                }
                let l = self.s.tcx.intern_list(&[a]);
                self.push(pk::OBLIG, bi, p.node, unpin_tr, l, 0);
            }
            self.unify(a, b);
            return Fire::Done;
        }
        match (fk, tk_) {
            (tk::REF | tk::REF_MUT, tk::REF | tk::REF_MUT) => self.coerce_ref_ref(i, from, to),
            (tk::REF | tk::REF_MUT, tk::PTR_CONST | tk::PTR_MUT) => self.coerce_ref_ptr(i, from, to),
            // Raw pointers: `*mut T` / `*const T` unsize to `dyn`/slice, and `*mut` -> `*const` drops mutability.
            (tk::PTR_MUT | tk::PTR_CONST, tk::PTR_MUT | tk::PTR_CONST)
                if !(fk == tk::PTR_CONST && tk_ == tk::PTR_MUT) =>
            {
                let (a, b) = (self.ent(from)[1], self.ent(to)[1]);
                let (sa, sb) = (self.shallow(a), self.shallow(b));
                if self.phase == 0
                    && self.is_unresolved_var(sa)
                    && (matches!(self.kind(sb), tk::DYN | tk::SLICE) || self.is_unresolved_var(sb))
                {
                    return Fire::Wait;
                }
                if self.kind(sb) == tk::DYN && self.kind(sa) != tk::DYN && (!self.is_infer(sa) || self.is_lit_var(sa)) {
                    self.unsize_hint(bi, sa, sb);
                    self.record_adj(p.node, Adj::Unsize);
                } else if self.is_upcast(sa, sb) {
                    self.record_adj(p.node, Adj::Unsize);
                } else if self.kind(sa) == tk::ARRAY && self.kind(sb) == tk::SLICE {
                    self.unify_array_slice(sa, sb);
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
                if let Some((ins, out)) = self.fn_def_sig(bi, from) {
                    let def = self.ent(from)[1];
                    let src = if matches!(self.w.kind(def), dk::STRUCT | dk::VARIANT) { 0 } else { self.sig_hdr(def) };
                    let head = self.s.tcx.list(self.ent(to)[1])[0];
                    // Reifying keeps the item's own safety and ABI; only safe -> `unsafe` may change after (E0308).
                    if !fn_hdr_coerces(src, head) {
                        self.type_err(bi, ek::MISMATCH, p.node, to, from);
                    }
                    let fp = self.intern_fn_ptr(head, &ins, out);
                    self.unify(fp, to);
                }
                self.record_adj(p.node, Adj::Reify);
                Fire::Done
            }
            (tk::CLOSURE, tk::FN_PTR) => {
                self.record_adj(p.node, Adj::ClosureFnPtr);
                if !self.closure_to_fn_ptr(from, to) {
                    self.type_err(bi, ek::MISMATCH, p.node, to, from);
                }
                Fire::Done
            }
            // `Pin<Box<?T>>` to `Pin<Box<dyn Future>>` / `Pin<Box<[T]>>` (`Pin`'s `CoerceUnsized`).
            (tk::ADT, tk::ADT) if self.pin_unsize(from, to).is_some() => {
                let (sx, sy) = self.pin_unsize(from, to).unwrap();
                if self.is_infer(sx) {
                    return if self.phase == 0 { Fire::Wait } else { self.unify_coerce(from, to) };
                }
                if self.kind(sy) == tk::SLICE {
                    self.unify_array_slice(sx, sy);
                } else {
                    self.unsize_hint(bi, sx, sy);
                }
                self.record_adj(p.node, Adj::Unsize);
                Fire::Done
            }
            // `Box<dyn Tr + Send>` to `Box<dyn Tr>`: same pointer/vtable, no adjustment.
            (tk::ADT, tk::ADT) if self.adt_drops_autos(from, to) => Fire::Done,
            // `Box<?T>` to `Box<[U]>`: wait for `?T`, releasing expected-call args (rule 782).
            (tk::ADT, tk::ADT) if self.phase == 0 && self.waits_for_unsize_source(from, to) => {
                self.release_expected_call(p.node);
                Fire::Wait
            }
            (tk::ADT, tk::ADT) if self.is_array_unsize_adt(from, to) => {
                let (lf, lt) = (self.ent(from)[2], self.ent(to)[2]);
                let (x, y, n) = {
                    let (ax, ay) = (self.list_ref(lf), self.list_ref(lt));
                    (ax[0], ay[0], ax.len().min(ay.len()))
                };
                let (sx, sy) = (self.shallow(x), self.shallow(y));
                self.unify_array_slice(sx, sy);
                self.unify_list_range(lf, lt, 1, n);
                self.record_adj(p.node, Adj::Unsize);
                Fire::Done
            }
            (_, tk::DYN) | (tk::ADT, tk::ADT) if self.is_unsize_adt(from, to) => {
                let (x, y) = (self.list_ref(self.ent(from)[2])[0], self.list_ref(self.ent(to)[2])[0]);
                let (sx, sy) = (self.shallow(x), self.shallow(y));
                if self.is_infer(sx) && self.phase == 0 {
                    // Release expected-call args (rule 782): an unsized target pointee is not an expected input.
                    self.release_expected_call(p.node);
                    return Fire::Wait;
                }
                if self.is_infer(sx) && !self.is_lit_var(sx) {
                    return self.unify_coerce(from, to);
                }
                if self.kind(sy) == tk::DYN {
                    if !self.is_upcast(sx, sy) && !self.drops_autos(sx, sy) {
                        self.unsize_hint(bi, sx, sy);
                    }
                } else {
                    self.struct_unsize_unify(bi, sx, sy);
                }
                self.record_adj(p.node, Adj::Unsize);
                Fire::Done
            }
            (tk::ADT, tk::ADT) if self.coerce_unsized_holds(bi, from, to) => {
                self.record_adj(p.node, Adj::Unsize);
                Fire::Done
            }
            // Safe fn pointer to unsafe fn pointer of the same ABI (`UnsafeFnPointer`).
            (tk::FN_PTR, tk::FN_PTR) => {
                let (lf_id, lt_id) = (self.ent(from)[1], self.ent(to)[1]);
                let (same_len, safe_to_unsafe, len) = {
                    let (lf, lt) = (self.list_ref(lf_id), self.list_ref(lt_id));
                    (lf.len() == lt.len(), lf[0] & 1 == 0 && lf[0] | 1 == lt[0], lf.len())
                };
                if same_len && safe_to_unsafe {
                    self.unify_list_range(lf_id, lt_id, 1, len);
                } else {
                    self.unify(from, to);
                }
                Fire::Done
            }
            (tk::ADT, tk::ADT) if self.ent(from)[1] != self.ent(to)[1] && self.coerces_shared(bi, from, to) => {
                Fire::Done
            }
            _ => self.unify_coerce(from, to),
        }
    }

    /// `fire_coerce` with the source still a variable: the source decides when it is known, so the site mostly waits.
    fn coerce_unknown_source(&mut self, i: usize, from: u32) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let to0 = self.shallow(p.b);
        if !self.is_infer(to0) && self.expected_node(p.node) {
            // Expected call (rule 782 / rule 1048): wait for its call item before accepting target.
            let g = self.unparen_g(p.node);
            if matches!(self.node_kind(g), k::E_CALL | k::E_METHOD) {
                if self.has_live_pend(p.body, |_, _, q| q.node == g && matches!(q.kind, pk::CALL | pk::METHOD)) {
                    return Fire::Wait;
                }
                self.inf.drain_own(&mut self.s.tcx);
                let a = self.shallow(p.a);
                if !self.is_infer(a) {
                    return self.fire_coerce(i);
                }
            }
            self.unify_now(p.a, p.b);
            return self.fire_coerce(i);
        }
        // Argument whose input is still unresolved (rule 1045).
        if p.c == cm::PLAIN && self.is_unresolved_var(to0) && self.expected_node(p.node) && self.is_call_arg(p.node) {
            let n = p.node - self.bi[bi].base;
            self.release_expected(bi, n);
        }
        if self.phase >= 1 {
            let to = self.shallow(p.b);
            if self.phase == 1
                && !self.is_infer(to)
                && matches!(self.kind(to), tk::ADT | tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT)
                && matches!(self.node_kind(p.node), k::E_METHOD | k::E_CALL)
                && self.has_live_pend(p.body, |_, _, q| q.node == p.node && matches!(q.kind, pk::METHOD | pk::CALL))
            {
                return Fire::Wait;
            }
            return self.unify_coerce(p.a, p.b);
        }
        let to = self.shallow(p.b);
        if matches!(self.ent(from)[2], 1 | 2) {
            if self.kind(to) == tk::NEVER {
                self.type_err(bi, ek::MISMATCH, p.node, to, from);
                return Fire::Done;
            }
            if self.is_unresolved_var(to)
                || (!self.is_infer(to) && !matches!(self.kind(to), tk::REF | tk::REF_MUT | tk::ADT))
            {
                return self.unify_coerce(p.a, p.b);
            }
        }
        if self.node_kind(p.node) == k::E_BLOCK && !self.block_has_tail(p.node) {
            return Fire::Wait;
        }
        if self.local_pending(bi, p.node) {
            return Fire::Wait;
        }
        if !self.is_infer(to)
            && (matches!(
                self.kind(to),
                tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::TUPLE | tk::ARRAY | tk::SLICE | tk::STR
            ) || (self.kind(to) == tk::FN_PTR
                && p.node != NONE
                && self.tail_coerce.get(p.node as usize).copied().unwrap_or(false)))
        {
            return self.unify_coerce(p.a, p.b);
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
        // could coerce to something else: a pointer, a fn item or closure (to a fn pointer), or a `CoerceUnsized`
        // smart pointer (`Box`, `Arc`, `Rc`, `Pin`, etc.) unless its pointee is already a slice/`str` (which cannot
        // unsize, upcast, or drop auto traits: `own = make(); &own` with `Box<[u32]>` decides `own` at once).
        let adt_coerces = fk == tk::ADT && {
            let def = self.ent(from)[1];
            if def == self.lang.pin {
                true
            } else if def == self.lang.boxed || self.adt_coerces(def) {
                let first = self.list_ref(self.ent(from)[2]).first().copied();
                !first.is_some_and(|a| {
                    let s = self.shallow(a);
                    matches!(self.kind(s), tk::SLICE | tk::STR)
                })
            } else {
                false
            }
        };
        let may_coerce = matches!(fk, tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::FN_DEF | tk::CLOSURE)
            || adt_coerces;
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
        // Drain this body's queued equalities before letting the source decide an unknown target.
        if self.phase == 0 && self.drain_own_resolves(p.b) {
            return self.fire_coerce(i);
        }
        self.mark_coerce_if_adj(p.node, p.b);
        self.unify_coerce(from, to)
    }

    /// `fire_coerce` from a reference to a reference.
    fn coerce_ref_ref(&mut self, i: usize, from: u32, to: u32) -> Fire {
        let p = self.pend[i];
        let bi = p.body as usize;
        let (a, b) = (self.ent(from)[1], self.ent(to)[1]);
        let m = self.kind(to) == tk::REF_MUT;
        // `&T` never becomes `&mut T`, by any deref or unsizing (rustc's `coerce_mutbls`: E0308).
        if m && self.kind(from) == tk::REF {
            self.type_err(bi, ek::MISMATCH, p.node, to, from);
            self.unify(a, b);
            return Fire::Done;
        }
        let (sa, sb) = (self.shallow(a), self.shallow(b));
        // Borrow operand gets sized referent as expected type (rule 780).
        if self.is_infer(sa)
            && !self.is_infer(sb)
            && !matches!(self.kind(sb), tk::SLICE | tk::STR | tk::DYN | tk::PARAM)
            && self.borrow_of_ref_operand(p.node)
        {
            self.unify_now(a, b);
            return self.fire_coerce(i);
        }
        // Unsize/deref coercion needs source pointee first (through phase 0, `pat_hold` rule 704, or pending coerce).
        if self.is_infer(sa) && !self.is_infer(sb) {
            if self.phase == 0 || self.pat_hold {
                return Fire::Wait;
            }
            if self.phase == 1 && self.has_live_pend(p.body, |s, j, q| j != i && q.kind == pk::COERCE && s.shallow(q.b) == sa) {
                return Fire::Wait;
            }
        }
        if self.phase == 0 && sa != sb && self.is_unresolved_var(sa) && self.is_unresolved_var(sb) {
            return Fire::Wait;
        }
        if p.c == cm::EXPECT && self.is_infer(sb) && self.phase == 0 && self.kind(sa) == tk::ARRAY {
            return Fire::Wait;
        }
        // Rule 782 / rule 720: expected call whose output holds this input's pointee `?T` waits for the output.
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
        if matches!(p.c, cm::SHARED_POINTEE | cm::POINTEE_SHARED_OUT)
            && self.is_infer(sb)
            && self.phase == 0
            && (self.is_unresolved_var(sa) || self.deref_step(bi, sa).is_some())
        {
            return Fire::Wait;
        }
        if self.phase == 0 && self.struct_unsize_waits(sa, sb) {
            return Fire::Wait;
        }
        if self.is_struct_unsize(sa, sb) {
            self.struct_unsize_unify(bi, sa, sb);
            self.record_reborrow_unsize(p.node, m);
            return Fire::Done;
        }
        // Drain this body's equalities before letting the source decide `?B` (rule 32).
        if self.is_infer(sb) && self.phase == 0 {
            if self.drain_own_resolves(b) {
                return self.fire_coerce(i);
            }
            let nb = self.shallow(b);
            if self.is_infer(nb) && self.proj_decides(p.body, nb) {
                return Fire::Wait;
            }
        }
        if self.is_upcast(sa, sb) {
            self.record_reborrow_unsize(p.node, m);
            return Fire::Done;
        }
        if self.drops_autos(sa, sb) || (self.kind(sa) == tk::ADT && self.adt_drops_autos(sa, sb)) {
            self.record_reborrow(p.node, m);
            return Fire::Done;
        }
        let arr_slice = self.kind(sa) == tk::ARRAY && self.kind(sb) == tk::SLICE;
        let lit_to_dyn = self.kind(sb) == tk::DYN && self.is_lit_var(sa);
        // rustc's `coerce_borrowed_pointer` unifies the whole referent at each autoderef step (rule 1041).
        let top = self.heads_compatible(sa, sb) && (self.fits(sa, sb, 0) || !self.deref_fits(bi, sa, sb));
        if top && !arr_slice && !lit_to_dyn {
            if self.is_infer(sb) || self.is_infer(sa) {
                self.unify_now(a, b);
            } else {
                self.unify(a, b);
            }
            self.record_reborrow(p.node, m);
            return Fire::Done;
        }
        if arr_slice {
            self.unify_array_slice(sa, sb);
            self.record_reborrow_unsize(p.node, m);
            return Fire::Done;
        }
        if self.kind(sb) == tk::DYN {
            self.unsize_hint(bi, sa, sb);
            self.record_reborrow_unsize(p.node, m);
            return Fire::Done;
        }
        // Deref coercion: step through `a` until a head matches `b`.
        let mut cur = self.resolve(sa);
        let mut steps = vec![Adj::Deref { overloaded: false }];
        for _ in 0..64 {
            let Some((n, ov)) = self.deref_step(bi, cur) else { break };
            let n = self.resolve(n);
            let sn = self.shallow(n);
            // Wait for an unresolved deref target (rule 1049).
            if self.is_unresolved_var(sn) && (self.phase == 0 || self.pat_hold) {
                return Fire::Wait;
            }
            steps.push(Adj::Deref { overloaded: ov });
            let matched = if self.heads_compatible(sn, sb) && (self.fits(sn, sb, 0) || !self.deref_fits(bi, sn, sb)) {
                self.unify(n, b);
                Some(false)
            } else if self.kind(sn) == tk::ARRAY && self.kind(sb) == tk::SLICE {
                self.unify_array_slice(sn, sb);
                Some(true)
            } else {
                None
            };
            if let Some(unsize) = matched {
                steps.push(Adj::Borrow { mutable: m });
                if unsize {
                    steps.push(Adj::Unsize);
                }
                for s in steps {
                    self.record_adj(p.node, s);
                }
                return Fire::Done;
            }
            cur = sn;
        }
        self.unify_coerce(from, to)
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
        // `&T` to `*mut T` (rustc's `coerce_mutbls`: E0308).
        if fk == tk::REF && self.kind(to) == tk::PTR_MUT {
            self.type_err(bi, ek::MISMATCH, p.node, to, from);
            self.unify(a, b);
            return Fire::Done;
        }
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
        if self.kind(sa) == tk::ARRAY && self.kind(sb) == tk::SLICE {
            self.unify_array_slice(sa, sb);
            self.record_reborrow_unsize(p.node, fk == tk::REF_MUT);
        } else if self.kind(sb) == tk::DYN
            && ((self.kind(sa) != tk::DYN && (!self.is_infer(sa) || self.is_lit_var(sa))) || self.is_upcast(sa, sb))
        {
            if self.kind(sa) != tk::DYN {
                self.unsize_hint(bi, sa, sb);
            }
            self.record_reborrow_unsize(p.node, fk == tk::REF_MUT);
        } else if self.is_struct_unsize(sa, sb) {
            self.struct_unsize_unify(bi, sa, sb);
            self.record_reborrow_unsize(p.node, fk == tk::REF_MUT);
        } else {
            self.unify(a, b);
        }
        self.record_adj(p.node, Adj::MutToConst);
        Fire::Done
    }

    /// A sound `pin_ergonomics` coercion from `from` to `to`, each a reference or a `Pin` of one, at least one a
    /// `Pin`, not both of the same form: `(pointee_a, pointee_b, needs_unpin)`. Never upgrades `&` to `&mut`.
    fn pin_coerce(&mut self, from: u32, to: u32) -> Option<(u32, u32, bool)> {
        let pin = self.lang.pin;
        if pin == crate::ast::NONE || !matches!(self.kind(from), tk::REF | tk::REF_MUT | tk::ADT) {
            return None;
        }
        // (pointee, pinned, mutable) of a reference or a `Pin` of a reference.
        let parts = |s: &mut Self, t: u32| -> Option<(u32, bool, bool)> {
            let e = s.ent(t);
            let (r, pinned) = if e[0] == tk::ADT && e[1] == pin {
                let r = *s.list_ref(e[2]).first()?;
                (s.shallow(r), true)
            } else {
                (t, false)
            };
            let k = s.kind(r);
            matches!(k, tk::REF | tk::REF_MUT).then(|| (s.ent(r)[1], pinned, k == tk::REF_MUT))
        };
        let (a, pa, ma) = parts(self, from)?;
        let (b, pb, mb) = parts(self, to)?;
        if !(pa || pb) || (pa, ma) == (pb, mb) || (!ma && mb) {
            return None;
        }
        Some((a, b, pa != pb))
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
        if tr == 0 || tr == concorde_ty::consts::NONE {
            return false;
        }
        // Full evaluation (not header-only selection!) so `where` clauses (`Ptr: CoerceUnsized<U>`, `T: Unsize<U>`)
        // are proven — e.g. `Pin<&i32> -> Pin<&mut i32>` and `Box<i32> -> Box<String>` must NOT match the blanket header.
        let prev = self.use_eval;
        self.use_eval = true;
        let ok = self.solve_trait(bi, tr, &[rf, rt], false) == Status::Ok;
        self.use_eval = prev;
        ok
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
        self.unify_list_range(ef[2], et[2], 1, n);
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

    /// The ADT defs with a `Deref` impl (`deref_step`), `None` if `Deref` is absent, has no impl table, or has any
    /// blanket / non-concrete self-type impl that could match an arbitrary ADT.
    pub(crate) fn deref_adts(
        w: &concorde_ty::solve_cpu::World,
        tcx: &concorde_ty::solve_cpu::Tcx,
        deref_tr: u32,
    ) -> Option<Vec<u32>> {
        if deref_tr == NONE || deref_tr == 0 {
            return None;
        }
        let &[a, b, e] = w.tseg.get(deref_tr as usize)?;
        if a == NONE || a >= e || b != NONE {
            return None;
        }
        let mut defs: Vec<u32> = Vec::new();
        for i in a..e {
            let st = w.impls[w.tent[i as usize][2] as usize].self_ty;
            match tcx.kind(st) {
                tk::ADT => defs.push(tcx.ent(st)[1]),
                tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::SLICE | tk::STR | tk::ARRAY
                | tk::TUPLE | tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::FN_PTR | tk::DYN => {}
                _ => return None,
            }
        }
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
        if tr == u32::MAX {
            return false;
        }
        let prev = self.use_eval;
        self.use_eval = true;
        let ok = self.solve_trait(bi, tr, &[from, to], false) == Status::Ok;
        self.use_eval = prev;
        ok
    }

    /// First type arguments `(x, y)` when `from` and `to` are instances of the same `CoerceUnsized` ADT.
    fn coerce_adt_first_args(&self, from: u32, to: u32) -> Option<(u32, u32)> {
        let (ef, et) = (self.ent(from), self.ent(to));
        if ef[0] != tk::ADT || et[0] != tk::ADT || ef[1] != et[1] || !self.adt_coerces(ef[1]) {
            return None;
        }
        Some((*self.list_ref(ef[2]).first()?, *self.list_ref(et[2]).first()?))
    }

    fn is_unsize_adt(&mut self, from: u32, to: u32) -> bool {
        let Some((x, y)) = self.coerce_adt_first_args(from, to) else { return false };
        let (sx, sy) = (self.shallow(x), self.shallow(y));
        (self.kind(sy) == tk::DYN && self.kind(sx) != tk::DYN) || self.is_struct_unsize(sx, sy) || self.is_upcast(sx, sy)
    }

    /// The same ADT whose first argument's tail is still a variable on the source side and unsized (a slice, `str`,
    /// `dyn`, a struct ending in one) on the target side: the coercion may be an unsizing (`Box<[T; N]>` to
    /// `Box<[T]>`, `Box<S<A16>>` to `Box<S<dyn Tr>>`), so it waits for the source.
    fn waits_for_unsize_source(&mut self, from: u32, to: u32) -> bool {
        let Some((x, y)) = self.coerce_adt_first_args(from, to) else { return false };
        let tail = self.struct_tail(x);
        self.is_unresolved_var(tail) && self.unsized_tail(y)
    }

    /// `Box<[T; N]>` to `Box<[T]>` (a smart pointer of an array to the same of a slice).
    fn is_array_unsize_adt(&mut self, from: u32, to: u32) -> bool {
        let Some((x, y)) = self.coerce_adt_first_args(from, to) else { return false };
        let (sx, sy) = (self.shallow(x), self.shallow(y));
        self.kind(sx) == tk::ARRAY && self.kind(sy) == tk::SLICE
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
        if self.pend[i].seen == fp {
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
                    && self.has_live_pend(p.body, |_, _, q| q.node == base + x && q.kind == pk::CAST)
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
                let lt_id = self.ent(target)[1];
                let lt_len = self.list_ref(lt_id).len();
                if let Some((ins, out)) = self.fn_def_sig(bi, from)
                    && ins.len() + 2 == lt_len
                {
                    for (j, &x) in ins.iter().chain([out].iter()).enumerate() {
                        let y = self.list_ref(lt_id)[1 + j];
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
                } else if let (Some(fa), Some(ta)) =
                    (self.list_ref(ef[2]).first().copied(), self.list_ref(et[2]).first().copied())
                {
                    let (sf, st) = (self.shallow(fa), self.shallow(ta));
                    if self.kind(sf) == tk::ARRAY && self.kind(st) == tk::SLICE {
                        self.unify_array_slice(sf, st);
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
        // Reject casts that rustc never allows (E0054/E0604/E0605/E0606).
        let from = self.shallow(self.ty[(base + first_op) as usize]);
        if from != target && !self.is_infer(from) && !self.is_infer(target) {
            let (fk, tk_) = (self.kind(from), self.kind(target));
            let invalid = !matches!(fk, tk::NEVER | tk::ERROR)
                && match tk_ {
                    tk::BOOL => fk != tk::BOOL,
                    tk::CHAR => fk != tk::CHAR && from != ty::UINT0,
                    tk::FLOAT => !matches!(
                        fk,
                        tk::INT
                            | tk::UINT
                            | tk::FLOAT
                            | tk::PARAM
                            | tk::ALIAS_PROJ
                            | tk::ALIAS_OPAQUE
                            | tk::ALIAS_INHERENT
                            | tk::ALIAS_FREE
                    ),
                    tk::PTR_MUT => fk == tk::REF,
                    tk::FN_PTR if fk == tk::FN_DEF => {
                        let def = self.ent(from)[1];
                        let src =
                            if matches!(self.w.kind(def), dk::STRUCT | dk::VARIANT) { 0 } else { self.sig_hdr(def) };
                        let dst = self.s.tcx.list(self.ent(target)[1])[0];
                        !fn_hdr_coerces(src, dst)
                    }
                    tk::FN_PTR if fk == tk::FN_PTR => {
                        let src = self.s.tcx.list(self.ent(from)[1])[0];
                        let dst = self.s.tcx.list(self.ent(target)[1])[0];
                        !fn_hdr_coerces(src, dst)
                    }
                    _ => false,
                };
            if invalid {
                self.type_err(bi, ek::MISMATCH, p.node, target, from);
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
        if e[1] == self.lang.result {
            let ret = self.try_target_of(bi, n);
            // Wait in phase 0 for enclosing closure's return type (rule 701).
            if self.phase == 0 && self.has_vars(arg1) && self.is_unresolved_var(ret) {
                return Fire::Wait;
            }
            let r = self.shallow(ret);
            let re = self.ent(r);
            if re[0] == tk::ADT && re[1] == self.lang.result {
                let ev = self.shallow(self.list_ref(re[2])[1]);
                if self.is_infer(ev) || self.has_vars(arg1) {
                    if self.phase == 0 {
                        return Fire::Wait;
                    }
                    if self.is_infer(ev) {
                        self.unify(ev, arg1);
                    } else if self.lang.from != u32::MAX {
                        let l = self.s.tcx.intern_list(&[ev, arg1]);
                        self.push(pk::OBLIG, bi, NONE, self.lang.from, l, 0);
                    }
                }
            }
        }
        if self.is_unresolved_var(arg0) {
            self.diverging.push((arg0, bi as u32));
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
    use crate::ast::{Body, NONE, k, lit};
    use crate::cx::{Adj, Chk, Lang};
    use crate::exec::Verdict;
    use crate::test_util::{Ast, base_tcx, def, empty_facts, empty_world, fn_sig, impl_rec, push};
    use concorde_resolve::consts::{dk, res};
    use concorde_ty::consts::{fnh, tf, tk, ty};
    use concorde_ty::solve_cpu::world::NS_VALUE;
    use concorde_ty::solve_cpu::{Solver, simp_of};

    /// Regression for `objc2::declare_class!`: `Self::method as extern "C" fn(_, _, _) -> _` must wait in
    /// `fire_cast` while `Self::method` is pending `pk::PATHREL`, then unify all 4 `_` holes.
    #[test]
    fn pathrel_method_cast_to_fn_ptr_with_infer_holes() {
        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        let (u8_ty, u16_ty, u32_ty) = (ty::UINT0, ty::UINT0 + 1, ty::UINT0 + 2);
        let app_ty = tcx.mk(tk::ADT, 1, empty);
        let method_list = tcx.intern_list(&[1 << fnh::ABI_SHIFT, u8_ty, u16_ty, u32_ty, ty::BOOL]);
        let method_ty = tcx.mk(tk::FN_PTR, method_list, 0);
        let reg_ty = fn_sig(&mut tcx, &[], ty::UNIT);
        tcx.freeze();

        let sym_handler = 0u32;
        let mut w = empty_world(5);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::STRUCT, 0, 0), def(dk::IMPL, 0, 0), def(dk::ASSOC_FN, 2, sym_handler), def(dk::ASSOC_FN, 2, 1)];
        (w.ty_of[2], w.ty_of[3], w.ty_of[4]) = (app_ty, method_ty, reg_ty);
        let simp = simp_of(&tcx, app_ty);
        w.impls.push(impl_rec(2, NONE, app_ty, simp, 0));
        w.assoc.insert((2, NS_VALUE | sym_handler), 3);

        let mut f = empty_facts(&w);
        f.syms = vec!["handler".into(), "register".into()];
        f.inherent.insert(simp, vec![0]);

        let mut cast_n = 0;
        let b = Ast::fn_body(4, 1, 0, |a, blk, _| {
            a.wrap(k::STMT_SEMI, 0, 0, blk, |a, stmt| {
                cast_n = a.wrap(k::E_CAST, 0, 0, stmt, |a, c| {
                    a.wrap(k::E_PATH, 0, 0, c, |a, p| {
                        a.0.res[p as usize] = res::make(res::SELF_TY_ALIAS, 2);
                        a.0.rest[p as usize] = 1;
                        a.node(k::PATH_SEG, 0, sym_handler, p);
                    });
                    a.wrap(k::TY_FN, k::F_EXTERN | k::F_HAS_RET, NONE, c, |a, fp| {
                        for _ in 0..4 {
                            a.node(k::TY_INFER, 0, 0, fp);
                        }
                    });
                    c
                });
            });
        });

        let lang = Lang::new(&f);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        let cast_ty = typed[0].ty[cast_n as usize];
        assert_eq!(cast_ty, method_ty, "cast must resolve all 4 `_` holes to extern \"C\" fn(u8, u16, u32) -> bool");
        assert_eq!(chk.s.tcx.flags(cast_ty) & tf::HAS_INFER, 0);
    }

    /// Regression for `naga`: `Result<i32, Wrap<?E>>?` inside `fn() -> Result<i32, Wrap<u32>>` must emit
    /// `Wrap<u32>: From<Wrap<?E>>` even though `Wrap<?E>` is an ADT containing an inference variable.
    #[test]
    fn try_result_with_wrapped_infer_err_emits_from_oblig() {
        let mut tcx = base_tcx();
        let (i32_ty, u32_ty) = (ty::INT0 + 2, ty::UINT0 + 2);
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let (wrap_p0, wrap_u32) = (tcx.adt(2, &[p0]), tcx.adt(2, &[u32_ty]));
        let (res_p0, res_u32) = (tcx.adt(1, &[i32_ty, wrap_p0]), tcx.adt(1, &[i32_ty, wrap_u32]));
        let from_tref = tcx.intern_list(&[p0, p0]);
        let (make_sig, test_sig) = (fn_sig(&mut tcx, &[], res_p0), fn_sig(&mut tcx, &[], res_u32));
        tcx.freeze();

        let mut w = empty_world(9);
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::ENUM, 0, 0),
            def(dk::STRUCT, 0, 0),
            def(dk::TRAIT, 0, 0),
            def(dk::IMPL, 0, 0),
            def(dk::FN, 0, 0),
            def(dk::FN, 0, 0),
            def(dk::VARIANT, 1, 0),
            def(dk::FIELD, 7, 0),
        ];
        (w.gen_total[1], w.gen_own[1]) = (2, 2);
        (w.gen_total[2], w.gen_own[2]) = (1, 1);
        w.gen_total[3] = 2;
        (w.gen_total[4], w.gen_own[4], w.impl_trait[4], w.ty_of[4]) = (1, 1, 3, p0);
        (w.gen_total[5], w.gen_own[5], w.ty_of[5]) = (1, 1, make_sig);
        (w.ty_of[6], w.gen_total[7], w.ty_of[8]) = (test_sig, 2, p0);
        let simp_blanket = simp_of(&tcx, p0);
        w.impls.push(impl_rec(4, 3, p0, simp_blanket, from_tref));
        w.tent = vec![[3, simp_blanket, 0]];
        w.tseg[3] = [0, 0, 1];

        let mut f = empty_facts(&w);
        f.ctor[7] = 1;
        f.fields.insert(7, vec![8]);

        let mut make_call = 0;
        let b = Ast::fn_body(6, 0, 0, |a, blk, _| {
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, st| {
                a.wrap(k::E_CALL, 0, 0, st, |a, ok| {
                    a.def_path(ok, 7);
                    a.wrap(k::E_TRY, 0, 0, ok, |a, tr| {
                        make_call = a.wrap(k::E_CALL, 0, 0, tr, |a, mc| { a.def_path(mc, 5); mc });
                    });
                });
            });
        });

        let mut lang = Lang::new(&f);
        (lang.result, lang.from) = (1, 3);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        assert_eq!(typed[0].ty[make_call as usize], res_u32, "`make()?` must bind `?E = u32` inside `Wrap<?E>` via `From`");
    }

    /// Regressions for fn-item reification through `const { if .. }` and nested diverging tail `E_BLOCK` propagating `never_to`.
    #[test]
    fn const_block_if_reifies_fn_items_and_nested_never_block_propagates() {
        let mut tcx = base_tcx();
        let fn_ptr = fn_sig(&mut tcx, &[], ty::UNIT);
        let div_sig = fn_sig(&mut tcx, &[], ty::NEVER);
        let test_sig = fn_sig(&mut tcx, &[], fn_ptr);
        tcx.freeze();

        let mut w = empty_world(5);
        w.defs[0] = def(dk::MOD, NONE, 0);
        for d in 1..=4 {
            w.defs[d] = def(dk::FN, 0, 0);
        }
        (w.ty_of[1], w.ty_of[2], w.ty_of[3], w.ty_of[4]) = (fn_ptr, fn_ptr, div_sig, test_sig);
        let f = empty_facts(&w);

        let (mut outer_div, mut inner_div, mut div_call, mut arm1, mut arm2, mut f1_path, mut f2_path) =
            (0, 0, 0, 0, 0, 0, 0);
        let b = Ast::fn_body(4, 0, 0, |a, blk, _| {
            a.wrap(k::STMT_SEMI, 0, 0, blk, |a, s1| {
                a.wrap(k::E_IF, k::F_HAS_ELSE, 0, s1, |a, if_d| {
                    a.lit(if_d, lit::BOOL, 0);
                    a.node(k::E_BLOCK, 0, 0, if_d);
                    outer_div = a.wrap(k::E_BLOCK, 0, 0, if_d, |a, ob| {
                        a.wrap(k::STMT_EXPR, 0, 0, ob, |a, os| {
                            inner_div = a.wrap(k::E_BLOCK, 0, 0, os, |a, ib| {
                                a.wrap(k::STMT_EXPR, 0, 0, ib, |a, is| {
                                    div_call = a.wrap(k::E_CALL, 0, 0, is, |a, c| { a.def_path(c, 3); c });
                                });
                                ib
                            });
                        });
                        ob
                    });
                });
            });
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, ts| {
                a.wrap(k::E_BLOCK, k::F_CONST, 0, ts, |a, cb| {
                    a.wrap(k::STMT_EXPR, 0, 0, cb, |a, cs| {
                        a.wrap(k::E_IF, k::F_HAS_ELSE, 0, cs, |a, if_f| {
                            a.lit(if_f, lit::BOOL, 0);
                            let arm_fn = |a: &mut Ast, d: u32| {
                                let mut p = 0;
                                let arm = a.wrap(k::E_BLOCK, 0, 0, if_f, |a, ab| {
                                    a.wrap(k::STMT_EXPR, 0, 0, ab, |a, st| { p = a.def_path(st, d); });
                                    ab
                                });
                                (arm, p)
                            };
                            (arm1, f1_path) = arm_fn(a, 1);
                            (arm2, f2_path) = arm_fn(a, 2);
                        });
                    });
                });
            });
        });

        let lang = Lang::new(&f);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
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

    /// Passing a non-mutating closure to `struct Deferred<F: FnMut()>(F)` must register `F: FnMut()` -> `FnMut` (1).
    #[test]
    fn tuple_struct_ctor_fn_mut_bound_infers_closure_kind_fn_mut() {
        use concorde_ty::consts::pk as ppk;
        use concorde_ty::solve_cpu::consts::lk;
        use concorde_ty::solve_cpu::world::Pred;

        let mut tcx = base_tcx();
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let fn_mut_args = tcx.intern_list(&[p0, ty::UNIT]);
        let test_sig = fn_sig(&mut tcx, &[], ty::UNIT);
        tcx.freeze();

        let mut w = empty_world(5);
        w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: fn_mut_args, b: 3 });
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::STRUCT, 0, 0), def(dk::FIELD, 1, 0), def(dk::TRAIT, 0, 0), def(dk::FN, 0, 0)];
        (w.gen_total[1], w.gen_own[1], w.pred_first[1], w.pred_count[1]) = (1, 1, 0, 1);
        (w.ty_of[2], w.gen_total[3], w.lang[3], w.lang_def[lk::FN_MUT as usize - 1], w.ty_of[4]) =
            (p0, 2, lk::FN_MUT as u8, 3, test_sig);

        let mut f = empty_facts(&w);
        for name in ["m", "Deferred", "0", "FnMut", "test"] {
            f.paths.push_child(NONE, name);
        }
        f.ctor[1] = 1;
        f.fields.insert(1, vec![2]);

        let mut cl = 0;
        let b = Ast::fn_body(4, 0, 0, |a, blk, _| {
            a.wrap(k::STMT_SEMI, 0, 0, blk, |a, stmt| {
                a.wrap(k::E_CALL, 0, 0, stmt, |a, call| {
                    a.def_path(call, 1);
                    cl = a.wrap(k::E_CLOSURE, 0, 0, call, |a, c| { a.node(k::E_TUPLE, 0, 0, c); c });
                });
            });
        });

        let mut lang = Lang::new(&f);
        lang.fn_mut = 3;
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        assert_eq!(chk.cl_info.get(&cl).map(|i| i.kind), Some(1), "Deferred<F: FnMut()>(|| ()) must infer FnMut");
        assert_eq!(chk.typed_with_verdicts(false).1, vec![Verdict::Clean]);
    }

    #[test]
    fn reborrow_fast_path_and_per_body_deref_proj_caches() {
        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        let u32_ty = ty::UINT0 + 2;
        let (ref_str, ref_mut_u32, ref_u32) =
            (tcx.mk(tk::REF, ty::STR, 0), tcx.mk(tk::REF_MUT, u32_ty, 0), tcx.mk(tk::REF, u32_ty, 0));
        let s_adt = tcx.mk(tk::ADT, 1, empty);
        let sig = fn_sig(&mut tcx, &[], ty::UNIT);
        tcx.freeze();

        let mut w = empty_world(5);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::STRUCT, 0, 0), def(dk::FN, 0, 0), def(dk::FN, 0, 0), def(dk::ASSOC_TY, 0, 0)];
        (w.ty_of[2], w.ty_of[3]) = (sig, sig);
        let f = empty_facts(&w);
        let mut lang = Lang::new(&f);
        lang.deref_target = 4;

        let make_body = |d: u32| {
            let mut b = Body { def: d, ..Default::default() };
            for _ in 0..3 {
                let n = push(&mut b, k::E_TUPLE, 0, 0, NONE);
                b.size[n as usize] = 1;
            }
            b
        };
        let (b0, b1) = (make_body(2), make_body(3));
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b0, &b1]);

        for (i, (from, to, mutable)) in [(ref_str, ref_str, false), (ref_mut_u32, ref_mut_u32, true), (ref_mut_u32, ref_u32, false)].into_iter().enumerate() {
            chk.push(crate::cx::pk::COERCE, 0, i as u32, from, to, crate::cx::cm::PLAIN);
            assert_eq!(chk.fire_coerce(i), crate::fire::Fire::Done);
            assert_eq!(chk.coerce_to.get(&(i as u32)).copied(), Some(to));
            assert_eq!(
                chk.adj.get(&(i as u32)).map(Vec::as_slice),
                Some(&[Adj::Deref { overloaded: false }, Adj::Borrow { mutable }][..])
            );
        }

        let c0 = chk.stats.solver_calls;
        assert_eq!(chk.deref_step(0, s_adt), None);
        let c1 = chk.stats.solver_calls;
        assert!(c1 > c0);
        assert_eq!(chk.deref_step(0, s_adt), None);
        assert_eq!(chk.stats.solver_calls, c1);
        assert_eq!(chk.deref_step(1, s_adt), None);
        assert_eq!(chk.stats.solver_calls, c1);
        chk.bi[1].env = chk.bi[0].env + 1;
        assert_eq!(chk.deref_step(1, s_adt), None);
        assert!(chk.stats.solver_calls > c1);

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

    /// `arm_lub` must promote the merged fn pointer to `unsafe fn` when a safe fn item precedes an `unsafe fn` item.
    #[test]
    fn arm_lub_joins_safe_and_unsafe_fn_items() {
        let mut tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        let safe_fp = fn_sig(&mut tcx, &[u32_ty], u32_ty);
        let unsafe_list = tcx.intern_list(&[fnh::UNSAFE, u32_ty, u32_ty]);
        let unsafe_fp = tcx.mk(tk::FN_PTR, unsafe_list, 0);
        let empty = tcx.intern_list(&[]);
        let (safe_def, unsafe_def) = (tcx.mk(tk::FN_DEF, 1, empty), tcx.mk(tk::FN_DEF, 2, empty));
        let test_sig = fn_sig(&mut tcx, &[], unsafe_fp);
        tcx.freeze();

        let mut w = empty_world(4);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 1), def(dk::FN, 0, 2), def(dk::FN, 0, 3)];
        (w.ty_of[1], w.ty_of[2], w.ty_of[3]) = (safe_fp, unsafe_fp, test_sig);
        let f = empty_facts(&w);
        let lang = Lang::new(&f);
        let b = Ast::fn_body(3, 3, 0, |_, _, _| {});

        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        let target = chk.fresh();
        let i0 = chk.pend.len();
        chk.push(crate::cx::pk::COERCE, 0, 0, safe_def, target, crate::cx::cm::ARM);
        chk.push(crate::cx::pk::COERCE, 0, 1, unsafe_def, target, crate::cx::cm::ARM);
        assert_eq!(chk.arm_lub(i0), Some(unsafe_fp));
    }

    /// P0 #3: `&T -> &mut T` and `&T -> *mut T` must be rejected; `&mut T -> &T` / `&T -> *const T` stay clean.
    #[test]
    fn rejects_ref_to_mut_ref_and_ref_to_mut_ptr_coercion() {
        let mut tcx = base_tcx();
        let i32_ty = ty::INT0 + 2;
        let (r_imm, r_mut) = (tcx.mk(tk::REF, i32_ty, 0), tcx.mk(tk::REF_MUT, i32_ty, 0));
        let (p_imm, p_mut) = (tcx.mk(tk::PTR_CONST, i32_ty, 0), tcx.mk(tk::PTR_MUT, i32_ty, 0));
        let sig = fn_sig(&mut tcx, &[], ty::UNIT);
        tcx.freeze();

        let mut w = empty_world(2);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 0)];
        w.ty_of[1] = sig;
        let f = empty_facts(&w);
        let lang = Lang::new(&f);
        let b = Ast::fn_body(1, 0, 0, |_, _, _| {});

        for (from, to, expect_ok) in [
            (r_imm, r_mut, false),
            (r_imm, p_mut, false),
            (r_mut, r_imm, true),
            (r_imm, p_imm, true),
            (r_mut, p_mut, true),
            (r_mut, p_imm, true),
        ] {
            let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b]);
            chk.push(crate::cx::pk::COERCE, 0, 0, from, to, crate::cx::cm::PLAIN);
            chk.run();
            let (_, verdicts) = chk.typed_with_verdicts(false);
            if expect_ok {
                assert_eq!(verdicts, vec![Verdict::Clean], "expected clean for {from} -> {to}");
            } else {
                assert!(matches!(verdicts[0], Verdict::TypeError(_)), "expected TypeError for {from} -> {to}, got {:?}", verdicts[0]);
            }
        }
    }

    /// P0 #4: `pin_coerce` requires `pin_ergonomics`, never upgrades `&` to `&mut`, and requires `T: Unpin` when
    /// wrapping or unwrapping `Pin`.
    #[test]
    fn pin_coerce_rejects_unsound_and_requires_unpin_and_feature() {
        const LK_UNPIN_IDX: usize = 20;

        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        let not_unpin = tcx.mk(tk::ADT, 2, empty);
        let is_unpin = tcx.mk(tk::ADT, 3, empty);
        let r_nu = tcx.mk(tk::REF, not_unpin, 0);
        let rm_nu = tcx.mk(tk::REF_MUT, not_unpin, 0);
        let pin_r_nu = tcx.adt(1, &[r_nu]);
        let pin_rm_nu = tcx.adt(1, &[rm_nu]);
        let rm_iu = tcx.mk(tk::REF_MUT, is_unpin, 0);
        let pin_rm_iu = tcx.adt(1, &[rm_iu]);
        let unpin_args = tcx.intern_list(&[is_unpin]);
        let sig = fn_sig(&mut tcx, &[], ty::UNIT);
        tcx.freeze();

        let simp_iu = simp_of(&tcx, is_unpin);
        let mut w = empty_world(7);
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::STRUCT, 0, 0), // 1: Pin
            def(dk::STRUCT, 0, 0), // 2: NotUnpin
            def(dk::STRUCT, 0, 0), // 3: IsUnpin
            def(dk::TRAIT, 0, 0),  // 4: Unpin
            def(dk::IMPL, 0, 0),   // 5: impl Unpin for IsUnpin
            def(dk::FN, 0, 0),     // 6: fn
        ];
        (w.gen_total[1], w.gen_own[1]) = (1, 1);
        w.gen_total[4] = 1;
        w.lang[4] = (LK_UNPIN_IDX + 1) as u8;
        w.lang_def[LK_UNPIN_IDX] = 4;
        (w.impl_trait[5], w.ty_of[5], w.ty_of[6]) = (4, is_unpin, sig);
        w.impls.push(impl_rec(5, 4, is_unpin, simp_iu, unpin_args));
        w.tent = vec![[4, simp_iu, 0]];
        w.tseg[4] = [0, NONE, 1];

        let mut f = empty_facts(&w);
        f.krate = vec![0; 7];
        f.crate_features = vec![vec![]];
        let b = Ast::fn_body(6, 0, 0, |_, _, _| {});

        // Without `pin_ergonomics`, ALL Pin coercions must fail.
        let mut lang = Lang::new(&f);
        lang.pin = 1;
        for (from, to) in [(pin_rm_nu, pin_r_nu), (pin_rm_iu, rm_iu), (rm_iu, pin_rm_iu)] {
            let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b]);
            chk.push(crate::cx::pk::COERCE, 0, 0, from, to, crate::cx::cm::PLAIN);
            chk.run();
            assert!(matches!(chk.typed_with_verdicts(false).1[0], Verdict::TypeError(_)));
        }

        // With `pin_ergonomics`: reject `& -> &mut` and `!Unpin` unpinning/pinning; allow `Pin<&mut T> -> Pin<&T>` and `Unpin`.
        f.crate_features = vec![vec!["pin_ergonomics".into()]];
        let mut lang = Lang::new(&f);
        lang.pin = 1;
        for (from, to, expect_ok) in [
            (pin_r_nu, rm_nu, false),     // Pin<&T> -> &mut T (mutability upgrade)
            (r_nu, pin_rm_nu, false),     // &T -> Pin<&mut T> (mutability upgrade)
            (pin_r_nu, pin_rm_nu, false), // Pin<&T> -> Pin<&mut T> (mutability upgrade)
            (pin_rm_nu, rm_nu, false),    // Pin<&mut !Unpin> -> &mut !Unpin (missing Unpin)
            (rm_nu, pin_rm_nu, false),    // &mut !Unpin -> Pin<&mut !Unpin> (missing Unpin)
            (pin_rm_nu, pin_r_nu, true),  // Pin<&mut !Unpin> -> Pin<&!Unpin> (ReborrowPin)
            (pin_rm_iu, rm_iu, true),     // Pin<&mut Unpin> -> &mut Unpin
            (rm_iu, pin_rm_iu, true),     // &mut Unpin -> Pin<&mut Unpin>
        ] {
            let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b]);
            chk.push(crate::cx::pk::COERCE, 0, 0, from, to, crate::cx::cm::PLAIN);
            chk.run();
            let (_, verdicts) = chk.typed_with_verdicts(false);
            if expect_ok {
                assert_eq!(verdicts, vec![Verdict::Clean], "expected clean for {from} -> {to}");
            } else {
                assert!(matches!(verdicts[0], Verdict::TypeError(_)), "expected TypeError for {from} -> {to}, got {:?}", verdicts[0]);
            }
        }
    }

    /// P0 #5: fn-item and closure-to-fn-ptr coercions must enforce safety, ABI, variadicity, captures, and arity.
    #[test]
    fn rejects_unsound_fn_item_and_closure_to_fn_ptr_coercions() {
        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        let u8_ty = ty::UINT0;
        let safe_fp = fn_sig(&mut tcx, &[], ty::UNIT);
        let safe_1_fp = fn_sig(&mut tcx, &[u8_ty], ty::UNIT);
        let unsafe_list = tcx.intern_list(&[fnh::UNSAFE, ty::UNIT]);
        let unsafe_fp = tcx.mk(tk::FN_PTR, unsafe_list, 0);
        let c_list = tcx.intern_list(&[1 << fnh::ABI_SHIFT, ty::UNIT]);
        let c_fp = tcx.mk(tk::FN_PTR, c_list, 0);
        let c_var_list = tcx.intern_list(&[(1 << fnh::ABI_SHIFT) | fnh::VARIADIC, ty::UNIT]);
        let c_var_fp = tcx.mk(tk::FN_PTR, c_var_list, 0);
        let safe_def = tcx.mk(tk::FN_DEF, 1, empty);
        let unsafe_def = tcx.mk(tk::FN_DEF, 2, empty);
        let c_def = tcx.mk(tk::FN_DEF, 3, empty);
        let c_var_def = tcx.mk(tk::FN_DEF, 4, empty);
        let cl_args = tcx.intern_list(&[ty::INT0, safe_fp, ty::UNIT]);
        let cl_free = tcx.mk(tk::CLOSURE, 100, cl_args);
        let cl_cap = tcx.mk(tk::CLOSURE, 101, cl_args);
        tcx.freeze();

        let mut w = empty_world(6);
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::FN, 0, 0),
            def(dk::FN, 0, 0),
            def(dk::FN, 0, 0),
            def(dk::FN, 0, 0),
            def(dk::FN, 0, 0),
        ];
        (w.ty_of[1], w.ty_of[2], w.ty_of[3], w.ty_of[4], w.ty_of[5]) = (safe_fp, unsafe_fp, c_fp, c_var_fp, safe_fp);
        let f = empty_facts(&w);
        let lang = Lang::new(&f);
        let b = Ast::fn_body(5, 0, 0, |_, _, _| {});

        for (from, to, expect_ok) in [
            (unsafe_def, safe_fp, false),  // unsafe fn -> safe fn
            (c_def, safe_fp, false),       // extern "C" fn -> Rust fn
            (c_var_def, c_fp, false),      // variadic -> non-variadic
            (safe_def, unsafe_fp, true),   // safe fn -> unsafe fn
            (c_def, c_fp, true),           // extern "C" fn -> extern "C" fn
            (cl_cap, safe_fp, false),      // capturing closure -> fn()
            (cl_free, safe_1_fp, false),   // wrong arity closure -> fn(u8)
            (cl_free, c_fp, false),        // closure -> extern "C" fn()
            (cl_free, safe_fp, true),      // non-capturing closure -> fn()
            (cl_free, unsafe_fp, true),    // non-capturing closure -> unsafe fn()
        ] {
            let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b]);
            chk.cl_upvars.insert(100, false);
            chk.cl_upvars.insert(101, true);
            chk.push(crate::cx::pk::COERCE, 0, 0, from, to, crate::cx::cm::PLAIN);
            chk.run();
            let (_, verdicts) = chk.typed_with_verdicts(false);
            if expect_ok {
                assert_eq!(verdicts, vec![Verdict::Clean], "expected clean for {from} -> {to}");
            } else {
                assert!(matches!(verdicts[0], Verdict::TypeError(_)), "expected TypeError for {from} -> {to}, got {:?}", verdicts[0]);
            }
        }
    }

    /// P0 #6: eager unsatisfied trait bounds (`E0277`), value-to-`!` coercions, invalid casts, and unrelated errors in
    /// bodies touching `{unsupported:}` must NOT be silently accepted.
    #[test]
    fn rejects_eager_oblig_value_to_never_invalid_casts_and_keeps_unrelated_errors() {
        use concorde_ty::consts::pk as ppk;
        use concorde_ty::solve_cpu::world::Pred;

        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        let u8_ty = ty::UINT0;
        let i32_ty = ty::INT0 + 2;
        let f64_ty = ty::FLOAT0 + 2;
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let no_ty = tcx.mk(tk::ADT, 1, empty);
        let tr_args = tcx.intern_list(&[p0]);
        let req_sig = fn_sig(&mut tcx, &[p0], ty::UNIT);
        let never_sig = fn_sig(&mut tcx, &[], ty::NEVER);
        let unit_sig = fn_sig(&mut tcx, &[], ty::UNIT);
        let r_i32 = tcx.mk(tk::REF, i32_ty, 0);
        let pm_i32 = tcx.mk(tk::PTR_MUT, i32_ty, 0);
        let pc_i32 = tcx.mk(tk::PTR_CONST, i32_ty, 0);
        let unsup_ty = tcx.mk(tk::ERROR, 1, 0);
        tcx.freeze();

        let mut w = empty_world(6);
        w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: tr_args, b: 2 });
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::STRUCT, 0, 0), // 1: No
            def(dk::TRAIT, 0, 0),  // 2: MyTrait
            def(dk::FN, 0, 0),     // 3: fn req<T: MyTrait>(_: T)
            def(dk::FN, 0, 0),     // 4: fn div() -> !
            def(dk::FN, 0, 0),     // 5: fn test()
        ];
        w.gen_total[2] = 1;
        (w.gen_total[3], w.gen_own[3], w.pred_first[3], w.pred_count[3], w.ty_of[3]) = (1, 1, 0, 1, req_sig);
        (w.ty_of[4], w.ty_of[5]) = (never_sig, unit_sig);
        let mut f = empty_facts(&w);
        for name in ["m", "No", "MyTrait", "req", "div", "test"] {
            f.paths.push_child(NONE, name);
        }
        let lang = Lang::new(&f);

        // 1. Eager E0277: `No: MyTrait` does not hold -> strict Verdict::TypeError.
        let b_oblig = Ast::fn_body(5, 0, 0, |_, _, _| {});
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_oblig]);
        let l = chk.s.tcx.intern_list(&[no_ty]);
        chk.push(crate::cx::pk::OBLIG, 0, 0, 2, l, 0);
        chk.run();
        let (_, v) = chk.typed_with_verdicts(false);
        assert!(matches!(&v[0], Verdict::TypeError(m) if m.contains("not satisfied")), "expected E0277, got {:?}", v[0]);

        // 2. Value -> `!` coercion (`5u8` where `!` is expected) -> strict Verdict::TypeError.
        let b_nev = Ast::fn_body(4, 0, 0, |a, blk, _| {
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, st| {
                let n = a.lit(st, lit::INT, 5);
                a.0.suffix[n as usize] = 0;
            });
        });
        f.syms.push("u8".into());
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_nev]);
        chk.run();
        let (_, v) = chk.typed_with_verdicts(false);
        assert!(matches!(v[0], Verdict::TypeError(_)), "expected value->! TypeError, got {:?}", v[0]);

        // 3. Invalid CPU casts (`bool as f64`, `i32 as bool`, `i32 as char`, `&i32 as *mut i32`) rejected; valid accepted.
        let mut b_cast = Body { def: 5, ..Default::default() };
        let cast_node = push(&mut b_cast, k::E_CAST, 0, 0, NONE);
        let op_node = push(&mut b_cast, k::E_TUPLE, 0, 0, cast_node);
        b_cast.size[cast_node as usize] = 2;
        b_cast.size[op_node as usize] = 1;
        for (from, to, expect_ok) in [
            (ty::BOOL, f64_ty, false),
            (i32_ty, ty::BOOL, false),
            (i32_ty, ty::CHAR, false),
            (r_i32, pm_i32, false),
            (u8_ty, ty::CHAR, true),
            (i32_ty, f64_ty, true),
            (r_i32, pc_i32, true),
        ] {
            let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_cast]);
            chk.ty[op_node as usize] = from;
            chk.ty[cast_node as usize] = to;
            let idx = chk.pend.len();
            chk.push(crate::cx::pk::CAST, 0, cast_node, to, 0, 0);
            assert_eq!(chk.fire_cast(idx), crate::fire::Fire::Done);
            let (_, v) = chk.typed_with_verdicts(false);
            if expect_ok {
                assert_eq!(v, vec![Verdict::Clean], "expected clean cast {from} as {to}");
            } else {
                assert!(matches!(v[0], Verdict::TypeError(_)), "expected invalid cast TypeError for {from} as {to}, got {:?}", v[0]);
            }
        }

        // 4. Unrelated real error is NOT silenced when the same body also has an `{unsupported:}` error.
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_oblig]);
        chk.type_err(0, crate::errors::ek::MISMATCH, 0, unsup_ty, u8_ty);
        chk.type_err(0, crate::errors::ek::MISMATCH, 0, ty::BOOL, u8_ty);
        let (_, v) = chk.typed_with_verdicts(false);
        assert!(matches!(v[0], Verdict::TypeError(_)), "unrelated error must not be silenced, got {:?}", v[0]);
    }

    /// `coerce_unsized_holds` must evaluate `where` clauses (not header-only select), so `Pin<&i32> -> Pin<&mut i32>`
    /// cannot bypass checking via `impl<P: CoerceUnsized<U>, U> CoerceUnsized<Pin<U>> for Pin<P>`.
    #[test]
    fn coerce_unsized_evaluates_where_clauses_rejects_pin_ref_to_mut() {
        use concorde_ty::consts::pk as ppk;
        use concorde_ty::solve_cpu::consts::lk;
        use concorde_ty::solve_cpu::world::Pred;

        let mut tcx = base_tcx();
        let i32_ty = ty::INT0 + 2;
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let p1 = tcx.mk(tk::PARAM, 1, 0);
        let pin_p0 = tcx.adt(1, &[p0]);
        let pin_p1 = tcx.adt(1, &[p1]);
        let cu_pin_args = tcx.intern_list(&[pin_p0, pin_p1]);
        let cu_where_args = tcx.intern_list(&[p0, p1]);
        let r_i32 = tcx.mk(tk::REF, i32_ty, 0);
        let rm_i32 = tcx.mk(tk::REF_MUT, i32_ty, 0);
        let pin_r = tcx.adt(1, &[r_i32]);
        let pin_rm = tcx.adt(1, &[rm_i32]);
        let sig = fn_sig(&mut tcx, &[], ty::UNIT);
        tcx.freeze();

        let simp_pin = simp_of(&tcx, pin_p0);
        let mut w = empty_world(5);
        w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: cu_where_args, b: 2 });
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::STRUCT, 0, 0), // 1: Pin<P>
            def(dk::TRAIT, 0, 0),  // 2: CoerceUnsized<U>
            def(dk::IMPL, 0, 0),   // 3: impl<P, U> CoerceUnsized<Pin<U>> for Pin<P> where P: CoerceUnsized<U>
            def(dk::FN, 0, 0),     // 4: fn test()
        ];
        (w.gen_total[1], w.gen_own[1]) = (1, 1);
        w.gen_total[2] = 2;
        w.lang[2] = lk::COERCE_UNSIZED as u8;
        w.lang_def[lk::COERCE_UNSIZED as usize - 1] = 2;
        (w.gen_total[3], w.gen_own[3], w.impl_trait[3], w.ty_of[3]) = (2, 2, 2, pin_p0);
        (w.pred_first[3], w.pred_count[3], w.ty_of[4]) = (0, 1, sig);
        w.impls.push(impl_rec(3, 2, pin_p0, simp_pin, cu_pin_args));
        w.tent = vec![[2, simp_pin, 0]];
        w.tseg[2] = [0, NONE, 1];

        let f = empty_facts(&w);
        let mut lang = Lang::new(&f);
        lang.pin = 1;
        let b = Ast::fn_body(4, 0, 0, |_, _, _| {});
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.push(crate::cx::pk::COERCE, 0, 0, pin_r, pin_rm, crate::cx::cm::PLAIN);
        chk.run();
        let (_, v) = chk.typed_with_verdicts(false);
        assert!(matches!(v[0], Verdict::TypeError(_)), "Pin<&i32> -> Pin<&mut i32> must fail, got {:?}", v[0]);
    }

    /// Wave 51: `E_FORMAT_ARGS` checks `Display`/`Debug`/etc. obligations and dynamic width `usize`.
    #[test]
    fn format_args_checks_display_debug_and_usize_width() {
        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        let no_fmt = tcx.mk(tk::ADT, 1, empty);
        let ok_fmt = tcx.mk(tk::ADT, 2, empty);
        let args_adt = tcx.mk(tk::ADT, 3, empty);
        let disp_args = tcx.intern_list(&[ok_fmt]);
        let sig_bad = fn_sig(&mut tcx, &[no_fmt], args_adt);
        let sig_ok = fn_sig(&mut tcx, &[ok_fmt, ty::UINT0 + 5], args_adt);
        tcx.freeze();

        let simp_ok = simp_of(&tcx, ok_fmt);
        let mut w = empty_world(9);
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::STRUCT, 0, 0), // 1: NoFmt
            def(dk::STRUCT, 0, 0), // 2: OkFmt
            def(dk::STRUCT, 0, 0), // 3: Arguments
            def(dk::TRAIT, 0, 0),  // 4: Display
            def(dk::TRAIT, 0, 0),  // 5: Debug
            def(dk::IMPL, 0, 0),   // 6: impl Display for OkFmt
            def(dk::FN, 0, 0),     // 7: fn bad(x: NoFmt) -> Arguments
            def(dk::FN, 0, 0),     // 8: fn ok(x: OkFmt, w: usize) -> Arguments
        ];
        (w.gen_total[4], w.gen_total[5]) = (1, 1);
        (w.impl_trait[6], w.ty_of[6], w.ty_of[7], w.ty_of[8]) = (4, ok_fmt, sig_bad, sig_ok);
        w.impls.push(impl_rec(6, 4, ok_fmt, simp_ok, disp_args));
        w.tent = vec![[4, simp_ok, 0]];
        w.tseg[4] = [0, NONE, 1];

        let mut f = empty_facts(&w);
        for name in ["m", "NoFmt", "OkFmt", "Arguments", "Display", "Debug", "impl_disp", "bad", "ok"] {
            f.paths.push_child(NONE, name);
        }
        let mut lang = Lang::new(&f);
        lang.arguments = 3;
        lang.fmt_traits[0] = 4; // Display
        lang.fmt_traits[1] = 5; // Debug

        // Bad: NoFmt with Display requirement -> strict E0277.
        let mut fmt_node = 0;
        let mut b_bad = Ast::fn_body(7, 0, 1, |a, blk, ps| {
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, st| {
                fmt_node = a.wrap(k::E_FORMAT_ARGS, 0, 0, st, |a, fa| {
                    a.local(fa, ps[0]);
                    fa
                });
            });
        });
        b_bad.fmt_reqs.push((fmt_node, 0, 0));
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_bad]);
        chk.run();
        let (typed, v) = chk.typed_with_verdicts(false);
        assert!(matches!(&v[0], Verdict::TypeError(m) if m.contains("not satisfied")), "got {:?}", v[0]);
        assert_eq!(crate::errors::ek::code(typed[0].errors[0].kind), Some("E0277"));

        // Good: OkFmt with Display + usize dynamic width -> Clean.
        let mut fmt_node_ok = 0;
        let mut b_ok = Ast::fn_body(8, 0, 2, |a, blk, ps| {
            a.wrap(k::STMT_EXPR, 0, 0, blk, |a, st| {
                fmt_node_ok = a.wrap(k::E_FORMAT_ARGS, 0, 0, st, |a, fa| {
                    a.local(fa, ps[0]);
                    a.local(fa, ps[1]);
                    fa
                });
            });
        });
        b_ok.fmt_reqs.push((fmt_node_ok, 0, 0));
        b_ok.fmt_reqs.push((fmt_node_ok, 1, crate::ast::FMT_USIZE));
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b_ok]);
        chk.run();
        assert_eq!(chk.typed_with_verdicts(false).1, vec![Verdict::Clean]);
    }

    /// Wave 51: normal user errors (`NO_METHOD`, `UNRESOLVED`, `NO_FIELD`, `NO_STRUCT_FIELD`) drop `unsupported:`,
    /// attach rustc error codes, never leak raw AST kind names, and suppress cascade errors in the same body.
    #[test]
    fn diagnostics_polish_codes_no_unsupported_and_cascade_suppression() {
        use crate::errors::{ek, human_node_kind};

        assert_eq!(ek::code(ek::MISMATCH), Some("E0308"));
        assert_eq!(ek::code(ek::OBLIG), Some("E0277"));
        assert_eq!(ek::code(ek::NO_METHOD), Some("E0599"));
        assert_eq!(ek::code(ek::UNRESOLVED), Some("E0425"));
        assert_eq!(ek::code(ek::NO_FIELD), Some("E0609"));
        assert_eq!(ek::code(ek::NO_STRUCT_FIELD), Some("E0560"));
        assert_eq!(ek::code(ek::ARGS), Some("E0061"));
        assert!(!human_node_kind(k::E_TRY).contains("E_"));
        assert!(!human_node_kind(k::PAT_IDENT).contains("PAT_"));
        assert!(!human_node_kind(k::E_CALL).contains("E_"));

        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        let s_ty = tcx.mk(tk::ADT, 1, empty);
        let sig = fn_sig(&mut tcx, &[s_ty], ty::UNIT);
        tcx.freeze();

        let mut w = empty_world(3);
        w.defs = vec![def(dk::MOD, NONE, 0), def(dk::STRUCT, 0, 0), def(dk::FN, 0, 0)];
        w.ty_of[2] = sig;
        let mut f = empty_facts(&w);
        for name in ["m", "MyStruct", "test"] {
            f.paths.push_child(NONE, name);
        }
        f.syms = vec!["bogus".into(), "nope".into(), "missing_var".into()];
        let lang = Lang::new(&f);

        // Chained missing method `x.bogus().nope()` must report ONE clean E0599 without `unsupported:` or cascades.
        let b_meth = Ast::fn_body(2, 0, 1, |a, blk, ps| {
            a.wrap(k::STMT_SEMI, 0, 0, blk, |a, st| {
                a.wrap(k::E_METHOD, 0, 0, st, |a, m2| {
                    a.wrap(k::E_METHOD, 0, 0, m2, |a, m1| {
                        a.local(m1, ps[0]);
                        a.node(k::PATH_SEG, 0, 0, m1);
                    });
                    a.node(k::PATH_SEG, 0, 1, m2);
                });
            });
        });
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx.clone()), &lang, vec![&b_meth]);
        chk.run();
        let (typed, v) = chk.typed_with_verdicts(false);
        assert!(matches!(v[0], Verdict::TypeError(_)), "expected TypeError, got {:?}", v[0]);
        assert_eq!(typed[0].errors.len(), 1, "chained missing method must not cascade: {:?}", typed[0].errors);
        assert_eq!(ek::code(typed[0].errors[0].kind), Some("E0599"));
        assert!(!typed[0].errors[0].msg.contains("unsupported:"), "{}", typed[0].errors[0].msg);
        assert!(typed[0].errors[0].msg.contains("no method named `bogus`"), "{}", typed[0].errors[0].msg);

        // Unresolved path must report E0425 without `unsupported:` or `(res ..., words ...)`.
        let b_unres = Ast::fn_body(2, 0, 1, |a, blk, _| {
            a.wrap(k::STMT_SEMI, 0, 0, blk, |a, st| {
                a.wrap(k::E_PATH, 0, 0, st, |a, p| {
                    a.node(k::PATH_SEG, 0, 2, p);
                });
            });
        });
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b_unres]);
        chk.run();
        let (typed, v) = chk.typed_with_verdicts(false);
        assert!(matches!(v[0], Verdict::TypeError(_)), "expected TypeError, got {:?}", v[0]);
        assert_eq!(typed[0].errors.len(), 1, "unresolved path must not cascade: {:?}", typed[0].errors);
        assert_eq!(ek::code(typed[0].errors[0].kind), Some("E0425"));
        assert!(typed[0].errors[0].msg.contains("cannot find value `missing_var`"));
        assert!(!typed[0].errors[0].msg.contains("words"));
    }

    /// Wave 51: `unsize_hint` emits auto-trait obligations for `dyn Trait + Send`, and `is_upcast` rejects adding
    /// an unproven `+ Send` auto trait during trait upcasting.
    #[test]
    fn unsize_and_upcast_enforce_dyn_auto_traits() {
        use concorde_ty::solve_cpu::consts::dyf;

        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        let s_ty = tcx.mk(tk::ADT, 1, empty);
        let l_sub = tcx.intern_list(&[2, 0, 0, 0]);
        let l_super_send = tcx.intern_list(&[3, 1, 4, 0, 0]);
        let l_sub_send = tcx.intern_list(&[2, 1, 4, 0, 0]);
        let dyn_sub = tcx.mk(tk::DYN, l_sub, 0);
        let dyn_super_send = tcx.mk(tk::DYN, l_super_send, 0);
        let dyn_sub_send = tcx.mk(tk::DYN, l_sub_send, 0);
        let sig = fn_sig(&mut tcx, &[], ty::UNIT);
        tcx.freeze();

        let mut w = empty_world(6);
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::STRUCT, 0, 0), // 1: S
            def(dk::TRAIT, 0, 0),  // 2: Sub
            def(dk::TRAIT, 0, 0),  // 3: Super
            def(dk::TRAIT, 0, 0),  // 4: Send (auto)
            def(dk::FN, 0, 0),     // 5: fn test
        ];
        w.dflags[4] = dyf::AUTO;
        w.ty_of[5] = sig;
        let f = empty_facts(&w);
        let lang = Lang::new(&f);
        let b = Ast::fn_body(5, 0, 0, |_, _, _| {});

        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        let before = chk.pend.len();
        chk.unsize_hint(0, s_ty, dyn_super_send);
        let pushed_send = chk.pend[before..].iter().any(|p| p.kind == crate::cx::pk::OBLIG && p.a == 4);
        assert!(pushed_send, "unsize_hint to `dyn Super + Send` must emit `Send` obligation");
        assert!(chk.is_upcast(dyn_sub_send, dyn_super_send), "dyn Sub + Send -> dyn Super + Send is valid");
        assert!(!chk.is_upcast(dyn_sub, dyn_super_send), "dyn Sub -> dyn Super + Send must be rejected");
    }

    /// Wave 51: post-`Completer` auto-trait re-check catches a closure capturing a `!Send` local when passed to
    /// `fn req_send<F: Send>(_: F)` (modeling `std::thread::spawn(move || drop(rc))`).
    #[test]
    fn closure_post_capture_auto_trait_recheck_rejects_non_send_capture() {
        use concorde_ty::consts::pk as ppk;
        use concorde_ty::solve_cpu::consts::dyf;
        use concorde_ty::solve_cpu::world::Pred;

        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let not_send = tcx.mk(tk::ADT, 1, empty);
        let send_p0 = tcx.intern_list(&[p0]);
        let send_ns = tcx.intern_list(&[not_send]);
        let req_sig = fn_sig(&mut tcx, &[p0], ty::UNIT);
        let test_sig = fn_sig(&mut tcx, &[not_send], ty::UNIT);
        tcx.freeze();

        let simp_ns = simp_of(&tcx, not_send);
        let mut w = empty_world(6);
        w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: send_p0, b: 2 });
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::STRUCT, 0, 0), // 1: NotSend
            def(dk::TRAIT, 0, 0),  // 2: Send (auto)
            def(dk::IMPL, 0, 0),   // 3: impl !Send for NotSend
            def(dk::FN, 0, 0),     // 4: fn req_send<F: Send>(_: F)
            def(dk::FN, 0, 0),     // 5: fn test(x: NotSend)
        ];
        w.dflags[2] = dyf::AUTO;
        w.gen_total[2] = 1;
        (w.impl_trait[3], w.ty_of[3]) = (2, not_send);
        let mut neg_im = impl_rec(3, 2, not_send, simp_ns, send_ns);
        neg_im.flags |= concorde_ty::index::iflag::NEG;
        w.impls.push(neg_im);
        w.tent = vec![[2, simp_ns, 0]];
        w.tseg[2] = [0, NONE, 1];
        (w.gen_total[4], w.gen_own[4], w.pred_first[4], w.pred_count[4], w.ty_of[4]) = (1, 1, 0, 1, req_sig);
        w.ty_of[5] = test_sig;

        let mut f = empty_facts(&w);
        for name in ["m", "NotSend", "Send", "neg_impl", "req_send", "test"] {
            f.paths.push_child(NONE, name);
        }
        let lang = Lang::new(&f);

        let b = Ast::fn_body(5, 0, 1, |a, blk, ps| {
            a.wrap(k::STMT_SEMI, 0, 0, blk, |a, st| {
                a.wrap(k::E_CALL, 0, 0, st, |a, call| {
                    a.def_path(call, 4);
                    a.wrap(k::E_CLOSURE, k::F_MOVE, 0, call, |a, cl| {
                        a.wrap(k::E_BLOCK, 0, 0, cl, |a, cblk| {
                            a.wrap(k::STMT_SEMI, 0, 0, cblk, |a, cs| {
                                a.local(cs, ps[0]);
                            });
                        });
                    });
                });
            });
        });

        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (typed, v) = chk.typed_with_verdicts(false);
        assert!(matches!(&v[0], Verdict::TypeError(m) if m.contains("not satisfied")), "expected !Send E0277, got {:?}", v[0]);
        assert_eq!(crate::errors::ek::code(typed[0].errors[0].kind), Some("E0277"));
    }
}
