//! Coercion sites (`fire_coerce`), reference/pointer/Pin/ADT unsizing coercions.

use super::cast::fn_hdr_coerces;
use crate::ast::{NONE, k};
use crate::cx::{Adj, Chk, cm, pk};
use crate::errors::ek;
use crate::fire::Fire;
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::Status;

impl Chk<'_> {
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
        if from == to && (is_plain(fk) || matches!(fk, tk::ADT | tk::FN_PTR | tk::NEVER)) {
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
                } else if self.upcast_unify(bi, sa, sb) {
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
            // `Pin<Box<?T>>` to `Pin<Box<dyn Future>>` / `Pin<Box<[T]>>` / `Pin<Box<dyn Super>>` (`Pin`'s `CoerceUnsized`).
            (tk::ADT, tk::ADT) if let Some((sx, sy)) = self.pin_unsize(from, to) => {
                if self.is_infer(sx) {
                    return if self.phase == 0 { Fire::Wait } else { self.unify_coerce(from, to) };
                }
                if self.kind(sy) == tk::SLICE {
                    self.unify_array_slice(sx, sy);
                } else if self.kind(sx) == tk::DYN {
                    if !self.upcast_unify(bi, sx, sy) {
                        let _ = self.drops_autos(sx, sy);
                    }
                } else {
                    self.unsize_hint(bi, sx, sy);
                }
                self.record_adj(p.node, Adj::Unsize);
                Fire::Done
            }
            // `Box<dyn Tr + Send>` to `Box<dyn Tr>`: same pointer/vtable, no adjustment.
            (tk::ADT, tk::ADT) if self.adt_drops_autos(from, to) => Fire::Done,
            // `Box<?T>` to `Box<[U]>`: wait for `?T`, releasing expected-call args (rule 782).
            (tk::ADT, tk::ADT) if (self.phase == 0 || self.pat_hold) && self.waits_for_unsize_source(from, to) => {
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
                if self.is_infer(sx) && (self.phase == 0 || self.pat_hold) {
                    // Release expected-call args (rule 782): an unsized target pointee is not an expected input.
                    self.release_expected_call(p.node);
                    return Fire::Wait;
                }
                if self.is_infer(sx) && !self.is_lit_var(sx) {
                    return self.unify_coerce(from, to);
                }
                if self.kind(sy) == tk::DYN {
                    if !self.upcast_unify(bi, sx, sy) && !self.drops_autos(sx, sy) {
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
        if (!self.is_infer(to0) || self.phase >= 1) && self.drain_own_resolves(p.a) {
            return self.fire_coerce(i);
        }
        // A live `pk::CALL` / `pk::METHOD` on this node (`exit_rustc(code) -> !` coerced to a tuple in Phase 0, or
        // `let bar: Box<dyn Bar> = v.clone()` in Phase 1, or expected-call rule 782/1048): let the call fire before
        // unifying `?ret` directly with `to0`, preserving both `Adj::NeverToAny` and `Adj::Unsize` (rule 94).
        if !self.is_infer(to0) {
            let g = self.unparen_g(p.node);
            let is_call_node = matches!(self.node_kind(g), k::E_CALL | k::E_METHOD);
            let expected = self.expected_node(p.node);
            if is_call_node
                && (self.phase < 2 || expected)
                && self.has_live_pend(p.body, |_, _, q| q.node == g && matches!(q.kind, pk::CALL | pk::METHOD))
            {
                return Fire::Wait;
            }
            // Local whose `for`/`match`/`if let` pattern binding, iterator-item projection, or deref/field/index
            // expr (`*pkg` -> `*const Pkg`, `cur_mod = submod`, `*p = found` in `wesl`) is still live: wait before
            // unifying (even when `expected`) so `&Cow<str>` / `&&T` / `&T` coerces to `&str` / `&T` / `*const T`.
            if matches!(self.kind(to0), tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT)
                && self.phase < 2
                && (self.local_pat_live(bi, p.node)
                    || self.local_pending(bi, p.node)
                    || self.proj_decides(p.body, from)
                    || (matches!(self.node_kind(g), k::E_UNARY | k::E_FIELD | k::E_INDEX)
                        && self.has_live_pend(p.body, |_, _, q| {
                            q.node == g && matches!(q.kind, pk::DEREF | pk::UNOP | pk::FIELD | pk::INDEX)
                        })))
            {
                return Fire::Wait;
            }
            if expected {
                if is_call_node {
                    self.inf.drain_own(&mut self.s.tcx);
                    let a = self.shallow(p.a);
                    if !self.is_infer(a) {
                        return self.fire_coerce(i);
                    }
                    // Wait for a live projection deciding the call's return type (e.g. `CollectAndApply::Output` ->
                    // `&RawList` deref-coercing to `&[GenericArg]` in `impl_interner.rs:296`).
                    if self.phase < 2 && self.proj_decides(p.body, a) {
                        return Fire::Wait;
                    }
                }
                self.unify_now(p.a, p.b);
                return self.fire_coerce(i);
            }
        }
        // Argument whose input is still unresolved (rule 1045).
        if p.c == cm::PLAIN && self.is_unresolved_var(to0) && self.expected_node(p.node) && self.is_call_arg(p.node) {
            let n = p.node - self.bi[bi].base;
            self.release_expected(bi, n);
        }
        if self.phase >= 1 {
            if self.phase == 1 {
                // Multi-source arm / closure-return coercions (e.g. `#[instrument(ret)]`, `demand.rs:606`, `cmse.rs:22`):
                // only while `to0` is still unknown (never delay once `to0` is concrete, or for `{int}`/`{float}` vars):
                // wait while `pat_hold`, while another arm/return into `to` is already known (it will resolve `to` via
                // `coerce_many` without destroying this coercion site), or while an inner coercion targets `from`.
                if self.is_infer(to0)
                    && !matches!(self.ent(from)[2], 1 | 2)
                    && matches!(p.c, cm::ARM | cm::EXPECT)
                    && self.has_other_arm_source(i)
                    && (self.pat_hold
                        || self.has_known_other_arm_source(i)
                        || self.has_live_pend(p.body, |s, j, q| {
                            j != i && q.kind == pk::COERCE && s.shallow(q.b) == from
                        }))
                {
                    return Fire::Wait;
                }
                // Assignment `*p = found` where both LHS (`pk::DEREF`/`FIELD`/`INDEX`) and RHS (`local_pending`)
                // are still infer vars in phase 1: wait so `&&T -> &T` deref coercion isn't destroyed by `?rhs = ?lhs`.
                if self.is_infer(to0)
                    && p.c == cm::ASSIGN
                    && (self.pat_hold
                        || self.local_pending(bi, p.node)
                        || self.has_live_pend(p.body, |s, _, q| {
                            matches!(q.kind, pk::DEREF | pk::FIELD | pk::INDEX)
                                && s.shallow(s.ty[q.node as usize]) == to0
                        }))
                {
                    return Fire::Wait;
                }
                // Untyped closure param passed to a `&T` parameter (`expr.rs:3370`: `.filter(|field| f(field))`):
                // wait through `pat_hold` so `.filter` binds `field: &&T` before deref-coercing to `&T`.
                if self.pat_hold
                    && matches!(self.kind(to0), tk::REF | tk::REF_MUT)
                    && self.is_untyped_closure_param(bi, p.node)
                {
                    return Fire::Wait;
                }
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
        // A reference whose pointee is still an unresolved variable (`&child.shape` before `pk::FIELD` resolves
        // `Box<Shape>`) must wait in phase 0 / `pat_hold` before unifying `?E = &?F` and bypassing deref coercion.
        if (self.phase == 0 || self.pat_hold) && matches!(fk, tk::REF | tk::REF_MUT) {
            let pt = self.ent(from)[1];
            if self.is_unresolved_var(pt) {
                return Fire::Wait;
            }
        }
        // An arm of an `if` / `match` in an expected position (a borrow's operand, an argument, a field's value, an
        // array element: rules 780, 781) waits in phase 0 for the type the position gives it, when it could unsize
        // (`&mut if c { Box::new(a) } else { Box::new(b) }` against `&mut Box<dyn Tr>`; `f(if c { Box::new(D) } else {
        // Box::new(S) })` against `Box<dyn Debug>`: the first arm decided the `if`'s type and the second was stored as
        // that type). A block's tail does the same (`cm::TAIL`, also for fn items / closures that may reify to an
        // expected `fn(...)` pointer). Fn items and closures meet by their own rule (`coerce_many`).
        // (A pointer to something unsized already, `Box<dyn Tr>`, `&[T]`, `&str`, has nothing left to unsize to: it
        // decides at once. Waiting let a later statement decide the type: `let mut v = vec![if c { b as Box<dyn Tr> }
        // else { .. }].pop().unwrap(); .. v = Box::new(String::new());` made it a `Box<String>`.)
        let smart_ptr =
            fk == tk::ADT && (self.ent(from)[1] == self.lang.boxed || self.adt_coerces(self.ent(from)[1]));
        let unsizes =
            (matches!(fk, tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT) || smart_ptr) && !self.points_to_unsized(from);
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
            matches!(fk, tk::REF | tk::REF_MUT | tk::FN_DEF | tk::FN_PTR | tk::CLOSURE | tk::PTR_MUT | tk::PTR_CONST)
                || smart_ptr;
        if pointer_like
            && (p.c == cm::ARM
                || (p.c == cm::EXPECT
                    && self.phase >= 1
                    && (self.in_array(p.node) || self.has_other_arm_source(i))))
        {
            let epoch = self.scratch_tmp.arm_wait_epoch;
            if self.scratch_tmp.arm_wait.get(&(to, p.c)) == Some(&epoch) {
                return Fire::Wait;
            }
            let drains0 = self.inf.own_drains;
            match self.coerce_many(i) {
                crate::lub::Many::Ty(m) => {
                    self.unify_now(to, m);
                    let now = self.shallow(p.b);
                    if !self.is_infer(now) {
                        return self.fire_coerce(i);
                    }
                }
                crate::lub::Many::Wait => {
                    if self.inf.own_drains != drains0 {
                        self.scratch_tmp.arm_wait_epoch = self.scratch_tmp.arm_wait_epoch.wrapping_add(1);
                    }
                    let ep = self.scratch_tmp.arm_wait_epoch;
                    self.scratch_tmp.arm_wait.insert((to, p.c), ep);
                    return Fire::Wait;
                }
                crate::lub::Many::Open => {}
            }
        }
        // A site that waits for its target (a closure body, a borrowed tuple element) waits only when the source
        // could coerce to something else: a pointer, a fn item or closure (to a fn pointer), or a `CoerceUnsized`
        // smart pointer (`Box`, `Arc`, `Rc`, `Pin`, etc.) unless its pointee is already a slice/`str` (which cannot
        // unsize, upcast, or drop auto traits: `own = make(); &own` with `Box<[u32]>` decides `own` at once).
        let adt_coerces = fk == tk::ADT
            && (self.ent(from)[1] == self.lang.pin
                || (smart_ptr
                    && !self.list_ref(self.ent(from)[2]).first().copied().is_some_and(|a| {
                        let s = self.shallow(a);
                        matches!(self.kind(s), tk::SLICE | tk::STR)
                    })));
        let safe_fn_ptr =
            fk == tk::FN_PTR && self.s.tcx.list(self.ent(from)[1])[0] & concorde_ty::consts::fnh::UNSAFE == 0;
        let may_coerce = matches!(fk, tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::FN_DEF | tk::CLOSURE)
            || safe_fn_ptr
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
        if self.phase < 2
            && p.c == cm::ASSIGN
            && may_coerce
            && self.has_live_pend(p.body, |s, _, q| {
                matches!(q.kind, pk::DEREF | pk::FIELD | pk::INDEX) && s.shallow(s.ty[q.node as usize]) == to
            })
        {
            return Fire::Wait;
        }
        // Drain this body's queued equalities before checking projections or earlier live coercions targeting `to`,
        // because an earlier call in the same round (`vec!` -> `write_box_via_move`) may have queued `?elem == ?T`
        // while keeping `?T` an inference variable.
        let mut to = to;
        if (self.phase == 0 || self.pat_hold) && may_coerce {
            self.inf.drain_own(&mut self.s.tcx);
            to = self.shallow(p.b);
            if !self.is_infer(to) {
                return self.fire_coerce(i);
            }
        }
        // A target a pending projection decides (an input `<<T::A as Tr2>::B as Tr3>::C` that normalizes to `fn()
        // -> u8`, or `&[]` in `opt.map_or(&[], |xs| &xs[..])` unsizing to `&[T]`): rustc has normalized the signature
        // before it coerces. For array refs (`&[]`), also wait in phase 0 for a closure's `FnOnce::Output` or live
        // `cm::EXPECT`/`cm::ARM` coercion targeting `to`, while non-array sources like `ptr::null()` in
        // `superclass.map_or(ptr::null(), |c| c)` let `ptr::null()` decide `*const ?T` first.
        let target_proj = if self.is_array_ref(from) {
            self.proj_decides(p.body, to)
                || self.has_live_pend(p.body, |s, j, q| {
                    j != i
                        && q.kind == pk::COERCE
                        && matches!(q.c, cm::EXPECT | cm::ARM)
                        && s.shallow(q.b) == to
                })
        } else {
            self.non_closure_proj_decides(p.body, to)
        };
        let targets_to = |s: &mut Self, t: u32| {
            let st = s.shallow(t);
            st == to
                || (!s.is_infer(st)
                    && s.s.tcx.any_node(st, concorde_ty::consts::tf::HAS_INFER, &|tcx, y| {
                        tcx.kind(y) == tk::INFER && s.inf.shallow_ro(tcx, y) == to
                    }))
        };
        if (self.phase == 0 || self.pat_hold)
            && may_coerce
            && ((self.phase == 0 && target_proj)
                || self.has_live_pend(p.body, |s, j, q| {
                    j != i && q.kind == pk::COERCE && q.node < p.node && targets_to(s, q.b)
                }))
        {
            return Fire::Wait;
        }
        // Drain this body's queued equalities before letting a non-coercing source decide an unknown target.
        if self.phase == 0 && !may_coerce && self.drain_own_resolves(p.b) {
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
        // Drain this body's queued equalities before assuming `sa` is still unknown (e.g. `pk::FIELD` just fired
        // earlier in the same round on `&child.shape` / `&defining_use.arg_regions`).
        if self.is_infer(sa) && !self.is_infer(sb) && self.drain_own_resolves(a) {
            return self.fire_coerce(i);
        }
        // Borrow operand gets sized referent as expected type (rule 780).
        if self.is_infer(sa)
            && !self.is_infer(sb)
            && !matches!(self.kind(sb), tk::SLICE | tk::STR | tk::DYN | tk::PARAM)
            && self.borrow_of_ref_operand(p.node)
        {
            self.unify_now(a, b);
            return self.fire_coerce(i);
        }
        // Unsize/deref coercion needs source pointee first (through phase 0, `pat_hold` rule 704, or a live producer
        // targeting `sa` directly — never an unrelated body item, which would deadlock `let x; x = ...; x.m()`).
        if self.is_infer(sa) && !self.is_infer(sb) {
            if self.phase == 0 || self.pat_hold {
                return Fire::Wait;
            }
            if self.phase == 1
                && self.has_live_pend(p.body, |s, j, q| {
                    j != i
                        && ((q.kind == pk::COERCE && s.shallow(q.b) == sa)
                            || (matches!(q.kind, pk::FIELD | pk::METHOD | pk::CALL | pk::INDEX)
                                && q.node != NONE
                                && s.shallow(s.ty[q.node as usize]) == sa)
                            || (q.kind == pk::PROJ && s.shallow(q.b) == sa))
                })
            {
                return Fire::Wait;
            }
        }
        if self.phase == 0 && sa != sb && self.is_unresolved_var(sa) && self.is_unresolved_var(sb) {
            return Fire::Wait;
        }
        if matches!(p.c, cm::EXPECT | cm::ASSIGN)
            && self.is_infer(sb)
            && (self.phase == 0 || (p.c == cm::ASSIGN && self.pat_hold))
            && self.kind(sa) == tk::ARRAY
        {
            return Fire::Wait;
        }
        // Rule 782 / rule 720: expected call whose output holds this input's pointee `?T` waits for the output.
        if matches!(p.c, cm::POINTEE_OUT | cm::POINTEE_SHARED_OUT)
            && self.is_infer(sb)
            && self.phase == 0
            && self.arg_of_expected_call(p.node)
            && (self.is_unresolved_var(sa)
                || self.kind(sa) == tk::ARRAY
                || (self.deref_step(bi, sa).is_some()
                    && !(self.points_to_unsized(sa)
                        && self.kind(sa) == tk::ADT
                        && self.adt_coerces(self.ent(sa)[1]))))
        {
            return Fire::Wait;
        }
        if ((p.c == cm::SHARED_POINTEE && (self.phase == 0 || self.pat_hold))
            || (p.c == cm::POINTEE_SHARED_OUT && self.phase == 0))
            && self.is_infer(sb)
            && (self.is_unresolved_var(sa) || self.deref_step(bi, sa).is_some())
        {
            if self.drain_own_resolves(b) {
                return self.fire_coerce(i);
            }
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
        if self.upcast_unify(bi, sa, sb) {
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
            && ((self.kind(sa) != tk::DYN && (!self.is_infer(sa) || self.is_lit_var(sa))) || self.upcast_unify(bi, sa, sb))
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

    /// `Pin<P<X>>` to `Pin<P<dyn ..>>` with the same pointer ADT `P` (a box) or reference (`Pin<&mut F>` ->
    /// `Pin<&mut dyn Future>`, `Pin<&F>` -> `Pin<&dyn Future>`): the pointees `(X, dyn ..)`.
    pub(super) fn pin_unsize(&mut self, from: u32, to: u32) -> Option<(u32, u32)> {
        let (ef, et) = (self.ent(from), self.ent(to));
        let pin = self.lang.pin;
        if ef[1] != et[1] || ef[1] != pin || pin == crate::ast::NONE {
            return None;
        }
        let (x, y) = (*self.list_ref(ef[2]).first()?, *self.list_ref(et[2]).first()?);
        let (x, y) = (self.shallow(x), self.shallow(y));
        let (ex, ey) = (self.ent(x), self.ent(y));
        let (px, py) = if ex[0] == tk::ADT && ey[0] == tk::ADT && ex[1] == ey[1] {
            (*self.list_ref(ex[2]).first()?, *self.list_ref(ey[2]).first()?)
        } else if matches!(ex[0], tk::REF | tk::REF_MUT)
            && matches!(ey[0], tk::REF | tk::REF_MUT)
            && (ex[0] == ey[0] || (ex[0] == tk::REF_MUT && ey[0] == tk::REF))
        {
            (ex[1], ey[1])
        } else {
            return None;
        };
        let (px, py) = (self.shallow(px), self.shallow(py));
        let to_dyn = self.kind(py) == tk::DYN && self.kind(px) != tk::DYN;
        let upcast_dyn = self.kind(px) == tk::DYN
            && self.kind(py) == tk::DYN
            && px != py
            && (self.is_upcast(px, py) || self.drops_autos(px, py));
        // `Pin<Box<[T; N]>>` to `Pin<Box<[T]>>` (futures' `Box::pin([])` into a pinned boxed slice).
        let to_slice = self.kind(py) == tk::SLICE && (self.kind(px) == tk::ARRAY || self.is_infer(px));
        (to_dyn || upcast_dyn || to_slice).then_some((px, py))
    }

    fn eval_trait(&mut self, bi: usize, tr: u32, args: &[u32]) -> bool {
        let prev = self.use_eval;
        self.use_eval = true;
        let ok = self.solve_trait(bi, tr, args, false) == Status::Ok;
        self.use_eval = prev;
        ok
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
        // Guard against unsound `dyn A -> dyn B` inside nested smart pointers (e.g. `Pin<Box<dyn A>> -> Pin<Box<dyn B>>`).
        let (mut tx, mut ty_) = (rf, rt);
        for _ in 0..8 {
            let (ex, ey) = (self.ent(tx), self.ent(ty_));
            if ex[0] != ey[0] {
                break;
            }
            match ex[0] {
                tk::ADT if ex[1] == ey[1] && self.adt_coerces(ex[1]) => {
                    let (Some(&nx), Some(&ny)) = (self.list_ref(ex[2]).first(), self.list_ref(ey[2]).first()) else {
                        break;
                    };
                    (tx, ty_) = (nx, ny);
                }
                tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT => (tx, ty_) = (ex[1], ey[1]),
                tk::DYN => {
                    if tx != ty_ && !self.upcast_unify(bi, tx, ty_) && !self.drops_autos(tx, ty_) {
                        return false;
                    }
                    break;
                }
                _ => break,
            }
        }
        let tr = self.w.lang_def[concorde_ty::solve_cpu::consts::lk::COERCE_UNSIZED as usize - 1];
        tr != 0 && tr != concorde_ty::consts::NONE && self.eval_trait(bi, tr, &[rf, rt])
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
    pub(crate) fn adt_coerces(&self, def: u32) -> bool {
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

    /// Whether `from: CoerceShared<to>` holds (the unstable `reborrow`).
    fn coerces_shared(&mut self, bi: usize, from: u32, to: u32) -> bool {
        let tr = if self.lang.coerce_shared != 0 {
            self.lang.coerce_shared
        } else {
            self.f.lookup("core::marker::CoerceShared")
        };
        tr != u32::MAX && self.eval_trait(bi, tr, &[from, to])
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
    /// `dyn`, a struct ending in one) — or a nested `CoerceUnsized` smart pointer / reference / raw pointer to one
    /// (`Pin<?P>` to `Pin<Box<dyn Future>>`, `Pin<&[T]>`) — on the target side: the coercion may be an unsizing
    /// (`Box<[T; N]>` to `Box<[T]>`, `Box<S<A16>>` to `Box<S<dyn Tr>>`, `Pin<Box<F>>` to `Pin<Box<dyn Future>>`),
    /// so it waits for the source.
    fn waits_for_unsize_source(&mut self, from: u32, to: u32) -> bool {
        let Some((x, y)) = self.coerce_adt_first_args(from, to) else { return false };
        let tail = self.struct_tail(x);
        if !self.is_unresolved_var(tail) {
            return false;
        }
        if self.unsized_tail(y) {
            return true;
        }
        // `Pin<?P>` -> `Pin<Box<dyn Future>>` / `Pin<&[T]>`: `Pin` propagates `CoerceUnsized` through its pointer.
        // Only `Pin` does this (`Box<Box<T>>` does NOT unsize to `Box<Box<dyn Tr>>`: `ahash`'s `Box::new(Box::new(..))`).
        if self.ent(from)[1] != self.lang.pin {
            return false;
        }
        let sy = self.shallow(y);
        match self.kind(sy) {
            tk::ADT if self.adt_coerces(self.ent(sy)[1]) => {
                self.list_ref(self.ent(sy)[2]).first().copied().is_some_and(|p| self.unsized_tail(p))
            }
            tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT => self.unsized_tail(self.ent(sy)[1]),
            _ => false,
        }
    }

    /// `Box<[T; N]>` to `Box<[T]>` (a smart pointer of an array to the same of a slice).
    fn is_array_unsize_adt(&mut self, from: u32, to: u32) -> bool {
        let Some((x, y)) = self.coerce_adt_first_args(from, to) else { return false };
        let (sx, sy) = (self.shallow(x), self.shallow(y));
        self.kind(sx) == tk::ARRAY && self.kind(sy) == tk::SLICE
    }

}
