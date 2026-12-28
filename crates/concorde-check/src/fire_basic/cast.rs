//! Explicit `as` cast checking (`fire_cast`).

use crate::ast::{k, lit};
use crate::cx::{Chk, pk};
use crate::errors::ek;
use crate::fire::Fire;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{tk, ty};

/// Whether a fn item of header `src` reifies to a fn pointer of header `dst`: the same ABI and variadicity, and safe
/// to `unsafe` at most (rustc's `ReifyFnPointer` + `UnsafeFnPointer`).
pub(super) fn fn_hdr_coerces(src: u32, dst: u32) -> bool {
    use concorde_ty::consts::fnh;
    src >> fnh::ABI_SHIFT == dst >> fnh::ABI_SHIFT
        && (src & fnh::VARIADIC) == (dst & fnh::VARIADIC)
        && (src & fnh::UNSAFE == 0 || dst & fnh::UNSAFE != 0)
}


impl Chk<'_> {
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
            // Wait while the operand's outer type is still an unresolved variable (e.g. a pending `pk::CALL` like
            // `checked::from_bytes(aligned_bytes) as *const NonZeroU32`) so ref-to-ptr coercion sees `&?T` and unifies
            // `?T = NonZeroU32` instead of discarding the cast before the call fires!
            if self.is_unresolved_var(from) && self.phase < 2 {
                return Fire::Wait;
            }
            let coerces = matches!(
                (self.kind(from), self.kind(target)),
                (tk::REF_MUT | tk::PTR_MUT, _) | (tk::REF | tk::PTR_CONST, tk::PTR_CONST)
            );
            if coerces {
                let fp = self.shallow(self.ent(from)[1]);
                // An earlier cast whose target defines `from` / `fp` (either nested `(... as *const _) as *const u8`
                // or via a local `let ptr = &*m.data as *const _; ptr as *const u8`) must run first so its source
                // pointee decides `fp` before this outer raw-pointer cast runs!
                if self.is_unresolved_var(fp)
                    && self.has_live_pend(p.body, |this, j, q| {
                        j != i && q.kind == pk::CAST && {
                            let qa = this.shallow(q.a);
                            qa == from
                                || (matches!(this.kind(qa), tk::PTR_CONST | tk::PTR_MUT)
                                    && this.shallow(this.ent(qa)[1]) == fp)
                        }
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
                    // References (`&?T as *const U`) must coerce with equal pointees (phase 1), whereas raw-pointer
                    // casts (`*mut ?X as *mut Entry<T>`, e.g. `Box::into_raw(iter.collect()) as *mut _`) allow
                    // differing pointees (`[Entry<T>]` -> `Entry<T>`) and must wait until phase 2 so trait obligations
                    // like `FromIterator` resolve `?X` first!
                    let min_phase = if matches!(self.kind(from), tk::REF | tk::REF_MUT) { 1 } else { 2 };
                    if self.phase < min_phase {
                        return Fire::Wait;
                    }
                    if self.drain_own_resolves(fp) {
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
            if (self.kind(tp) == tk::DYN || self.kind(target) == tk::REF_MUT) && self.is_infer(from) && self.phase == 0
            {
                return Fire::Wait;
            }
            if self.kind(tp) == tk::SLICE
                && matches!(self.kind(from), tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT)
            {
                let (te, fp) = (self.ent(tp)[1], self.shallow(self.ent(from)[1]));
                // (Either way: `&mut [] as *mut _` into a `*mut [isize]` gives the empty array its element type.)
                if self.kind(fp) == tk::ARRAY {
                    let fe = self.ent(fp)[1];
                    self.unify(te, fe);
                } else if self.kind(fp) == tk::SLICE {
                    let fe = self.ent(fp)[1];
                    if self.is_unresolved_var(fe) || self.is_unresolved_var(te) {
                        // Raw-pointer slice casts (`*mut [MaybeUninit<T>] as *mut [T]`) allow differing element types,
                        // so wait until phase 2 before unifying an unresolved raw-slice element type with the target.
                        if matches!(self.kind(from), tk::PTR_CONST | tk::PTR_MUT) {
                            if self.phase < 2 {
                                return Fire::Wait;
                            }
                            if self.is_unresolved_var(fe) && self.drain_own_resolves(fe) {
                                return Fire::Wait;
                            }
                        }
                        self.unify(te, fe);
                    }
                } else if self.is_unresolved_var(fp) && self.phase < 2 {
                    return Fire::Wait;
                } else if self.is_unresolved_var(fp) && matches!(self.kind(from), tk::REF | tk::REF_MUT) {
                    self.unify(tp, fp);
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
            } else if self.kind(tp) == tk::DYN
                && matches!(self.kind(from), tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT)
                && !(self.kind(from) == tk::REF && matches!(self.kind(target), tk::REF_MUT | tk::PTR_MUT))
            {
                let fp = self.shallow(self.ent(from)[1]);
                if self.is_infer(fp) && self.phase == 0 {
                    return Fire::Wait;
                }
                if self.kind(fp) == tk::DYN {
                    if fp != tp && !self.upcast_unify(bi, fp, tp) && !self.drops_autos(fp, tp) {
                        // Same principal & auto traits (e.g. `dyn Assoc<A = u32> as dyn Assoc<A = bool>` or `_` holes):
                        // unify the two `dyn` types; otherwise reject unrelated traits / downcasts / added auto traits.
                        self.unify(fp, tp);
                    }
                } else if !matches!(self.kind(fp), tk::ERROR | tk::NEVER) {
                    let mut src = fp;
                    if matches!(self.kind(from), tk::REF | tk::REF_MUT)
                        && matches!(self.kind(target), tk::REF | tk::REF_MUT)
                        && !self.is_infer(fp)
                    {
                        let l = self.list(self.ent(tp)[1]);
                        let parts = concorde_ty::solve_cpu::tcx::dyn_parts(&l);
                        if parts.principal != crate::ast::NONE && parts.principal != 0 {
                            let mut args = vec![fp];
                            args.extend_from_slice(&l[parts.args.clone()]);
                            if self.solve_trait(bi, parts.principal, &args, false) == concorde_ty::solve_cpu::Status::No
                            {
                                let (steps, _) = self.autoderef(bi, fp);
                                for (st, _) in steps.into_iter().skip(1) {
                                    let st = self.shallow(st);
                                    if matches!(self.kind(st), tk::DYN | tk::ERROR) {
                                        src = st;
                                        break;
                                    }
                                    args[0] = st;
                                    if self.solve_trait(bi, parts.principal, &args, false)
                                        != concorde_ty::solve_cpu::Status::No
                                    {
                                        src = st;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if !matches!(self.kind(src), tk::DYN | tk::ERROR) {
                        self.unsize_hint(bi, src, tp);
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
                if let Some((sx, sy)) = self.pin_unsize(from, target) {
                    if self.is_infer(sx) && self.phase == 0 {
                        return Fire::Wait;
                    }
                    if self.kind(sy) == tk::SLICE {
                        self.unify_array_slice(sx, sy);
                    } else if self.kind(sy) == tk::DYN {
                        if self.kind(sx) == tk::DYN {
                            if !self.upcast_unify(bi, sx, sy) {
                                let _ = self.drops_autos(sx, sy);
                            }
                        } else {
                            self.unsize_hint(bi, sx, sy);
                        }
                    }
                } else if !self.adt_coerces(et[1]) {
                    self.unify(from, target);
                } else if let (Some(fa), Some(ta)) =
                    (self.list_ref(ef[2]).first().copied(), self.list_ref(et[2]).first().copied())
                {
                    let (sf, st) = (self.shallow(fa), self.shallow(ta));
                    if self.kind(sf) == tk::ARRAY && self.kind(st) == tk::SLICE {
                        self.unify_array_slice(sf, st);
                    } else if self.kind(st) == tk::DYN {
                        if self.kind(sf) == tk::DYN {
                            if sf != st && !self.upcast_unify(bi, sf, st) && !self.drops_autos(sf, st) {
                                self.unify(sf, st);
                            }
                        } else {
                            if self.is_infer(sf) && self.phase == 0 {
                                return Fire::Wait;
                            }
                            self.unsize_hint(bi, sf, st);
                        }
                    }
                }
            }
        }
        // `[] as [u8; 0]`, `[1, 2] as [u8; 2]`, `(1, 2) as (u8, u16)`: an identity cast between arrays or tuples
        // unifies source and target so `[] as [u8; 0]` binds `[?T; 0]` to `[u8; 0]` instead of falling back to
        // `[(); 0]` (e.g. `http::header::value::HeaderValue::from_static`).
        if matches!(self.kind(target), tk::ARRAY | tk::TUPLE) {
            let from = self.shallow(self.ty[(base + first_op) as usize]);
            if self.is_infer(from) && self.phase == 0 {
                return Fire::Wait;
            }
            if self.kind(from) == self.kind(target) {
                self.unify(from, target);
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
                    tk::PTR_MUT | tk::REF_MUT => fk == tk::REF,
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

}
