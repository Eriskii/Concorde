//! Expressions: places, adjustments, calls and their signatures' flows, operators, aggregates, closures' captures.

use crate::build::{
    B, BorrowRead, Gave, Op, OpK, SharedCache, SmallU32, VF_REF_ONLY_TOP, VF_SPLIT_FUTURE, VF_SPLIT_FUTURE_ITER,
    VF_SPLIT_ITER, VF_SPLIT_OUT, VF_SUMMARIZED, is_scalar_ty, push_flow,
};
use crate::ir::*;
use crate::sig::{ALL, INNER, OUT, TOP};
use concorde_check::ast::k;
use concorde_check::capture_place::{IMM, MUT, PK, UNIQUE, VALUE};
use concorde_check::cx::Adj;
use concorde_resolve::consts::{dk, pf, res};
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::tcx::FxMap;

/// Field keys for a field named by symbol whose position the walk could not find.
const NAMED_FIELD: u32 = 0x4000_0000;
/// The field key of every field of a union.
const UNION_FIELD: u32 = 0x3FFF_FFFF;

impl B<'_, '_> {
    pub fn nty(&self, n: u32) -> u32 {
        self.tb.ty.get(n as usize).copied().unwrap_or(0)
    }
    pub fn kind(&self, n: u32) -> u16 {
        self.tb.body.kind[n as usize]
    }
    pub fn fl(&self, n: u32) -> u32 {
        self.tb.body.flags[n as usize]
    }
    pub fn kids(&self, n: u32) -> concorde_check::ast::Kids {
        self.tb.body.kid_list(n)
    }

    #[inline]
    fn fn_edition(&self, d: u32) -> bool {
        let krate = self.cx.f.krate.get(d as usize).copied().unwrap_or(0);
        self.cx.f.crate_edition.get(krate as usize).map_or(self.edition_2024, |&e| e >= 2024)
    }

    /// If expression `n` is a direct argument to a non-constructor call or method call `p`,
    /// returns `(p, callee_def, arg_idx)` where `arg_idx < 32` matches `Sig` input numbering.
    fn parent_call_arg(&self, n: u32) -> Option<(u32, u32, usize)> {
        let p = self.tb.body.parent[n as usize];
        if p == concorde_check::ast::NONE {
            return None;
        }
        let kids = self.kids(p);
        let (def, arg_idx) = match self.kind(p) {
            k::E_CALL => {
                let pos = kids.get(1..)?.iter().position(|&x| x == n)?;
                let (def, ctor) = self.call_callee(p, kids[0], true);
                if ctor {
                    return None;
                }
                (def?, pos)
            }
            k::E_METHOD => {
                let pos = kids.get(2..)?.iter().position(|&x| x == n)?;
                (self.tb.callee.get(&p)?.0, 1 + pos)
            }
            _ => return None,
        };
        (arg_idx < 32).then_some((p, def, arg_idx))
    }

    /// Node `n`'s value: evaluated, adjusted, consumed.
    pub fn val_node(&mut self, n: u32) -> Result<u32, Gave> {
        let o = self.adj(n)?;
        Ok(self.consume(o, n))
    }

    /// Node `n` evaluated and adjusted, not consumed.
    pub fn adj(&mut self, n: u32) -> Result<Op, Gave> {
        // Cancel redundant shared `&(&T)` followed by a leading builtin `Adj::Deref { overloaded: false }`
        // (e.g. `self.layout_of_local(&self.frame(), ...)`): avoids merging `TOP` (`&self`) and `INNER` (`'tcx`)
        // into the outer borrow's `INNER` slot before immediately dereferencing it back to `&T`.
        if self.kind(n) == k::E_REF
            && self.fl(n) & (k::F_REF_MUT | k::F_REF_RAW) == 0
            && self.k.has_adj.get(n as usize).copied().unwrap_or(false)
            && let Some(adjs) = self.tb.adj.get(&n)
            && matches!(adjs.first(), Some(Adj::Deref { overloaded: false }))
            && (adjs.len() == 1 || matches!(adjs.get(1), Some(Adj::Deref { overloaded: false })))
            && let Some(&c) = self.kids(n).first()
            && self.cx.tys.kind(self.nty(c)) == tk::REF
        {
            let o = self.adj(c)?;
            let o = match o.k {
                OpK::V(_) => o,
                OpK::P(_) => {
                    let ty = o.ty;
                    let v = self.consume(o, c);
                    Op::val(v, ty)
                }
            };
            return self.apply_adjs_slice(n, o, 1);
        }
        let o = self.expr(n)?;
        self.apply_adjs_slice(n, o, 0)
    }

    /// Evaluates `n` for its effects; a place it names is consumed (`x;` moves `x`).
    pub fn effect(&mut self, n: u32) -> Result<(), Gave> {
        let v = self.val_node(n)?;
        let _ = v;
        Ok(())
    }

    fn apply_adjs_slice(&mut self, n: u32, o: Op, skip: usize) -> Result<Op, Gave> {
        if self.tb.adj.is_empty() || !self.k.has_adj.get(n as usize).copied().unwrap_or(false) {
            return Ok(o);
        }
        let tb = self.tb;
        let Some(adjs) = tb.adj.get(&n) else { return Ok(o) };
        let adjs = &adjs[skip..];
        let mut cur = o;
        let receiver_of = self.receiver_of(n);
        for (i, a) in adjs.iter().enumerate() {
            cur = match *a {
                Adj::Deref { overloaded: false } => {
                    // `probe.rs`'s autoderef emits a synthetic non-overloaded `Deref` for `[T; N] -> [T]` before
                    // `Adj::Unsize` (or slice indexing); it is an unsizing step, not a pointer dereference.
                    if self.cx.tys.kind(cur.ty) == tk::ARRAY
                        || (cur.ty == 0 && matches!(adjs.get(i + 1), Some(Adj::Unsize)))
                    {
                        cur
                    } else {
                        self.deref_builtin(cur, n)
                    }
                }
                Adj::Deref { overloaded: true } => {
                    let later_mut = adjs[i + 1..].iter().any(|x| matches!(x, Adj::Borrow { mutable: true }));
                    let mutable = later_mut
                        || (!adjs[i + 1..].iter().any(|x| matches!(x, Adj::Borrow { .. })) && self.mut_ctx(n));
                    self.deref_overloaded(Some(n), cur, mutable, n)
                }
                Adj::Borrow { mutable } => {
                    let last = i + 1 == adjs.len();
                    let two_phase = if mutable && last { receiver_of } else { None };
                    let read = if last
                        && let Some(cn) = receiver_of
                    {
                        let rv = match &cur.k {
                            OpK::V(v) => *v,
                            OpK::P(p) => self.root_val(p),
                        };
                        if self.kids(cn).first() == Some(&n) {
                            self.method_borrow_read(cn, cur.ty, rv, mutable)
                        } else if self.temp_ref_val(rv).is_some() && self.call_arg_is_adt_inner_only(n) {
                            BorrowRead::InnerOnly
                        } else {
                            BorrowRead::All
                        }
                    } else {
                        BorrowRead::All
                    };
                    let t = self.borrow_expr_mode(Some(n), cur, mutable, two_phase, n, true, read);
                    Op::val(t, 0)
                }
                Adj::NeverToAny => Op::none(),
                Adj::Unsize | Adj::Reify | Adj::ClosureFnPtr | Adj::MutToConst => {
                    // Array-to-slice method receiver (`[Deref*, Unsize, Borrow]`): unsizing `[T; N]` -> `[T]` in place
                    // before borrowing preserves the underlying place (local, reborrowed ref, or promotable temp).
                    if matches!(a, Adj::Unsize)
                        && adjs[i + 1..].iter().any(|x| matches!(x, Adj::Borrow { .. }))
                    {
                        cur
                    } else {
                        let to = self.tb.coerce_to.get(&n).copied().unwrap_or(0);
                        let is_mut_ref = self.cx.tys.kind(cur.ty) == tk::REF_MUT;
                        match (&cur.k, a) {
                            // `&mut T` coerced is reborrowed, not moved: as a raw pointer (no loan), or unsized.
                            (OpK::P(p), Adj::MutToConst) if is_mut_ref => {
                                self.reborrow_mut_as_raw(*p, n);
                                Op::val(NONE, to)
                            }
                            (OpK::P(_), Adj::Unsize) if is_mut_ref => {
                                let d = self.deref_builtin(cur, n);
                                let t = self.borrow(d, true, None, n, false);
                                Op::val(t, to)
                            }
                            _ => {
                                let v = self.consume(cur, n);
                                // A coercion to a type that holds no region (a raw or fn pointer) keeps no loan.
                                let v = if to != 0 && !self.carries(to) { NONE } else { v };
                                Op::val(v, to)
                            }
                        }
                    }
                }
            };
        }
        Ok(cur)
    }

    /// The `E_METHOD` whose receiver `n` is.
    /// The call `n` is an operand of (a method's receiver or argument, a call's argument): a `&mut` borrow made
    /// there (an autoref, a reborrow coercion) is two-phase, activated by the call.
    fn receiver_of(&self, n: u32) -> Option<u32> {
        let p = self.tb.body.parent[n as usize];
        if p == concorde_check::ast::NONE {
            return None;
        }
        let first = self.kids(p).first() == Some(&n);
        match self.kind(p) {
            k::E_METHOD => Some(p),
            k::E_CALL if !first => Some(p),
            _ => None,
        }
    }

    /// Whether the place of `n` is used mutably (assigned, `&mut`-borrowed, a field or index of such a place).
    pub fn mut_ctx(&self, n: u32) -> bool {
        let mut n = n;
        for _ in 0..64 {
            if self.k.has_adj.get(n as usize).copied().unwrap_or(false)
                && let Some(a) = self.tb.adj.get(&n)
                && let Some(Adj::Borrow { mutable }) = a.iter().rev().find(|x| matches!(x, Adj::Borrow { .. }))
            {
                return *mutable;
            }
            let p = self.tb.body.parent[n as usize];
            if p == concorde_check::ast::NONE {
                return false;
            }
            let first = self.kids(p).first() == Some(&n);
            match self.kind(p) {
                k::E_PAREN => {}
                k::E_ASSIGN | k::E_ASSIGN_OP => return first,
                k::E_REF => return self.fl(p) & k::F_REF_MUT != 0,
                k::E_FIELD | k::E_TUPLE_FIELD | k::E_INDEX if first => {}
                k::E_UNARY if self.fl(p) & 3 == k::U_DEREF => {}
                _ => return false,
            }
            n = p;
        }
        false
    }

    pub(crate) fn ptr_of(&self, t: u32) -> Option<Ptr> {
        let e = self.cx.tys.ent(t);
        match e[0] {
            tk::REF => Some(Ptr::Shared),
            tk::REF_MUT => Some(Ptr::Mut),
            tk::PTR_CONST => Some(Ptr::Raw { mutable: false }),
            tk::PTR_MUT => Some(Ptr::Raw { mutable: true }),
            tk::ADT if e[1] == self.cx.tys.boxed => Some(Ptr::Box),
            _ => None,
        }
    }

    pub(crate) fn project(&self, o: &Op, pr: Proj, ty: u32) -> Op {
        let (place, root_ty) = match &o.k {
            OpK::P(p) => (p.with(pr), o.root_ty),
            OpK::V(v) => (Place::temp(*v, pr), o.ty),
        };
        Op::place_root(place, ty, root_ty)
    }

    fn reborrow_mut_as_raw(&mut self, p: Place, n: u32) {
        let d = p.with(Proj::Deref(Ptr::Mut));
        if let Root::Local(_) = d.root {
            let id = self.place_id(&d);
            self.pt(op::ACCESS, id, acc::READ, n);
        }
        self.use_root(&d, n);
    }

    /// Resolves `(callee_def, is_ctor)` for call expression `call_node` with callee node `callee`.
    pub(crate) fn call_callee(&self, call_node: u32, callee: u32, path_only: bool) -> (Option<u32>, bool) {
        let r = self.tb.body.res[callee as usize];
        let rc = res::class(r);
        let chosen = self.tb.callee.get(&callee).or_else(|| self.tb.callee.get(&call_node)).map(|c| c.0);
        let ct = self.cx.tys.ent(self.nty(callee));
        let def = if path_only && (self.kind(callee) != k::E_PATH || !matches!(rc, res::DEF | res::SELF_CTOR)) {
            None
        } else {
            let allow_res = rc == res::DEF || (path_only && rc == res::SELF_CTOR);
            chosen
                .or_else(|| (ct[0] == tk::FN_DEF).then_some(ct[1]))
                .or_else(|| (allow_res && self.tb.body.rest[callee as usize] & pf::REST_MASK == 0).then(|| res::payload(r)))
        };
        let is_ctor = (rc == res::SELF_CTOR && chosen.is_none())
            || def.is_some_and(|d| matches!(self.cx.w.kind(d), dk::STRUCT | dk::VARIANT));
        (def, is_ctor)
    }

    /// A builtin deref of `o` (of type `o.ty`).
    pub(crate) fn deref_builtin(&mut self, o: Op, _n: u32) -> Op {
        let ptr = self.ptr_of(o.ty).unwrap_or(Ptr::Shared);
        let ty = self.cx.tys.pointee(o.ty).unwrap_or(0);
        self.project(&o, Proj::Deref(ptr), ty)
    }

    /// `*Deref::deref(&o)` / `*DerefMut::deref_mut(&mut o)`: a place behind the call's reference, which holds the
    /// borrow of `o`.
    pub(crate) fn deref_overloaded(&mut self, expr_node: Option<u32>, o: Op, mutable: bool, n: u32) -> Op {
        let e = self.cx.tys.ent(o.ty);
        let read = if e[0] == tk::ADT && self.shared.deref_adt_inner_only(self.cx, e[1]) {
            BorrowRead::InnerOnly
        } else {
            BorrowRead::All
        };
        let t = self.borrow_expr_mode(expr_node, o, mutable, None, n, true, read);
        self.use_val(t, n);
        let ptr = if mutable { Ptr::Mut } else { Ptr::Shared };
        Op::place(Place::temp(t, Proj::Deref(ptr)), 0)
    }

    fn is_pin_mut(&self, t: u32) -> bool {
        let Some(pin) = self.shared.pin_adt(self.cx) else { return false };
        let e = self.cx.tys.ent(t);
        e[0] == tk::ADT
            && e[1] == pin
            && self.cx.tys.list(e[2]).first().is_some_and(|&inner| self.cx.tys.kind(inner) == tk::REF_MUT)
    }

    fn is_fn_mut_future(&self, t: u32) -> bool {
        let e = self.cx.tys.ent(t);
        if e[0] != tk::ADT {
            return false;
        }
        self.cx.tys.list(e[2]).iter().any(|&a| {
            let ae = self.cx.tys.ent(a);
            if ae[0] != tk::CLOSURE {
                return false;
            }
            let args = self.cx.tys.list(ae[2]);
            args.len().checked_sub(3).is_some_and(|i| args[i].wrapping_sub(concorde_ty::consts::ty::INT0) == 1)
        })
    }

    fn is_use_cloned(&self, t: u32) -> bool {
        if !self.cx.tys.ok(t) {
            return false;
        }
        let e = self.cx.tys.ent(t);
        if e[0] == tk::ADT && self.shared.use_cloned_adts(self.cx).contains_key(&e[1]) {
            return true;
        }
        if let Some(tr) = self.shared.use_cloned_trait(self.cx) {
            return self.env.iter().any(|c| match *c {
                concorde_ty::solve_cpu::goal::Clause::Trait { trait_def, args } => {
                    trait_def == tr && self.cx.tys.list(args).first().copied() == Some(t)
                }
                _ => false,
            });
        }
        false
    }

    /// The field key of field `sym` of a value of type `t`.
    fn field_key(&self, t: u32, sym: u32) -> u32 {
        let e = self.cx.tys.ent(t);
        // A union's fields share their memory: one key for all (moves, initializations and borrows of one are of all).
        if e[0] == tk::ADT && self.cx.w.kind(e[1]) == dk::UNION {
            return UNION_FIELD;
        }
        if e[0] == tk::ADT
            && let Some(fs) = self.cx.f.fields.get(&e[1])
            && let Some(i) = fs.iter().position(|&f| self.cx.w.defs[f as usize].name == sym)
        {
            return i as u32;
        }
        NAMED_FIELD | (sym & 0x3FFF_FFFF)
    }

    pub(crate) fn fold_val(&mut self, vs: &[u32], ty: u32, n: u32, all: bool) -> u32 {
        let r = self.val_for(ty);
        self.def_val(r, n);
        for &v in vs {
            self.use_val(v, n);
            if all { self.flow(v, ALL, r, ALL); } else { self.flow_same(v, r); }
        }
        r
    }

    pub(crate) fn fold_vals(&mut self, vs: &[u32], ty: u32, n: u32, all: bool) -> Op {
        Op::val(self.fold_val(vs, ty, n, all), ty)
    }

    /// Evaluates `n` (no adjustments of its own).
    pub fn expr(&mut self, n: u32) -> Result<Op, Gave> {
        let ty = self.nty(n);
        let kd = self.kind(n);
        Ok(match kd {
            k::E_PAREN => match self.kids(n).first() {
                Some(&c) => self.adj(c)?,
                None => Op::none(),
            },
            k::E_PATH | k::E_FIELD_INIT if kd == k::E_PATH || self.kids(n).is_empty() => {
                let r = self.tb.body.res[n as usize];
                match res::class(r) {
                    res::LOCAL => {
                        let l = self.local(res::payload(r));
                        // Shorthand `S { x }` stores the coerced field type on `n`; start adjustments from `x`'s own type.
                        let lty = self.ir.locals[l as usize].ty;
                        Op::place(Place::local(l), if kd == k::E_FIELD_INIT && lty != 0 { lty } else { ty })
                    }
                    res::DEF if self.cx.w.kind(res::payload(r)) == dk::STATIC => {
                        Op::place(Place { root: Root::Other, projs: Projs::new() }, ty)
                    }
                    _ => Op::val(NONE, ty),
                }
            }
            k::E_FIELD_INIT => {
                let c = self.kids(n)[0];
                let v = self.val_node(c)?;
                Op::val(v, ty)
            }
            k::E_FIELD | k::E_TUPLE_FIELD => {
                let base = self.kids(n)[0];
                let b = self.adj(base)?;
                let key = if kd == k::E_TUPLE_FIELD {
                    self.tb.body.litval[n as usize] as u32
                } else {
                    self.field_key(b.ty, self.tb.body.payload[n as usize])
                };
                self.project(&b, Proj::Field(key), ty)
            }
            k::E_INDEX => self.index(n, ty)?,
            k::E_UNARY => {
                let c = self.kids(n)[0];
                if self.fl(n) & 3 == k::U_DEREF {
                    let o = self.adj(c)?;
                    if self.ptr_of(o.ty).is_some() {
                        let mut d = self.deref_builtin(o, n);
                        d.ty = ty;
                        d
                    } else {
                        let mutable = self.mut_ctx(n);
                        let mut d = self.deref_overloaded(Some(c), o, mutable, n);
                        d.ty = ty;
                        d
                    }
                } else {
                    let v = self.val_node(c)?;
                    self.fold_vals(&[v], ty, n, true)
                }
            }
            k::E_REF => {
                let c = self.kids(n)[0];
                let o = self.adj(c)?;
                if self.fl(n) & k::F_REF_RAW != 0 {
                    // A raw borrow takes no loan; it is an access.
                    if let OpK::P(p) = &o.k
                        && matches!(p.root, Root::Local(_))
                    {
                        let id = self.place_id(p);
                        let mutable = self.fl(n) & k::F_REF_MUT != 0;
                        if mutable {
                            let p = *p;
                            self.check_mutable(&p, n, true);
                        }
                        let a = if mutable { acc::BORROW_MUT } else { acc::READ };
                        self.pt(op::ACCESS, id, a, n);
                    }
                    Op::val(NONE, ty)
                } else {
                    let mutable = self.fl(n) & k::F_REF_MUT != 0;
                    let read = self.ref_arg_borrow_read(n, o.ty, mutable);
                    let t = self.borrow_expr_mode(Some(c), o, mutable, None, n, true, read);
                    Op::val(t, ty)
                }
            }
            k::E_CALL => self.call(n, ty)?,
            k::E_METHOD => self.method(n, ty)?,
            k::E_BINARY => self.binary(n, ty)?,
            k::E_ASSIGN => {
                self.assign(n)?;
                Op::none()
            }
            k::E_ASSIGN_OP => {
                self.assign_op(n)?;
                Op::none()
            }
            k::E_CAST if !self.carries(ty) => {
                // A cast to a type without regions (`x as *mut _`, `n as u8`): a `&mut` place is reborrowed as a raw
                // pointer, not moved.
                let c = self.kids(n)[0];
                let o = self.adj(c)?;
                match &o.k {
                    OpK::P(p) if self.cx.tys.kind(o.ty) == tk::REF_MUT => self.reborrow_mut_as_raw(*p, n),
                    _ => {
                        let v = self.consume(o, c);
                        self.use_val(v, n);
                    }
                }
                Op::val(NONE, ty)
            }
            k::E_USE => {
                let c = self.kids(n)[0];
                let o = self.adj(c)?;
                if !self.is_copy(o.ty) && self.is_use_cloned(o.ty) {
                    // `UseCloned`: `x.use` clones via `&x` rather than moving `x`.
                    let t = self.borrow_expr(Some(c), o, false, None, n, false);
                    self.use_val(t, n);
                    let r = self.val_for(ty);
                    self.def_val(r, n);
                    self.flow(t, INNER, r, ALL);
                    Op::val(r, ty)
                } else {
                    let v = self.consume(o, c);
                    self.fold_vals(&[v], ty, n, false)
                }
            }
            k::E_AWAIT => {
                let c = self.kids(n)[0];
                let v = self.val_node(c)?;
                if self.is_split_future_val(v) {
                    // Summarized `async { ... }` block, `PollFn` wrapping a summarized closure, or pass-through
                    // combinator (`race`/`or`/`zip`/`join_all`) over split futures: `v.TOP` holds 100% of `Output`
                    // loans, while `v.INNER` holds capture loans live only until `.await` completes (`use_val(v, n)`).
                    let r = self.val_for(ty);
                    self.def_val(r, n);
                    self.use_val(v, n);
                    self.flow(v, TOP, r, ALL);
                    Op::val(r, ty)
                } else if let Some(orig_fut) = self.split_fut_ref_val(v) {
                    // `Pin<&mut Fut>` / `&mut Fut` (`pin_mut!(fut); fut.await;` or `fut.as_mut().await`):
                    // `use_val(v, n)` keeps `'pin` and `fut.INNER` live through `.await`; only `orig_fut.TOP` (`Output`) escapes.
                    let r = self.val_for(ty);
                    self.def_val(r, n);
                    self.use_val(v, n);
                    self.flow(orig_fut, TOP, r, ALL);
                    Op::val(r, ty)
                } else if self.is_fn_mut_future(self.nty(c)) {
                    // Unsummarized `PollFn<F>` where `F: FnMut(&mut Context) -> Poll<T>` cannot return its own
                    // `&mut` capture (`TOP`), only regions inside those captures (`INNER`) or `IMM` captures.
                    let r = self.val_for(ty);
                    self.def_val(r, n);
                    self.use_val(v, n);
                    self.flow(v, INNER, r, ALL);
                    Op::val(r, ty)
                } else {
                    self.fold_vals(&[v], ty, n, true)
                }
            }
            k::E_CAST | k::E_TRY => {
                let v = self.val_node(self.kids(n)[0])?;
                let out = self.fold_vals(&[v], ty, n, false);
                if kd == k::E_TRY {
                    if let OpK::V(ov) = out.k
                        && ov != NONE
                    {
                        self.set_val_flag(ov, self.val_flags(v) & VF_REF_ONLY_TOP);
                        let tmask = self.tuple_inner_only_mask(v);
                        if tmask != 0 {
                            self.k.tuple_inner_only_vals.push((ov, tmask));
                        }
                    }
                    // The residual returns early (every scope but the parameters' dies).
                    let exit = self.ir.exit;
                    let (cont, ret) = (self.new_block(), self.new_block());
                    self.goto(cont);
                    self.goto(ret);
                    self.enter(ret);
                    self.kill_open_stmt_temps(n);
                    self.kill_scopes_above(1, n);
                    self.goto(exit);
                    self.enter(cont);
                }
                out
            }
            k::E_STRUCT | k::E_TUPLE | k::E_ARRAY | k::E_RANGE | k::E_REPEAT => self.aggregate(n, ty)?,
            k::E_FORMAT_ARGS => {
                let mut ts = SmallU32::default();
                for c in self.kids(n) {
                    let o = self.adj(c)?;
                    ts.push(self.borrow(o, false, None, c, false));
                }
                self.fold_vals(ts.as_slice(), ty, n, true)
            }
            k::E_LIT | k::E_INFER | k::E_MACRO | k::E_BUILTIN => Op::val(NONE, ty),
            k::E_CLOSURE => self.closure(n, ty)?,
            k::E_BLOCK => self.block_expr(n, ty)?,
            k::E_IF => self.if_expr(n, ty)?,
            k::E_MATCH => self.match_expr(n, ty)?,
            k::E_LOOP | k::E_WHILE | k::E_FOR => self.loop_expr(n, ty)?,
            k::E_LET => {
                // `let` outside a condition (a let chain handled elsewhere): its pattern binds nothing usable.
                let v = self.cond_bool(n)?;
                let _ = v;
                Op::val(NONE, ty)
            }
            k::E_RETURN | k::E_BREAK | k::E_CONTINUE | k::E_BECOME | k::E_YEET => {
                self.jump_expr(n)?;
                Op::none()
            }
            k::E_YIELD => {
                for c in self.kids(n) {
                    let v = self.val_node(c)?;
                    self.use_val(v, n);
                }
                Op::val(NONE, ty)
            }
            _ => return Err(k::kind_name(kd)),
        })
    }

    fn index(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let kids = self.kids(n);
        let base = self.adj(kids[0])?;
        let builtin = matches!(self.cx.tys.kind(base.ty), tk::ARRAY | tk::SLICE) && !self.tb.callee.contains_key(&n);
        if builtin {
            let i = self.val_node(kids[1])?;
            self.use_val(i, n);
            return Ok(self.project(&base, Proj::Index, ty));
        }
        // `*Index::index(&base, i)` / `*IndexMut::index_mut(&mut base, i)`.
        let mutable = self.mut_ctx(n);
        let t = self.borrow_expr(Some(kids[0]), base, mutable, None, n, true);
        let i = self.val_node(kids[1])?;
        self.use_val(t, n);
        self.use_val(i, n);
        let ptr = if mutable { Ptr::Mut } else { Ptr::Shared };
        Ok(Op::place(Place::temp(t, Proj::Deref(ptr)), ty))
    }

    /// The result of call `n` to `def` (None: unknown callee) with input values `inputs`.
    fn finish_call(&mut self, n: u32, ty: u32, def: Option<u32>, inputs: &[u32], extra: Option<u32>) -> u32 {
        let r = self.val_for(ty);
        self.def_val(r, n);
        self.activate(n);
        for &v in inputs {
            self.use_val(v, n);
        }
        if let Some(v) = extra {
            self.use_val(v, n);
        }
        let n_live = inputs.iter().filter(|&&v| v != NONE).count();
        let may_flow = (n_live >= 1 && r != NONE) || n_live >= 2;
        if n_live >= 1 && let Some(d) = def {
            let kids = self.tb.body.kid_list(n);
            let is_method = self.tb.body.kind[n as usize] == k::E_METHOD;
            let recv_ty = if is_method && !kids.is_empty() { self.nty(kids[0]) } else { 0 };
            let recv_is_split_val = !inputs.is_empty() && self.is_split_iter_val(inputs[0]);
            let recv_is_split_future_iter = !inputs.is_empty() && self.is_split_future_iter_val(inputs[0]);
            let recv_is_multi_adt = recv_ty != 0 && self.is_multi_region_adt(recv_ty);
            let recv_is_ref_vec = is_method
                && self.shared.is_vec_push(self.cx, d)
                && recv_ty != 0
                && self.is_ref_elem_seq_ty(recv_ty);
            let recv_is_split_future_vec = is_method
                && self.shared.is_vec_push(self.cx, d)
                && inputs.len() == 2
                && inputs[1] != NONE
                && self.is_split_future_val(inputs[1]);
            let is_option_map_ref = is_method
                && r != NONE
                && inputs.len() == 2
                && inputs[0] == NONE
                && self.shared.is_option_map(self.cx, d)
                && self.is_single_ref_wrapper_ty(ty);
            let inputs_all_split_future = !inputs.is_empty()
                && inputs.iter().any(|&v| self.is_split_future_val(v))
                && inputs.iter().all(|&v| v == NONE || self.is_split_future_val(v));
            let inputs_all_split_future_iter = !inputs.is_empty()
                && inputs.iter().any(|&v| self.is_split_future_iter_val(v))
                && inputs.iter().all(|&v| v == NONE || self.is_split_future_iter_val(v));
            let is_poll_fn_summarized =
                r != NONE && inputs.len() == 1 && self.is_summarized_val(inputs[0]) && self.is_fn_mut_future(ty);
            let ret_is_output_only_future =
                r != NONE && inputs_all_split_future_iter && self.shared.future_adt_output_only_assoc(self.cx, ty);
            let single_split_fut_ref = (r != NONE && inputs.len() == 1)
                .then(|| self.split_fut_ref_val(inputs[0]))
                .flatten();
            let pin_as_mut_split_fut = (r != NONE && is_method && self.shared.is_pin_as_ref(self.cx, d))
                .then(|| {
                    let &k0 = kids.first()?;
                    if self.tb.body.kind[k0 as usize] != k::E_PATH {
                        return None;
                    }
                    let res = self.tb.body.res[k0 as usize];
                    if res::class(res) != res::LOCAL {
                        return None;
                    }
                    let root = crate::build::alias_root_in(&self.tb.body.alias, res::payload(res));
                    let &l = self.k.local_of.get(root as usize)?;
                    (l != NONE).then(|| self.split_fut_ref_val(self.ir.locals[l as usize].val)).flatten()
                })
                .flatten();
            let ed = self.fn_edition(d);
            let sig = self.sigs.get_shared_ref(self.shared, self.cx, d, ed);
            if r != NONE {
                let mut flags = 0u8;
                if sig.self_ref_in_ref_only {
                    flags |= VF_REF_ONLY_TOP;
                }
                if sig.returns_split_iter {
                    flags |= VF_SPLIT_ITER;
                }
                if sig.returns_split_out {
                    flags |= VF_SPLIT_OUT;
                }
                if sig.returns_split_future
                    || (sig.is_passthrough
                        && (inputs_all_split_future || is_poll_fn_summarized || ret_is_output_only_future))
                {
                    flags |= VF_SPLIT_FUTURE;
                } else if sig.is_passthrough && inputs_all_split_future_iter {
                    flags |= VF_SPLIT_FUTURE_ITER;
                }
                if let Some(fv) = pin_as_mut_split_fut.or_else(|| sig.is_passthrough.then_some(single_split_fut_ref).flatten()) {
                    self.k.split_fut_refs.push((r, fv));
                }
                if flags != 0 {
                    let i = r as usize;
                    if i >= self.k.val_flags.len() {
                        self.k.val_flags.resize(i + 1, 0);
                    }
                    self.k.val_flags[i] |= flags;
                }
                if sig.tuple_inner_only_mask != 0 {
                    self.k.tuple_inner_only_vals.push((r, sig.tuple_inner_only_mask));
                }
            }
            if sig.static_inputs != 0 {
                for (i, &src) in inputs.iter().enumerate() {
                    if i < 32 && (sig.static_inputs & (1u32 << i)) != 0 && src != NONE {
                        self.ir.param_vals.push(src);
                    }
                }
            }
            if may_flow {
                let tb = self.tb;
                let cx = self.cx;
                let shared = self.shared;
                let mut mark_val = |v: u32, flag: u8| {
                    if v != NONE && flag != 0 {
                        let i = v as usize;
                        if i >= self.k.val_flags.len() {
                            self.k.val_flags.resize(i + 1, 0);
                        }
                        self.k.val_flags[i] |= flag;
                    }
                };
                let val_consumer_split = is_method
                    && !recv_is_split_future_iter
                    && shared.is_val_iter_item_consumer(cx, d)
                    && (recv_is_split_val || (recv_ty != 0 && shared.is_split_iter_adapter(cx, recv_ty)));
                let val_consumer_inner = !val_consumer_split
                    && !recv_is_split_future_iter
                    && is_method
                    && shared.is_val_iter_item_consumer(cx, d)
                    && recv_ty != 0
                    && cx.tys.kind(recv_ty) == tk::ADT
                    && shared.iter_adt_inner_only(cx, cx.tys.ent(recv_ty)[1]);
                let arg_node = |idx: u8| -> Option<u32> {
                    if is_method && idx == 0 { kids.first().copied() } else { kids.get(1 + idx as usize).copied() }
                };
                // Split-bucket iterator adapters (`Filter`, `TakeWhile`, `SkipWhile`, `Inspect`,
                // `Map`, `FilterMap`, `FlatMap`, `MapWhile`, `Cloned`, `Copied`): keep item-producing loans in
                // `TOP` and adapter/closure-only loans in `INNER`.
                if is_method
                    && r != NONE
                    && !inputs.is_empty()
                    && shared.is_future_poll(cx, d)
                    && let Some(&(_, orig_fut)) = self.k.split_fut_refs.iter().find(|&&(x, _)| x == inputs[0])
                {
                    // `Pin<&mut SplitFut>::poll(&mut cx) -> Poll<Output>`: only `orig_fut.TOP` escapes into `Poll<Output>`.
                    push_flow(&mut self.ir.edges, orig_fut, TOP, r, ALL);
                } else if is_option_map_ref
                    && let Some(&cb_arg) = kids.get(2)
                    && tb.body.kind[cb_arg as usize] == k::E_CLOSURE
                    && let Some(&ci) = self.k.closures.get(&cb_arg)
                    && let Some(sum) = self.k.closure_summaries.get(ci)
                    && sum.known
                    && sum.param_mask == 0
                    && !sum.item_cap_mask.is_empty()
                    && !sum.ret_inner_cap_mask.is_empty()
                {
                    // `opt.map(|x| &body... )` returning `Option<&'a T<'tcx>>` when `opt` carries no loans:
                    // keep outer borrow loans (`ret_val.TOP`) in `r.TOP` and pointee loans (`ret_val.INNER`) in `r.INNER`.
                    let edges = &mut self.ir.edges;
                    for (k, cap) in tb.closures[ci].caps.iter().enumerate() {
                        let root = crate::build::alias_root_in(&tb.body.alias, cap.var);
                        let Some(&l) = self.k.local_of.get(root as usize) else { continue };
                        if l == NONE {
                            continue;
                        }
                        let lv = self.ir.locals[l as usize].val;
                        for (mask, dst_b) in [
                            (sum.item_cap_mask.get(k).copied().unwrap_or(7), TOP),
                            (sum.ret_inner_cap_mask.get(k).copied().unwrap_or(7), INNER),
                        ] {
                            if mask & 1 != 0 && inputs[1] != NONE {
                                push_flow(edges, inputs[1], TOP, r, dst_b);
                            }
                            if mask & 2 != 0 && lv != NONE {
                                push_flow(edges, lv, TOP, r, dst_b);
                            }
                            if mask & 4 != 0 && lv != NONE {
                                push_flow(edges, lv, INNER, r, dst_b);
                            }
                        }
                    }
                } else if (recv_is_ref_vec || recv_is_split_future_vec)
                    && inputs.len() == 2
                    && inputs[1] != NONE
                    && let Some(&k0) = kids.first()
                    && tb.body.kind[k0 as usize] == k::E_PATH
                    && res::class(tb.body.res[k0 as usize]) == res::LOCAL
                {
                    // `vec.push(elem)` on `Vec<&'a T<'tcx>>`, `Vec<(u128, &'a T<'tcx>)>`, or `Vec<SplitFuture>`:
                    // preserve `elem.TOP -> vec.TOP` and `elem.INNER -> vec.INNER`.
                    let root = crate::build::alias_root_in(&tb.body.alias, res::payload(tb.body.res[k0 as usize]));
                    if let Some(&l) = self.k.local_of.get(root as usize)
                        && l != NONE
                    {
                        let lv = self.ir.locals[l as usize].val;
                        let edges = &mut self.ir.edges;
                        push_flow(edges, inputs[1], TOP, lv, TOP);
                        push_flow(edges, inputs[1], INNER, lv, INNER);
                        if recv_is_split_future_vec {
                            mark_val(lv, VF_SPLIT_FUTURE_ITER);
                        }
                    } else {
                        push_flow(&mut self.ir.edges, inputs[1], ALL, inputs[0], INNER);
                    }
                } else if is_method
                    && recv_is_split_future_iter
                    && r != NONE
                    && inputs.len() == 1
                    && shared.is_iter_collect(cx, d)
                    && (ret_is_output_only_future
                        || (cx.tys.ok(ty)
                            && cx.tys.ent(ty)[0] == tk::ADT
                            && (shared.is_vec_adt(cx, cx.tys.ent(ty)[1]) || cx.tys.ent(ty)[1] == cx.tys.boxed)))
                {
                    // `iter.collect::<Vec<_>>()` / `iter.collect::<Box<[_]>>()` / `iter.collect::<JoinAll<_>>()`
                    // over split futures preserves `TOP` (`Future::Output`) and `INNER` (captures) separately.
                    let edges = &mut self.ir.edges;
                    push_flow(edges, inputs[0], TOP, r, TOP);
                    push_flow(edges, inputs[0], INNER, r, INNER);
                    mark_val(r, if ret_is_output_only_future { VF_SPLIT_FUTURE } else { VF_SPLIT_FUTURE_ITER });
                } else if r != NONE && inputs.len() == 1 && shared.is_deref_item_iter(cx, ty) {
                    let edges = &mut self.ir.edges;
                    if inputs[0] != NONE {
                        if recv_is_split_val || (recv_ty != 0 && shared.is_split_iter_adapter(cx, recv_ty)) {
                            push_flow(edges, inputs[0], TOP, r, TOP);
                            push_flow(edges, inputs[0], INNER, r, INNER);
                        } else {
                            push_flow(edges, inputs[0], INNER, r, TOP);
                            push_flow(edges, inputs[0], TOP, r, INNER);
                        }
                    }
                } else if r != NONE
                    && inputs.len() == 2
                    && let Some((inner_iter_ty, is_map)) = shared.split_iter_inner(cx, ty)
                {
                    let (param_mask, cb_ret_split_future) = if !is_map {
                        (7u8, false)
                    } else {
                        let cb_arg = kids.get(2).copied().unwrap_or(NONE);
                        if cb_arg != NONE
                            && tb.body.kind[cb_arg as usize] == k::E_CLOSURE
                            && let Some(&ci) = self.k.closures.get(&cb_arg)
                            && let Some(sum) = self.k.closure_summaries.get(ci)
                            && sum.known
                        {
                            if sum.ret_split_future {
                                (sum.item_param_mask, true)
                            } else {
                                (sum.param_mask, false)
                            }
                        } else {
                            (7u8, false)
                        }
                    };
                    let out_split_future_iter = cb_ret_split_future || (!is_map && recv_is_split_future_iter);
                    let edges = &mut self.ir.edges;
                    if inputs[0] != NONE {
                        if param_mask == 0 {
                            push_flow(edges, inputs[0], ALL, r, INNER);
                        } else if (!is_map && recv_is_split_future_iter)
                            || (!recv_is_split_future_iter
                                && (shared.is_split_iter_adapter(cx, inner_iter_ty) || recv_is_split_val))
                            || (cb_ret_split_future && recv_is_split_future_iter)
                        {
                            push_flow(edges, inputs[0], TOP, r, TOP);
                            push_flow(edges, inputs[0], INNER, r, INNER);
                        } else if !recv_is_split_future_iter
                            && (cx.tys.kind(inner_iter_ty) == tk::REF_MUT
                                || ((param_mask & (1 | 2)) == 0 && recv_is_multi_adt))
                        {
                            // `impl<I: Iterator> Iterator for &mut I`, or mapping a multi-region `Iter<'a, T>`
                            // where the closure only forwards `param.INNER` (never `param.TOP` = `'a`):
                            // keep `'a` (`TOP`) in `r.INNER` and `T` (`INNER`) in `r.TOP`.
                            push_flow(edges, inputs[0], INNER, r, TOP);
                            push_flow(edges, inputs[0], TOP, r, INNER);
                        } else {
                            push_flow(edges, inputs[0], ALL, r, TOP);
                            if out_split_future_iter {
                                push_flow(edges, inputs[0], ALL, r, INNER);
                            }
                        }
                    }
                    if inputs[1] != NONE {
                        if is_map {
                            push_flow(edges, inputs[1], TOP, r, TOP);
                        }
                        push_flow(edges, inputs[1], ALL, r, INNER);
                    }
                    if out_split_future_iter {
                        mark_val(r, VF_SPLIT_FUTURE_ITER);
                    }
                } else {
                    let local_val = |node: u32| -> Option<u32> {
                        if tb.body.kind[node as usize] != k::E_PATH {
                            return None;
                        }
                        let res = tb.body.res[node as usize];
                        if res::class(res) != res::LOCAL {
                            return None;
                        }
                        let root = crate::build::alias_root_in(&tb.body.alias, res::payload(res));
                        let &l = self.k.local_of.get(root as usize)?;
                        (l != NONE).then(|| self.ir.locals[l as usize].val)
                    };
                    let orig_self_split_val = if sig.self_adt_split_out && is_method && r != NONE && !inputs.is_empty() {
                        self.k
                            .temp_ref_vals
                            .iter()
                            .find(|&&(x, _)| x == inputs[0])
                            .map(|&(_, tv)| tv)
                            .or_else(|| {
                                recv_is_multi_adt
                                    .then(|| kids.first().copied().and_then(local_val).filter(|&lv| lv != NONE))
                                    .flatten()
                            })
                    } else {
                        None
                    };
                    let mut callee_args: Option<&[u32]> = None;
                    for (&[i, sb, dst, db], cond) in sig.flows.iter().zip(&sig.conds) {
                        let Some(&src) = inputs.get(i as usize) else { continue };
                        if src == NONE {
                            continue;
                        }
                        let target = if dst == OUT { r } else { inputs.get(dst as usize).copied().unwrap_or(NONE) };
                        if target == NONE {
                            continue;
                        }
                        // A flow only through type parameters instantiated with types that hold no region carries nothing.
                        if !cond.is_empty() {
                            let args = *callee_args.get_or_insert_with(|| {
                                tb.callee
                                    .get(&n)
                                    .or_else(|| tb.body.kid_list(n).first().and_then(|c| tb.callee.get(c)))
                                    .map_or(&[], |a| a.1.as_slice())
                            });
                            if !args.is_empty()
                                && !cond.iter().any(|&p| param_carries_with(cx, shared, self.carry_memo, d, p, args))
                            {
                                continue;
                            }
                        }
                        // When passing `&f` / `&mut f` of a summarized closure local to an `impl Fn*` (`cb_out`)
                        // parameter (via `impl<F: FnMut> FnMut for &mut F`), the closure's return loans sit in
                        // `f.TOP`, not in the `&mut f` borrow loan (`src.TOP`).
                        let mut flow_src = src;
                        if sb == TOP
                            && (i as usize) < 32
                            && (sig.cb_out_inputs & (1u32 << i)) != 0
                            && let Some(an) = arg_node(i)
                            && tb.body.kind[an as usize] == k::E_REF
                            && tb.body.flags[an as usize] & k::F_REF_RAW == 0
                            && let Some(&target_node) = tb.body.kid_list(an).first()
                            && let Some(lv) = local_val(target_node)
                            && (lv == NONE || self.k.val_flags.get(lv as usize).is_some_and(|&f| f & VF_SUMMARIZED != 0))
                        {
                            flow_src = lv;
                        }
                        let flow_sb = if val_consumer_split && i == 0 && dst == OUT {
                            TOP
                        } else if val_consumer_inner && i == 0 && dst == OUT {
                            INNER
                        } else {
                            sb
                        };
                        if i == 0 && sb == INNER && dst == OUT && let Some(ov) = orig_self_split_val {
                            if db == TOP {
                                push_flow(&mut self.ir.edges, ov, TOP, r, TOP);
                            } else if db == INNER {
                                push_flow(&mut self.ir.edges, ov, INNER, r, INNER);
                            } else {
                                push_flow(&mut self.ir.edges, flow_src, flow_sb, target, db);
                            }
                            continue;
                        }
                        if dst != OUT && db == TOP {
                            // Write-back targeting only the leading lifetime `'a` of `&mut Adt<'a, Rest...>`:
                            // when the argument is `&mut local` of a multi-region ADT, write directly into
                            // `local.TOP` so `'a` does not pollute `local.INNER` (`Rest...`).
                            let local_node = arg_node(dst).and_then(|an| {
                                if tb.body.kind[an as usize] == k::E_REF && tb.body.flags[an as usize] & k::F_REF_RAW == 0 {
                                    tb.body.kid_list(an).first().copied()
                                } else if is_method && dst == 0 {
                                    Some(an)
                                } else {
                                    None
                                }
                            });
                            let mut redirected = false;
                            if let Some(ln) = local_node
                                && let Some(lv) = local_val(ln)
                                && lv != NONE
                                && let lty = tb.ty.get(ln as usize).copied().unwrap_or(0)
                                && shared.is_multi_region_adt_cached(cx, lty, self.carry_memo)
                            {
                                push_flow(&mut self.ir.edges, flow_src, flow_sb, lv, TOP);
                                redirected = true;
                            }
                            if !redirected {
                                push_flow(&mut self.ir.edges, flow_src, flow_sb, target, INNER);
                            }
                        } else {
                            push_flow(&mut self.ir.edges, flow_src, flow_sb, target, db);
                        }
                        if dst != OUT
                            && !self.k.split_fut_refs.is_empty()
                            && let Some(&(_, fv)) = self.k.split_fut_refs.iter().find(|&&(x, _)| x == target)
                        {
                            // Any write-back into a `split_fut_ref` (`Pin::set`, `mem::swap`, etc.) may replace
                            // the underlying future: flow into `fv.ALL` so `fv.TOP` stays sound.
                            push_flow(&mut self.ir.edges, flow_src, flow_sb, fv, ALL);
                        }
                    }
                }
            }
        } else if r != NONE
            && let Some(d) = def
        {
            let ed = self.fn_edition(d);
            if self.sigs.get_shared_ref(self.shared, self.cx, d, ed).returns_split_future {
                self.set_val_flag(r, VF_SPLIT_FUTURE);
            }
        }
        // A call that does not return (its node's type may be the `!`'s coercion target): what follows is unreachable.
        if self.cx.tys.kind(ty) == tk::NEVER || def.is_some_and(|d| self.returns_never(d)) {
            self.unreachable();
        }
        r
    }

    /// Whether `t` is unsized: `str`, a slice, a trait object, or a struct whose last field is one of them.
    fn is_unsized(&self, t: u32) -> bool {
        let e = self.cx.tys.ent(t);
        match e[0] {
            tk::STR | tk::SLICE | tk::DYN => true,
            tk::ADT if self.cx.w.kind(e[1]) == dk::STRUCT => {
                let last = self.cx.f.fields.get(&e[1]).and_then(|f| f.last().copied());
                last.and_then(|f| self.cx.w.ty_of.get(f as usize))
                    .is_some_and(|&ft| matches!(self.cx.tys.kind(ft), tk::STR | tk::SLICE | tk::DYN))
            }
            _ => false,
        }
    }

    /// Whether fn `d`'s signature returns `!`.
    fn returns_never(&self, d: u32) -> bool {
        let sig = self.cx.w.ty_of.get(d as usize).copied().unwrap_or(0);
        let e = self.cx.tys.ent(sig);
        e[0] == tk::FN_PTR && self.cx.tys.list(e[1]).last().is_some_and(|&o| self.cx.tys.kind(o) == tk::NEVER)
    }

    fn call(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let kids = self.kids(n);
        let callee = kids[0];
        let (callee_def, ctor) = self.call_callee(n, callee, true);
        if ctor {
            let mut vs = SmallU32::default();
            for &a in &kids[1..] {
                vs.push(self.val_node(a)?);
            }
            let e = self.cx.tys.ent(ty);
            if e[0] == tk::ADT
                && self.sigs.struct_field_buckets(self.shared, self.cx, e[1]).is_some_and(|b| b.len() == vs.len())
            {
                let r = self.val_for(ty);
                self.def_val(r, n);
                for (i, &v) in vs.iter().enumerate() {
                    let mask = self.sigs.struct_fields[&e[1]].as_deref().unwrap()[i];
                    self.use_val(v, n);
                    self.flow_struct_field(v, r, mask);
                }
                return Ok(Op::val(r, ty));
            }
            let merge = self.is_multi_region_adt(ty);
            return Ok(self.fold_vals(vs.as_slice(), ty, n, merge));
        }
        if let Some(_d) = callee_def {
            let def = callee_def;
            let mut vs = SmallU32::default();
            for &a in &kids[1..] {
                vs.push(self.arg_node(a)?);
            }
            let rv = self.finish_call(n, ty, def, vs.as_slice(), None);
            return Ok(Op::val(rv, ty));
        }
        // A call of a value: a closure by its kind, else the value itself (a fn pointer, `&dyn Fn`, a parameter).
        let c = self.adj(callee)?;
        let cty = c.ty;
        let e = self.cx.tys.ent(cty);
        // The kind: the `Fn*` / `AsyncFn*` method the call goes through, else a closure type's own kind.
        let through = self.tb.callee.get(&n).and_then(|c| self.cx.fn_calls.iter().position(|&d| d == c.0)).map(|i| i % 3);
        let kind = match through {
            Some(k) => Some(k as u32),
            None if e[0] == tk::CLOSURE => {
                let args = self.cx.tys.list(e[2]);
                Some(args.len().checked_sub(3).map_or(2, |i| args[i].wrapping_sub(concorde_ty::consts::ty::INT0)))
            }
            None => None,
        };
        // A reference called through `Fn*` is dereferenced first (rustc's `FnMut::call_mut(&mut *f, ..)`, so `f`
        // need not be `mut`).
        let c = if kind.is_some() && matches!(e[0], tk::REF | tk::REF_MUT) && matches!(c.k, OpK::P(_)) {
            self.deref_builtin(c, callee)
        } else {
            c
        };
        let cv = match kind {
            Some(0) => self.borrow(c, false, None, callee, false),
            Some(1) => self.borrow(c, true, None, callee, true),
            _ => self.consume(c, callee),
        };
        let mut vs = SmallU32::default();
        for &a in &kids[1..] {
            vs.push(self.arg_node(a)?);
        }
        let rv = self.finish_call(n, ty, None, vs.as_slice(), Some(cv));
        Ok(Op::val(rv, ty))
    }

    fn method(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let kids = self.kids(n);
        let recv = self.adj(kids[0])?;
        // A receiver still a place where the method takes a reference (an autoref the adjustments do not show: a
        // parenthesized receiver, a by-value `self` whose `Self` is a reference) is borrowed.
        let tb = self.tb;
        let callee = tb.callee.get(&n);
        let by_ref = match (&recv.k, callee) {
            (OpK::P(_), Some((d, args))) => {
                let sr = self.shared.self_ref_cached(self.cx, *d);
                // (A trait method's first argument is `Self`.)
                let in_trait = self.cx.w.kind(self.cx.w.parent(*d)) == dk::TRAIT;
                let self_arg = if in_trait { args.first().map_or(0, |&a| self.cx.tys.kind(a)) } else { 0 };
                let recv_ref = matches!(self.cx.tys.kind(recv.ty), tk::REF | tk::REF_MUT);
                match (sr, self_arg) {
                    (1, _) => Some(false),
                    (2, _) => Some(true),
                    (0, tk::REF) if !recv_ref => Some(false),
                    (0, tk::REF_MUT) if !recv_ref => Some(true),
                    // `pin_ergonomics`: `pn.method()` where `pn: Pin<&mut T>` and `self` is `&pin const self` /
                    // `Pin<&Self>` (`ReborrowPin`) reborrows `pn` shared rather than moving it.
                    (0, _) if self.is_pin_mut(recv.ty) && crate::sig::pin_shared_self_of(self.cx.ar, self.cx.w, *d) => {
                        Some(false)
                    }
                    // An unsized receiver cannot be moved: the method took it by reference.
                    _ if self.is_unsized(recv.ty) => Some(false),
                    _ => None,
                }
            }
            _ => None,
        };
        let rv = match by_ref {
            Some(m) => {
                let recv_v = match &recv.k {
                    OpK::V(v) => *v,
                    OpK::P(p) => self.root_val(p),
                };
                let read = self.method_borrow_read(n, recv.ty, recv_v, m);
                self.borrow_expr_mode(Some(kids[0]), recv, m, m.then_some(n), kids[0], true, read)
            }
            None => self.consume(recv, kids[0]),
        };
        let mut vs = SmallU32::default();
        vs.push(rv);
        for &a in &kids[2..] {
            vs.push(self.arg_node(a)?);
        }
        let def = self.tb.callee.get(&n).map(|c| c.0);
        let r = self.finish_call(n, ty, def, vs.as_slice(), None);
        Ok(Op::val(r, ty))
    }

    /// A call argument: a `&mut` place passed on is reborrowed (`&mut *x`, rustc's coercion of an argument to the
    /// parameter's `&mut` type), not moved.
    pub fn arg_node(&mut self, a: u32) -> Result<u32, Gave> {
        let o = self.adj(a)?;
        if matches!(o.k, OpK::P(_)) && self.cx.tys.kind(o.ty) == tk::REF_MUT {
            let d = self.deref_builtin(o, a);
            let call = self.receiver_of(a);
            return Ok(self.borrow(d, true, call, a, false));
        }
        Ok(self.consume(o, a))
    }

    fn is_scalar(&self, t: u32) -> bool {
        is_scalar_ty(self.cx, t)
    }

    fn binary(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let kids = self.kids(n);
        let opk = self.fl(n) & k::F_OP_MASK;
        if opk == k::B_AND || opk == k::B_OR {
            let a = self.val_node(kids[0])?;
            self.use_val(a, n);
            let rhs = self.new_block();
            let join = self.new_block();
            self.goto(rhs);
            self.goto(join);
            self.enter(rhs);
            let b = self.val_node(kids[1])?;
            self.use_val(b, n);
            self.goto(join);
            self.enter(join);
            return Ok(Op::val(NONE, ty));
        }
        let (lt, rt) = (self.nty(kids[0]), self.nty(kids[1]));
        let overloaded = !(self.is_scalar(lt) && self.is_scalar(rt)) || self.tb.callee.contains_key(&n);
        if overloaded && (k::B_EQ..=k::B_GE).contains(&opk) {
            // `PartialEq::eq(&a, &b)`: both operands borrowed.
            let a = self.adj(kids[0])?;
            let ta = self.borrow(a, false, None, kids[0], false);
            let b = self.adj(kids[1])?;
            let tb = self.borrow(b, false, None, kids[1], false);
            self.use_val(ta, n);
            self.use_val(tb, n);
            return Ok(Op::val(NONE, ty));
        }
        let (a, b) = (self.val_node(kids[0])?, self.val_node(kids[1])?);
        Ok(self.fold_vals(&[a, b], ty, n, true))
    }

    /// `lhs = rhs`.
    fn assign(&mut self, n: u32) -> Result<(), Gave> {
        let kids = self.kids(n);
        if self.has_discard_lhs(kids[0]) {
            let o = self.adj(kids[1])?;
            return self.assign_op_place(kids[0], kids[1], o, n);
        }
        let v = self.val_node(kids[1])?;
        self.assign_to(kids[0], v, n)
    }

    fn has_discard_lhs(&self, lhs: u32) -> bool {
        match self.kind(lhs) {
            k::E_INFER => true,
            k::E_PAREN => self.kids(lhs).first().is_some_and(|&c| self.has_discard_lhs(c)),
            k::E_TUPLE | k::E_ARRAY => self.kids(lhs).iter().any(|&c| self.has_discard_lhs(c)),
            _ => false,
        }
    }

    fn assign_op_place(&mut self, lhs: u32, rhs_node: u32, o: Op, n: u32) -> Result<(), Gave> {
        match self.kind(lhs) {
            k::E_INFER => {
                self.inspect(&o, n);
                return Ok(());
            }
            k::E_PAREN => {
                let c = self.kids(lhs)[0];
                return self.assign_op_place(c, rhs_node, o, n);
            }
            k::E_TUPLE if matches!(o.k, OpK::P(_)) => {
                let e = self.cx.tys.ent(o.ty);
                let elem_tys = if e[0] == tk::TUPLE { self.cx.tys.list(e[1]) } else { &[] };
                for (i, c) in self.kids(lhs).into_iter().enumerate() {
                    if self.kind(c) == k::E_RANGE {
                        continue;
                    }
                    let sub_ty = elem_tys.get(i).copied().unwrap_or(0);
                    let sub = self.project(&o, Proj::Field(i as u32), sub_ty);
                    self.assign_op_place(c, rhs_node, sub, n)?;
                }
                return Ok(());
            }
            _ => {}
        }
        let v = self.consume(o, rhs_node);
        self.assign_to(lhs, v, n)
    }

    /// Writes value `v` to the assignee expression `lhs` (a place, or a destructuring of places).
    fn assign_to(&mut self, lhs: u32, v: u32, n: u32) -> Result<(), Gave> {
        match self.kind(lhs) {
            k::E_TUPLE | k::E_ARRAY | k::E_CALL | k::E_STRUCT => {
                let skip = if self.kind(lhs) == k::E_TUPLE || self.kind(lhs) == k::E_ARRAY { 0 } else { 1 };
                for c in self.kids(lhs).into_iter().skip(skip) {
                    let c = if self.kind(c) == k::E_FIELD_INIT {
                        match self.kids(c).first() {
                            Some(&x) => x,
                            None => c,
                        }
                    } else {
                        c
                    };
                    if self.kind(c) == k::E_RANGE {
                        continue;
                    }
                    self.assign_to(c, v, n)?;
                }
                return Ok(());
            }
            k::E_INFER => return Ok(()),
            k::E_PAREN => {
                let c = self.kids(lhs)[0];
                return self.assign_to(c, v, n);
            }
            _ => {}
        }
        let o = self.adj(lhs)?;
        let OpK::P(p) = o.k else { return Ok(()) };
        self.write_place(&p, v, n);
        Ok(())
    }

    /// An assignment of value `v` to place `p`.
    pub fn write_place(&mut self, p: &Place, v: u32, n: u32) {
        let root = self.root_val(p);
        if p.projs.is_empty() {
            // The local is overwritten whole: its old value is dead before this point, the new one live after.
            self.def_val(root, n);
        }
        self.use_val(v, n);
        if let Root::Local(l) = p.root {
            let id = self.place_id(p);
            self.pt(op::ACCESS, id, acc::WRITE, n);
            self.check_mutable(p, n, false);
            if p.projs.is_empty() {
                self.pt(op::ASSIGN, l, 0, n);
            }
            if let Some(path) = self.path_of(p) {
                self.pt(op::INIT, path, 0, n);
            }
        }
        // A write into part of a local (or through a pointer it holds) uses it; only a whole overwrite does not.
        if !p.projs.is_empty() {
            self.use_root(p, n);
        }
        if root != NONE {
            let first = p.projs.iter().position(|x| matches!(x, Proj::Deref(Ptr::Shared | Ptr::Mut | Ptr::Raw { .. })));
            match first {
                None => self.flow_same(v, root),
                Some(0) => {
                    self.flow(v, ALL, root, INNER);
                    if matches!(p.projs.first(), Some(Proj::Deref(Ptr::Mut)))
                        && let Some(fv) = self.split_fut_ref_val(root)
                    {
                        self.flow(v, ALL, fv, ALL);
                    }
                }
                Some(_) => self.flow(v, ALL, root, ALL),
            }
        }
    }

    fn assign_op(&mut self, n: u32) -> Result<(), Gave> {
        let kids = self.kids(n);
        let (lt, rt) = (self.nty(kids[0]), self.nty(kids[1]));
        if self.is_scalar(lt) && self.is_scalar(rt) && !self.tb.callee.contains_key(&n) {
            let v = self.val_node(kids[1])?;
            self.use_val(v, n);
            let o = self.adj(kids[0])?;
            if let OpK::P(p) = o.k
                && let Root::Local(l) = p.root
            {
                let id = self.place_id(&p);
                self.pt(op::ACCESS, id, acc::READ, n);
                self.pt(op::ACCESS, id, acc::WRITE, n);
                self.check_mutable(&p, n, false);
                if p.projs.is_empty() {
                    self.pt(op::ASSIGN, l, 0, n);
                }
                if p.through_ptr() {
                    self.use_root(&p, n);
                }
            }
            return Ok(());
        }
        // `AddAssign::add_assign(&mut lhs, rhs)`: the left place borrowed (two-phase), then the right operand.
        let o = self.adj(kids[0])?;
        let t = self.borrow(o, true, Some(n), kids[0], true);
        let v = self.val_node(kids[1])?;
        let def = self.tb.callee.get(&n).map(|c| c.0);
        let ty = self.nty(n);
        let _ = self.finish_call(n, ty, def, &[t, v], None);
        Ok(())
    }

    fn flow_struct_field(&mut self, v: u32, r: u32, mask: u8) {
        if v == NONE || r == NONE {
            return;
        }
        if mask & 4 != 0 {
            self.flow_same(v, r);
        } else if mask & 16 != 0 {
            self.flow(v, TOP, r, INNER);
            self.flow(v, INNER, r, TOP);
        } else {
            match mask & 3 {
                1 => self.flow(v, ALL, r, TOP),
                2 => self.flow(v, ALL, r, INNER),
                3 => self.flow(v, ALL, r, ALL),
                _ => {}
            }
        }
    }

    fn aggregate(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let kd = self.kind(n);
        if kd == k::E_STRUCT && self.fl(n) & k::F_HAS_BASE == 0 {
            let e = self.cx.tys.ent(ty);
            let owner_def = if e[0] == tk::ADT {
                let first_path = self.kids(n).first().copied().filter(|&c| self.kind(c) == k::E_PATH);
                let var_def = first_path
                    .map(|p| self.tb.body.res[p as usize])
                    .filter(|&r| res::class(r) == res::DEF)
                    .map(res::payload)
                    .filter(|&d| self.cx.w.kind(d) == dk::VARIANT);
                Some(var_def.unwrap_or(e[1]))
            } else {
                None
            };
            if let Some(odef) = owner_def
                && let Some(fields) = self.cx.f.fields.get(&odef)
                && self.sigs.struct_field_buckets(self.shared, self.cx, odef).is_some_and(|b| b.len() == fields.len())
            {
                let r = self.val_for(ty);
                self.def_val(r, n);
                for (i, c) in self.kids(n).into_iter().enumerate() {
                    if self.kind(c) == k::E_PATH && i == 0 {
                        continue;
                    }
                    let mask = self
                        .tb
                        .body
                        .field_pos(c, fields, |d| self.cx.w.defs[d as usize].name)
                        .and_then(|pos| self.sigs.struct_fields[&odef].as_deref()?.get(pos).copied())
                        .unwrap_or(3);
                    if mask & 8 != 0
                        && self.kind(c) == k::E_FIELD_INIT
                        && let Some(&init) = self.kids(c).first()
                        && self.kind(init) == k::E_REF
                        && self.fl(init) & k::F_REF_RAW == 0
                        && let Some(&target) = self.kids(init).first()
                        && self.kind(target) == k::E_PATH
                        && res::class(self.tb.body.res[target as usize]) == res::LOCAL
                    {
                        let l = self.local(res::payload(self.tb.body.res[target as usize]));
                        let lv = self.ir.locals[l as usize].val;
                        if lv == NONE || self.is_summarized_val(lv) {
                            // `&'a [mut] (dyn Fn*(...) -> R + 'a)` field (e.g. `RegionFolder::name`):
                            // borrow with `ClosureRef` so `t.INNER` does not write back into `lv.TOP`,
                            // flow `v.ALL -> r.TOP` for `'a`, and only `lv.TOP -> r.INNER` for `R`.
                            let mutable = self.fl(init) & k::F_REF_MUT != 0;
                            let o = self.adj(target)?;
                            let t = self.borrow_expr_mode(Some(target), o, mutable, None, init, true, BorrowRead::ClosureRef);
                            let adj_op = self.apply_adjs_slice(init, Op::val(t, self.nty(init)), 0)?;
                            let v = self.consume(adj_op, init);
                            self.use_val(v, n);
                            self.flow(v, ALL, r, TOP);
                            self.flow(lv, TOP, r, INNER);
                            continue;
                        }
                    }
                    let v = self.val_node(c)?;
                    self.use_val(v, n);
                    self.flow_struct_field(v, r, mask);
                }
                return Ok(Op::val(r, ty));
            }
        }
        let mut vs = SmallU32::default();
        for (i, c) in self.kids(n).into_iter().enumerate() {
            match self.kind(c) {
                // A struct literal's path.
                k::E_PATH if kd == k::E_STRUCT && i == 0 => {}
                // `..base`: the fields not named are read from `base`.
                _ if kd == k::E_STRUCT && self.fl(n) & k::F_HAS_BASE != 0 && self.kind(c) != k::E_FIELD_INIT => {
                    let o = self.adj(c)?;
                    if let OpK::P(p) = &o.k {
                        if let Root::Local(_) = p.root {
                            for &f in self.unnamed_fields(n).as_slice() {
                                let id = self.place_id(&p.with(Proj::Field(f)));
                                self.pt(op::ACCESS, id, acc::READ, c);
                            }
                        }
                        self.use_root(p, c);
                        let r = self.val_for(o.ty);
                        if r != NONE {
                            let slots = self.place_slots(p, o.root_ty);
                            for &s in slots.tops() {
                                self.edge(s, Ir::slot(r, TOP));
                            }
                            for &s in slots.inners() {
                                self.edge(s, Ir::slot(r, INNER));
                            }
                        }
                        vs.push(r);
                    } else {
                        vs.push(self.consume(o, c));
                    }
                }
                // The repeat count is a constant.
                _ if kd == k::E_REPEAT && i == 1 => {}
                _ => vs.push(self.val_node(c)?),
            }
        }
        let merge = self.is_multi_region_adt(ty);
        let out = self.fold_vals(vs.as_slice(), ty, n, merge);
        if kd == k::E_ARRAY
            && !merge
            && let OpK::V(rv) = out.k
            && rv != NONE
            && !vs.is_empty()
            && vs.iter().any(|&v| self.is_split_future_val(v))
            && vs.iter().all(|&v| v == NONE || self.is_split_future_val(v))
        {
            self.set_val_flag(rv, VF_SPLIT_FUTURE_ITER);
        }
        Ok(out)
    }

    /// Chooses `BorrowRead` for the `&self`/`&mut self` receiver of `call_node`:
    /// - `WriteOnly` if `mutable` and no flow from input 0 can reach a live destination at this call site
    ///   (prevents `v.TOP -> t.INNER -> v.INNER` self-pollution on `checker.visit_body(body)`).
    /// - `TopOnly` if calling an `Iterator` item consumer (`next`, `try_collect`, `find`, `peek`, ...) on a
    ///   split-bucket iterator whose `TOP` holds item loans and `INNER` holds iterator/closure-only loans.
    /// - `InnerOnly` if `recv_ty` is a multi-region ADT `Adt<'a, Rest...>` and the callee never reads `'a`.
    fn method_borrow_read(&mut self, call_node: u32, recv_ty: u32, recv_val: u32, mutable: bool) -> BorrowRead {
        if self.kind(call_node) != k::E_METHOD {
            return BorrowRead::All;
        }
        let Some(&(d, _)) = self.tb.callee.get(&call_node) else { return BorrowRead::All };
        let ret_carries = self.carries(self.nty(call_node));
        let is_split_val = self.is_split_iter_val(recv_val);
        let ed = self.fn_edition(d);
        let sig = self.sigs.get_shared_ref(self.shared, self.cx, d, ed);
        if mutable && sig.known {
            let is_read = sig.flows.iter().any(|&[src, _, dst, _]| src == 0 && (dst != OUT || ret_carries));
            if !is_read {
                return BorrowRead::WriteOnly;
            }
        }
        let self_adt_inner = sig.self_adt_inner_only;
        let self_adt_top = sig.self_adt_top_only;
        let ret_self_assoc_sym = sig.ret_self_assoc_sym;
        if self.shared.is_pin_as_ref(self.cx, d) && self.cx.tys.ok(recv_ty) {
            let re = self.cx.tys.ent(recv_ty);
            if re[0] == tk::ADT
                && let Some(&p_ty) = self.cx.tys.list(re[2]).first()
                && self.cx.tys.ok(p_ty)
            {
                let pe = self.cx.tys.ent(p_ty);
                if matches!(pe[0], tk::REF | tk::REF_MUT)
                    || (pe[0] == tk::ADT && self.shared.deref_adt_inner_only(self.cx, pe[1]))
                {
                    return BorrowRead::InnerOnly;
                }
            }
        }
        if self.shared.is_slice_concat(self.cx, d) && self.is_ref_elem_seq_ty(recv_ty) {
            return BorrowRead::InnerOnly;
        }
        if let Some(asym) = ret_self_assoc_sym
            && self.is_split_out_val(recv_val)
            && self.shared.assoc_ty_param_drops_refs(self.cx, recv_ty, asym)
        {
            return BorrowRead::InnerOnly;
        }
        if self.shared.is_vec_as_slice(self.cx, d)
            && self.is_ref_elem_seq_ty(recv_ty)
            && self.call_arg_is_adt_inner_only(call_node)
        {
            return BorrowRead::InnerOnly;
        }
        if self.shared.is_mut_iter_item_consumer(self.cx, d) {
            if !self.is_split_future_iter_val(recv_val)
                && (is_split_val || self.shared.is_split_iter_adapter(self.cx, recv_ty))
            {
                return BorrowRead::TopOnly;
            }
            if self.cx.tys.kind(recv_ty) == tk::ADT
                && self.shared.iter_adt_inner_only(self.cx, self.cx.tys.ent(recv_ty)[1])
            {
                return BorrowRead::InnerOnly;
            }
        }
        if self_adt_inner && (self.is_multi_region_adt(recv_ty) || self.is_single_ref_wrapper_ty(recv_ty)) {
            return BorrowRead::InnerOnly;
        }
        if self_adt_top && (self.is_multi_region_adt(recv_ty) || self.is_single_ref_wrapper_ty(recv_ty)) {
            return BorrowRead::TopOnly;
        }
        BorrowRead::All
    }

    /// True if call/method expression `n` is passed directly as an argument whose callee's `arg_adt_inner_only`
    /// bit is set (e.g. `self.match_candidates(..., expanded_candidates.as_mut_slice())`).
    fn call_arg_is_adt_inner_only(&mut self, n: u32) -> bool {
        let Some((_, d, arg_idx)) = self.parent_call_arg(n) else { return false };
        let ed = self.fn_edition(d);
        let sig = self.sigs.get_shared_ref(self.shared, self.cx, d, ed);
        sig.known && (sig.arg_adt_inner_only & (1u32 << arg_idx)) != 0
    }

    /// Chooses `BorrowRead` for an explicit `&expr` / `&mut expr` node `n` passed as a call/method argument:
    /// - `WriteOnly` if `mutable` and no flow from this argument reaches a live destination at this call site
    ///   (e.g. `value.fold_with(&mut folder)`, `visit::walk_crate(&mut info_collector, krate)`).
    /// - `ClosureRef` if `mutable` and passing `&mut closure` to an `impl Fn*` (`cb_out_inputs`) parameter.
    /// - `InnerOnly` if passing `&Adt<'a, Rest...>` / `&mut Adt<'a, Rest...>` / `&Vec<&T>` whose `'a` never participates.
    fn ref_arg_borrow_read(&mut self, n: u32, pointee_ty: u32, mutable: bool) -> BorrowRead {
        let is_ref_seq = self.is_ref_elem_seq_ty(pointee_ty);
        if self.k.has_adj.get(n as usize).copied().unwrap_or(false)
            && let Some(adjs) = self.tb.adj.get(&n)
            && !adjs.iter().all(|a| {
                matches!(a, Adj::Deref { overloaded: false } | Adj::Borrow { .. } | Adj::Unsize)
                    || (is_ref_seq && matches!(a, Adj::Deref { overloaded: true }))
            })
        {
            return BorrowRead::All;
        }
        let Some((p, d, arg_idx)) = self.parent_call_arg(n) else { return BorrowRead::All };
        let ret_carries = self.carries(self.nty(p));
        let ed = self.fn_edition(d);
        let sig = self.sigs.get_shared_ref(self.shared, self.cx, d, ed);
        if !sig.known {
            return BorrowRead::All;
        }
        if mutable {
            let is_read =
                sig.flows.iter().any(|&[src, _, dst, _]| src as usize == arg_idx && (dst != OUT || ret_carries));
            if !is_read {
                return BorrowRead::WriteOnly;
            }
            if (sig.cb_out_inputs & (1u32 << arg_idx)) != 0 && self.cx.tys.kind(pointee_ty) == tk::CLOSURE {
                return BorrowRead::ClosureRef;
            }
        }
        if (sig.arg_adt_inner_only & (1u32 << arg_idx)) != 0
            && (is_ref_seq || self.is_multi_region_adt(pointee_ty))
        {
            return BorrowRead::InnerOnly;
        }
        BorrowRead::All
    }

    /// The positions of the fields of struct literal `n`'s type that its field inits do not name.
    fn unnamed_fields(&self, n: u32) -> SmallU32 {
        let mut out = SmallU32::default();
        let e = self.cx.tys.ent(self.nty(n));
        let Some(fields) = (e[0] == tk::ADT).then(|| self.cx.f.fields.get(&e[1])).flatten() else { return out };
        let mut named = SmallU32::default();
        for c in self.kids(n) {
            if self.kind(c) == k::E_FIELD_INIT
                && let Some(pos) = self.tb.body.field_pos(c, fields, |d| self.cx.w.defs[d as usize].name)
            {
                named.push(pos as u32);
            }
        }
        for i in 0..fields.len() as u32 {
            if !named.as_slice().contains(&i) {
                out.push(i);
            }
        }
        out
    }

    /// A closure (or async block) `n`: its captures are borrowed or moved here; the closure holds what they hold.
    pub fn closure(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let r = self.val_for(ty);
        self.def_val(r, n);
        if self.k.closures.is_empty() {
            return Ok(Op::val(r, ty));
        }
        let Some(&ci) = self.k.closures.get(&n) else { return Ok(Op::val(r, ty)) };
        let tb = self.tb;
        let before = self.ir.loans.len();
        let is_closure_expr = self.kind(n) == k::E_CLOSURE;
        let is_async_block = self.kind(n) == k::E_BLOCK && self.fl(n) & k::F_ASYNC != 0;
        let has_summary = (is_closure_expr || is_async_block)
            && self.k.closure_summaries.get(ci).is_some_and(|s| s.known);
        let use_item_mask = has_summary
            && self.k.closure_summaries.get(ci).is_some_and(|s| !s.item_cap_mask.is_empty())
            && {
                let p = self.tb.body.parent[n as usize];
                let ret_split_fut = self.k.closure_summaries.get(ci).is_some_and(|s| s.ret_split_future);
                p != concorde_check::ast::NONE
                    && matches!(self.kind(p), k::E_METHOD | k::E_CALL)
                    && self.kids(p).get(2) == Some(&n)
                    && (self.shared.is_flat_map_ty(self.cx, self.nty(p))
                        || (ret_split_fut
                            && self.shared.split_iter_inner(self.cx, self.nty(p)).is_some_and(|(_, is_map)| is_map)))
            };
        for (k, cap) in tb.closures[ci].caps.iter().enumerate() {
            let Some((place, pty)) = self.cap_place(cap.var, &cap.projs) else { continue };
            let o = Op::place(place, if cap.place_ty != 0 { cap.place_ty } else { pty });
            let root_ty = o.root_ty;
            let v = match cap.kind {
                IMM => self.borrow(o, false, None, n, false),
                UNIQUE => self.borrow_expr_mode(None, o, true, None, n, false, BorrowRead::NoWriteBack),
                MUT => self.borrow_expr_mode(None, o, true, None, n, true, BorrowRead::NoWriteBack),
                VALUE => self.consume(o, n),
                _ => NONE,
            };
            self.use_val(v, n);
            if has_summary {
                // `r.INNER` holds ALL captures (needed as long as the closure itself lives or escapes).
                // `r.TOP` holds ONLY what flows into the closure's return value (or inner iterator's `Item` for `FlatMap`).
                self.flow(v, ALL, r, INNER);
                let mask = self
                    .k
                    .closure_summaries
                    .get(ci)
                    .and_then(|s| if use_item_mask { s.item_cap_mask.get(k) } else { s.cap_mask.get(k) })
                    .copied()
                    .unwrap_or(7);
                if cap.kind == VALUE {
                    if mask & (1 | 2) != 0 {
                        self.flow(v, TOP, r, TOP);
                    }
                    if mask & (1 | 4) != 0 {
                        self.flow(v, INNER, r, TOP);
                    }
                } else {
                    if mask & 1 != 0 {
                        self.flow(v, TOP, r, TOP);
                    }
                    if mask & (2 | 4) != 0 && r != NONE {
                        let slots = self.place_slots(&place, root_ty);
                        if mask & 2 != 0 {
                            for &s in slots.tops() {
                                self.edge(s, Ir::slot(r, TOP));
                            }
                        }
                        if mask & 4 != 0 {
                            for &s in slots.inners() {
                                self.edge(s, Ir::slot(r, TOP));
                            }
                        }
                    }
                }
            } else if cap.kind == IMM {
                // An `IMM` capture (`&'a T`) can be copied out of `&mut self` in a `FnMut` closure (including `PollFn`).
                self.flow(v, ALL, r, ALL);
            } else {
                self.flow_same(v, r);
            }
        }
        if is_closure_expr {
            for l in &mut self.ir.loans[before..] {
                l.closure_cap = true;
            }
            if has_summary {
                self.set_val_flag(r, VF_SUMMARIZED);
            }
        } else if is_async_block && has_summary {
            self.set_val_flag(r, VF_SPLIT_FUTURE);
        }
        Ok(Op::val(r, ty))
    }

    /// Whether borrowing expression `n` (`&n` or `&mut n`, of type `ty`) is rvalue-promoted to `'static` by rustc.
    pub fn is_promotable(&mut self, n: u32, mutable: bool, ty: u32) -> bool {
        let mut c = n;
        while self.kind(c) == k::E_PAREN {
            match self.kids(c).first() {
                Some(&x) => c = x,
                None => return false,
            }
        }
        if mutable {
            // `&mut` is promoted for empty arrays (`&mut []`, `&mut [_; 0]`, `&mut EMPTY_CONST_ARRAY`) or `const { .. }`.
            return match self.kind(c) {
                k::E_ARRAY => self.kids(c).is_empty(),
                k::E_REPEAT => {
                    self.cx.tys.array_len(ty) == Some(0)
                        || self.kids(c).get(1).is_some_and(|&len| {
                            self.kind(len) == k::E_LIT && self.tb.body.litval[len as usize] == 0
                        })
                }
                k::E_BLOCK => {
                    self.fl(c) & k::F_CONST != 0
                        || (self.cx.tys.array_len(ty) == Some(0) && self.promotable_expr(c, true, 0))
                }
                k::E_INDEX => self.kids(c).first().is_some_and(|&base| self.is_promotable(base, true, self.nty(base))),
                k::E_MACRO | k::E_BUILTIN | k::E_INFER => true,
                _ => self.cx.tys.array_len(ty) == Some(0) && self.promotable_expr(c, true, 0),
            };
        }
        self.promotable_expr(c, true, 0)
    }

    /// Whether `t` is an ADT that directly implements `Drop` (including `Box`) or is `UnsafeCell`.
    fn adt_blocks_promotion(&self, t: u32) -> bool {
        let e = self.cx.tys.ent(t);
        e[0] == tk::ADT
            && (e[1] == self.cx.tys.boxed
                || self.shared.all_drop_adts(self.cx).contains_key(&e[1])
                || self.shared.unsafe_cell(self.cx) == Some(e[1]))
    }

    #[inline]
    fn is_promotable_fn(&self, d: u32) -> bool {
        self.shared.is_promotable_fn(self.cx, d)
    }

    /// Whether `n` names a place inside a `static` item (whose `&` / `&raw const` address is a `'static` constant).
    fn is_static_place(&mut self, n: u32, depth: u32) -> bool {
        if depth > 32 {
            return false;
        }
        let kids = self.kids(n);
        match self.kind(n) {
            k::E_PAREN | k::E_FIELD | k::E_TUPLE_FIELD => {
                kids.first().is_some_and(|&c| self.is_static_place(c, depth + 1))
            }
            k::E_INDEX => {
                kids.len() >= 2
                    && self.is_static_place(kids[0], depth + 1)
                    && self.promotable_expr(kids[1], false, depth + 1)
            }
            k::E_PATH => {
                let r = self.tb.body.res[n as usize];
                res::class(r) == res::DEF
                    && self.tb.body.rest[n as usize] & pf::REST_MASK == 0
                    && self.cx.w.kind(res::payload(r)) == dk::STATIC
            }
            _ => false,
        }
    }

    fn promotable_expr(&mut self, n: u32, top: bool, depth: u32) -> bool {
        if depth > 32 {
            return true;
        }
        if !top
            && self.k.has_adj.get(n as usize).copied().unwrap_or(false)
            && let Some(a) = self.tb.adj.get(&n)
        {
            let shared = self.cx.tys.kind(self.nty(n)) == tk::REF;
            let mut derefs = 0u32;
            for x in a {
                match x {
                    Adj::Reify | Adj::Unsize | Adj::ClosureFnPtr => {}
                    Adj::Deref { overloaded: false } if shared => derefs += 1,
                    Adj::Borrow { mutable: false } => derefs = derefs.saturating_sub(1),
                    _ => return false,
                }
            }
            if derefs != 0 {
                return false;
            }
        }
        let kd = self.kind(n);
        let fl = self.fl(n);
        let kids = self.kids(n);
        match kd {
            k::E_LIT | k::E_INFER | k::E_MACRO | k::E_BUILTIN => true,
            k::E_BLOCK => {
                if fl & k::F_CONST != 0 {
                    return true;
                }
                if fl & (k::F_ASYNC | k::F_GEN | k::F_TRY | k::F_BLOCK_LABEL) != 0 {
                    return false;
                }
                let mut stmts = SmallU32::default();
                for c in self.tb.body.kid_list(n) {
                    if !matches!(self.kind(c), k::LIFETIME | k::ATTR) {
                        stmts.push(c);
                    }
                }
                let Some(&last) = stmts.last() else { return false };
                for &s in &stmts[..stmts.len() - 1] {
                    let sk = self.kind(s);
                    if matches!(sk, k::STMT_LET | k::STMT_SEMI | k::STMT_EXPR)
                        || (k::E_LIT..=k::E_USE).contains(&sk)
                    {
                        return false;
                    }
                }
                let tail = match self.kind(last) {
                    k::STMT_EXPR => match self.kids(last).last() {
                        Some(&e) => e,
                        None => return false,
                    },
                    tk_ if (k::E_LIT..=k::E_USE).contains(&tk_) && tk_ != k::ARM => last,
                    _ => return false,
                };
                self.promotable_expr(tail, top, depth + 1)
            }
            k::E_PAREN => kids.first().is_some_and(|&c| self.promotable_expr(c, top, depth + 1)),
            k::E_REF => {
                let Some(&c) = kids.first() else { return false };
                if fl & k::F_REF_RAW != 0 {
                    return fl & k::F_REF_MUT == 0 && self.is_static_place(c, depth + 1);
                }
                if fl & k::F_REF_MUT != 0 {
                    self.is_promotable(c, true, self.nty(c))
                } else {
                    self.is_static_place(c, depth + 1) || self.promotable_expr(c, false, depth + 1)
                }
            }
            k::E_PATH => {
                let r = self.tb.body.res[n as usize];
                if res::class(r) == res::LOCAL || self.adt_blocks_promotion(self.nty(n)) {
                    return false;
                }
                let is_const_def = |d: u32| {
                    matches!(
                        self.cx.w.kind(d),
                        dk::CONST | dk::ASSOC_CONST | dk::CONST_PARAM | dk::STRUCT | dk::VARIANT | dk::FN | dk::ASSOC_FN
                    )
                };
                if let Some(&(d, _)) = self.tb.callee.get(&n) {
                    return is_const_def(d);
                }
                if fl & k::F_QSELF != 0 {
                    return true;
                }
                let rest = self.tb.body.rest[n as usize] & pf::REST_MASK;
                match res::class(r) {
                    res::DEF => is_const_def(res::payload(r)) || rest != 0,
                    res::SELF_CTOR => true,
                    res::PRIM | res::SELF_TY_PARAM | res::SELF_TY_ALIAS => rest != 0,
                    _ => false,
                }
            }
            k::E_CLOSURE => self.k.closures.get(&n).is_none_or(|&ci| self.tb.closures[ci].caps.is_empty()),
            k::E_ARRAY => kids.is_empty() || kids.iter().all(|&c| self.promotable_expr(c, false, depth + 1)),
            k::E_REPEAT => {
                self.cx.tys.array_len(self.nty(n)) == Some(0)
                    || kids.get(1).is_some_and(|&len| {
                        self.kind(len) == k::E_LIT && self.tb.body.litval[len as usize] == 0
                    })
                    || kids.first().is_some_and(|&c| self.promotable_expr(c, false, depth + 1))
            }
            k::E_TUPLE | k::E_RANGE => kids.iter().all(|&c| self.promotable_expr(c, false, depth + 1)),
            k::E_FIELD_INIT => {
                if let Some(&c) = kids.first() {
                    self.promotable_expr(c, false, depth + 1)
                } else {
                    res::class(self.tb.body.res[n as usize]) != res::LOCAL
                }
            }
            k::E_STRUCT => {
                !self.adt_blocks_promotion(self.nty(n))
                    && kids[1..].iter().all(|&c| self.promotable_expr(c, false, depth + 1))
            }
            k::E_FIELD | k::E_TUPLE_FIELD => kids.first().is_some_and(|&c| {
                !self.adt_blocks_promotion(self.nty(c)) && self.promotable_expr(c, top, depth + 1)
            }),
            k::E_INDEX => {
                kids.len() >= 2
                    && self.promotable_expr(kids[0], false, depth + 1)
                    && ((top
                        && !self.tb.callee.contains_key(&n)
                        && matches!(self.cx.tys.kind(self.nty(kids[0])), tk::ARRAY | tk::SLICE))
                        || self.promotable_expr(kids[1], false, depth + 1))
            }
            k::E_CAST => kids.first().is_some_and(|&c| self.promotable_expr(c, false, depth + 1)),
            k::E_UNARY => {
                fl & 3 != k::U_DEREF && kids.first().is_some_and(|&c| self.promotable_expr(c, false, depth + 1))
            }
            k::E_BINARY => {
                let op = fl & k::F_OP_MASK;
                let ok_op = match op {
                    k::B_DIV | k::B_REM => kids.get(1).is_some_and(|&rhs| {
                        !(self.kind(rhs) == k::E_LIT && self.tb.body.litval[rhs as usize] == 0)
                    }),
                    k::B_AND | k::B_OR => kids.iter().all(|&c| self.cx.tys.kind(self.nty(c)) == tk::BOOL),
                    _ => true,
                };
                ok_op
                    && kids.iter().all(|&c| {
                        matches!(
                            self.cx.tys.kind(self.nty(c)),
                            tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR
                        ) && self.promotable_expr(c, false, depth + 1)
                    })
            }
            k::E_CALL => {
                let Some(&callee) = kids.first() else { return false };
                if self.adt_blocks_promotion(self.nty(n)) {
                    return false;
                }
                let (def, is_ctor) = self.call_callee(n, callee, false);
                let ok_callee = is_ctor
                    || def.is_some_and(|d| {
                        matches!(self.cx.w.kind(d), dk::FN | dk::ASSOC_FN) && self.is_promotable_fn(d)
                    });
                ok_callee && kids[1..].iter().all(|&c| self.promotable_expr(c, false, depth + 1))
            }
            k::E_METHOD => {
                if self.adt_blocks_promotion(self.nty(n)) {
                    return false;
                }
                let ok_callee = self.tb.callee.get(&n).is_some_and(|&(d, _)| self.is_promotable_fn(d));
                ok_callee
                    && kids.first().is_some_and(|&c| self.promotable_expr(c, false, depth + 1))
                    && kids.get(2..).is_none_or(|a| a.iter().all(|&c| self.promotable_expr(c, false, depth + 1)))
            }
            _ => false,
        }
    }

    /// The place a capture names: the local `var` and the projections, derefs typed along the way.
    fn cap_place(&mut self, var: u32, projs: &[PK]) -> Option<(Place, u32)> {
        if var as usize >= self.tb.body.len() {
            return None;
        }
        let l = self.local(var);
        let mut p = Place::local(l);
        let mut t = self.ir.locals[l as usize].ty;
        let mut args: &[u32] = &[];
        for x in projs {
            // A parameter of the last ADT's arguments, resolved.
            if self.cx.tys.kind(t) == tk::PARAM {
                let i = self.cx.tys.ent(t)[1] as usize;
                t = args.get(i).copied().unwrap_or(0);
            }
            match *x {
                PK::Deref => {
                    let ptr = self.ptr_of(t)?;
                    p = p.with(Proj::Deref(ptr));
                    t = self.cx.tys.pointee(t).unwrap_or(0);
                }
                PK::Field(i, var) => {
                    let e = self.cx.tys.ent(t);
                    let key = if e[0] == tk::ADT && self.cx.w.kind(e[1]) == dk::UNION { UNION_FIELD } else { i };
                    p = p.with(Proj::Field(key));
                    t = match e[0] {
                        tk::TUPLE => self.cx.tys.list(e[1]).get(i as usize).copied().unwrap_or(0),
                        tk::ADT => {
                            let owner = if self.cx.w.kind(e[1]) == dk::ENUM {
                                self.cx.f.variants.get(&e[1]).and_then(|v| v.get(var as usize)).copied().unwrap_or(e[1])
                            } else {
                                e[1]
                            };
                            args = self.cx.tys.list(e[2]);
                            let fd = self.cx.f.fields.get(&owner).and_then(|v| v.get(i as usize)).copied();
                            fd.map_or(0, |f| self.cx.w.ty_of.get(f as usize).copied().unwrap_or(0))
                        }
                        _ => 0,
                    };
                }
                PK::Index | PK::Subslice => {
                    p = p.with(Proj::Index);
                    let e = self.cx.tys.ent(t);
                    t = if matches!(e[0], tk::ARRAY | tk::SLICE) { e[1] } else { 0 };
                }
            }
        }
        Some((p, t))
    }
}

/// Whether type parameter `sym` of fn `d` (or of its impl or trait; `SELF_COND`: the trait's `Self`) is
/// instantiated in `args` with a type that can hold a region (unknown: yes).
fn param_carries_with(
    cx: &crate::Cx<'_>,
    shared: &SharedCache,
    carry_memo: &mut FxMap<u32, bool>,
    d: u32,
    sym: u32,
    args: &[u32],
) -> bool {
    if sym == crate::sig::SELF_COND {
        return args.first().is_none_or(|&t| shared.carries_fast(cx, t, carry_memo));
    }
    for owner in [d, cx.w.parent(d)] {
        let Some(pds) = cx.f.param_defs.get(&owner) else { continue };
        for &pd in pds {
            if cx.w.defs.get(pd as usize).is_some_and(|x| x.name == sym) {
                return match cx.f.param_index.get(&pd).and_then(|&i| args.get(i as usize)) {
                    Some(&t) => shared.carries_fast(cx, t, carry_memo),
                    None => true,
                };
            }
        }
    }
    true
}
