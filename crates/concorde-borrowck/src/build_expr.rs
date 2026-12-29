//! Expressions: places, adjustments, operators, assignments, and aggregates.

use crate::build::{
    B, BorrowRead, Gave, Op, OpK, SmallU32, UNION_FIELD, VF_REF_ONLY_TOP, VF_SPLIT_FUTURE, VF_SPLIT_FUTURE_ITER,
    VF_SPLIT_ITER, VF_SUMMARIZED, is_scalar_ty,
};
use crate::ir::*;
use crate::sig::{ALL, INNER, TOP};
use concorde_check::ast::k;
use concorde_check::cx::Adj;
use concorde_resolve::consts::{dk, pf, res};
use concorde_ty::consts::tk;

/// Field keys for a field named by symbol whose position the walk could not find.
const NAMED_FIELD: u32 = 0x4000_0000;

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
    pub(crate) fn has_adj(&self, n: u32) -> bool {
        self.k.has_adj.get(n as usize).copied().unwrap_or(false)
    }
    #[inline]
    pub(crate) fn is_non_raw_ref(&self, n: u32) -> bool {
        self.kind(n) == k::E_REF && self.fl(n) & k::F_REF_RAW == 0
    }
    #[inline]
    pub(crate) fn adt_def(&self, ty: u32) -> Option<u32> {
        self.cx.tys.ok(ty).then(|| self.cx.tys.ent(ty)).filter(|e| e[0] == tk::ADT).map(|e| e[1])
    }
    pub(crate) fn flow_to(&mut self, src: u32, sb: u8, use_v: u32, ty: u32, n: u32, db: u8) -> Op {
        let r = self.val_for(ty);
        self.def_val(r, n);
        self.use_val(use_v, n);
        self.flow(src, sb, r, db);
        Op::val(r, ty)
    }

    /// Node `n`'s value: evaluated, adjusted, consumed.
    pub fn val_node(&mut self, n: u32) -> Result<u32, Gave> {
        let o = self.adj(n)?;
        Ok(self.consume(o, n))
    }

    /// Node `n` evaluated and adjusted, not consumed.
    pub fn adj(&mut self, n: u32) -> Result<Op, Gave> {
        // Cancel redundant shared `&(&T)` followed by a leading builtin `Adj::Deref { overloaded: false }`:
        // avoids merging `TOP` (`&self`) and `INNER` (`'tcx`) before immediately dereferencing back to `&T`.
        if self.is_non_raw_ref(n)
            && self.fl(n) & k::F_REF_MUT == 0
            && self.has_adj(n)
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
        let _ = self.val_node(n)?;
        Ok(())
    }

    fn apply_adjs_slice(&mut self, n: u32, o: Op, skip: usize) -> Result<Op, Gave> {
        if self.tb.adj.is_empty() || !self.has_adj(n) {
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

    pub(crate) fn receiver_of(&self, n: u32) -> Option<u32> {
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
            if self.has_adj(n)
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
                k::E_UNARY if self.fl(p) & 3 == k::U_DEREF => {
                    // Dereferencing a raw pointer (`*mut T` / `*const T`) copies the pointer by shared read;
                    // writing `**sym = 42` (`Sym<*mut T>: Deref<Target = *mut T>`) does not need `&mut sym`.
                    if matches!(self.cx.tys.kind(self.nty(n)), tk::PTR_MUT | tk::PTR_CONST) {
                        return false;
                    }
                }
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

    pub(crate) fn is_pin_mut(&self, t: u32) -> bool {
        let Some(pin) = self.shared.well_known(self.cx).pin_adt else { return false };
        let e = self.cx.tys.ent(t);
        e[0] == tk::ADT
            && e[1] == pin
            && self.cx.tys.list(e[2]).first().is_some_and(|&inner| self.cx.tys.kind(inner) == tk::REF_MUT)
    }

    pub(crate) fn is_fn_mut_future(&self, t: u32) -> bool {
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
        if let Some(tr) = self.shared.well_known(self.cx).use_cloned_trait {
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
            k::E_UNARY if self.fl(n) & 3 == k::U_DEREF => {
                let c = self.kids(n)[0];
                let o = self.adj(c)?;
                let mut d = if self.ptr_of(o.ty).is_some() {
                    self.deref_builtin(o, n)
                } else {
                    let mutable = self.mut_ctx(n);
                    self.deref_overloaded(Some(c), o, mutable, n)
                };
                d.ty = ty;
                d
            }
            k::E_UNARY => {
                let v = self.val_node(self.kids(n)[0])?;
                self.fold_vals(&[v], ty, n, true)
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
                    self.flow_to(t, INNER, t, ty, n, ALL)
                } else {
                    let v = self.consume(o, c);
                    self.fold_vals(&[v], ty, n, false)
                }
            }
            k::E_AWAIT => {
                let c = self.kids(n)[0];
                let v = self.val_node(c)?;
                let split_flow = if self.has_val_flag(v, VF_SPLIT_FUTURE) {
                    Some((v, TOP))
                } else if let Some(orig_fut) = self.split_fut_ref_val(v) {
                    Some((orig_fut, TOP))
                } else if self.is_fn_mut_future(self.nty(c)) {
                    Some((v, INNER))
                } else {
                    None
                };
                if let Some((src, sb)) = split_flow {
                    self.flow_to(src, sb, v, ty, n, ALL)
                } else {
                    self.fold_vals(&[v], ty, n, true)
                }
            }
            k::E_CAST if matches!(self.cx.tys.kind(ty), tk::REF | tk::REF_MUT) => {
                // `x as &T` / `x as &mut T` on `x: &mut T` is an implicit reborrow (`&*x` / `&mut *x`), not a move.
                let c = self.kids(n)[0];
                let o = self.adj(c)?;
                if matches!(o.k, OpK::P(_)) && self.cx.tys.kind(o.ty) == tk::REF_MUT {
                    let mutable = self.cx.tys.kind(ty) == tk::REF_MUT;
                    let d = self.deref_builtin(o, n);
                    let t = self.borrow(d, mutable, None, n, false);
                    Op::val(t, ty)
                } else {
                    let v = self.consume(o, c);
                    self.fold_vals(&[v], ty, n, false)
                }
            }
            k::E_CAST | k::E_TRY => {
                let v = self.val_node(self.kids(n)[0])?;
                let out = self.fold_vals(&[v], ty, n, false);
                if kd == k::E_TRY {
                    if let OpK::V(ov) = out.k
                        && ov != NONE
                    {
                        self.set_val_flag(
                            ov,
                            self.val_flags(v) & (VF_REF_ONLY_TOP | VF_SPLIT_FUTURE | VF_SPLIT_ITER | VF_SPLIT_FUTURE_ITER),
                        );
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
                let _ = self.cond_bool(n)?;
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
        // `*Index::index(&base, i)` / `*IndexMut::index_mut(&mut base, i)` (two-phase on `&mut base`).
        let mutable = self.mut_ctx(n);
        let split_ref_map = !mutable
            && matches!(&base.k, OpK::P(p) if self.has_val_flag(self.root_val(p), crate::build::VF_DOUBLE_REF_TOP))
            && self.is_shared_ref_or_ref_tuple(ty);
        let t = if split_ref_map {
            let lv = match &base.k { OpK::P(p) => self.root_val(p), _ => NONE };
            let t = self.borrow_expr_mode(Some(kids[0]), base, false, None, n, true, BorrowRead::InnerOnly);
            if lv != NONE {
                self.flow(lv, TOP, t, TOP);
                self.set_val_flag(t, crate::build::VF_DOUBLE_REF_TOP);
            }
            t
        } else {
            self.borrow_expr(Some(kids[0]), base, mutable, mutable.then_some(n), n, true)
        };
        let i = self.val_node(kids[1])?;
        self.activate(n);
        self.use_val(t, n);
        self.use_val(i, n);
        let ptr = if mutable { Ptr::Mut } else { Ptr::Shared };
        Ok(Op::place(Place::temp(t, Proj::Deref(ptr)), ty))
    }

    fn binary(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let kids = self.kids(n);
        let opk = self.fl(n) & k::F_OP_MASK;
        if opk == k::B_AND || opk == k::B_OR {
            let a = self.val_node(kids[0])?;
            self.use_val(a, n);
            let (rhs, join) = (self.new_block(), self.new_block());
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
        let overloaded = !(is_scalar_ty(self.cx, lt) && is_scalar_ty(self.cx, rt)) || self.tb.callee.contains_key(&n);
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
                let skip = usize::from(!matches!(self.kind(lhs), k::E_TUPLE | k::E_ARRAY));
                for c in self.kids(lhs).into_iter().skip(skip) {
                    let c = if self.kind(c) == k::E_FIELD_INIT { self.kids(c).first().copied().unwrap_or(c) } else { c };
                    if self.kind(c) != k::E_RANGE {
                        self.assign_to(c, v, n)?;
                    }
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
        self.poison_tuple_elems(root);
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
        if (is_scalar_ty(self.cx, lt) && is_scalar_ty(self.cx, rt)) && !self.tb.callee.contains_key(&n) {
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

    pub(crate) fn flow_struct_field(&mut self, v: u32, r: u32, mask: u8) {
        if v == NONE || r == NONE {
            return;
        }
        if mask & crate::sig_adt::BOUND_SPILL != 0 {
            self.flow(v, ALL, r, ALL);
        } else if mask & 4 != 0 {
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
            let owner_def = self.adt_def(ty).map(|adt| {
                self.kids(n)
                    .first()
                    .copied()
                    .filter(|&c| self.kind(c) == k::E_PATH)
                    .map(|p| self.tb.body.res[p as usize])
                    .filter(|&r| res::class(r) == res::DEF)
                    .map(res::payload)
                    .filter(|&d| self.cx.w.kind(d) == dk::VARIANT)
                    .unwrap_or(adt)
            });
            if let Some(odef) = owner_def
                && let Some(fields) = self.cx.f.fields.get(&odef)
                && self.sigs.struct_field_buckets(self.shared, self.cx, odef).is_some_and(|b| b.len() == fields.len())
            {
                let r = self.val_for(ty);
                self.def_val(r, n);
                let track_fields = self.adt_def(ty) == Some(odef)
                    && (2..=8).contains(&fields.len())
                    && self.shared.struct_disjoint_lt_fields(self.cx, odef);
                let mut field_vals = [NONE; 8];
                let mut filled = 0u8;
                for (i, c) in self.kids(n).into_iter().enumerate() {
                    if self.kind(c) == k::E_PATH && i == 0 {
                        continue;
                    }
                    let pos = self.tb.body.field_pos(c, fields, |d| self.cx.w.defs[d as usize].name);
                    let mask = pos
                        .and_then(|pos| self.sigs.struct_fields[&odef].as_deref()?.get(pos).copied())
                        .unwrap_or(3);
                    if mask & 8 != 0
                        && self.kind(c) == k::E_FIELD_INIT
                        && let Some(&init) = self.kids(c).first()
                        && self.is_non_raw_ref(init)
                        && let Some(&target) = self.kids(init).first()
                        && let Some(lv) = self.local_val_of_path(target)
                        && (lv == NONE || self.has_val_flag(lv, VF_SUMMARIZED))
                    {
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
                    let v = self.val_node(c)?;
                    self.use_val(v, n);
                    self.flow_struct_field(v, r, mask);
                    if track_fields && let Some(p) = pos && p < 8 {
                        field_vals[p] = v;
                        filled |= 1u8 << p;
                    }
                }
                if track_fields && filled == ((1u16 << fields.len()) - 1) as u8 {
                    self.set_tuple_elems(r, field_vals, fields.len() as u8);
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
        if kd == k::E_TUPLE
            && let OpK::V(rv) = out.k
            && rv != NONE
            && (2..=8).contains(&vs.len())
        {
            let mut arr = [NONE; 8];
            arr[..vs.len()].copy_from_slice(vs.as_slice());
            self.last_tuple_vals = Some((rv, arr, vs.len() as u8));
            self.set_tuple_elems(rv, arr, vs.len() as u8);
        }
        if kd == k::E_ARRAY
            && !merge
            && let OpK::V(rv) = out.k
            && rv != NONE
            && !vs.is_empty()
            && vs.iter().any(|&v| self.has_val_flag(v, VF_SPLIT_FUTURE))
            && vs.iter().all(|&v| v == NONE || self.has_val_flag(v, VF_SPLIT_FUTURE))
        {
            self.set_val_flag(rv, VF_SPLIT_FUTURE_ITER);
        }
        Ok(out)
    }

    /// The positions of the fields of struct literal `n`'s type that its field inits do not name.
    fn unnamed_fields(&self, n: u32) -> SmallU32 {
        let mut out = SmallU32::default();
        let Some(fields) = self.adt_def(self.nty(n)).and_then(|d| self.cx.f.fields.get(&d)) else { return out };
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
}
