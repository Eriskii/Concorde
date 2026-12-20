//! Expressions: places, adjustments, calls and their signatures' flows, operators, aggregates, closures' captures.

use crate::build::{B, Gave, Op, OpK, SharedCache, SmallU32, is_scalar_ty, push_flow};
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

    /// Node `n`'s value: evaluated, adjusted, consumed.
    pub fn val_node(&mut self, n: u32) -> Result<u32, Gave> {
        let o = self.adj(n)?;
        Ok(self.consume(o, n))
    }

    /// Node `n` evaluated and adjusted, not consumed.
    pub fn adj(&mut self, n: u32) -> Result<Op, Gave> {
        let o = self.expr(n)?;
        self.apply_adjs(n, o)
    }

    /// Evaluates `n` for its effects; a place it names is consumed (`x;` moves `x`).
    pub fn effect(&mut self, n: u32) -> Result<(), Gave> {
        let v = self.val_node(n)?;
        let _ = v;
        Ok(())
    }

    fn apply_adjs(&mut self, n: u32, o: Op) -> Result<Op, Gave> {
        if self.tb.adj.is_empty() || !self.k.has_adj.get(n as usize).copied().unwrap_or(false) {
            return Ok(o);
        }
        let tb = self.tb;
        let Some(adjs) = tb.adj.get(&n) else { return Ok(o) };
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
                    let t = self.borrow_expr(Some(n), cur, mutable, two_phase, n, true);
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
        let t = self.borrow_expr(expr_node, o, mutable, None, n, true);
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
                        Op::place(Place::local(l), ty)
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
                    let t = self.borrow_expr(Some(c), o, self.fl(n) & k::F_REF_MUT != 0, None, n, true);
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
                if self.is_fn_mut_future(self.nty(c)) {
                    // `PollFn<F>` where `F: FnMut(&mut Context) -> Poll<T>` cannot return its own `&mut` capture
                    // (`TOP`), only regions inside those captures (`INNER`) or `IMM` captures (which flow into both).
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
            let e24 = self.edition_2024;
            let krate = self.cx.f.krate.get(d as usize).copied().unwrap_or(0);
            let ed = self.cx.f.crate_edition.get(krate as usize).map_or(e24, |&e| e >= 2024);
            let sig = self.sigs.get_shared_ref(self.shared, self.cx, d, ed);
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
                let carry_memo = &mut *self.carry_memo;
                let edges = &mut self.ir.edges;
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
                        if !args.is_empty() && !cond.iter().any(|&p| param_carries_with(cx, shared, carry_memo, d, p, args)) {
                            continue;
                        }
                    }
                    push_flow(edges, src, sb, target, db);
                }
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
            return Ok(self.fold_vals(vs.as_slice(), ty, n, false));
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
            Some(m) => self.borrow_expr(Some(kids[0]), recv, m, m.then_some(n), kids[0], true),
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
                Some(0) => self.flow(v, ALL, root, INNER),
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

    fn aggregate(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let kd = self.kind(n);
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
                            let slots = self.place_slots(p);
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
        Ok(self.fold_vals(vs.as_slice(), ty, n, false))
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
        for cap in &tb.closures[ci].caps {
            let Some((place, pty)) = self.cap_place(cap.var, &cap.projs) else { continue };
            let o = Op::place(place, if cap.place_ty != 0 { cap.place_ty } else { pty });
            let v = match cap.kind {
                IMM => self.borrow(o, false, None, n, false),
                UNIQUE => self.borrow(o, true, None, n, false),
                MUT => self.borrow(o, true, None, n, true),
                VALUE => self.consume(o, n),
                _ => NONE,
            };
            self.use_val(v, n);
            if cap.kind == IMM {
                // An `IMM` capture (`&'a T`) can be copied out of `&mut self` in a `FnMut` closure (including `PollFn`).
                self.flow(v, ALL, r, ALL);
            } else {
                self.flow_same(v, r);
            }
        }
        if self.kind(n) == k::E_CLOSURE {
            for l in &mut self.ir.loans[before..] {
                l.closure_cap = true;
            }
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
                    p = p.with(Proj::Field(i));
                    let e = self.cx.tys.ent(t);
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
