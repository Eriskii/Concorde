//! Constraint generation: per node, from the AST and the variables of its children only (so every node can be
//! processed independently). Output: equalities on `inf.eqs`, pending items, per-node facts.

use crate::ast::{NONE, k, lit};
use crate::cx::{Chk, Pending, is_pat_kind, pk};
use concorde_ty::consts::{ck, tk, ty};

impl Chk<'_> {
    pub fn g(&self, bi: usize, n: u32) -> u32 {
        self.bi[bi].base + n
    }

    pub fn int_value(&self, bi: usize, n: u32) -> Option<u64> {
        let v = self.bodies[bi].litval[n as usize];
        (v != u64::MAX).then_some(v)
    }

    pub fn gen_all(&mut self) {
        // Pass 0: classes of literal variables, enclosing targets, break flags.
        for bi in 0..self.bodies.len() {
            let b = self.bodies[bi];
            let base = self.bi[bi].base;
            self.inf.set_body(bi as u32);
            for n in 0..b.len() as u32 {
                let g = base + n;
                let kd = b.kind[n as usize];
                if kd == k::E_LIT || kd == k::PAT_LIT {
                    let c = match b.lit[n as usize] {
                        lit::INT if b.suffix[n as usize] == NONE => crate::infer::CLASS_INT,
                        lit::FLOAT if b.suffix[n as usize] == NONE => crate::infer::CLASS_FLOAT,
                        _ => 0,
                    };
                    self.inf.class[g as usize] = c;
                }
                self.ty[g as usize] = self.inf.vty(&mut self.s.tcx, g);
                if is_pat_kind(kd) || kd == k::SELF_PARAM {
                    self.pexp[g as usize] = self.fresh();
                    self.bm[g as usize] = 255;
                }
            }
            for n in 0..b.len() as u32 {
                let kd = b.kind[n as usize];
                if matches!(
                    kd,
                    k::E_BREAK | k::E_CONTINUE | k::E_CLOSURE | k::E_LOOP | k::E_WHILE | k::E_FOR | k::E_BLOCK
                ) {
                    self.find_targets(bi, n);
                }
            }
        }
        for bi in 0..self.bodies.len() {
            self.inf.set_body(bi as u32);
            self.gen_body(bi);
        }
        self.inf.set_body(crate::ast::NONE);
    }

    /// For `break`/`continue`: the loop or labeled block they leave.
    fn find_targets(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let kd = b.kind[n as usize];
        if !matches!(kd, k::E_BREAK | k::E_CONTINUE) {
            return;
        }
        let label = b.first_of(n, k::LIFETIME).map(|l| b.payload[l as usize]);
        let mut p = b.parent[n as usize];
        while p != NONE {
            let pk_ = b.kind[p as usize];
            let ok = match pk_ {
                k::E_LOOP | k::E_WHILE | k::E_FOR => match label {
                    None => true,
                    Some(l) => b
                        .first_of(p, k::LIFETIME)
                        .is_some_and(|x| b.payload[x as usize] == l && b.fl(p) & k::F_LABEL != 0),
                },
                // `break` and `continue` do not leave an `async` / `gen` block.
                k::E_BLOCK if crate::coroutine::is_closure_like(b, p) => break,
                k::E_BLOCK => label.is_some_and(|l| {
                    b.fl(p) & k::F_BLOCK_LABEL != 0
                        && b.first_of(p, k::LIFETIME).is_some_and(|x| b.payload[x as usize] == l)
                }),
                k::E_CLOSURE => break,
                _ => false,
            };
            if ok {
                self.target[(base + n) as usize] = base + p;
                if kd == k::E_BREAK {
                    self.has_break[(base + p) as usize] = true;
                }
                return;
            }
            p = b.parent[p as usize];
        }
    }

    fn gen_body(&mut self, bi: usize) {
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        if crate::dbg::body_filter().is_some() {
            crate::dbg::set_body(self.f.paths.get(self.bi[bi].def as usize).map(String::as_str));
        }
        // Parameters and the body block.
        let params = self.bi[bi].params.clone();
        let mut pi = 0;
        if let Some(ps) = b.first_of(0, k::PARAMS) {
            for c in b.children(ps).collect::<Vec<_>>() {
                // A C-variadic definition's `args: ...` (past the signature's inputs) is a `VaList`.
                let pt = match params.get(pi) {
                    Some(&t) => t,
                    None if self.sig_hdr(b.def) & concorde_ty::consts::fnh::VARIADIC != 0 => {
                        match self.f.def("core::ffi::va_list::VaList") {
                            Some(d) => self.s.tcx.adt(d, &[]),
                            None => ty::ERROR,
                        }
                    }
                    None => ty::ERROR,
                };
                pi += 1;
                let g = base + c;
                self.inf.cur_node = g;
                self.unify(self.ty[g as usize], pt);
                if b.kind[c as usize] == k::SELF_PARAM {
                    self.unify(self.pexp[g as usize], pt);
                    self.bm[g as usize] = 0;
                } else if let Some(pat) = b.children(c).next() {
                    self.unify(self.pexp[(base + pat) as usize], pt);
                    self.bm[(base + pat) as usize] = 0;
                }
            }
        }
        let ret = self.bi[bi].ret;
        if let Some(body) = b.children(0).find(|&c| b.kind[c as usize] == k::E_BLOCK) {
            // The body's expected type is the return type: its tail is coerced to it, the block has that type.
            let bt = self.ty[(base + body) as usize];
            self.inf.cur_node = base + body;
            self.unify(bt, ret);
            self.tail_coerce[(base + body) as usize] = true;
        }
        for n in 0..b.len() as u32 {
            self.inf.cur_node = base + n;
            self.gen_node(bi, n);
        }
        self.inf.cur_node = NONE;
    }

    /// Whether the expression `n` is surely checked without an expected type (rustc's `NoExpectation`): the
    /// initializer of a `let` without a type, a method receiver, the base of a field access or of indexing, a `for`
    /// loop's iterator, a `match` scrutinee, an expression statement; through parentheses and borrows (`&[..]` has the
    /// borrow's expectation).
    fn surely_unexpected(&self, bi: usize, n: u32) -> bool {
        let b = self.bodies[bi];
        let mut c = n;
        for _ in 0..64 {
            let p = b.parent[c as usize];
            if p == NONE {
                return false;
            }
            let kids = b.kid_list(p);
            match b.kind[p as usize] {
                k::E_PAREN | k::E_REF => c = p,
                k::STMT_LET => {
                    let init = b.fl(p) & k::F_LET_INIT != 0 && kids.get(1) == Some(&c);
                    return b.fl(p) & k::F_HAS_TY == 0 && init;
                }
                k::E_METHOD | k::E_FIELD | k::E_TUPLE_FIELD | k::E_INDEX | k::E_MATCH => {
                    return kids.first() == Some(&c);
                }
                k::E_FOR => return kids.len() >= 2 && kids[kids.len() - 2] == c,
                k::STMT_SEMI => return true,
                _ => return false,
            }
        }
        false
    }

    /// Whether the tuple expression `n` is checked against an expected type: the operand of `return`, the
    /// initializer of an annotated `let`, an argument, a field's value, or (through block tails and `if` / `match`
    /// arms) the tail of a block whose tail is coerced.
    pub(crate) fn tuple_expected(&self, bi: usize, n: u32) -> bool {
        let b = self.bodies[bi];
        let mut c = n;
        for _ in 0..64 {
            let mut p = b.parent[c as usize];
            while p != NONE && b.kind[p as usize] == k::E_PAREN {
                c = p;
                p = b.parent[p as usize];
            }
            if p == NONE {
                return false;
            }
            match b.kind[p as usize] {
                k::E_RETURN | k::E_BECOME => return true,
                // An argument of a call or method call (checked against its formal input type: `call((Box::new(|_|
                // ()),))` against `(Box<dyn Fn(i32)>,)`) or a field's value in a struct literal (rustc's
                // `check_argument_types`, `check_expr_struct_fields`).
                k::E_CALL | k::E_METHOD if b.kid_list(p).first() != Some(&c) => return true,
                k::E_FIELD_INIT => return true,
                // The value of an assignment, checked against the place's type (rustc's `check_expr_assign`):
                // crossbeam's `select!` writes `sel[i] = (r, i, ptr)` with `r: &Receiver<T>` into a
                // `(&dyn SelectHandle, usize, *const u8)`; without the expectation the tuple stayed `(&Receiver<T>,
                // ..)`, 24 bytes stored over the 32-byte element, and the handle's vtable was its index. Not a
                // destructuring assignment (rustc's desugaring binds the value without an expected type).
                k::E_ASSIGN => {
                    let kids = b.kid_list(p);
                    let destructures = kids.first().is_some_and(|&l| {
                        matches!(b.kind[l as usize], k::E_TUPLE | k::E_ARRAY | k::E_STRUCT | k::E_CALL | k::E_INFER)
                    });
                    return kids.get(1) == Some(&c) && !destructures;
                }
                k::STMT_LET => return b.fl(p) & k::F_HAS_TY != 0 && b.kid_list(p).last() == Some(&c),
                k::STMT_EXPR => {
                    let blk = b.parent[p as usize];
                    if blk == NONE || b.kind[blk as usize] != k::E_BLOCK || b.kid_list(blk).last() != Some(&p) {
                        return false;
                    }
                    if self.tail_coerce[(self.bi[bi].base + blk) as usize] {
                        return true;
                    }
                    // The body of a closure with a return type (`|| -> (&dyn H, u8) { (&x, 1) }`): checked against it.
                    let cl = b.parent[blk as usize];
                    if cl != NONE
                        && b.kind[cl as usize] == k::E_CLOSURE
                        && b.fl(cl) & k::F_CL_RET != 0
                        && b.kid_list(cl).last() == Some(&blk)
                    {
                        return true;
                    }
                    c = blk;
                }
                // A `break` value has the expectation of the loop or labeled block it leaves (rustc's
                // `check_expr_break`: `let v: (&dyn H, u8) = loop { break (&x, 1); }`).
                k::E_BREAK => {
                    let base = self.bi[bi].base;
                    let tg = self.target[(base + p) as usize];
                    if tg == NONE || tg < base || !matches!(b.kind[(tg - base) as usize], k::E_LOOP | k::E_BLOCK) {
                        return false;
                    }
                    c = tg - base;
                }
                // An element of an array literal after the first is checked against the element type the ones
                // before it decided (rustc's `check_expr_array`: `[("a", f as fn()), ("b", g)]` reifies `g`); the first
                // has the array's expectation.
                k::E_ARRAY if b.kids(p).first() != Some(&c) => return true,
                k::E_ARRAY => c = p,
                // The operand of a borrow has the expected referent (rustc's `check_expr_addr_of`: `&[(1, &[7, 8])]`
                // against `&[(u64, &[u8])]` checks the array, then the tuples, against it).
                k::E_REF if b.fl(p) & k::F_REF_RAW == 0 => c = p,
                // An element of a tuple that has an expected type (rustc's `check_expr_tup`), a repeat's element.
                k::E_TUPLE => c = p,
                k::E_REPEAT if b.kids(p).first() == Some(&c) => c = p,
                // The initializer of a const or static has the declared type.
                _ if p == 0 && b.parent[0] == NONE && b.kind[0] != k::E_CLOSURE => return true,
                // An arm of an `if` (not its condition) or the body of a `match` arm.
                k::E_IF if b.kid_list(p).first() != Some(&c) => c = p,
                k::ARM if b.kid_list(p).last() == Some(&c) => {
                    let m = b.parent[p as usize];
                    if m == NONE {
                        return false;
                    }
                    c = m;
                }
                _ => return false,
            }
        }
        false
    }

    /// The operand `o` of a borrow (rule 780): a plain block with a tail, an `if` with `else` or a `match` (through
    /// parentheses) is checked against the referent the borrow is expected to have (rustc's `check_expr_addr_of`
    /// gives a sized referent as the operand's expectation): its tail is a coercion site to its type (the parent is
    /// generated first) and its tail or arms wait in phase 0 for that type when they could coerce (`fire_coerce`, which
    /// unifies the operand's type with the target's referent when the borrow coerces). `h(&mut { Box::new(D(1)) })`
    /// against `&mut Box<dyn Tr>`: the block's type was `Box::new`'s `Box<?T>`, the borrow's coercion has no unsizing
    /// through `&mut`, so `?T` became `dyn Tr` (a `Box::<dyn Tr>::new` instance that traps); `&mut if c { Box::new(a) }
    /// else { Box::new(b) }` likewise.
    fn ref_operand_expects(&mut self, bi: usize, o: u32) {
        let b = self.bodies[bi];
        let mut o = o;
        while b.kind[o as usize] == k::E_PAREN {
            o = b.kid_list(o)[0];
        }
        let go = self.g(bi, o);
        let ok = match b.kind[o as usize] {
            k::E_BLOCK => {
                b.fl(o) & (k::F_TRY | k::F_CONST) == 0
                    && Self::coro_block_flavor(b, o).is_none()
                    && b.kid_list(o).last().is_some_and(|&c| b.kind[c as usize] == k::STMT_EXPR)
            }
            k::E_IF => b.fl(o) & k::F_HAS_ELSE != 0,
            k::E_MATCH => b.kid_list(o).len() > 1,
            _ => false,
        };
        if ok {
            self.ref_expect.insert(go, ());
            if b.kind[o as usize] == k::E_BLOCK {
                self.tail_coerce[go as usize] = true;
            }
        }
    }

    /// A loop's body is checked against `()` (rustc's `check_block_no_value`): a tail is coerced to it, through
    /// nested blocks (`for _ in 0..3 { unsafe { mem::zeroed() } }` makes `zeroed`'s `T` the unit type). A body
    /// without a tail stays `()` or `!` (`fire_block`).
    fn loop_body_unit(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let Some(&body) = b.kid_list(n).last() else { return };
        if b.kind[body as usize] != k::E_BLOCK {
            return;
        }
        let has_tail = b.kid_list(body).last().is_some_and(|&c| b.kind[c as usize] == k::STMT_EXPR);
        if has_tail {
            let gb = self.g(bi, body);
            self.tail_coerce[gb as usize] = true;
            self.unify(self.ty[gb as usize], ty::UNIT);
        }
    }

    pub fn coerce_site(&mut self, bi: usize, node: u32, from: u32, to: u32) {
        self.push(Pending { kind: pk::COERCE, body: bi as u32, node, a: from, b: to, c: 0, seen: 0, alive: true });
        self.stats.created[pk::COERCE as usize] += 1;
        self.expect_at.entry(node).or_insert((to, false));
    }

    /// `coerce_site` of an arm of an `if` / `match` into the expression's type (`c = 4`): the arms' least upper bound
    /// (`fire_basic.rs`, `arm_lub`). The arms' type is no expectation of the arm (it may be another arm's type): an arm
    /// has the `if` / `match`'s own (`expectation_of`).
    pub fn coerce_arm(&mut self, bi: usize, node: u32, from: u32, to: u32) {
        let had = self.expect_at.contains_key(&node);
        self.coerce_site(bi, node, from, to);
        self.pend.last_mut().unwrap().c = 4;
        if !had {
            self.expect_at.remove(&node);
        }
    }

    pub fn item(&mut self, kind: u8, bi: usize, node: u32) {
        self.push(Pending { kind, body: bi as u32, node, a: NONE, b: NONE, c: NONE, seen: 0, alive: true });
        self.stats.created[kind as usize] += 1;
    }

    pub fn gen_node(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let g = self.g(bi, n);
        let t = self.ty[g as usize];
        let kd = b.kind[n as usize];
        let kids = b.kid_list(n);
        let tk_ = |s: &Self, c: u32| s.ty[(s.bi[bi].base + c) as usize];
        if is_pat_kind(kd) {
            return self.gen_pat(bi, n);
        }
        match kd {
            k::E_LIT => self.gen_lit(bi, n),
            // `x.use` (ergonomic_clones): the operand's type (a copy, a clone or the value moved).
            k::E_PAREN | k::E_USE => {
                let c = tk_(self, kids[0]);
                // `type_ascribe!(e, T)`: `e` has type `T` (rustc's `check_expr_with_hint` and `demand_eqtype`).
                if kd == k::E_PAREN
                    && b.fl(n) & k::F_ASCRIBE != 0
                    && let Some(&tc) = kids.get(1)
                {
                    let tt = self.lower_ty(bi, tc);
                    self.unify(t, tt);
                }
                self.unify(t, c)
            }
            k::E_PATH => {
                let p = b.parent[n as usize];
                if p == crate::ast::NONE || b.kind[p as usize] != k::E_STRUCT {
                    self.gen_path(bi, n)
                }
            }
            k::E_BLOCK => self.gen_block(bi, n),
            k::STMT_LET => self.gen_let(bi, n),
            k::STMT_EXPR | k::STMT_SEMI => {}
            k::E_TUPLE => {
                // With an expected type (a `return`, a tail coerced to the return type, an annotated `let`), an
                // element is a coercion site to the expected element type (`return (s, &[], &[])` against
                // `(&[T], &[U], &[T])`, `(argc, argv.cast())` against `(isize, *const *const c_char)`), as in rustc's
                // `check_expr_tuple`; one that may coerce (a pointer, a fn item, a box) waits for that type in the
                // first phase, others unify at once (`fire_coerce`). Literals unify at once.
                let expected = self.tuple_expected(bi, n);
                let mut es = vec![];
                for &c in &kids {
                    let ct = tk_(self, c);
                    if expected && b.kind[c as usize] != k::E_LIT {
                        let e = self.fresh();
                        self.push(Pending {
                            kind: pk::COERCE,
                            body: bi as u32,
                            node: self.g(bi, c),
                            a: ct,
                            b: e,
                            c: 1,
                            seen: 0,
                            alive: true,
                        });
                        self.stats.created[pk::COERCE as usize] += 1;
                        es.push(e);
                    } else {
                        es.push(ct);
                    }
                }
                let tt = self.tuple(&es);
                self.unify(t, tt)
            }
            k::E_ARRAY => {
                let e = self.fresh();
                // Elements wait for an expected element type (`let a: [&dyn T; 2] = [&x, &y]`) before the first one
                // fixes the element type by unification. Without an expectation (`let a = ["ab", "c"];`) nothing will
                // come: they meet as `if` arms do, in rustc's `CoerceMany` order (rule 460), so a method call on an
                // element sees the type in the first phase (`a[0].len()` was `ExactSizeIterator::len` of `&_`).
                let c_mode = if self.surely_unexpected(bi, n) { 4 } else { 1 };
                for &c in &kids {
                    let ct = tk_(self, c);
                    self.push(Pending {
                        kind: pk::COERCE,
                        body: bi as u32,
                        node: self.g(bi, c),
                        a: ct,
                        b: e,
                        c: c_mode,
                        seen: 0,
                        alive: true,
                    });
                    self.stats.created[pk::COERCE as usize] += 1;
                }
                let len = self.const_usize(kids.len() as u64);
                let at = self.mk(tk::ARRAY, e, len);
                self.unify(t, at)
            }
            k::E_REPEAT => {
                // The element is a coercion site to the element type, which waits for an expected one like an array
                // element's (rustc's `check_expr_repeat` coerces it to the expectation: `[r; 2]` against `[&dyn Foo;
                // 2]`, `[X; 0]` against `[Weak<dyn Send>; 0]`).
                let ct = tk_(self, kids[0]);
                let e = self.fresh();
                self.push(Pending {
                    kind: pk::COERCE,
                    body: bi as u32,
                    node: self.g(bi, kids[0]),
                    a: ct,
                    b: e,
                    c: 1,
                    seen: 0,
                    alive: true,
                });
                self.stats.created[pk::COERCE as usize] += 1;
                let mut len = self.len_const(bi, kids[1]);
                // Any other count is an anonymous const, evaluated by lowering: `[UNEVAL, owner, 0, 2 | node << 2]`.
                if self.s.tcx.list(len).first().is_none_or(|&x| x == ck::ERROR) {
                    let owner = self.bi[bi].def;
                    len = self.s.tcx.intern_list(&[ck::UNEVAL, owner, 0, 2 | kids[1] << 2]);
                }
                let at = self.mk(tk::ARRAY, e, len);
                self.unify(t, at);
                let lt = tk_(self, kids[1]);
                self.unify(lt, Self::usize_ty());
            }
            k::E_REF => {
                let c = tk_(self, kids[0]);
                if b.fl(n) & k::F_REF_RAW == 0 {
                    self.ref_operand_expects(bi, kids[0]);
                }
                if b.fl(n) & k::F_REF_RAW != 0 {
                    let tt = self.mk(if b.fl(n) & k::F_REF_MUT != 0 { tk::PTR_MUT } else { tk::PTR_CONST }, c, 0);
                    self.unify(t, tt);
                } else {
                    let mut tt = self.ref_(c, b.fl(n) & k::F_REF_MUT != 0);
                    // `&pin mut x`: `Pin<&mut X>` (the same pointer; lowering borrows as for `&mut x`).
                    if b.fl(n) & k::F_REF_PIN != 0 {
                        tt = self.pin_(tt);
                    }
                    self.unify(t, tt);
                }
            }
            k::E_IF => self.gen_if(bi, n),
            k::E_MATCH => self.gen_match(bi, n),
            k::E_LOOP => {
                if !self.has_break[g as usize] {
                    self.unify(t, ty::NEVER);
                }
                self.loop_body_unit(bi, n);
            }
            k::E_WHILE | k::E_FOR | k::E_ASSIGN | k::E_ASSIGN_OP => {
                self.unify(t, ty::UNIT);
                if kd != k::E_ASSIGN && kd != k::E_ASSIGN_OP {
                    self.loop_body_unit(bi, n);
                }
                match kd {
                    k::E_WHILE => {
                        let c = kids[kids.len() - 2];
                        let ct = tk_(self, c);
                        self.unify(ct, ty::BOOL);
                    }
                    k::E_FOR => self.gen_for(bi, n),
                    k::E_ASSIGN => {
                        let (l, r) = (tk_(self, kids[0]), tk_(self, kids[1]));
                        self.coerce_site(bi, self.g(bi, kids[1]), r, l);
                        // rustc checks the place first: a value that may coerce waits for the place's type
                        // (`s.c = &[5, 6]` into a `*const [u32]` field), also through the first half of phase 1
                        // (`c = 9`, rule 783), where what waited before it decides first.
                        self.pend.last_mut().unwrap().c = 9;
                    }
                    _ => self.item(pk::ASSIGN_OP, bi, g),
                }
            }
            k::E_LET => {
                self.unify(t, ty::BOOL);
                let st = tk_(self, kids[1]);
                self.unify(self.pexp[self.g(bi, kids[0]) as usize], st);
                let gp = self.g(bi, kids[0]);
                self.bm[gp as usize] = 0;
            }
            k::E_BREAK | k::E_CONTINUE | k::E_RETURN | k::E_BECOME => self.gen_jump(bi, n),
            k::E_CALL => self.item(pk::CALL, bi, g),
            k::E_METHOD => self.item(pk::METHOD, bi, g),
            k::E_FIELD => self.item(pk::FIELD, bi, g),
            k::E_TUPLE_FIELD => self.item(pk::TUPLE_FIELD, bi, g),
            k::E_INDEX => self.item(pk::INDEX, bi, g),
            k::E_UNARY => {
                let op = b.fl(n) & 3;
                self.item(if op == k::U_DEREF { pk::DEREF } else { pk::UNOP }, bi, g)
            }
            k::E_BINARY => {
                let op = b.fl(n) & k::F_OP_MASK;
                if op >= k::B_AND {
                    let (l, r) = (tk_(self, kids[0]), tk_(self, kids[1]));
                    self.unify(l, ty::BOOL);
                    self.unify(r, ty::BOOL);
                    self.unify(t, ty::BOOL);
                } else {
                    self.item(pk::BINOP, bi, g)
                }
            }
            k::E_CAST => {
                let target = b.kid_list(n).into_iter().find(|&c| (k::TY_PATH..=k::TY_TYPEOF).contains(&b.kind[c as usize]));
                if let Some(tc) = target {
                    let tt = self.lower_ty(bi, tc);
                    self.unify(t, tt);
                    self.push(Pending {
                        kind: pk::CAST,
                        body: bi as u32,
                        node: g,
                        a: tt,
                        b: NONE,
                        c: NONE,
                        seen: 0,
                        alive: true,
                    });
                    self.stats.created[pk::CAST as usize] += 1;
                }
            }
            k::E_RANGE => {
                let fl = b.fl(n);
                let lo = fl & k::F_RANGE_LO != 0;
                let hi = fl & k::F_RANGE_HI != 0;
                let incl = fl & k::F_RANGE_INCL != 0;
                let idx = match (lo, hi, incl) {
                    (false, false, _) => 0,
                    (true, false, _) => 1,
                    (false, true, false) => 2,
                    (true, true, false) => 3,
                    (true, true, true) => 4,
                    (false, true, true) => 5,
                };
                let d = self.lang.range[idx];
                if idx == 0 {
                    let tt = self.adt(d, &[]);
                    self.unify(t, tt);
                } else {
                    let e = self.fresh();
                    for &c in &kids {
                        let ct = tk_(self, c);
                        self.unify(ct, e);
                    }
                    let tt = self.adt(d, &[e]);
                    self.unify(t, tt);
                }
            }
            k::E_TRY => self.item(pk::TRY, bi, g),
            k::E_STRUCT => self.gen_struct(bi, n),
            k::E_FORMAT_ARGS => {
                let tt = self.adt(self.lang.arguments, &[]);
                self.unify(t, tt)
            }
            k::E_CLOSURE => self.gen_closure(bi, n),
            k::E_YIELD => self.gen_yield(bi, n),
            k::E_AWAIT => self.gen_await(bi, n),
            k::E_INFER => {}
            // `builtin # offset_of(Type, field)`: a `usize` (its arguments are not expressions).
            k::E_BUILTIN if self.f.syms.get(b.payload[n as usize] as usize).is_some_and(|s| s == "offset_of") => {
                self.unify(t, Self::usize_ty())
            }
            k::ARRAY_LEN
            | k::CONST_INIT
            | k::DISCR
            | k::FN
            | k::PARAMS
            | k::PARAM
            | k::SELF_PARAM
            | k::ARM
            | k::E_FIELD_INIT
            | k::ATTR
            | k::ABI
            | k::LIFETIME
            // `dyn FnOnce() + Send + '_` in a body (`thread::spawn_unchecked`'s transmute): the type lowering skips it.
            | k::LIFETIME_BOUND
            // `for<'a>` in a body's type (`for<'a> fn(&'a T)`, `dyn for<'r> FnMut(&'r usize)`) or on a closure: regions
            // are erased, so the binder and its lifetime parameters say nothing about types.
            | k::BINDER
            | k::LIFETIME_PARAM
            | k::DELIM
            | k::PATH_SEG => {}
            k::E_MACRO => self.unsupported(bi, "unexpanded macro"),
            _ if (k::TY_PATH..=k::TY_TYPEOF).contains(&kd)
                || kd == k::TRAIT_BOUND
                || kd == k::CONST_ARG
                || kd == k::ASSOC_BINDING => {}
            _ => self.unsupported(bi, k::kind_name(kd)),
        }
    }
}
