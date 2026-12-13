//! Generation for literals, blocks, `let`, `if`, `match` and jumps.

use crate::ast::{NONE, k, lit};
use crate::cx::{Chk, Pending, is_pat_kind, pk};
use concorde_ty::consts::ty;

impl Chk<'_> {
    pub fn gen_lit(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let t = self.ty[self.g(bi, n) as usize];
        let suf = b.suffix[n as usize];
        let sty = if suf != NONE { self.suffix_ty(suf) } else { None };
        match b.lit[n as usize] {
            lit::INT | lit::FLOAT => {
                if let Some(s) = sty {
                    self.unify(t, s)
                } else if suf != NONE {
                    self.unsupported(bi, "literal suffix");
                }
            }
            lit::STR => {
                let r = self.ref_(ty::STR, false);
                self.unify(t, r)
            }
            lit::BYTESTR => {
                let n = b.litval[n as usize] & 0xFFFF_FFFF;
                let len = self.const_usize(n);
                let at = self.mk(concorde_ty::consts::tk::ARRAY, ty::UINT0, len);
                let r = self.ref_(at, false);
                self.unify(t, r)
            }
            // `c"..."`: `&'static CStr`.
            lit::CSTR => {
                let d = self.f.lookup("core::ffi::c_str::CStr");
                if d == u32::MAX {
                    return self.unsupported(bi, "C string literal without core::ffi::CStr");
                }
                let cs = self.adt(d, &[]);
                let r = self.ref_(cs, false);
                self.unify(t, r)
            }
            lit::CHAR => self.unify(t, ty::CHAR),
            lit::BYTE => self.unify(t, ty::UINT0),
            lit::BOOL => self.unify(t, ty::BOOL),
            _ => self.unsupported(bi, "literal kind"),
        }
    }

    fn suffix_ty(&self, sym: u32) -> Option<u32> {
        let name = self.f.syms.get(sym as usize)?;
        concorde_resolve::consts::PRIM_NAMES.iter().position(|p| p == name).map(|i| crate::lower_ty::prim_ty(i as u32))
    }

    pub fn gen_block(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        // A plain block with a tail in an expected position (an argument, a field's value, an array element: rule
        // 781) coerces its tail to its type, which the position's coercion site decides first.
        let gn = self.g(bi, n);
        if !self.tail_coerce[gn as usize]
            && b.fl(n) & (k::F_TRY | k::F_CONST | k::F_BLOCK_LABEL) == 0
            && Self::coro_block_flavor(b, n).is_none()
            && b.kid_list(n).last().is_some_and(|&c| b.kind[c as usize] == k::STMT_EXPR)
            && self.tuple_expected(bi, n)
        {
            self.tail_coerce[gn as usize] = true;
            self.ref_expect.insert(gn, ());
        }
        let mut t = self.ty[self.g(bi, n) as usize];
        if b.fl(n) & (k::F_UNSAFE | k::F_CONST) != 0 && b.fl(n) & (k::F_BLOCK_LABEL | k::F_TRY) != 0 {
            self.unsupported(bi, "block form");
        }
        let coro = Self::coro_block_flavor(b, n);
        if let Some(fl) = coro {
            // The node is the coroutine; `t` is the block's own value, its return type.
            t = self.gen_coro_block(bi, n, fl);
        }
        if b.fl(n) & k::F_TRY != 0 {
            t = self.gen_try_block(bi, n, t);
        }
        let stmts: Vec<u32> = b
            .kid_list(n)
            .into_iter()
            .filter(|&c| matches!(b.kind[c as usize], k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI))
            .collect();
        let tail = stmts.last().copied().filter(|&c| b.kind[c as usize] == k::STMT_EXPR);
        let labeled = b.fl(n) & k::F_BLOCK_LABEL != 0;
        match tail {
            Some(s) => {
                let e = b.kid_list(s)[0];
                let et = self.ty[self.g(bi, e) as usize];
                let tail_kind = b.kind[e as usize];
                if coro.is_some() {
                    self.coro_block_tail(bi, e, t);
                } else if self.tail_coerce[self.g(bi, n) as usize]
                    && matches!(tail_kind, k::E_BLOCK | k::E_IF | k::E_MATCH)
                {
                    // The expected type reaches a nested block / `if` / `match` tail: its arms coerce to that type.
                    self.unify(t, et);
                    let ge = self.g(bi, e);
                    if tail_kind == k::E_BLOCK {
                        self.tail_coerce[ge as usize] = true;
                    }
                    // (A borrow's operand, rule 780: the nested tail or arms wait for the referent too.)
                    if self.ref_expect.contains_key(&self.g(bi, n)) {
                        self.ref_expect.insert(ge, ());
                    }
                    self.expect_at.entry(ge).or_insert((t, false));
                } else if labeled || self.tail_coerce[self.g(bi, n) as usize] {
                    let ge = self.g(bi, e);
                    let had = self.expect_at.contains_key(&ge);
                    self.coerce_site(bi, ge, et, t);
                    // An expected block (rules 780, 781): the tail waits in phase 0 for the block's type when it could
                    // unsize (`c = 7`).
                    if self.ref_expect.contains_key(&self.g(bi, n)) {
                        self.pend.last_mut().unwrap().c = 7;
                    }
                    // A labeled block without an expectation: its type is what its `break`s and tail make it, as
                    // an `if`'s arms (no expectation of the tail).
                    if !had && !self.tail_coerce[self.g(bi, n) as usize] {
                        self.expect_at.remove(&ge);
                    }
                } else {
                    self.unify(t, et);
                }
            }
            None => {
                self.item(pk::BLOCK, bi, self.g(bi, n));
                if b.fl(n) & k::F_TRY != 0 && coro.is_none() {
                    // A `try` block's own `()` / `!` is its output (`t`), not the node's `R`.
                    self.pend.last_mut().unwrap().a = t;
                }
                if coro.is_some() {
                    // The block's own `()` or `!` coerces to the return type (a `return` may have decided it), at
                    // its last statement.
                    // (A `let` counts by its initializer: `let _x: (String, !) = (.., return v);` diverges.)
                    let last = stmts.iter().rev().find_map(|&s| {
                        if b.kind[s as usize] != k::STMT_LET {
                            return Some(b.kids(s)[0]);
                        }
                        let kids = b.kid_list(s);
                        let pi = kids.iter().position(|&c| is_pat_kind(b.kind[c as usize]))?;
                        let ii = pi + 1 + (b.fl(s) & k::F_HAS_TY != 0) as usize;
                        (b.fl(s) & k::F_LET_INIT != 0).then(|| kids.get(ii).copied()).flatten()
                    });
                    match last {
                        Some(e) => {
                            let bv = self.fresh();
                            self.pend.last_mut().unwrap().a = bv;
                            let ge = self.g(bi, e);
                            self.push(Pending {
                                kind: pk::COERCE,
                                body: bi as u32,
                                node: ge,
                                a: bv,
                                b: t,
                                c: 1,
                                seen: 0,
                                alive: true,
                            });
                            self.stats.created[pk::COERCE as usize] += 1;
                        }
                        None => self.pend.last_mut().unwrap().a = t,
                    }
                }
            }
        }
        // Non-tail expression statements without `;` must be `()`.
        for &s in &stmts {
            if b.kind[s as usize] == k::STMT_EXPR && Some(s) != tail {
                let e = b.kid_list(s)[0];
                let et = self.ty[self.g(bi, e) as usize];
                self.coerce_site(bi, self.g(bi, e), et, ty::UNIT);
            }
        }
    }

    /// `try { .. }` of type `r`: the block's own value (its tail, or `()`) has a fresh type `v` with
    /// `r: Try<Output = v>`; a `?` inside returns its residual into `r` (`try_target_of`).
    fn gen_try_block(&mut self, bi: usize, _n: u32, r: u32) -> u32 {
        let v = self.fresh();
        let tr = self.f.lookup("core::ops::try_trait::Try");
        let l = self.s.tcx.intern_list(&[r]);
        self.push(Pending { kind: pk::OBLIG, body: bi as u32, node: NONE, a: tr, b: l, c: 0, seen: 0, alive: true });
        self.stats.created[pk::OBLIG as usize] += 1;
        let alias = self.mk_alias(self.f.lookup("core::ops::try_trait::Try::Output"), &[r]);
        self.push_proj(bi, alias, v);
        v
    }

    pub fn gen_let(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let kids = b.kid_list(n);
        let pat = kids.iter().copied().find(|&c| is_pat_kind(b.kind[c as usize])).unwrap();
        let gp = self.g(bi, pat);
        self.bm[gp as usize] = 0;
        let mut i = kids.iter().position(|&c| is_pat_kind(b.kind[c as usize])).unwrap() + 1;
        let mut ann = None;
        if b.fl(n) & k::F_HAS_TY != 0 {
            ann = kids.get(i).copied();
            i += 1;
        }
        let init = if b.fl(n) & k::F_LET_INIT != 0 { kids.get(i).copied() } else { None };
        let pe = self.pexp[gp as usize];
        match (ann, init) {
            (Some(a), Some(i)) => {
                let at = self.lower_ty(bi, a);
                self.unify(pe, at);
                self.expect_has_type(bi, i, at);
                let it = self.ty[self.g(bi, i) as usize];
                self.coerce_site(bi, self.g(bi, i), it, at);
            }
            (Some(a), None) => {
                let at = self.lower_ty(bi, a);
                self.unify(pe, at)
            }
            (None, Some(i)) => {
                let it = self.ty[self.g(bi, i) as usize];
                self.unify(pe, it)
            }
            _ => {}
        }
    }

    /// Expression `e` is checked against the known type `t` (rustc's `ExpectHasType`: an annotated `let`'s initializer,
    /// a `return` operand; rule 200). An `if` with `else`, a `match`, a `loop` with a `break` or a block there has that
    /// type: the arms of an `if` / `match` and the `break` values coerce to it (its `CoerceMany` target), not to the
    /// first one's type (`let d: &dyn Debug = match r { Ok(ref s) => s, Err(_) => v }` unsizes both arms), and a block's
    /// tail coerces to it, as for a fn body's tail.
    fn expect_has_type(&mut self, bi: usize, e: u32, t: u32) {
        let b = self.bodies[bi];
        let mut e = e;
        while b.kind[e as usize] == k::E_PAREN {
            e = b.kid_list(e)[0];
        }
        let ge = self.g(bi, e);
        let has_arms = match b.kind[e as usize] {
            k::E_IF => b.fl(e) & k::F_HAS_ELSE != 0,
            k::E_MATCH => b.kid_list(e).len() > 1,
            // Without a `break` a `loop` is `!`, which coerces to anything.
            k::E_LOOP => self.has_break[ge as usize],
            // A plain or labeled block (not a coroutine, `try` or `const` one): a labeled one coerces its tail anyway.
            k::E_BLOCK => {
                if b.fl(e) & (k::F_TRY | k::F_CONST) != 0 || Self::coro_block_flavor(b, e).is_some() {
                    return;
                }
                self.tail_coerce[ge as usize] = true;
                true
            }
            _ => false,
        };
        if has_arms {
            let et = self.ty[ge as usize];
            self.unify(et, t);
        }
    }

    pub fn gen_if(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let g = self.g(bi, n);
        // In an expected position (rule 781) the arms wait for the type the position gives (`fire_coerce`).
        if b.fl(n) & k::F_HAS_ELSE != 0 && self.tuple_expected(bi, n) {
            self.ref_expect.insert(g, ());
        }
        let t = self.ty[g as usize];
        let cs = b.kid_list(n);
        let has_else = b.fl(n) & k::F_HAS_ELSE != 0;
        let npairs = (cs.len() - has_else as usize) / 2;
        for i in 0..npairs {
            let ct = self.ty[self.g(bi, cs[2 * i]) as usize];
            self.unify(ct, ty::BOOL);
            let bt = self.ty[self.g(bi, cs[2 * i + 1]) as usize];
            if has_else {
                self.coerce_arm(bi, self.g(bi, cs[2 * i + 1]), bt, t);
            } else {
                self.coerce_site(bi, self.g(bi, cs[2 * i + 1]), bt, ty::UNIT);
            }
        }
        if has_else {
            let e = *cs.last().unwrap();
            let et = self.ty[self.g(bi, e) as usize];
            self.coerce_arm(bi, self.g(bi, e), et, t);
        } else {
            self.unify(t, ty::UNIT);
        }
    }

    pub fn gen_match(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        // In an expected position (rule 781) the arms wait for the type the position gives (`fire_coerce`).
        if b.kid_list(n).len() > 1 && self.tuple_expected(bi, n) {
            let g = self.g(bi, n);
            self.ref_expect.insert(g, ());
        }
        let t = self.ty[self.g(bi, n) as usize];
        let kids = b.kid_list(n);
        let st = self.ty[self.g(bi, kids[0]) as usize];
        for &a in &kids[1..] {
            if b.kind[a as usize] != k::ARM {
                continue;
            }
            let ak = b.kid_list(a);
            let pat = ak[0];
            self.unify(self.pexp[self.g(bi, pat) as usize], st);
            let gp = self.g(bi, pat);
            self.bm[gp as usize] = 0;
            let body = *ak.last().unwrap();
            if b.fl(a) & k::F_HAS_GUARD != 0 {
                let gt = self.ty[self.g(bi, ak[1]) as usize];
                self.unify(gt, ty::BOOL);
            }
            let bt = self.ty[self.g(bi, body) as usize];
            self.coerce_arm(bi, self.g(bi, body), bt, t);
        }
        if kids.len() == 1 {
            self.unify(t, ty::NEVER);
        }
    }

    pub fn gen_jump(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let g = self.g(bi, n);
        let t = self.ty[g as usize];
        self.unify(t, ty::NEVER);
        let val = b.kid_list(n).into_iter().find(|&c| b.kind[c as usize] != k::LIFETIME);
        match b.kind[n as usize] {
            // `become f(..)` (an explicit tail call) returns the call's value.
            k::E_RETURN | k::E_BECOME => {
                let ret = self.closure_ret_of(bi, n);
                let vt = match val {
                    Some(v) => self.ty[self.g(bi, v) as usize],
                    None => ty::UNIT,
                };
                if let Some(v) = val {
                    self.expect_has_type(bi, v, ret);
                    self.coerce_site(bi, self.g(bi, v), vt, ret);
                } else {
                    self.unify(ret, ty::UNIT);
                }
            }
            k::E_BREAK => {
                let tg = self.target[g as usize];
                if tg == NONE {
                    return;
                }
                let loop_kind = self.node_kind(tg);
                if matches!(loop_kind, k::E_LOOP | k::E_BLOCK) {
                    let tt = self.ty[tg as usize];
                    match val {
                        Some(v) => {
                            let vt = self.ty[self.g(bi, v) as usize];
                            self.coerce_site(bi, self.g(bi, v), vt, tt);
                            // A labeled block in an expected position (rules 780, 781): its `break` values wait for
                            // its type as its tail does (`&{ 'l: { if c { break 'l gbox(s) } .. } }`).
                            if self.ref_expect.contains_key(&tg) {
                                self.pend.last_mut().unwrap().c = 7;
                            }
                        }
                        None => self.unify(tt, ty::UNIT),
                    }
                }
            }
            _ => {}
        }
    }

    /// The return type `return`/`?` in node `n` targets: the enclosing closure's, else the fn's.
    /// The type a `?` at `n` returns its residual into: the innermost `try` block's, else the closure's or fn's.
    pub fn try_target_of(&mut self, bi: usize, n: u32) -> u32 {
        let b = self.bodies[bi];
        let mut p = b.parent[n as usize];
        while p != NONE {
            if crate::coroutine::is_closure_like(b, p) {
                return self.closure_ret_var(bi, p);
            }
            if b.kind[p as usize] == k::E_BLOCK && b.fl(p) & k::F_TRY != 0 {
                return self.ty[self.g(bi, p) as usize];
            }
            p = b.parent[p as usize];
        }
        self.bi[bi].ret
    }

    pub fn closure_ret_of(&mut self, bi: usize, n: u32) -> u32 {
        let b = self.bodies[bi];
        let mut p = b.parent[n as usize];
        while p != NONE {
            if crate::coroutine::is_closure_like(b, p) {
                return self.closure_ret_var(bi, p);
            }
            p = b.parent[p as usize];
        }
        self.bi[bi].ret
    }
}
