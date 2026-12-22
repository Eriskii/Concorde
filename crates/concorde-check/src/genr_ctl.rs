//! Generation for literals, blocks, `let`, `if`, `match` and jumps.

use crate::ast::{NONE, k, lit};
use crate::cx::{Chk, is_pat_kind, pk};
use concorde_ty::consts::ty;

impl Chk<'_> {
    /// Returns the expression child of `STMT_SEMI`/`STMT_EXPR` or the initializer of `STMT_LET`, if any.
    pub(crate) fn stmt_expr(b: &crate::ast::Body, s: u32) -> Option<u32> {
        match b.kind[s as usize] {
            k::STMT_SEMI | k::STMT_EXPR => b.first_kid(s),
            k::STMT_LET if b.fl(s) & k::F_LET_INIT != 0 => {
                let kids = b.kid_list(s);
                let pi = kids.iter().position(|&c| is_pat_kind(b.kind[c as usize]))?;
                kids.get(pi + 1 + (b.fl(s) & k::F_HAS_TY != 0) as usize).copied()
            }
            _ => None,
        }
    }

    /// Returns the tail `STMT_EXPR` child of a plain (non-`try`, non-coroutine) block `blk`, if any.
    pub(crate) fn plain_block_tail(b: &crate::ast::Body, blk: u32) -> Option<u32> {
        if blk == NONE
            || b.kind[blk as usize] != k::E_BLOCK
            || b.fl(blk) & k::F_TRY != 0
            || Self::coro_block_flavor(b, blk).is_some()
        {
            return None;
        }
        b.children(blk)
            .filter(|&c| matches!(b.kind[c as usize], k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI))
            .last()
            .filter(|&c| b.kind[c as usize] == k::STMT_EXPR)
    }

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
                let d = if self.lang.cstr != 0 { self.lang.cstr } else { self.f.lookup("core::ffi::c_str::CStr") };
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
        let mut last_non_attr = None;
        let mut last_stmt = None;
        let mut n_stmt_expr = 0u32;
        for c in b.children(n) {
            let ck = b.kind[c as usize];
            if ck != k::ATTR {
                last_non_attr = Some(c);
                if matches!(ck, k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI) {
                    last_stmt = Some(c);
                    if ck == k::STMT_EXPR {
                        n_stmt_expr += 1;
                    }
                }
            }
        }
        // A plain block with a tail in an expected position (an argument, a field's value, an array element: rule
        // 781) coerces its tail to its type, which the position's coercion site decides first.
        let gn = self.g(bi, n);
        let coro = Self::coro_block_flavor(b, n);
        if !self.tail_coerce[gn as usize]
            && b.fl(n) & k::F_TRY == 0
            && coro.is_none()
            && last_non_attr.is_some_and(|c| b.kind[c as usize] == k::STMT_EXPR)
            && self.in_expected_position(bi, n)
        {
            self.tail_coerce[gn as usize] = true;
            self.ref_expect.insert(gn, ());
        }
        let mut t = self.ty[gn as usize];
        if b.fl(n) & (k::F_UNSAFE | k::F_CONST) != 0 && b.fl(n) & (k::F_BLOCK_LABEL | k::F_TRY) != 0 {
            self.unsupported(bi, "block form");
        }
        if let Some(fl) = coro {
            // The node is the coroutine; `t` is the block's own value, its return type.
            t = self.gen_coro_block(bi, n, fl);
        }
        if b.fl(n) & k::F_TRY != 0 {
            t = self.gen_try_block(bi, n, t);
        }
        let tail = last_stmt.filter(|&c| b.kind[c as usize] == k::STMT_EXPR);
        let labeled = b.fl(n) & k::F_BLOCK_LABEL != 0;
        match tail {
            Some(s) => {
                let e = b.first_kid(s).unwrap();
                let et = self.ty[self.g(bi, e) as usize];
                let tail_kind = b.kind[e as usize];
                if coro.is_some() {
                    self.coro_block_tail(bi, e, t);
                } else if self.tail_coerce[self.g(bi, n) as usize]
                    && match tail_kind {
                        k::E_BLOCK => Self::plain_block_tail(b, e).is_some(),
                        k::E_IF => b.fl(e) & k::F_HAS_ELSE != 0,
                        k::E_MATCH => b.has_two_kids(e),
                        _ => false,
                    }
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
                    // unsize (`cm::TAIL`).
                    if self.ref_expect.contains_key(&self.g(bi, n)) {
                        self.pend.last_mut().unwrap().c = crate::cx::cm::TAIL;
                    }
                    // A labeled block without an expectation: its type is what its `break`s and tail make it, as
                    // an `if`'s arms (no expectation of the tail).
                    if !had && !self.tail_coerce[self.g(bi, n) as usize] {
                        self.expect_at.remove(&ge);
                    }
                } else {
                    // An `if` / `match` arm block whose tail syntactically diverges (`else { return }`): in rustc the
                    // block has a diverging variable unified with the other arms' type while the tail coerces (`!` to
                    // that type), so `{ return }` in `if let Some(x) = .. { x } else { return }` has `x`'s type.
                    let p = b.parent[n as usize];
                    let is_arm_blk = p != NONE
                        && match b.kind[p as usize] {
                            k::E_IF => b.first_kid(p) != Some(n),
                            k::ARM => b.last_kid(p) == Some(n),
                            _ => false,
                        };
                    let div_tail = matches!(tail_kind, k::E_RETURN | k::E_BREAK | k::E_CONTINUE)
                        || (tail_kind == k::E_MATCH
                            && b.children(e).filter(|&c| b.kind[c as usize] != k::ATTR).count() == 1);
                    if is_arm_blk && div_tail {
                        let ge = self.g(bi, e);
                        self.coerce_site(bi, ge, et, t);
                        self.diverging.push((t, bi as u32));
                    } else {
                        self.unify(t, et);
                    }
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
                    let last = b
                        .children(n)
                        .filter_map(|s| Self::stmt_expr(b, s))
                        .last();
                    match last {
                        Some(e) => {
                            let bv = self.fresh();
                            self.pend.last_mut().unwrap().a = bv;
                            let ge = self.g(bi, e);
                            self.push(pk::COERCE, bi, ge, bv, t, crate::cx::cm::EXPECT);
                        }
                        None => self.pend.last_mut().unwrap().a = t,
                    }
                }
            }
        }
        // Non-tail expression statements without `;` must be `()`.
        if n_stmt_expr > u32::from(tail.is_some()) {
            for s in b.children(n) {
                if b.kind[s as usize] == k::STMT_EXPR && Some(s) != tail {
                    let e = b.first_kid(s).unwrap();
                    let et = self.ty[self.g(bi, e) as usize];
                    self.coerce_site(bi, self.g(bi, e), et, ty::UNIT);
                }
            }
        }
    }

    /// `try { .. }` of type `r`: the block's own value (its tail, or `()`) has a fresh type `v` with
    /// `r: Try<Output = v>`; a `?` inside returns its residual into `r` (`try_target_of`).
    fn gen_try_block(&mut self, bi: usize, _n: u32, r: u32) -> u32 {
        let v = self.fresh();
        let tr = if self.lang.try_ != 0 { self.lang.try_ } else { self.f.lookup("core::ops::try_trait::Try") };
        let l = self.s.tcx.intern_list(&[r]);
        self.push(pk::OBLIG, bi, NONE, tr, l, 0);
        let out_item =
            if self.lang.try_output != 0 { self.lang.try_output } else { self.f.lookup("core::ops::try_trait::Try::Output") };
        let alias = self.mk_alias(out_item, &[r]);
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
        // `let pat = init else { diverging_block };`: the `else` block must diverge to `!` (E0308).
        if b.fl(n) & k::F_LET_ELSE != 0
            && let Some(&els) = kids.get(i + usize::from(init.is_some()))
        {
            let ge = self.g(bi, els);
            let et = self.ty[ge as usize];
            self.coerce_site(bi, ge, et, ty::NEVER);
        }
    }

    pub fn gen_if(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let g = self.g(bi, n);
        // In an expected position (rule 781) the arms wait for the type the position gives (`fire_coerce`).
        if b.fl(n) & k::F_HAS_ELSE != 0 && self.in_expected_position(bi, n) {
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
                let arm = cs[2 * i + 1];
                let ga = self.g(bi, arm);
                if Self::plain_block_tail(b, arm).is_some() {
                    self.tail_coerce[ga as usize] = true;
                    self.unify(bt, ty::UNIT);
                } else {
                    self.coerce_site(bi, ga, bt, ty::UNIT);
                }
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
        if b.kid_list(n).len() > 1 && self.in_expected_position(bi, n) {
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
            // `become f(..)` (an explicit tail call) returns the call's value; `do yeet` (`F_TRY`) targets the
            // innermost `try` block if inside one, else the enclosing closure or fn.
            k::E_RETURN | k::E_BECOME => {
                let ret = if b.fl(n) & k::F_TRY != 0 {
                    self.try_target_of(bi, n)
                } else {
                    self.closure_ret_of(bi, n)
                };
                let vt = match val {
                    Some(v) => self.ty[self.g(bi, v) as usize],
                    None => ty::UNIT,
                };
                if let Some(v) = val {
                    self.expect_has_type(bi, v, ret);
                    let sr = self.shallow(ret);
                    if self.is_infer(sr) {
                        self.push(pk::COERCE, bi, self.g(bi, v), vt, ret, crate::cx::cm::EXPECT);
                    } else {
                        self.coerce_site(bi, self.g(bi, v), vt, ret);
                    }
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
                        // The values of a loop's `break`s merge like arms (`lub.rs`).
                        Some(v) => {
                            let vt = self.ty[self.g(bi, v) as usize];
                            self.coerce_arm(bi, self.g(bi, v), vt, tt);
                            // (A labeled block in an expected position, rules 780, 781: its `break` values wait for its
                            // type, `arm_of_ref_operand`.)
                        }
                        None => self.unify(tt, ty::UNIT),
                    }
                }
            }
            _ => {}
        }
    }

    fn enclosing_ret_kind(&mut self, bi: usize, n: u32, stop_at_try: bool) -> (u32, bool) {
        let b = self.bodies[bi];
        let mut p = b.parent[n as usize];
        while p != NONE {
            if crate::coroutine::is_closure_like(b, p) {
                return (self.closure_ret_var(bi, p), false);
            }
            if stop_at_try && b.kind[p as usize] == k::E_BLOCK && b.fl(p) & k::F_TRY != 0 {
                return (self.ty[self.g(bi, p) as usize], true);
            }
            p = b.parent[p as usize];
        }
        (self.bi[bi].ret, false)
    }

    /// The type a `?` at `n` returns its residual into, plus whether that target is a `try { ... }` block.
    pub fn try_target_is_try_block(&mut self, bi: usize, n: u32) -> (u32, bool) {
        self.enclosing_ret_kind(bi, n, true)
    }

    /// The type a `?` at `n` returns its residual into: the innermost `try` block's, else the closure's or fn's.
    pub fn try_target_of(&mut self, bi: usize, n: u32) -> u32 {
        self.enclosing_ret_kind(bi, n, true).0
    }

    pub fn closure_ret_of(&mut self, bi: usize, n: u32) -> u32 {
        self.enclosing_ret_kind(bi, n, false).0
    }
}
