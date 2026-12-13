//! Expectations: the type an expression is checked against (rustc's `Expectation`), and how a call's expected type
//! reaches its arguments (rustc's `expected_inputs_for_expected_output`, `docs/TYPES.md` rules 720, 780-782).
//!
//! - **Where an expected type comes from.** A coercion site's target is its node's expected type (`expect_at`, recorded
//!   by `coerce_site`); `expectation_of` finds a node's through the parentheses, block tails, `if` / `match` arms and
//!   array, tuple and borrow operands around it, which pass theirs on. `in_expected_position` tells from the syntax
//!   whether a node has one (an argument, a field's value, a `return` operand, an annotated `let`'s initializer, ..),
//!   `surely_unexpected` whether it surely has none.
//! - **A call whose expected type is known when it fires** (rule 720, `arg_targets`). rustc relates the callee's formal
//!   output to that type in a snapshot it rolls back (`fudge_inference_if_ok`), reads the formal inputs off it, and
//!   coerces each argument to such an expected input (unless that type is unsized: `Expectation::rvalue_hint`); the
//!   formal input is then equated with the coerced type. So the expectation decides the target of the argument's
//!   coercion, and binds the callee's parameters only through that coercion: `Ref::from_raw(NonNull::from(x))` against
//!   `Ref<dyn Display>` coerces `NonNull<u32>` to `NonNull<dyn Display>`. `expected_inputs` is that relation, binding
//!   nothing. `expected_pointee_inputs` does it for a pointer input whose pointee is an argument of the output, with the
//!   target of a coercion of the call's value as the expected type.
//! - **An expected type that comes later** (rules 780-782, `Chk::ref_expect`). The rounds may fire an expression before
//!   the site that gives its expected type: a borrow's operand, a block / `if` / `match` in an expected position and a
//!   call in one whose inputs are in its output are marked, and their tails, arms and arguments wait in phase 0 for the
//!   type when they could unsize (`fire_coerce` asks `expected_node`, `arm_of_ref_operand`, `arg_of_expected_call` and
//!   `borrow_of_ref_operand`); an unsizing site that decides nothing of them lets them decide
//!   (`release_expected_call`).

use crate::ast::{Body, NONE, k};
use crate::cx::{Chk, pk};
use concorde_ty::consts::{CONST_TAG, UNSET, tf, tk};
use concorde_ty::solve_cpu::tcx::dyn_parts;

/// Most pairs one relation of an output to its expected type takes (more: no expectation).
const MAX_STEPS: usize = 4096;

impl Chk<'_> {
    /// The type the expression at global node `g` of body `bi` is expected to have (rustc's `ExpectHasType`) when its
    /// head is known, as recorded and resolved: its own (`expect_at`), or what the expressions around it pass on of
    /// theirs (parentheses, a block to its tail, an `if` / `match` to its arms, an array to its elements, a tuple to its
    /// elements, a borrow to its operand).
    pub fn expectation_of(&mut self, bi: usize, g: u32) -> Option<(u32, u32)> {
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let mut n = g - base;
        // What each expression on the way up takes of its parent's expectation: 0 the same, 1 the element of an array or
        // slice, 2 + i the tuple element i, 1 << 31 the referent of a reference or raw pointer.
        let mut steps: Vec<u32> = vec![];
        for _ in 0..32 {
            if let Some(&(t, rvalue)) = self.expect_at.get(&(base + n)) {
                return self.project_expectation(t, rvalue, &steps).map(|r| (t, r));
            }
            let p = b.parent[n as usize];
            if p == NONE || p as usize >= b.len() {
                return None;
            }
            match b.kind[p as usize] {
                k::E_PAREN if b.fl(p) & k::F_ASCRIBE == 0 => n = p,
                // A block's tail: the block's type is the tail's (the last statement, an expression without `;`).
                k::STMT_EXPR => {
                    let blk = b.parent[p as usize];
                    if blk == NONE || b.kind[blk as usize] != k::E_BLOCK {
                        return None;
                    }
                    if b.fl(blk) & (k::F_TRY | k::F_CONST) != 0 || Self::coro_block_flavor(b, blk).is_some() {
                        return None;
                    }
                    let last = b
                        .children(blk)
                        .filter(|&c| matches!(b.kind[c as usize], k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI))
                        .last();
                    if last != Some(p) {
                        return None;
                    }
                    n = blk;
                }
                // An `if`'s branch (not a condition), with an `else`: the arms have the `if`'s expectation.
                k::E_IF => {
                    let cs = b.kid_list(p);
                    let has_else = b.fl(p) & k::F_HAS_ELSE != 0;
                    let pos = cs.iter().position(|&c| c == n)?;
                    let arm = pos % 2 == 1 || (has_else && pos + 1 == cs.len());
                    if !arm || !has_else {
                        return None;
                    }
                    n = p;
                }
                // A `match` arm's body.
                k::ARM => {
                    if b.kid_list(p).last() != Some(&n) {
                        return None;
                    }
                    let m = b.parent[p as usize];
                    if m == NONE || b.kind[m as usize] != k::E_MATCH {
                        return None;
                    }
                    n = m;
                }
                // An element of an array literal, the element of a repeat expression (not its count): rustc's
                // `check_expr_array` / `check_expr_repeat` expect the expected array's element type.
                k::E_ARRAY => {
                    steps.push(1);
                    n = p;
                }
                k::E_REPEAT if b.kid_list(p).first() == Some(&n) => {
                    steps.push(1);
                    n = p;
                }
                // `check_expr_tuple`: element `i` expects the expected tuple's element `i`.
                k::E_TUPLE => {
                    let i = b.kid_list(p).iter().position(|&c| c == n)?;
                    steps.push(2 + i as u32);
                    n = p;
                }
                // `check_expr_addr_of`: the operand expects the expected reference's referent.
                k::E_REF if b.fl(p) & k::F_REF_RAW == 0 => {
                    steps.push(1 << 31);
                    n = p;
                }
                _ => return None,
            }
        }
        None
    }

    /// The expectation `steps` (from `expectation_of`, innermost first) make of the expected type `t` (`rvalue`: rustc's
    /// `ExpectRvalueLikeUnsized`, which only an array's elements read): the resolved type if it is an `ExpectHasType`
    /// with a known head.
    fn project_expectation(&mut self, t: u32, rvalue: bool, steps: &[u32]) -> Option<u32> {
        let (mut t, mut rvalue) = (t, rvalue);
        for &st in steps.iter().rev() {
            let s = self.shallow(t);
            let e = self.ent(s);
            (t, rvalue) = match st {
                // (`to_option`: also an unsized expectation.)
                1 if matches!(e[0], tk::ARRAY | tk::SLICE) => (e[1], false),
                // A call is no place: the operand's expectation is `rvalue_hint` of the referent.
                0x8000_0000 if !rvalue && matches!(e[0], tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT) => {
                    (e[1], self.unsized_tail(e[1]))
                }
                i if !rvalue && (2..0x8000_0000).contains(&i) && e[0] == tk::TUPLE => {
                    (*self.s.tcx.list(e[1]).get(i as usize - 2)?, false)
                }
                _ => return None,
            };
        }
        let s = self.shallow(t);
        (!rvalue && !self.is_infer(s)).then_some(t)
    }

    /// The bound type of variable `v` in the table or in `extra` (the relation's own bindings).
    fn bound_in(&self, v: u32, extra: &[(u32, u32)]) -> u32 {
        match self.inf.ivar.get(v as usize) {
            Some(&b) if b != UNSET => b,
            _ => extra.iter().find(|x| x.0 == v).map_or(UNSET, |x| x.1),
        }
    }

    /// Follows the bindings at the head of `t`, the relation's own included (no path compression: the table stays as
    /// it is).
    fn head_in(&self, mut t: u32, extra: &[(u32, u32)]) -> u32 {
        for _ in 0..MAX_STEPS {
            let Some((v, _)) = self.s.tcx.as_infer(t) else { break };
            let b = self.bound_in(v, extra);
            if b == UNSET {
                break;
            }
            t = b;
        }
        t
    }

    /// Whether variable `v` occurs in `t` (following bindings); also when the walk is too long to tell.
    fn occurs_in(&self, v: u32, t: u32, extra: &[(u32, u32)]) -> bool {
        self.var_in(t, extra, &|w| w == v)
    }

    /// Whether a variable `hit` accepts occurs in `t`, bound or not (following bindings); also when the walk is too long
    /// to tell.
    fn var_in(&self, t: u32, extra: &[(u32, u32)], hit: &dyn Fn(u32) -> bool) -> bool {
        let tcx = &self.s.tcx;
        let (mut stack, mut kids) = (vec![t], vec![]);
        let mut n = 0;
        while let Some(x) = stack.pop() {
            n += 1;
            if n > MAX_STEPS {
                return true;
            }
            if x == UNSET || x == 0 || x & CONST_TAG != 0 || tcx.flags(x) & tf::HAS_INFER == 0 {
                continue;
            }
            if let Some((w, _)) = tcx.as_infer(x) {
                if hit(w) {
                    return true;
                }
                let b = self.bound_in(w, extra);
                if b != UNSET {
                    stack.push(b);
                }
                continue;
            }
            kids.clear();
            tcx.kids(x, &mut kids);
            stack.extend_from_slice(&kids);
        }
        false
    }

    /// The types the arguments of the call at global node `g` coerce to, for the formal inputs `ins` and output `out`:
    /// where the call has an expected type, the expected inputs (`expected_inputs`) that are sized (rustc's
    /// `rvalue_hint`: `Box::new(x)` against `Box<dyn Tr>` expects no `dyn Tr` of `x`), each formal input equated with
    /// its expected one; the formal inputs otherwise.
    pub fn arg_targets(&mut self, bi: usize, g: u32, ins: &[u32], out: u32) -> (Vec<u32>, Vec<Option<u32>>) {
        let mut targets = ins.to_vec();
        let mut rvalue = vec![None; ins.len()];
        if ins.is_empty() || self.s.tcx.arg_flags(out) & tf::HAS_INFER == 0 {
            return (targets, rvalue);
        }
        let Some((raw, exp)) = self.expectation_of(bi, g) else { return (targets, rvalue) };
        // An opaque return type in its defining body expects nothing (rustc's `expected_inputs_for_expected_output`
        // returns none for it): the variable that stands for it, bound or not.
        if !self.opaque_vars.is_empty() {
            let ov = std::mem::take(&mut self.opaque_vars);
            let held = self.var_in(raw, &[], &|w| ov.contains(&w));
            self.opaque_vars = ov;
            if held {
                return (targets, rvalue);
            }
        }
        // The call's own equalities so far (its receiver's adjusted type, its turbofish) go in first: rustc relates the
        // output as instantiated with them.
        self.inf.drain_own(&mut self.s.tcx);
        let Some(ie) = self.expected_inputs(out, exp, ins) else { return (targets, rvalue) };
        for (j, e) in ie.into_iter().enumerate() {
            let Some(e) = e else { continue };
            if self.unsized_tail(e) {
                // `ExpectRvalueLikeUnsized`: no coercion target, but an array argument's elements read it.
                rvalue[j] = Some(e);
                continue;
            }
            self.unify(ins[j], e);
            targets[j] = e;
        }
        (targets, rvalue)
    }

    /// Relates the formal output `out` to the expected type `exp` without binding anything (rustc's snapshot) and returns,
    /// for each input of `ins` that holds a variable the relation binds, the input resolved with those bindings (`None`
    /// for the others: their expected input is the formal one); `None` when the two do not unify (rustc then has no
    /// expected inputs) or nothing is bound. Projections and consts relate to anything (they say nothing here).
    pub fn expected_inputs(&mut self, out: u32, exp: u32, ins: &[u32]) -> Option<Vec<Option<u32>>> {
        let mut extra: Vec<(u32, u32)> = vec![];
        let mut stack = vec![(out, exp)];
        let (mut ka, mut kb) = (vec![], vec![]);
        let mut steps = 0;
        while let Some((a, b)) = stack.pop() {
            steps += 1;
            if steps > MAX_STEPS {
                return None;
            }
            if a == b || a == UNSET || b == UNSET || a == 0 || b == 0 || (a | b) & CONST_TAG != 0 {
                continue;
            }
            let (a, b) = (self.head_in(a, &extra), self.head_in(b, &extra));
            if a == b {
                continue;
            }
            let tcx = &self.s.tcx;
            let (ea, eb) = (tcx.ent(a), tcx.ent(b));
            match (ea[0] == tk::INFER, eb[0] == tk::INFER) {
                (true, true) => {
                    let (ca, cb) = (ea[2], eb[2]);
                    if ca != 0 && cb != 0 && ca != cb {
                        return None;
                    }
                    // The more specific class is the root.
                    if ca == 0 {
                        extra.push((ea[1], b))
                    } else {
                        extra.push((eb[1], a))
                    }
                    continue;
                }
                (true, false) | (false, true) => {
                    let (v, other) = if ea[0] == tk::INFER { (ea, b) } else { (eb, a) };
                    let ok = match v[2] {
                        1 => matches!(tcx.kind(other), tk::INT | tk::UINT | tk::ERROR),
                        2 => matches!(tcx.kind(other), tk::FLOAT | tk::ERROR),
                        _ => true,
                    };
                    if !ok || self.occurs_in(v[1], other, &extra) {
                        return None;
                    }
                    extra.push((v[1], other));
                    continue;
                }
                _ => {}
            }
            if matches!(ea[0], tk::ALIAS_PROJ | tk::ERROR) || matches!(eb[0], tk::ALIAS_PROJ | tk::ERROR) {
                continue;
            }
            if ea[0] != eb[0] {
                return None;
            }
            match ea[0] {
                tk::PARAM if ea[1] != eb[1] => return None,
                tk::FOREIGN | tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::STR | tk::NEVER => {
                    return None;
                }
                tk::ADT | tk::FN_DEF | tk::CLOSURE | tk::ALIAS_OPAQUE | tk::ALIAS_INHERENT | tk::ALIAS_FREE
                    if ea[1] != eb[1] =>
                {
                    return None;
                }
                tk::FN_PTR if tcx.list(ea[1])[0] != tcx.list(eb[1])[0] => return None,
                tk::DYN => {
                    let (la, lb) = (tcx.list(ea[1]), tcx.list(eb[1]));
                    let (da, db) = (dyn_parts(la), dyn_parts(lb));
                    if da.principal != db.principal
                        || la[da.autos.clone()] != lb[db.autos.clone()]
                        || da.args.len() != db.args.len()
                    {
                        return None;
                    }
                }
                _ => {}
            }
            ka.clear();
            kb.clear();
            tcx.kids(a, &mut ka);
            tcx.kids(b, &mut kb);
            if ka.len() != kb.len() {
                return None;
            }
            stack.extend(ka.iter().copied().zip(kb.iter().copied()).rev());
        }
        if extra.is_empty() {
            return None;
        }
        let touched: Vec<bool> =
            ins.iter().map(|&x| self.var_in(x, &[], &|w| extra.iter().any(|e| e.0 == w))).collect();
        if !touched.contains(&true) {
            return None;
        }
        // Resolve the inputs with the relation's bindings in the table, then take them out again (each was a free
        // variable's).
        for &(v, t) in &extra {
            self.inf.ivar[v as usize] = t;
        }
        let r = ins.iter().zip(&touched).map(|(&x, &t)| t.then(|| self.resolve(x))).collect();
        for &(v, _) in &extra {
            self.inf.ivar[v as usize] = UNSET;
        }
        Some(r)
    }

    /// Whether the expression `n` is surely checked without an expected type (rustc's `NoExpectation`): the
    /// initializer of a `let` without a type, a method receiver, the base of a field access or of indexing, a `for`
    /// loop's iterator, a `match` scrutinee, an expression statement; through parentheses and borrows (`&[..]` has the
    /// borrow's expectation).
    pub(crate) fn surely_unexpected(&self, bi: usize, n: u32) -> bool {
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

    /// Whether expression `n` is checked against an expected type: the operand of `return`, the initializer of an
    /// annotated `let`, an argument, a field's value, an assigned value, or (through parentheses, block tails, `if` /
    /// `match` arms, `break` values, array and tuple elements and borrows) a part of one of those.
    pub(crate) fn in_expected_position(&self, bi: usize, n: u32) -> bool {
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
    pub(crate) fn ref_operand_expects(&mut self, bi: usize, o: u32) {
        let b = self.bodies[bi];
        let o = b.unparen(o);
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

    /// Expression `e` is checked against the known type `t` (rustc's `ExpectHasType`: an annotated `let`'s initializer,
    /// a `return` operand; rule 200). An `if` with `else`, a `match`, a `loop` with a `break` or a block there has that
    /// type: the arms of an `if` / `match` and the `break` values coerce to it (its `CoerceMany` target), not to the
    /// first one's type (`let d: &dyn Debug = match r { Ok(ref s) => s, Err(_) => v }` unsizes both arms), and a block's
    /// tail coerces to it, as for a fn body's tail.
    pub(crate) fn expect_has_type(&mut self, bi: usize, e: u32, t: u32) {
        let b = self.bodies[bi];
        let e = b.unparen(e);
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

    /// Global node `g`'s body, the body's base and `g`'s local node with the parentheses around it peeled.
    fn unparen_at(&self, g: u32) -> (&Body, u32, u32) {
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        (b, base, b.unparen(g - base))
    }

    /// Whether node `g` is a borrow (through parentheses) whose operand waits for the borrow's expected referent
    /// (`Chk::ref_expect`, rule 780).
    pub(crate) fn borrow_of_ref_operand(&self, g: u32) -> bool {
        if g == NONE {
            return false;
        }
        let (b, base, n) = self.unparen_at(g);
        b.kind[n as usize] == k::E_REF
            && b.fl(n) & k::F_REF_RAW == 0
            && self.ref_expect.contains_key(&(base + b.unparen(b.kid_list(n)[0])))
    }

    /// A call (through parentheses) whose arguments waited for its expected output (rule 782) meets an unsizing site
    /// that decides nothing of them: they decide.
    pub(crate) fn release_expected_call(&mut self, g: u32) {
        if g == NONE || self.ref_expect.is_empty() {
            return;
        }
        let (b, base, n) = self.unparen_at(g);
        if matches!(b.kind[n as usize], k::E_CALL | k::E_METHOD) {
            self.ref_expect.remove(&(base + n));
        }
    }

    /// Whether node `g` is an argument of a call whose arguments wait for its expected output (rule 782).
    pub(crate) fn arg_of_expected_call(&self, g: u32) -> bool {
        if g == NONE || self.ref_expect.is_empty() {
            return false;
        }
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let p = b.parent[(g - base) as usize];
        p != NONE && matches!(b.kind[p as usize], k::E_CALL | k::E_METHOD) && self.ref_expect.contains_key(&(base + p))
    }

    /// Whether node `g` (through parentheses) is a block, `if` or `match` in an expected position (rule 781), or a
    /// call whose arguments wait for its expected output (rule 782).
    pub(crate) fn expected_node(&self, g: u32) -> bool {
        if g == NONE || self.ref_expect.is_empty() {
            return false;
        }
        let (_, base, n) = self.unparen_at(g);
        self.ref_expect.contains_key(&(base + n))
    }

    /// Whether node `g` is an arm of an `if` / `match` that waits for its expected type (rules 780, 781).
    pub(crate) fn arm_of_ref_operand(&self, g: u32) -> bool {
        if g == NONE || self.ref_expect.is_empty() {
            return false;
        }
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let mut p = b.parent[(g - base) as usize];
        if p != NONE && b.kind[p as usize] == k::ARM {
            p = b.parent[p as usize];
        }
        // (A `break` value of a labeled block in an expected position: its arms are the `break`s and the tail.)
        if p != NONE && b.kind[p as usize] == k::E_BREAK {
            let tg = self.target[(base + p) as usize];
            return tg != NONE && self.ref_expect.contains_key(&tg);
        }
        p != NONE && matches!(b.kind[p as usize], k::E_IF | k::E_MATCH) && self.ref_expect.contains_key(&(base + p))
    }

    /// The type a `let` annotation gives the call whose argument is node `arg` (`let b: Big = take(&mut x)`), through
    /// parentheses; `None` for any other call.
    pub(crate) fn let_expectation(&mut self, arg: u32) -> Option<u32> {
        let bi = self.body_of(arg);
        let base = self.bi[bi].base;
        let b = &self.bodies[bi];
        let call = b.parent[(arg - base) as usize];
        if call == NONE || b.kind[call as usize] != k::E_CALL {
            return None;
        }
        let mut c = call;
        let mut p = b.parent[c as usize];
        while p != NONE && b.kind[p as usize] == k::E_PAREN {
            c = p;
            p = b.parent[c as usize];
        }
        if p == NONE || b.kind[p as usize] != k::STMT_LET || b.fl(p) & k::F_HAS_TY == 0 {
            return None;
        }
        let kids = b.kid_list(p);
        if kids.get(2) != Some(&c) {
            return None;
        }
        Some(self.ty[(base + kids[0]) as usize])
    }

    /// rustc's expected inputs from the expected output, for pointer inputs: an input `*mut ?U` (`&?U`) whose `?U`
    /// is an argument of the ADT output, when the call's value coerces to a known instance of that ADT, gets the
    /// instance's argument (`Box::from_raw_in(raw as *mut [T; 1], alloc)` as a `Box<[T], A>` tail: `?U = [T]`, and the
    /// argument unsizes; unifying with the argument first made the box `Box<[T; 1]>`).
    pub(crate) fn expected_pointee_inputs(&mut self, bi: usize, g: u32, ins: &[u32], out: u32) {
        let so = self.shallow(out);
        if self.kind(so) != tk::ADT {
            return;
        }
        let oargs = self.list(self.ent(so)[2]);
        let mut wanted = vec![];
        for &i in ins {
            let si = self.shallow(i);
            if !matches!(self.kind(si), tk::PTR_MUT | tk::PTR_CONST | tk::REF | tk::REF_MUT) {
                continue;
            }
            let pv = self.shallow(self.ent(si)[1]);
            if !self.is_unresolved_var(pv) {
                continue;
            }
            if let Some(k) =
                oargs.iter().position(|&x| x & concorde_ty::consts::CONST_TAG == 0 && self.shallow(x) == pv)
            {
                wanted.push((pv, k));
            }
        }
        if wanted.is_empty() {
            return;
        }
        let t = self.shallow(self.ty[g as usize]);
        let mut expected = None;
        let mut k = 0;
        while let Some(j) = self.body_item(bi as u32, k) {
            k += 1;
            let q = self.pend[j];
            if !q.alive || q.kind != pk::COERCE || self.shallow(q.a) != t {
                continue;
            }
            let e = self.shallow(q.b);
            if self.kind(e) == tk::ADT && self.ent(e)[1] == self.ent(so)[1] {
                expected = Some(e);
                break;
            }
        }
        let Some(e) = expected else { return };
        let eargs = self.list(self.ent(e)[2]);
        for (pv, k) in wanted {
            if let Some(&ea) = eargs.get(k) {
                self.unify(pv, ea);
            }
        }
    }

    /// Whether input `inp` is `&?T` / `&mut ?T` with `?T` the call's output `out` (`mem::take(dest: &mut T) -> T`,
    /// `Clone::clone(&self) -> Self`): a `let` annotation of the call's value may decide `?T` (`fire_coerce`).
    pub(crate) fn pointee_is_output(&mut self, inp: u32, out: u32) -> bool {
        let t = self.shallow(inp);
        if !matches!(self.kind(t), tk::REF | tk::REF_MUT) {
            return false;
        }
        let pt = self.shallow(self.ent(t)[1]);
        self.is_unresolved_var(pt) && self.shallow(out) == pt
    }

    /// Whether input `inp` is an unresolved variable `?T` that the output `out` holds (`Some(x)`, `gid(x)`,
    /// `Box::new(x)`): the call's expected output decides it (rule 782).
    pub(crate) fn input_in_output(&mut self, inp: u32, out: u32) -> bool {
        let t = self.shallow(inp);
        let Some((v, _)) = self.s.tcx.as_infer(t) else { return false };
        self.is_unresolved_var(t) && self.mentions_var(out, v)
    }

    /// Whether `t` holds the inference variable `v` (bindings not followed).
    pub(crate) fn mentions_var(&self, t: u32, v: u32) -> bool {
        self.s.tcx.any_node(t, tf::HAS_INFER, &|tcx, y| tcx.as_infer(y).is_some_and(|(w, _)| w == v))
    }
}
