//! A call's expected type and the argument types it expects (rustc's `expected_inputs_for_expected_output`,
//! `docs/TYPES.md` rule 720).
//!
//! rustc checks a call against the type its context expects. It relates the callee's formal output to that type in a
//! snapshot it rolls back (`fudge_inference_if_ok`), reads the formal inputs off it, and checks and coerces each argument
//! to such an expected input (unless that type is unsized: `Expectation::rvalue_hint`); the formal input is then equated
//! with the coerced type. So the expectation decides the target of the argument's coercion before the argument's
//! expression is checked, and binds the callee's parameters only through that coercion: `Ref::from_raw(NonNull::from(x))`
//! against `Ref<dyn Display>` coerces `NonNull<u32>` (the source, whose `From` impl decided it) to `NonNull<dyn Display>`.
//! Here the expected type is a coercion site's target (`expect_at`), found through the parentheses, block tails and `if` /
//! `match` arms around the call that pass theirs on.

use crate::ast::{NONE, k};
use crate::cx::Chk;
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
}
